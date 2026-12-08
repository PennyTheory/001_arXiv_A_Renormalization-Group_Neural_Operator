from __future__ import annotations

import datetime as dt
import math
import time
from pathlib import Path

import numpy as np
import torch

from common import (
    STUDY,
    atomic_json,
    dns_implementation_hash,
    ensure_layout,
    file_sha256,
    fitted_slope,
    gpu_info,
    initial_state,
    load_checkpoint,
    load_protocol,
    make_sim,
    protocol_hash,
    require_cuda,
    rfft_geometry,
    save_checkpoint,
    spectrum_from_rfft,
)

METRIC_NAMES = [
    "mean",
    "mean_square",
    "abs_max",
    "velocity_rms",
    "kinetic_energy",
    "model_rfft_energy",
    "high_tail_energy_fraction",
    "cfl_proxy",
]


def new_progress(protocol: dict) -> dict:
    return {
        "study_id": protocol["study_id"],
        "protocol_sha256": protocol_hash(),
        "status": "running",
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seeds": {
            str(seed): {
                "phase": "pending",
                "spinup_steps_completed": 0,
                "next_snapshot": 0,
                "dns_steps_completed": 0,
            }
            for seed in protocol["dns"]["trajectory_seeds"]
        },
    }


def open_arrays(protocol: dict, resume: bool):
    dns = protocol["dns"]
    n = int(dns["N"])
    nseed = len(dns["trajectory_seeds"])
    nframe = int(dns["saved_frames_per_trajectory"])
    max_shell = int(math.ceil(math.sqrt(3.0) * n / 2.0)) + 1
    mode = "r+" if resume else "w+"
    data = np.lib.format.open_memmap(
        STUDY / "data" / "turb3d_256_velocity.npy",
        mode=mode,
        dtype=np.float32,
        shape=(nseed, nframe, 3, n, n, n),
    )
    spectra = np.lib.format.open_memmap(
        STUDY / "data" / "streaming_spectra.npy",
        mode=mode,
        dtype=np.float64,
        shape=(nseed, nframe, max_shell),
    )
    metrics = np.lib.format.open_memmap(
        STUDY / "data" / "streaming_frame_metrics.npy",
        mode=mode,
        dtype=np.float64,
        shape=(nseed, nframe, len(METRIC_NAMES)),
    )
    return data, spectra, metrics


def checkpoint_for(seed: int) -> Path:
    return STUDY / "checkpoints" / f"seed_{seed}_state.pt"


def flush_and_checkpoint(data, spectra, metrics, path, uhat, metadata, progress_path, progress):
    data.flush()
    spectra.flush()
    metrics.flush()
    save_checkpoint(path, uhat, metadata)
    atomic_json(progress_path, progress)


def main() -> None:
    ensure_layout()
    protocol = load_protocol()
    dns = protocol["dns"]
    pilot_path = STUDY / "results" / "pilot_result.json"
    if not pilot_path.exists():
        raise RuntimeError("Pilot result is missing; run pilot_dns.py first")
    import json
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    if pilot.get("protocol_sha256") != protocol_hash() or not pilot.get("passed"):
        raise RuntimeError("Full DNS is forbidden because the locked pilot did not pass")

    progress_path = STUDY / "checkpoints" / "generation_progress.json"
    data_path = STUDY / "data" / "turb3d_256_velocity.npy"
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("protocol_sha256") != protocol_hash():
            raise RuntimeError("Generation progress belongs to another protocol")
        resume = True
    else:
        if data_path.exists():
            raise RuntimeError("Data file exists without progress metadata; refusing overwrite")
        progress = new_progress(protocol)
        atomic_json(progress_path, progress)
        resume = False

    if progress.get("status") == "complete":
        print("DNS generation is already complete")
        return

    data, spectra, metrics = open_arrays(protocol, resume)
    device = require_cuda()
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    n = int(dns["N"])
    dt_dns = float(dns["timestep"])
    dx = 2.0 * math.pi / n
    high_start = int(protocol["spectral_diagnostics"]["high_tail_start_shell"])

    for trajectory, seed_value in enumerate(dns["trajectory_seeds"]):
        seed = int(seed_value)
        state = progress["seeds"][str(seed)]
        if state["phase"] == "complete":
            continue
        sim = make_sim(protocol)
        shell, conjugate_weight, outside = rfft_geometry(sim)
        checkpoint_path = checkpoint_for(seed)

        if checkpoint_path.exists() and state["phase"] != "pending":
            uhat, metadata = load_checkpoint(checkpoint_path, device)
            if int(metadata["seed"]) != seed:
                raise RuntimeError(f"Seed mismatch in {checkpoint_path}")
            for key in ("phase", "spinup_steps_completed", "next_snapshot", "dns_steps_completed"):
                state[key] = metadata[key]
            atomic_json(progress_path, progress)
        elif seed == int(protocol["pilot"]["trajectory_seed"]):
            pilot_checkpoint = STUDY / pilot["checkpoint"]
            uhat, metadata = load_checkpoint(pilot_checkpoint, device)
            state.update({
                "phase": "snapshots",
                "spinup_steps_completed": int(dns["spinup_steps"]),
                "dns_steps_completed": int(dns["spinup_steps"]),
                "next_snapshot": 0,
            })
            save_checkpoint(checkpoint_path, uhat, {"seed": seed, **state})
            atomic_json(progress_path, progress)
        else:
            uhat = initial_state(sim, seed)
            state["phase"] = "spinup"
            atomic_json(progress_path, progress)

        if state["phase"] == "spinup":
            target = int(dns["spinup_steps"])
            interval = int(dns["checkpoint_spinup_interval"])
            for step in range(int(state["spinup_steps_completed"]), target):
                uhat = sim.step(uhat, dt_dns)
                done = step + 1
                if done % 100 == 0:
                    print(f"seed={seed} spinup {done}/{target}", flush=True)
                if done % interval == 0 or done == target:
                    if not torch.isfinite(uhat).all():
                        raise FloatingPointError(f"Non-finite state for seed {seed} at spinup {done}")
                    state["spinup_steps_completed"] = done
                    state["dns_steps_completed"] = done
                    save_checkpoint(checkpoint_path, uhat, {"seed": seed, **state})
                    atomic_json(progress_path, progress)
            state["phase"] = "snapshots"
            state["next_snapshot"] = 0
            save_checkpoint(checkpoint_path, uhat, {"seed": seed, **state})
            atomic_json(progress_path, progress)

        stride = int(dns["snapshot_stride"])
        nframe = int(dns["saved_frames_per_trajectory"])
        checkpoint_interval = int(dns["checkpoint_snapshot_interval"])
        for frame in range(int(state["next_snapshot"]), nframe):
            for _ in range(stride):
                uhat = sim.step(uhat, dt_dns)
            if not torch.isfinite(uhat).all():
                raise FloatingPointError(f"Non-finite state for seed {seed}, frame {frame}")

            u32 = torch.fft.irfftn(uhat, s=(n,) * 3, dim=(1, 2, 3)).to(torch.float32)
            stored_hat = torch.fft.rfftn(u32, dim=(1, 2, 3))
            spectrum = spectrum_from_rfft(stored_hat, n, shell, conjugate_weight.to(torch.float32))
            energy_mode = (
                0.5 * stored_hat.abs().square().sum(0) * conjugate_weight.to(torch.float32)
                / float(n**6)
            )
            total_energy = energy_mode.sum()
            high_fraction = spectrum[high_start:].sum() / total_energy.clamp_min(1e-30)
            frame_metrics = np.array([
                float(u32.mean(dtype=torch.float64).item()),
                float(u32.square().mean(dtype=torch.float64).item()),
                float(u32.abs().max().item()),
                float(torch.sqrt(u32.square().mean()).item()),
                float(total_energy.item()),
                float(stored_hat.abs().square().sum().item() / n**3),
                float(high_fraction.item()),
                float((dt_dns * u32.abs().sum(0).max() / dx).item()),
            ], dtype=np.float64)
            data[trajectory, frame] = u32.cpu().numpy()
            spectra[trajectory, frame] = spectrum.detach().cpu().numpy()
            metrics[trajectory, frame] = frame_metrics
            state["next_snapshot"] = frame + 1
            state["dns_steps_completed"] += stride
            print(
                f"seed={seed} frame={frame+1}/{nframe} "
                f"KE={frame_metrics[4]:.6g} tail={frame_metrics[6]:.3e} "
                f"CFL={frame_metrics[7]:.3f}",
                flush=True,
            )
            if (frame + 1) % checkpoint_interval == 0 or frame + 1 == nframe:
                flush_and_checkpoint(
                    data, spectra, metrics, checkpoint_path, uhat,
                    {"seed": seed, **state}, progress_path, progress,
                )

        state["phase"] = "complete"
        flush_and_checkpoint(
            data, spectra, metrics, checkpoint_path, uhat,
            {"seed": seed, **state}, progress_path, progress,
        )

    first20 = metrics[0, :20]
    mean = float(np.mean(first20[:, METRIC_NAMES.index("mean")]))
    mean_square = float(np.mean(first20[:, METRIC_NAMES.index("mean_square")]))
    scale = math.sqrt(max(mean_square - mean * mean, 0.0))
    reference_stride = int(protocol["spectral_diagnostics"]["reference_frame_stride"])
    bands = [protocol["spectral_diagnostics"]["common_fit_shells_inclusive"]]
    bands += protocol["spectral_diagnostics"]["extended_fit_shells_inclusive"]
    references = []
    for trajectory in range(len(dns["trajectory_seeds"])):
        reference_raw = np.mean(spectra[trajectory, ::reference_stride], axis=0)
        references.append({
            "trajectory": trajectory,
            "seed": int(dns["trajectory_seeds"][trajectory]),
            "frame_indices": list(range(0, int(dns["saved_frames_per_trajectory"]), reference_stride)),
            "slopes": {f"k{lo}_to_{hi}": fitted_slope(reference_raw, [lo, hi]) for lo, hi in bands},
            "maximum_high_tail_energy_fraction": float(np.max(metrics[trajectory, :, 6])),
            "maximum_cfl_proxy": float(np.max(metrics[trajectory, :, 7])),
        })

    print("Computing SHA-256 of the full DNS file", flush=True)
    digest = file_sha256(data_path)
    summary = {
        "study_id": protocol["study_id"],
        "protocol_sha256": protocol_hash(),
        "dns_implementation_sha256": dns_implementation_hash(),
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "data_file": str(data_path.relative_to(STUDY)),
        "data_sha256": digest,
        "data_shape": list(data.shape),
        "data_dtype": str(data.dtype),
        "data_nbytes": int(data.nbytes),
        "normalization_scale_first_20_frames_trajectory_0": scale,
        "metric_names": METRIC_NAMES,
        "references": references,
        "elapsed_seconds_this_invocation": time.time() - started,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "gpu": gpu_info(),
    }
    atomic_json(STUDY / "results" / "dns_generation_summary.json", summary)
    progress["status"] = "complete"
    progress["completed_utc"] = summary["completed_utc"]
    atomic_json(progress_path, progress)
    print(f"DNS GENERATION COMPLETE sha256={digest}", flush=True)


if __name__ == "__main__":
    main()
