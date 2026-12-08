"""Train and evaluate a genuinely learned, bounded 3-D closure correction.

Training uses trajectory 0 of the 48^3 data only.  The final checkpoint is selected
on later, non-overlapping trajectory-0 windows.  Trajectory 1 remains untouched until
the locked 48^3 test.  The same learned controller weights are then transferred to
128^3 and 256^3; only the previously calibrated classical CL anchor, physical time
step, cutoff and energy set-point remain resolution-specific.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from experiments.generate_data3d import DT as DT48_DNS, STRIDE as STRIDE48
from experiments.gen_data3d_128 import DT as DT128_DNS, STRIDE as STRIDE128
from rgno.spectral import kinetic_energy_spectrum3d
from rgno.sweep import BoundedLearnedEddyCorrection3d, PortHamiltonianRGNO3dEddy

ROOT = Path(__file__).resolve().parents[1]
DEV = "cuda"
CL = 0.267 * 1.4 ** -1.5
OUT = ROOT / "results" / "bounded_learned_3d_closure.json"
CKPT = ROOT / "results" / "checkpoints" / "bounded_learned_3d_closure.pt"


def atomic_json(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def spectrum(field):
    _, energy = kinetic_energy_spectrum3d(field)
    return energy.detach().cpu().numpy()


def differentiable_log_spectrum(field, shell_matrix, band):
    power = torch.fft.fftn(field, dim=(-3, -2, -1)).abs().square().sum(1).flatten(1)
    shell_energy = power @ shell_matrix.T
    return torch.log(shell_energy.clamp_min(1e-8))[:, band]


def shell_matrix(n, device):
    k = torch.fft.fftfreq(n, d=1.0 / n, device=device)
    kx, ky, kz = torch.meshgrid(k, k, k, indexing="ij")
    shell = torch.sqrt(kx.square() + ky.square() + kz.square()).round().long().flatten()
    count = int(shell.max()) + 1
    matrix = F.one_hot(shell, num_classes=count).T.to(torch.float32)
    return matrix


def data48_metadata(data):
    scale = float(torch.tensor(np.asarray(data[0, :40])).std())
    sample = torch.tensor(np.asarray(data[0, ::8]), device=DEV) / scale
    estar = float(
        torch.fft.rfftn(sample, dim=(2, 3, 4)).abs().square().sum((1, 2, 3, 4)).mean()
        / 48**3
    )
    del sample
    return scale, estar


def make_model(n, kc, nsub, dt, estar, nu0_scale, controller_state=None):
    model = BoundedLearnedEddyCorrection3d(
        N=n, nsub=nsub, kc=kc, dt0=dt, Estar=estar,
        nu0=CL * nu0_scale, correction_bins=8, hidden=24,
        max_log_correction=0.7,
    ).to(DEV)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("controller."))
    if controller_state is not None:
        model.controller.load_state_dict(controller_state)
    return model


def train_model(quick=False):
    data = np.load(ROOT / "results" / "data" / "turb3d_hermitian.npy", mmap_mode="r")
    scale, estar = data48_metadata(data)
    train = torch.tensor(np.asarray(data[0]), dtype=torch.float32) / scale
    matrix = shell_matrix(48, DEV)
    band = torch.arange(3, 16, device=DEV)
    starts = [20, 70, 120] if not quick else [20]
    horizon = 24 if not quick else 4
    chunks = 4 if not quick else 1
    epochs = 18 if not quick else 1
    model = make_model(48, 16.0, 4, DT48_DNS * STRIDE48, estar, 0.003)
    optimizer = torch.optim.AdamW(model.controller.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    best = None
    started = time.time()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for start in starts:
            state = train[start:start + 1].to(DEV)
            for chunk_index in range(chunks):
                optimizer.zero_grad(set_to_none=True)
                loss = 0.0
                for offset in range(1, horizon // chunks + 1):
                    state = checkpoint(model, state, use_reentrant=False)
                    target_index = start + chunk_index * (horizon // chunks) + offset
                    target = train[target_index:target_index + 1].to(DEV)
                    predicted_log = differentiable_log_spectrum(state, matrix, band)
                    target_log = differentiable_log_spectrum(target, matrix, band)
                    loss = loss + F.mse_loss(predicted_log, target_log)
                    if chunk_index == 0 and offset <= 2:
                        loss = loss + 0.1 * F.mse_loss(state, target)
                loss = loss / (horizon // chunks)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.controller.parameters(), 1.0)
                optimizer.step()
                epoch_loss += float(loss.detach())
                state = state.detach()
        scheduler.step()
        validation = None
        if quick or (epoch + 1) % 3 == 0 or epoch == epochs - 1:
            validation = evaluate_resolution(
                model, data, scale, [(0, 190), (0, 220)],
                reference_frames=(0, range(180, 260, 10)), band=np.arange(3, 16),
                steps=40 if quick else 120, spectrum_start=20 if quick else 60,
                spectrum_stride=10,
            )
            score = validation["spectral_log_rmse"]
            if score is not None and (best is None or score < best[0]):
                best = (score, epoch, {
                    key: value.detach().cpu().clone()
                    for key, value in model.controller.state_dict().items()
                })
        score = validation["spectral_log_rmse"] if validation else None
        correction = validation["correction_range"] if validation else None
        print(
            f"epoch={epoch:02d} train={epoch_loss:.4f} "
            f"val_log_rmse={score} correction={correction}",
            flush=True,
        )
    if best is None:
        raise RuntimeError("No finite validation checkpoint")
    model.controller.load_state_dict(best[2])
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(CKPT) + ".tmp")
    torch.save({
        "controller": best[2], "selected_epoch": best[1],
        "validation_log_rmse": best[0], "training_resolution": 48,
    }, temporary)
    os.replace(temporary, CKPT)
    return model, data, scale, estar, {
        "selected_epoch": best[1], "validation_log_rmse": best[0],
        "elapsed_seconds": time.time() - started,
        "train_starts": starts, "training_horizon": horizon,
        "epochs": epochs, "trainable_params": sum(p.numel() for p in model.controller.parameters()),
    }


@torch.no_grad()
def reference_spectrum(data, scale, trajectory, frames):
    values = []
    for frame in frames:
        field = torch.tensor(np.asarray(data[trajectory, frame]), device=DEV) / scale
        values.append(spectrum(field))
    return np.mean(values, axis=0)


@torch.no_grad()
def evaluate_resolution(model, data, scale, initial_conditions, reference_frames,
                        band, steps, spectrum_start, spectrum_stride,
                        reference_override=None):
    if reference_override is None:
        ref_trajectory, ref_indices = reference_frames
        reference = reference_spectrum(data, scale, ref_trajectory, ref_indices)
    else:
        reference = np.asarray(reference_override)
    per_ic = []
    correction_min = float("inf")
    correction_max = 0.0
    numerator = denominator = internal = 0
    for trajectory, frame in initial_conditions:
        state = torch.tensor(np.asarray(data[trajectory, frame]), device=DEV) / scale
        initial_max = float(state.abs().max())
        spectra = []
        finite = True
        for step in range(steps):
            state, diagnostics = model(state[None], return_diagnostics=True)
            state = state[0]
            correction_min = min(correction_min, diagnostics.get("correction_min", 1.0))
            correction_max = max(correction_max, diagnostics.get("correction_max", 1.0))
            numerator += diagnostics["numerator_clamp_activations"]
            denominator += diagnostics["denominator_clamp_activations"]
            internal += diagnostics["n_internal_substeps"]
            if not torch.isfinite(state).all():
                finite = False
                break
            if step >= spectrum_start and step % spectrum_stride == 0:
                spectra.append(spectrum(state))
        item = {"finite": finite}
        if finite and spectra:
            mean_spectrum = np.mean(spectra, axis=0)
            delta = np.log(mean_spectrum[band] + 1e-30) - np.log(reference[band] + 1e-30)
            item.update({
                "amplitude_ratio": float(state.abs().max() / initial_max),
                "spectral_log_rmse": float(np.sqrt(np.mean(np.square(delta)))),
                "slope": float(np.polyfit(np.log(band), np.log(mean_spectrum[band] + 1e-30), 1)[0]),
            })
        per_ic.append(item)
    survivors = [item for item in per_ic if item["finite"] and "slope" in item]
    def mean(name):
        values = [item[name] for item in survivors]
        return float(np.mean(values)) if values else None
    return {
        "n_rollouts": len(per_ic), "nonfinite_count": len(per_ic) - len(survivors),
        "amplitude_ratio": mean("amplitude_ratio"),
        "spectral_log_rmse": mean("spectral_log_rmse"),
        "rollout_slope": mean("slope"),
        "reference_slope": float(np.polyfit(np.log(band), np.log(reference[band] + 1e-30), 1)[0]),
        "numerator_clamp_activations": numerator,
        "denominator_clamp_activations": denominator,
        "n_internal_substeps": internal,
        "correction_range": [correction_min, correction_max],
        "per_initial_condition": per_ic,
    }


def classical_from_learned(model):
    classical = PortHamiltonianRGNO3dEddy(
        N=model.N, nsub=model.nsub, kc=model.kc,
        dt0=float(model.log_dt_b.exp()), Estar=float(model.log_Estar_b.exp()),
        nu0=float(model.log_nu0.exp()), Ccusp=float(model.log_Ccusp.exp()),
    ).to(DEV)
    classical.dloss.data.copy_(model.dloss.data)
    classical.gain.data.copy_(model.gain.data)
    return classical


def evaluate_48(model, data, scale, quick):
    kwargs = dict(
        data=data, scale=scale, initial_conditions=[(1, 20), (1, 70), (1, 120), (1, 170), (1, 220)],
        reference_frames=(1, range(0, 260, 20)), band=np.arange(3, 16),
        steps=30 if quick else 270, spectrum_start=15 if quick else 135,
        spectrum_stride=10 if quick else 20,
    )
    return evaluate_resolution(model, **kwargs)


def main(quick=False, train_only=False):
    if "--transfer-only" in sys.argv:
        transfer()
        return
    model, data48, scale48, estar48, training = train_model(quick=quick)
    output = {
        "protocol": {
            "training_resolution": 48,
            "training_trajectory": 0,
            "validation_trajectory": 0,
            "test_trajectory": 1,
            "controller_transfer": "identical learned controller weights; resolution-specific frozen classical anchors",
            "max_log_correction": model.max_log_correction,
            "checkpoint": str(CKPT.relative_to(ROOT)),
        },
        "training": training,
        "test_48": {
            "classical_anchor": evaluate_48(
                classical_from_learned(model), data48, scale48, quick
            ),
            "bounded_learned": evaluate_48(model, data48, scale48, quick),
        },
    }
    atomic_json(OUT, output)
    print(json.dumps(output, indent=2), flush=True)
    print(f"saved {OUT}")
    if train_only:
        return
    transfer()


def locked_controller_state():
    payload = torch.load(CKPT, map_location="cpu", weights_only=True)
    return payload["controller"]


def compare_pair(learned, data, scale, **evaluation):
    return {
        "classical_anchor": evaluate_resolution(
            classical_from_learned(learned), data=data, scale=scale, **evaluation
        ),
        "bounded_learned": evaluate_resolution(
            learned, data=data, scale=scale, **evaluation
        ),
    }


def transfer_128(controller_state):
    data = np.load(
        ROOT / "results" / "data" / "turb3d_128_hermitian.npy", mmap_mode="r"
    )
    scale = float(np.std(np.asarray(data[0, :20]).astype(np.float32)))
    energy = []
    for frame in range(0, data.shape[1], 12):
        field = torch.tensor(np.asarray(data[0, frame]), device=DEV) / scale
        energy.append(float(
            torch.fft.rfftn(field, dim=(1, 2, 3)).abs().square().sum() / 128**3
        ))
    learned = make_model(
        128, 42.0, 6, DT128_DNS * STRIDE128, float(np.mean(energy)), 0.001,
        controller_state=controller_state,
    ).eval()
    return compare_pair(
        learned, data, scale,
        initial_conditions=[(1, 20), (1, 120)],
        reference_frames=(1, range(0, data.shape[1], 12)),
        band=np.arange(4, 30), steps=600, spectrum_start=300,
        spectrum_stride=25,
    )


def transfer_256(controller_state):
    study = ROOT / "studies" / "three_d_256"
    generation = json.loads(
        (study / "results" / "dns_generation_summary.json").read_text(encoding="utf-8")
    )
    closure = json.loads(
        (study / "results" / "closure_results.json").read_text(encoding="utf-8")
    )
    protocol = json.loads((study / "protocol.json").read_text(encoding="utf-8"))
    data = np.load(study / generation["data_file"], mmap_mode="r")
    scale = float(generation["normalization_scale_first_20_frames_trajectory_0"])
    stored_spectra = np.load(study / "data" / "streaming_spectra.npy", mmap_mode="r")
    reference_stride = int(protocol["spectral_diagnostics"]["reference_frame_stride"])
    reference = np.mean(stored_spectra[1, ::reference_stride], axis=0) / scale**2
    learned = make_model(
        256, 85.0, 12, 0.0225, float(closure["energy_setpoint"]), 0.003,
        controller_state=controller_state,
    ).eval()
    return compare_pair(
        learned, data, scale,
        initial_conditions=[(1, 20), (1, 120)],
        reference_frames=(1, ()), reference_override=reference,
        band=np.arange(4, 30), steps=600, spectrum_start=300,
        spectrum_stride=25,
    )


def transfer():
    if not CKPT.exists():
        raise FileNotFoundError(f"locked checkpoint missing: {CKPT}")
    output = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    controller_state = locked_controller_state()
    output["test_128"] = transfer_128(controller_state)
    atomic_json(OUT, output)
    print("completed locked 128^3 transfer", json.dumps(output["test_128"], indent=2), flush=True)
    output["test_256"] = transfer_256(controller_state)
    atomic_json(OUT, output)
    print("completed locked 256^3 transfer", json.dumps(output["test_256"], indent=2), flush=True)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv, train_only="--train-only" in sys.argv)
