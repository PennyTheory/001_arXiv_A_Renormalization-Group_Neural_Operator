from __future__ import annotations

import datetime as dt
import sys
import time

import numpy as np
import torch

from common import (
    STUDY,
    atomic_json,
    dns_implementation_hash,
    ensure_layout,
    fitted_slope,
    forced_linear_lawson_order_test,
    gpu_info,
    initial_state,
    load_checkpoint,
    load_protocol,
    make_sim,
    protocol_hash,
    require_cuda,
    save_checkpoint,
    state_diagnostics,
)


def main() -> int:
    ensure_layout()
    protocol = load_protocol()
    dns = protocol["dns"]
    pilot = protocol["pilot"]
    result_path = STUDY / "results" / "pilot_result.json"
    spectrum_path = STUDY / "results" / "pilot_spectrum.npz"
    progress_path = STUDY / "checkpoints" / "pilot_progress.json"
    checkpoint_path = STUDY / "checkpoints" / "pilot_seed1_spinup.pt"
    if result_path.exists():
        print(f"Refusing to overwrite completed pilot: {result_path}")
        return 0

    device = require_cuda()
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    started_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    sim = make_sim(protocol)

    completed = 0
    if checkpoint_path.exists() and progress_path.exists():
        uhat, metadata = load_checkpoint(checkpoint_path, device)
        completed = int(metadata["spinup_steps_completed"])
        print(f"Resuming pilot from spinup step {completed}", flush=True)
    else:
        uhat = initial_state(sim, int(pilot["trajectory_seed"]))
        atomic_json(progress_path, {
            "protocol_sha256": protocol_hash(),
            "spinup_steps_completed": 0,
            "status": "running",
        })

    target = int(dns["spinup_steps"])
    interval = int(dns["checkpoint_spinup_interval"])
    for step in range(completed, target):
        uhat = sim.step(uhat, float(dns["timestep"]))
        done = step + 1
        if done % 100 == 0:
            print(f"pilot spinup {done}/{target} elapsed={time.time()-started:.1f}s", flush=True)
        if done % interval == 0 or done == target:
            if not torch.isfinite(uhat).all():
                raise FloatingPointError(f"Non-finite Fourier state at pilot step {done}")
            metadata = {"seed": int(pilot["trajectory_seed"]), "spinup_steps_completed": done}
            save_checkpoint(checkpoint_path, uhat, metadata)
            atomic_json(progress_path, {
                "protocol_sha256": protocol_hash(),
                "spinup_steps_completed": done,
                "status": "running" if done < target else "spinup_complete",
            })

    acceptance = pilot["acceptance"]
    diagnostics = state_diagnostics(
        sim,
        uhat,
        float(dns["timestep"]),
        int(acceptance["high_tail_start_shell"]),
        do_roundtrip=True,
    )
    spectrum = diagnostics.pop("spectrum")
    slope = fitted_slope(spectrum, acceptance["common_band"])
    forced_order = forced_linear_lawson_order_test()
    checks = {
        "all_values_finite": diagnostics["finite"] is acceptance["all_values_finite"],
        "common_band_slope": bool(
            np.isfinite(slope)
            and abs(slope - acceptance["target_slope"])
            <= acceptance["maximum_absolute_slope_error"]
        ),
        "relative_divergence": diagnostics["relative_divergence_max"]
        < acceptance["maximum_relative_divergence"],
        "rfft_roundtrip": diagnostics["rfft_roundtrip_relative_max"]
        < acceptance["maximum_rfft_roundtrip_residual"],
        "high_tail_energy": diagnostics["high_tail_energy_fraction"]
        < acceptance["maximum_high_tail_energy_fraction"],
        "cfl_proxy": diagnostics["cfl_proxy"] < acceptance["maximum_cfl_proxy"],
        "forced_linear_order": forced_order["minimum_observed_order"]
        >= acceptance["minimum_forced_linear_observed_order"],
    }
    passed = all(checks.values())
    np.savez_compressed(
        spectrum_path,
        spectrum=spectrum,
        wavenumber=np.arange(len(spectrum)),
        protocol_sha256=np.array(protocol_hash()),
    )
    result = {
        "study_id": protocol["study_id"],
        "protocol_sha256": protocol_hash(),
        "dns_implementation_sha256": dns_implementation_hash(),
        "started_utc": started_utc,
        "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "passed": passed,
        "checks": checks,
        "common_band_slope": slope,
        "diagnostics": diagnostics,
        "forced_linear_lawson_order_test": forced_order,
        "elapsed_seconds": time.time() - started,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "gpu": gpu_info(),
        "checkpoint": str(checkpoint_path.relative_to(STUDY)),
        "spectrum_file": str(spectrum_path.relative_to(STUDY)),
    }
    atomic_json(result_path, result)
    atomic_json(progress_path, {
        "protocol_sha256": protocol_hash(),
        "spinup_steps_completed": target,
        "status": "accepted" if passed else "failed",
    })
    print(f"PILOT {'PASS' if passed else 'FAIL'} slope={slope:+.4f}")
    print(checks)
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
