from __future__ import annotations

import datetime as dt
import json
import time

import numpy as np
import torch

from common import (
    STUDY,
    atomic_json,
    file_sha256,
    load_protocol,
    make_sim,
    protocol_hash,
    require_cuda,
    state_diagnostics,
)


def main() -> None:
    protocol = load_protocol()
    dns = protocol["dns"]
    generation_path = STUDY / "results" / "dns_generation_summary.json"
    if not generation_path.exists():
        raise RuntimeError("DNS generation summary is missing")
    generation = json.loads(generation_path.read_text(encoding="utf-8"))
    if generation.get("protocol_sha256") != protocol_hash():
        raise RuntimeError("Generation summary protocol mismatch")

    data_path = STUDY / generation["data_file"]
    data = np.load(data_path, mmap_mode="r")
    expected_shape = (
        len(dns["trajectory_seeds"]),
        int(dns["saved_frames_per_trajectory"]),
        3,
        int(dns["N"]), int(dns["N"]), int(dns["N"]),
    )
    started = time.time()
    nonfinite_frames = []
    observed_abs_max = 0.0
    for trajectory in range(data.shape[0]):
        for frame in range(data.shape[1]):
            view = np.asarray(data[trajectory, frame])
            if not np.isfinite(view).all():
                nonfinite_frames.append([trajectory, frame])
            observed_abs_max = max(observed_abs_max, float(np.max(np.abs(view))))
            print(f"finiteness scan trajectory={trajectory} frame={frame+1}/{data.shape[1]}", flush=True)

    device = require_cuda()
    sim = make_sim(protocol)
    spot_diagnostics = []
    for trajectory, frame in [(0, 0), (0, data.shape[1]-1), (1, 0), (1, data.shape[1]-1)]:
        u = torch.tensor(np.asarray(data[trajectory, frame]), device=device)
        uhat = torch.fft.rfftn(u.to(torch.float64), dim=(1, 2, 3))
        diag = state_diagnostics(
            sim, uhat, float(dns["timestep"]),
            int(protocol["spectral_diagnostics"]["high_tail_start_shell"]),
            do_roundtrip=True,
        )
        diag.pop("spectrum")
        diag.update({"trajectory": trajectory, "frame": frame})
        spot_diagnostics.append(diag)

    digest = file_sha256(data_path)
    checks = {
        "shape": tuple(data.shape) == expected_shape,
        "dtype_float32": data.dtype == np.float32,
        "nbytes": int(data.nbytes) == int(np.prod(expected_shape)) * 4,
        "all_frames_finite": not nonfinite_frames,
        "sha256_matches_generation": digest == generation["data_sha256"],
        "spot_relative_divergence": all(
            item["relative_divergence_max"]
            < protocol["pilot"]["acceptance"]["maximum_relative_divergence"]
            for item in spot_diagnostics
        ),
        "spot_rfft_roundtrip": all(
            item["rfft_roundtrip_relative_max"]
            < protocol["pilot"]["acceptance"]["maximum_rfft_roundtrip_residual"]
            for item in spot_diagnostics
        ),
    }
    report = {
        "study_id": protocol["study_id"],
        "protocol_sha256": protocol_hash(),
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "passed": all(checks.values()),
        "checks": checks,
        "shape": list(data.shape),
        "dtype": str(data.dtype),
        "nbytes": int(data.nbytes),
        "sha256": digest,
        "nonfinite_frames": nonfinite_frames,
        "observed_abs_max": observed_abs_max,
        "spot_diagnostics": spot_diagnostics,
        "elapsed_seconds": time.time() - started,
    }
    atomic_json(STUDY / "results" / "dns_validation.json", report)
    print(f"DNS VALIDATION {'PASS' if report['passed'] else 'FAIL'}")
    if not report["passed"]:
        raise RuntimeError("DNS validation failed; closure execution is forbidden")


if __name__ == "__main__":
    main()
