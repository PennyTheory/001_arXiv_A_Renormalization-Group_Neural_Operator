from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from common import STUDY, atomic_json, load_protocol, protocol_hash
from run_closure import closure_implementation_hash


def main() -> None:
    protocol = load_protocol()
    expected_hash = protocol_hash()
    checks: dict[str, bool] = {}

    def load(name: str):
        path = STUDY / "results" / name
        checks[f"exists:{name}"] = path.is_file() and path.stat().st_size > 0
        value = json.loads(path.read_text(encoding="utf-8"))
        checks[f"protocol:{name}"] = value.get("protocol_sha256") == expected_hash
        return value

    pilot = load("pilot_result.json")
    generation = load("dns_generation_summary.json")
    validation = load("dns_validation.json")
    closure = load("closure_results.json")
    final = load("final_study_summary.json")
    checks["pilot_passed"] = pilot["passed"] and all(pilot["checks"].values())
    checks["dns_validation_passed"] = validation["passed"] and all(validation["checks"].values())
    checks["dns_hash_chain"] = (
        generation["data_sha256"] == validation["sha256"] == final["dns_sha256"]
    )

    data = np.load(STUDY / generation["data_file"], mmap_mode="r")
    expected_shape = (
        len(protocol["dns"]["trajectory_seeds"]),
        protocol["dns"]["saved_frames_per_trajectory"],
        3,
        protocol["dns"]["N"], protocol["dns"]["N"], protocol["dns"]["N"],
    )
    checks["data_shape"] = data.shape == expected_shape
    checks["data_dtype"] = data.dtype == np.float32
    checks["data_payload_bytes"] = data.nbytes == generation["data_nbytes"]

    candidates = closure["calibration_candidates"]
    expected_scales = protocol["closure"]["nu0_scale_candidates"]
    checks["candidate_count"] = len(candidates) == len(expected_scales) == 15
    checks["candidate_order"] = [item["nu0_scale"] for item in candidates] == expected_scales
    checks["candidate_hashes"] = all(
        item["protocol_sha256"] == expected_hash
        and item["closure_implementation_sha256"] == closure_implementation_hash()
        for item in candidates
    )
    checks["calibration_ics_locked"] = all(
        item["calibration"]["initial_conditions"]
        == protocol["closure"]["calibration_initial_conditions"]
        for item in candidates
    )
    eligible = [
        item for item in candidates
        if item["calibration"]["nonfinite_count"] == 0
        and item["calibration"]["blowup_fraction"] == 0
        and item["calibration"]["clamp_activations"] == 0
        and item["calibration"]["spectral_error"] is not None
        and math.isfinite(item["calibration"]["spectral_error"])
        and item["calibration"]["rollout_slope"] is not None
        and math.isfinite(item["calibration"]["rollout_slope"])
    ]
    recomputed = min(
        eligible,
        key=lambda item: (
            abs(item["calibration"]["rollout_slope"] - closure["reference_slope_calibration"]),
            item["calibration"]["spectral_error"],
        ),
    )
    checks["eligible_count"] = len(eligible) == closure["eligible_candidate_count"] == 12
    checks["selection_recomputed"] = recomputed["nu0_scale"] == closure["selected_nu0_scale"]
    checks["test_evaluated_once"] = closure["test_evaluation_count"] == 1
    checks["test_ics_locked"] = (
        closure["held_out_test"]["initial_conditions"]
        == protocol["closure"]["test_initial_conditions"]
    )
    checks["test_finite"] = (
        closure["held_out_test"]["nonfinite_count"] == 0
        and closure["held_out_test"]["blowup_fraction"] == 0
    )
    checks["test_safeguard_inactive"] = closure["held_out_test"]["clamp_activations"] == 0
    expected_test_substeps = (
        len(protocol["closure"]["test_initial_conditions"])
        * protocol["closure"]["rollout_steps"]
        * protocol["closure"]["nsub"]
    )
    checks["test_internal_substeps"] = (
        closure["held_out_test"]["n_internal_substeps"] == expected_test_substeps == 14400
    )
    checks["physical_horizon"] = math.isclose(
        protocol["closure"]["operator_timestep"] * protocol["closure"]["rollout_steps"],
        protocol["closure"]["physical_horizon"],
    )
    checks["final_complete"] = final["numerically_complete"]
    checks["manuscript_not_modified_by_study"] = final["manuscript_modified"] is False

    required_figures = [
        "dns_reference_spectra.png", "dns_reference_spectra.pdf",
        "closure_calibration_scan.png", "closure_calibration_scan.pdf",
        "dns_streaming_diagnostics.png", "dns_streaming_diagnostics.pdf",
    ]
    checks["diagnostic_figures"] = all(
        (STUDY / "figures" / name).is_file()
        and (STUDY / "figures" / name).stat().st_size > 0
        for name in required_figures
    )
    transient = [
        str(path.relative_to(STUDY)) for path in STUDY.rglob("*")
        if path.name.endswith(".tmp") or path.name == "__pycache__"
    ]
    checks["no_transient_files"] = not transient
    report = {
        "study_id": protocol["study_id"],
        "protocol_sha256": expected_hash,
        "passed": all(checks.values()),
        "passed_count": sum(checks.values()),
        "check_count": len(checks),
        "checks": checks,
        "transient_files": transient,
    }
    atomic_json(STUDY / "results" / "study_audit.json", report)
    print(f"STUDY AUDIT {report['passed_count']}/{report['check_count']} "
          f"{'PASS' if report['passed'] else 'FAIL'}")
    if not report["passed"]:
        raise RuntimeError("Study audit failed")


if __name__ == "__main__":
    main()
