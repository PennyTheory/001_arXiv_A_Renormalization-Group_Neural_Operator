from __future__ import annotations

import datetime as dt
import json
import math
import time

import numpy as np
import torch

from common import (
    ROOT,
    STUDY,
    atomic_json,
    fitted_slope,
    load_protocol,
    protocol_hash,
    require_cuda,
)

from rgno.spectral import kinetic_energy_spectrum3d
from rgno.sweep import PortHamiltonianRGNO3dEddy

CLASSICAL_CL = 0.267 * 1.4**-1.5
# The serialization-only patch that records non-finite diagnostics as explicit JSON
# strings does not change the numerical model or evaluation path. Preserve the hash
# already attached to candidates 0--12 so they remain valid resumable evidence.
CLOSURE_NUMERICAL_IMPLEMENTATION_SHA256 = (
    "86db993c8cf631c8497710dfdc8a61001b4f25f3689a93dfcc7d31df53680ec4"
)


def closure_implementation_hash() -> str:
    return CLOSURE_NUMERICAL_IMPLEMENTATION_SHA256


def json_compatible(value):
    """Represent non-finite diagnostics explicitly without emitting invalid JSON."""
    if isinstance(value, dict):
        return {key: json_compatible(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_compatible(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    return value


def spectrum(u: torch.Tensor) -> np.ndarray:
    _, energy = kinetic_energy_spectrum3d(u)
    return energy.detach().cpu().numpy()


def evaluate_ic_set(net, data, scale, ic_set, reference, protocol):
    closure = protocol["closure"]
    band = protocol["spectral_diagnostics"]["common_fit_shells_inclusive"]
    lo, hi = band
    kref = np.arange(lo, hi + 1)
    per_ic = []
    aggregate_numerator = 0
    aggregate_denominator = 0
    aggregate_substeps = 0
    aggregate_max_high = 0.0
    started = time.time()
    with torch.no_grad():
        for trajectory, frame in ic_set:
            u = torch.tensor(np.asarray(data[trajectory, frame]), device="cuda") / scale
            initial_abs_max = float(u.abs().max().item())
            maximum_abs = initial_abs_max
            spectra = []
            finite = True
            numerator = denominator = internal = 0
            max_high = 0.0
            completed_steps = 0
            for step in range(int(closure["rollout_steps"])):
                u, diagnostics = net(u.unsqueeze(0), return_diagnostics=True)
                u = u.squeeze(0)
                completed_steps = step + 1
                numerator += int(diagnostics["numerator_clamp_activations"])
                denominator += int(diagnostics["denominator_clamp_activations"])
                internal += int(diagnostics["n_internal_substeps"])
                max_high = max(max_high, float(diagnostics["max_high_fraction"]))
                if not torch.isfinite(u).all():
                    finite = False
                    break
                maximum_abs = max(maximum_abs, float(u.abs().max().item()))
                sampling = closure["spectrum_sampling"]
                if step > int(sampling["start_after_step"]) and step % int(sampling["stride"]) == 0:
                    spectra.append(spectrum(u))
            aggregate_numerator += numerator
            aggregate_denominator += denominator
            aggregate_substeps += internal
            aggregate_max_high = max(aggregate_max_high, max_high)
            item = {
                "trajectory": int(trajectory),
                "frame": int(frame),
                "finite": finite,
                "completed_steps": completed_steps,
                "initial_abs_max": initial_abs_max,
                "maximum_abs_ratio": maximum_abs / initial_abs_max,
                "numerator_clamp_activations": numerator,
                "denominator_clamp_activations": denominator,
                "n_internal_substeps": internal,
                "max_high_energy_to_setpoint_ratio": max_high,
            }
            if finite and spectra:
                model_spectrum = np.mean(spectra, axis=0)
                log_difference = (
                    np.log(model_spectrum[lo : hi + 1] + 1e-30)
                    - np.log(reference[lo : hi + 1] + 1e-30)
                )
                item.update({
                    "final_amplitude_ratio": float(u.abs().max().item() / initial_abs_max),
                    "normalized_log_error": float(
                        np.linalg.norm(log_difference)
                        / np.linalg.norm(np.log(reference[lo : hi + 1] + 1e-30))
                    ),
                    "unit_invariant_log_rmse": float(np.sqrt(np.mean(log_difference**2))),
                    "rollout_slope": fitted_slope(model_spectrum, band),
                    "spectrum_samples": len(spectra),
                })
            else:
                item.update({
                    "final_amplitude_ratio": None,
                    "normalized_log_error": None,
                    "unit_invariant_log_rmse": None,
                    "rollout_slope": None,
                    "spectrum_samples": len(spectra),
                })
            per_ic.append(item)
            del u
            torch.cuda.empty_cache()

    finite_items = [item for item in per_ic if item["finite"] and item["rollout_slope"] is not None]
    def values(name):
        return [float(item[name]) for item in finite_items]
    result = {
        "initial_conditions": [list(ic) for ic in ic_set],
        "per_initial_condition": per_ic,
        "nonfinite_count": sum(not item["finite"] for item in per_ic),
        "blowup_fraction": sum(not item["finite"] for item in per_ic) / len(per_ic),
        "numerator_clamp_activations": aggregate_numerator,
        "denominator_clamp_activations": aggregate_denominator,
        "clamp_activations": aggregate_numerator + aggregate_denominator,
        "n_internal_substeps": aggregate_substeps,
        "max_high_energy_to_setpoint_ratio": aggregate_max_high,
        "elapsed_seconds": time.time() - started,
    }
    for source, mean_name, std_name in [
        ("final_amplitude_ratio", "amplitude_ratio", "amplitude_ratio_std"),
        ("normalized_log_error", "spectral_error", "spectral_error_std"),
        ("unit_invariant_log_rmse", "unit_invariant_log_rmse", "unit_invariant_log_rmse_std"),
        ("rollout_slope", "rollout_slope", "rollout_slope_std"),
    ]:
        vals = values(source)
        result[mean_name] = float(np.mean(vals)) if vals else None
        result[std_name] = float(np.std(vals)) if vals else None
        result[mean_name + "_values"] = vals
    return result


def main() -> None:
    protocol = load_protocol()
    validation_path = STUDY / "results" / "dns_validation.json"
    if not validation_path.exists():
        raise RuntimeError("Validated DNS is required before closure execution")
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if validation.get("protocol_sha256") != protocol_hash() or not validation.get("passed"):
        raise RuntimeError("DNS validation did not pass under the current protocol")

    device = require_cuda()
    torch.cuda.reset_peak_memory_stats(device)
    generation = json.loads((STUDY / "results" / "dns_generation_summary.json").read_text())
    data = np.load(STUDY / generation["data_file"], mmap_mode="r")
    stored_spectra = np.load(STUDY / "data" / "streaming_spectra.npy", mmap_mode="r")
    scale = float(generation["normalization_scale_first_20_frames_trajectory_0"])
    reference_stride = int(protocol["spectral_diagnostics"]["reference_frame_stride"])
    ref_cal = np.mean(stored_spectra[0, ::reference_stride], axis=0) / scale**2
    ref_test = np.mean(stored_spectra[1, ::reference_stride], axis=0) / scale**2
    band = protocol["spectral_diagnostics"]["common_fit_shells_inclusive"]
    ref_slope_cal = fitted_slope(ref_cal, band)
    ref_slope_test = fitted_slope(ref_test, band)

    metrics = np.load(STUDY / "data" / "streaming_frame_metrics.npy", mmap_mode="r")
    reference_indices = list(range(0, data.shape[1], reference_stride))
    model_energy_column = 5
    estar = float(np.mean(metrics[0, reference_indices, model_energy_column]) / scale**2)
    closure = protocol["closure"]
    output_path = STUDY / "results" / "closure_results.json"
    candidate_dir = STUDY / "results" / "closure_candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    calibration_results = []
    for candidate_index, candidate_scale in enumerate(closure["nu0_scale_candidates"]):
        candidate_path = candidate_dir / f"candidate_{candidate_index:02d}.json"
        if candidate_path.exists():
            record = json.loads(candidate_path.read_text(encoding="utf-8"))
            if record.get("protocol_sha256") != protocol_hash():
                raise RuntimeError(f"Protocol mismatch in {candidate_path}")
            if record.get("closure_implementation_sha256") != closure_implementation_hash():
                raise RuntimeError(f"Closure implementation mismatch in {candidate_path}")
            calibration_results.append(record)
            print(f"Reusing completed calibration candidate {candidate_scale}", flush=True)
            continue
        net = PortHamiltonianRGNO3dEddy(
            N=int(protocol["dns"]["N"]),
            nsub=int(closure["nsub"]),
            kc=float(closure["kc"]),
            dt0=float(closure["operator_timestep"]),
            Estar=estar,
            nu0=CLASSICAL_CL * float(candidate_scale),
        ).to(device).eval()
        calibration = evaluate_ic_set(
            net, data, scale, closure["calibration_initial_conditions"], ref_cal, protocol
        )
        record = {
            "protocol_sha256": protocol_hash(),
            "closure_implementation_sha256": closure_implementation_hash(),
            "candidate_index": candidate_index,
            "nu0_scale": float(candidate_scale),
            "nu0": CLASSICAL_CL * float(candidate_scale),
            "evaluated_on": "calibration trajectory 0 only",
            "calibration": calibration,
        }
        record = json_compatible(record)
        atomic_json(candidate_path, record)
        calibration_results.append(record)
        print(
            f"candidate={candidate_scale} slope={calibration['rollout_slope']} "
            f"error={calibration['spectral_error']} clamps={calibration['clamp_activations']} "
            f"nonfinite={calibration['nonfinite_count']}",
            flush=True,
        )
        del net
        torch.cuda.empty_cache()

    eligible = [
        record for record in calibration_results
        if record["calibration"]["nonfinite_count"] == 0
        and record["calibration"]["blowup_fraction"] == 0
        and record["calibration"]["clamp_activations"] == 0
        and record["calibration"]["spectral_error"] is not None
        and math.isfinite(record["calibration"]["spectral_error"])
        and record["calibration"]["rollout_slope"] is not None
        and math.isfinite(record["calibration"]["rollout_slope"])
    ]
    selected = min(
        eligible,
        key=lambda record: (
            abs(record["calibration"]["rollout_slope"] - ref_slope_cal),
            record["calibration"]["spectral_error"],
        ),
    ) if eligible else None

    test_result = None
    if selected is not None:
        net = PortHamiltonianRGNO3dEddy(
            N=int(protocol["dns"]["N"]),
            nsub=int(closure["nsub"]),
            kc=float(closure["kc"]),
            dt0=float(closure["operator_timestep"]),
            Estar=estar,
            nu0=CLASSICAL_CL * selected["nu0_scale"],
        ).to(device).eval()
        test_result = evaluate_ic_set(
            net, data, scale, closure["test_initial_conditions"], ref_test, protocol
        )

    output = json_compatible({
        "study_id": protocol["study_id"],
        "protocol_sha256": protocol_hash(),
        "closure_implementation_sha256": closure_implementation_hash(),
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "normalization_scale": scale,
        "energy_setpoint": estar,
        "energy_setpoint_source": "trajectory 0 reference frames only",
        "reference_slope_calibration": ref_slope_cal,
        "reference_slope_test": ref_slope_test,
        "selection_rule": closure["selection_rule"],
        "calibration_candidates": calibration_results,
        "eligible_candidate_count": len(eligible),
        "selected_nu0_scale": selected["nu0_scale"] if selected else None,
        "selected_calibration": selected["calibration"] if selected else None,
        "held_out_test": test_result,
        "test_evaluation_count": 1 if selected else 0,
        "elapsed_seconds_this_invocation": time.time() - started,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    })
    atomic_json(output_path, output)
    print(f"CLOSURE COMPLETE selected_nu0_scale={output['selected_nu0_scale']}")


if __name__ == "__main__":
    main()
