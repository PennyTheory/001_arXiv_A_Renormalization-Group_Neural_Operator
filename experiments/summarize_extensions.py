"""Aggregate the modern cross-resolution and bounded 3-D closure extensions."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODERN = ROOT / "results" / "modern_crossres.json"
CLOSURE = ROOT / "results" / "bounded_learned_3d_closure.json"
OUT = ROOT / "results" / "extension_summary.json"


def mean_std(values):
    finite = np.asarray([value for value in values if value is not None], dtype=float)
    return {
        "mean": float(finite.mean()) if finite.size else None,
        "std": float(finite.std()) if finite.size else None,
        "n": int(finite.size),
    }


def summarize_modern(raw):
    summary = {}
    for model, seeds in raw["models"].items():
        model_summary = {}
        for resolution in raw["protocol"]["test_resolutions"]:
            key = str(resolution)
            records = [seed["resolutions"][key] for seed in seeds]
            rollouts = [
                item
                for record in records
                for item in record["rollout"]["per_initial_condition"]
            ]
            survivors = [item for item in rollouts if item["finite"]]
            model_summary[key] = {
                "one_step_relative_l2": mean_std([
                    record["one_step"]["relative_l2"] for record in records
                ]),
                "unseen_high_k_relative_l2": mean_std([
                    record["one_step"]["unseen_high_k_relative_l2"]
                    for record in records
                ]),
                "blowup_count": int(sum(not item["finite"] for item in rollouts)),
                "n_rollouts": len(rollouts),
                "survivor_slope": mean_std([item.get("slope") for item in survivors]),
                "survivor_spectral_log_rmse": mean_std([
                    item.get("spectral_log_rmse") for item in survivors
                ]),
                "survivor_amplitude_ratio": mean_std([
                    item.get("amplitude_ratio") for item in survivors
                ]),
            }
        summary[model] = model_summary
    return summary


def summarize_closure(raw):
    summary = {}
    for resolution in (48, 128, 256):
        pair = raw[f"test_{resolution}"]
        classical = pair["classical_anchor"]
        learned = pair["bounded_learned"]
        summary[str(resolution)] = {
            "n_rollouts": learned["n_rollouts"],
            "classical_log_rmse": classical["spectral_log_rmse"],
            "learned_log_rmse": learned["spectral_log_rmse"],
            "relative_log_rmse_improvement_percent": 100.0 * (
                classical["spectral_log_rmse"] - learned["spectral_log_rmse"]
            ) / classical["spectral_log_rmse"],
            "reference_slope": learned["reference_slope"],
            "classical_slope": classical["rollout_slope"],
            "learned_slope": learned["rollout_slope"],
            "classical_absolute_slope_error": abs(
                classical["rollout_slope"] - learned["reference_slope"]
            ),
            "learned_absolute_slope_error": abs(
                learned["rollout_slope"] - learned["reference_slope"]
            ),
            "classical_nonfinite": classical["nonfinite_count"],
            "learned_nonfinite": learned["nonfinite_count"],
            "learned_safeguard_activations": (
                learned["numerator_clamp_activations"]
                + learned["denominator_clamp_activations"]
            ),
            "learned_internal_substeps": learned["n_internal_substeps"],
            "learned_correction_range": learned["correction_range"],
        }
    return summary


def main():
    modern = json.loads(MODERN.read_text(encoding="utf-8"))
    closure = json.loads(CLOSURE.read_text(encoding="utf-8"))
    output = {
        "modern_cross_resolution_protocol": modern["protocol"],
        "modern_cross_resolution": summarize_modern(modern),
        "bounded_learned_3d_closure": summarize_closure(closure),
        "interpretation": {
            "modern_baselines": (
                "RG-NO is reproducibly finite on the training grid but not uniformly "
                "stable after resolution transfer; all unseen-high-k errors are large."
            ),
            "learned_3d_closure": (
                "The locked bounded controller remains finite and safeguard-inactive at "
                "all resolutions. It improves full-band log-RMSE at 48, 128, and 256, "
                "but improves the fitted slope only at 48."
            ),
        },
    }
    if any(
        len(records) != len(modern["protocol"]["seeds"])
        for records in modern["models"].values()
    ):
        raise RuntimeError("Incomplete modern-baseline seed set")
    temporary = Path(str(OUT) + ".tmp")
    temporary.write_text(json.dumps(output, indent=2), encoding="utf-8")
    os.replace(temporary, OUT)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
