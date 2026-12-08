from __future__ import annotations

import datetime as dt
import json

from common import STUDY, atomic_json, load_protocol, protocol_hash


def read_result(name: str):
    path = STUDY / "results" / name
    if not path.exists():
        raise RuntimeError(f"Required result is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("protocol_sha256") != protocol_hash():
        raise RuntimeError(f"Protocol mismatch: {path}")
    return value


def main() -> None:
    protocol = load_protocol()
    pilot = read_result("pilot_result.json")
    generation = read_result("dns_generation_summary.json")
    validation = read_result("dns_validation.json")
    closure = read_result("closure_results.json")
    test = closure.get("held_out_test")
    safeguards_inactive = bool(
        test
        and test["clamp_activations"] == 0
        and test["nonfinite_count"] == 0
        and test["blowup_fraction"] == 0
    )
    complete = bool(
        pilot["passed"]
        and validation["passed"]
        and closure["eligible_candidate_count"] > 0
        and test is not None
    )
    conclusion = (
        "Consistent with the cross-resolution evidence of the paper; do not interpret "
        "the three-resolution result grid as grid convergence."
        if complete and safeguards_inactive
        else "Do not integrate as confirmatory evidence without explicit diagnosis; "
             "the complete numerical record is retained as a non-confirming result."
    )
    summary = {
        "study_id": protocol["study_id"],
        "protocol_sha256": protocol_hash(),
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "numerically_complete": complete,
        "pilot_passed": pilot["passed"],
        "dns_validation_passed": validation["passed"],
        "dns_sha256": generation["data_sha256"],
        "reference_diagnostics": generation["references"],
        "selected_nu0_scale": closure["selected_nu0_scale"],
        "eligible_candidate_count": closure["eligible_candidate_count"],
        "held_out_test": test,
        "held_out_safeguards_inactive": safeguards_inactive,
        "manuscript_integration_decision": conclusion,
        "manuscript_modified": False
    }
    atomic_json(STUDY / "results" / "final_study_summary.json", summary)
    print(conclusion)


if __name__ == "__main__":
    main()
