"""Fast (CPU, < 1 min) integrity check of this repository.

1. every file matches MANIFEST.sha256;
2. every published JSON and npz file parses, and the headline result files are
   cross-checked for internal consistency;
3. the trimmed DNS arrays pass through the 2-D and 3-D spectrum code.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent

_nonstd = []


def _const(token):
    _nonstd.append(token)
    return float(token)

sys.path.insert(0, str(ROOT))
from rgno.spectral import energy_spectrum, kinetic_energy_spectrum3d  # noqa: E402

for line in (ROOT / "MANIFEST.sha256").read_text().splitlines():
    digest, rel = line.split("  ", 1)
    assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
print("checksums ......................... PASS")

all_json = sorted(ROOT.rglob("*.json"))
assert len(all_json) >= 30, len(all_json)
for path in all_json:
    json.loads(path.read_text(), parse_constant=_const)
# Blow-up records legitimately store inf, so non-standard literals are counted,
# not rejected; they must be confined to inf/nan values.
assert set(_nonstd) <= {"Infinity", "-Infinity", "NaN"}, set(_nonstd)
print(f"all {len(all_json)} JSON files parse ({len(_nonstd)} inf/nan literals) ..... PASS")

for name in ["all_results.json", "stability_study.json", "porthamiltonian.json",
             "ph_capacity.json", "capacity_stability.json", "reynolds.json",
             "results3d.json", "results3d_128.json", "learned_3d_closure_controls.json",
             "modern_crossres.json", "bounded_learned_3d_closure.json",
             "extension_summary.json", "data_validation.json"]:
    json.loads((ROOT / "results" / name).read_text())
with np.load(ROOT / "results/figdata.npz", allow_pickle=False) as archive:
    assert all(not archive[k].dtype.hasobject for k in archive.files)

modern = json.loads((ROOT / "results/modern_crossres.json").read_text())
assert modern["protocol"]["test_resolutions"] == [64, 128, 256]
assert all(len(records) == 3 for records in modern["models"].values())
bounded = json.loads((ROOT / "results/bounded_learned_3d_closure.json").read_text())
assert bounded["training"]["trainable_params"] == 968
assert all(bounded[f"test_{r}"]["bounded_learned"]["nonfinite_count"] == 0
           for r in (48, 128, 256))
ckpt = torch.load(ROOT / "results/checkpoints/bounded_learned_3d_closure.pt",
                  map_location="cpu", weights_only=True)
assert ckpt["training_resolution"] == 48
assert ckpt["selected_epoch"] == bounded["training"]["selected_epoch"]
assert all(torch.isfinite(v).all() for v in ckpt["controller"].values())
study = json.loads((ROOT / "studies/three_d_256/results/closure_results.json").read_text())
assert study["selected_nu0_scale"] == 0.003
assert study["test_evaluation_count"] == 1
assert study["held_out_test"]["nonfinite_count"] == 0
print("structured results ................ PASS")

meta = json.loads((ROOT / "results/data_trimmed/trimmed_indices.json").read_text())
for name, m in meta.items():
    arr = np.load(ROOT / "results/data_trimmed" / name)
    assert list(arr.shape) == m["trimmed_shape"] and np.isfinite(arr).all(), name
w = torch.tensor(np.load(ROOT / "results/data_trimmed/turb256_trim.npy")[0, 0:1])
_, e2 = energy_spectrum(w)
u = torch.tensor(np.load(ROOT / "results/data_trimmed/turb3d_trim.npy")[0, 0])
_, e3 = kinetic_energy_spectrum3d(u)
assert torch.isfinite(e2).all() and torch.isfinite(e3).all()
print("trimmed data + spectrum code ...... PASS")
print("repository validation PASS")
