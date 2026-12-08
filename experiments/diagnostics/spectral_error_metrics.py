"""Compute unit-invariant spectral-error diagnostics for the 2-D baselines.

The manuscript's spectral log-error
        ||log E_model - log E_DNS||_2 / ||log E_DNS||_2
is UNIT-DEPENDENT: rescaling the spectrum's units (E -> cE) shifts both logs by the
constant log c, leaving the numerator unchanged but changing the denominator
||log E_DNS||. So the absolute value (0.063, 0.107, ...) is not a conventional
dimensionless relative error; it should be reported alongside a unit-INVARIANT metric.

This script recomputes, from the stored rollout spectra in figdata.npz, the
unit-invariant alternatives:
        RMSE[log(E_model/E_DNS)]        (invariant up to the offset it measures)
        mean |log(E_model/E_DNS)|
and decomposes RMSE into a constant-offset part (a pure units/normalization mismatch,
= |mean log-ratio|) and a shape part (= std of the log-ratio, offset-removed), over the
same fitted band k in [6,27] used in the paper. It also prints the old normalized value
for cross-checking, and the geometric-mean model/DNS ratio (the constant offset).

Output: results/diagnostics/spectral_error_metrics.json
Run:    python experiments/diagnostics/spectral_error_metrics.py
"""
import os, json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
F = np.load(os.path.join(ROOT, "results", "figdata.npz"))
BAND = np.arange(6, 28)          # k in [6,27], the fitted band of the manuscript


def analyse(kind):
    Em = F[f"{kind}_specmean"]; n = int(F[f"{kind}_specn"][0])
    Eref = F["ref_spec"]
    m = BAND[(Eref[BAND] > 0) & (Em[BAND] > 0)]
    if len(m) == 0:
        return None
    logratio = np.log(Em[m]) - np.log(Eref[m])
    rmse = float(np.sqrt(np.mean(logratio**2)))                       # unit-invariant
    mean_abs = float(np.mean(np.abs(logratio)))                       # unit-invariant
    offset = float(np.mean(logratio))                                 # constant units mismatch
    shape = float(np.std(logratio))                                   # offset-removed shape error
    geo_ratio = float(np.exp(offset))                                 # geometric-mean E_model/E_DNS
    old_norm = float(np.linalg.norm(np.log(Em[m]) - np.log(Eref[m])) /
                     np.linalg.norm(np.log(Eref[m])))                 # manuscript's unit-dependent value
    return dict(n_survivors=n, band=[int(m.min()), int(m.max())],
                rmse_logratio=rmse, mean_abs_logratio=mean_abs,
                offset_logratio=offset, shape_std_logratio=shape,
                geometric_mean_ratio=geo_ratio,
                old_normalized_value=old_norm)


def main():
    out = {"note": "unit-invariant spectral-error metrics vs the manuscript's "
                   "unit-dependent normalized value; band k in [6,27]. "
                   "rmse_logratio^2 ~ offset^2 + shape^2; offset is a pure "
                   "units/normalization mismatch, shape is the genuine spectral error.",
           "models": {}}
    for kind in ["rgno", "fno", "fno_diss", "unet"]:
        r = analyse(kind)
        if r is None:
            continue
        out["models"][kind] = r
        print(f"{kind:9s} n={r['n_survivors']:2d}  RMSE[log-ratio]={r['rmse_logratio']:.3f}  "
              f"(offset={r['offset_logratio']:+.3f}, shape={r['shape_std_logratio']:.3f}, "
              f"geo-ratio={r['geometric_mean_ratio']:.2f})  old-normalized={r['old_normalized_value']:.3f}")
    dst = os.path.join(ROOT, "results", "diagnostics", "spectral_error_metrics.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(out, open(dst, "w"), indent=2)
    print("saved", os.path.relpath(dst, ROOT))


if __name__ == "__main__":
    main()
