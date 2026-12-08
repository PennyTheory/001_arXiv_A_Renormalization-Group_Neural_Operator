"""Diagnose seed-cluster dependence in the 2-D long-rollout failure data.

The ``0/60'' blow-up statistic comprises five trained-model seed clusters, each with
12 initial conditions. These rollouts are not 60 independent Bernoulli trials. This
script exposes the seed/initial-condition hierarchy and reports cluster-aware
diagnostics without assigning an unsupported simple binomial confidence interval.

This script reconstructs the per-(seed, IC) failure matrix directly from the stored
rollout envelope `figdata.npz[<model>_amax_all]` (shape (60,161), the max|omega| trace
sampled every 5 steps for every one of the 5 seeds x 12 ICs), applies the SAME blow-up
criterion as the paper (max|omega| non-finite OR >= 3x its initial value at any step),
and reports:

  * the per-seed failure counts (exposes the clustering),
  * the naive i.i.d. binomial one-sided 95% upper bound (for zero-failure rows),
  * a cluster bootstrap 95% upper bound (resample the 5 seed-clusters with replacement),
  * a cluster-level "rule of three" bound treating each seed as the independent unit.

Row order in `*_amax_all` is seed-major then IC (see experiments/run_all.py: the loop is
`for sd in range(nseed): for (s_ic,fr) in ic_list:`), so reshape(5,12) recovers
[seed, IC].

Output: results/diagnostics/cluster_dependence.json
Run:    python experiments/diagnostics/cluster_dependence.py
"""
import os, json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
F = np.load(os.path.join(ROOT, "results", "figdata.npz"))
BLOWUP_FACTOR = 3.0
N_SEED, N_IC = 5, 12
ALPHA = 0.05
rng = np.random.default_rng(0)


def fail_matrix(kind):
    """(5,12) boolean blow-up matrix from the stored max|omega| envelope."""
    A = F[f"{kind}_amax_all"]            # (60, 161), NaN after an early break
    a0 = A[:, 0]
    bad = (~np.isfinite(A).all(1)) | (np.nanmax(A, 1) > BLOWUP_FACTOR * a0)
    return bad.reshape(N_SEED, N_IC)


def cluster_bootstrap_upper(M, B=200_000, alpha=ALPHA):
    """95th percentile of the pooled failure rate when the 5 seed-clusters are
    resampled with replacement. For an all-zero matrix this is 0 (degenerate),
    which is why we also report the cluster rule-of-three below."""
    S = M.shape[0]
    rates = np.empty(B)
    for b in range(B):
        rates[b] = M[rng.integers(0, S, S)].mean()
    return float(np.percentile(rates, 100 * (1 - alpha)))


def cluster_rule_of_three(n_clusters, alpha=ALPHA):
    """One-sided 95% upper bound with zero failures over n_clusters independent
    units: 1 - alpha^(1/n_clusters). With 5 seeds this is 45.1%."""
    return float(1 - alpha ** (1 / n_clusters))


def iid_upper(k, n, alpha=ALPHA):
    return float(1 - alpha ** (1 / n)) if k == 0 else None


def main():
    out = {"criterion": "max|omega| non-finite or >= 3x initial at any step",
           "n_seed": N_SEED, "n_ic": N_IC,
           "cluster_rule_of_three_5seeds": cluster_rule_of_three(N_SEED),
           "models": {}}
    for kind in ["rgno", "rgno_untied", "fno", "fno_diss", "unet"]:
        M = fail_matrix(kind)
        k, n = int(M.sum()), M.size
        rec = dict(
            blowup_count=k, n_rollouts=n, blowup_rate=k / n,
            per_seed_failures=M.sum(1).astype(int).tolist(),
            seeds_with_any_failure=int((M.sum(1) > 0).sum()),
            iid_binomial_upper95=iid_upper(k, n),
            cluster_bootstrap_upper95=cluster_bootstrap_upper(M),
        )
        out["models"][kind] = rec
        print(f"{kind:12s} {k:2d}/{n}  per-seed={rec['per_seed_failures']}  "
              f"iid95up={rec['iid_binomial_upper95']}  "
              f"clusterBoot95up={rec['cluster_bootstrap_upper95']:.3f}")
    print(f"\ncluster rule-of-three (0 failures, 5 seeds) = "
          f"{out['cluster_rule_of_three_5seeds']:.4f}")

    dst = os.path.join(ROOT, "results", "diagnostics", "cluster_dependence.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(out, open(dst, "w"), indent=2)
    print("saved", os.path.relpath(dst, ROOT))


if __name__ == "__main__":
    main()
