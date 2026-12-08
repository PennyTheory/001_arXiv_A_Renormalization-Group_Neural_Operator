#!/usr/bin/env bash
# reproduce.sh -- regenerate the turbulence data (if missing), every reported number
# (2-D main study, port-Hamiltonian operator, accuracy-stability study, cross-Reynolds,
# 3-D 48^3 / 128^3 / 256^3), the numerical theorem checks, and all figures.
# Dependency order; safe to re-run (data steps are skipped when the array exists).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
PY="${PY:-python}"
D=results/data
mkdir -p "$D"
run() { echo -e "\n=== $* ==="; "$@"; }
skip_if() { if [ -f "$1" ]; then echo "  [skip] $1 exists"; return 0; else return 1; fi; }

# ---- 1. data generation ----
skip_if $D/turb256.npy              || run $PY experiments/generate_data.py
for n in lo med hi; do skip_if $D/turbRe_$n.npy || { run $PY experiments/gen_reynolds.py; break; }; done
skip_if $D/turb3d_hermitian.npy     || run $PY experiments/generate_data3d.py
skip_if $D/turb3d_128_hermitian.npy || run $PY experiments/gen_data3d_128.py
run $PY experiments/validate_3d_data.py

# ---- 2. numerical theorem checks (20/20) ----
run $PY verify_theory.py

# ---- 3. 2-D main results (main results table, Figs 2-5) ----
run $PY experiments/run_all.py
run $PY experiments/run_modern_crossres.py
run $PY experiments/diagnostics/spectral_error_metrics.py
run $PY experiments/diagnostics/cluster_dependence.py

# ---- 4. port-Hamiltonian operator and accuracy-stability frontier (Figs 7-8) ----
run $PY experiments/train_porthamiltonian.py
run $PY experiments/run_stability_study.py
run $PY experiments/run_capacity_stability.py
run $PY experiments/run_ph_capacity.py
run $PY experiments/diagnostics/quadratic_invariants.py

# ---- 5. cross-Reynolds transfer (Fig 6) ----
run $PY experiments/run_reynolds.py

# ---- 6. 3-D cross-resolution closure study (3-D table, Figs 9-10) ----
run $PY experiments/run_3d.py
run $PY experiments/run_3d_128.py
run $PY experiments/run_learned_3d_closure_controls.py
# The isolated 256^3 study writes its 60.4 GB array below studies/three_d_256/data.
# Its scripts refuse to overwrite completed results, so when the 256^3 array has not
# been generated locally the published results are moved aside (for comparison) first.
S256=studies/three_d_256
if [ ! -f $S256/data/turb3d_256_velocity.npy ]; then
  if [ -d $S256/results_published ]; then
    echo "  [resume] interrupted 256^3 regeneration; keeping partial results in $S256/results"
  elif [ -f $S256/results/pilot_result.json ]; then
    mv $S256/results $S256/results_published
    mkdir -p $S256/results
    mkdir -p $S256/data_published
    for f in streaming_spectra.npy streaming_frame_metrics.npy; do
      if [ -f $S256/data/$f ]; then mv $S256/data/$f $S256/data_published/; fi
    done
    rmdir $S256/data_published 2>/dev/null || true
    echo "  published 256^3 results moved to $S256/results_published (for later comparison)"
  fi
fi
[ -f studies/three_d_256/results/pilot_result.json ]            || run $PY studies/three_d_256/scripts/pilot_dns.py
[ -f studies/three_d_256/results/dns_generation_summary.json ]  || run $PY studies/three_d_256/scripts/generate_dns.py
[ -f studies/three_d_256/results/dns_validation.json ]          || run $PY studies/three_d_256/scripts/validate_dns.py
[ -f studies/three_d_256/results/closure_results.json ]         || run $PY studies/three_d_256/scripts/run_closure.py
run $PY experiments/train_bounded_3d_closure.py
run $PY experiments/summarize_extensions.py
run $PY studies/three_d_256/scripts/summarize.py
run $PY studies/three_d_256/scripts/make_diagnostics.py
run $PY studies/three_d_256/scripts/audit_study.py

# ---- 7. figures ----
run $PY figures/make_figures.py

echo -e "\nAll numbers regenerated under results/ and studies/three_d_256/results/;"
echo "figures written to figures/output/."
