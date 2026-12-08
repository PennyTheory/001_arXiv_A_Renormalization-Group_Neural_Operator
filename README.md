# A Renormalization-Group Neural Operator

Code and structured results for the paper

> **A Renormalization-Group Neural Operator: A Scale-Equivariant, Structure-Preserving
> Operator with a Provable Energy Bound for Turbulence Surrogates** (arXiv preprint).

The repository contains everything needed to verify the paper: the GPU pseudospectral
DNS that generates all training/test data, the RG-NO models and baselines, every
experiment script, numerical regression checks for the theorems, the figure script,
and the structured result files from which all reported tables and figures are drawn.

## Layout

```
rgno/                  core library
  dns.py, dns3d.py       GPU pseudospectral 2-D / 3-D Navier-Stokes DNS (forced turbulence)
  spectral.py            RG coarse-graining semigroup, energy spectra, octave tiling
  models.py              RG-NO (octave-tied), untied ablation, FNO, U-Net, port-Hamiltonian operator
  sweep.py               energy-consistent operator variants (accuracy-stability study)
verify_theory.py       numerical regression checks of the theorems (20 assertions)
experiments/           data generation and every experiment of the paper
studies/three_d_256/   locked-protocol 256^3 3-D extension study (protocol, scripts, results)
figures/               plotting style + make_figures.py (Figs 1-10)
results/               published structured results (*.json, figdata.npz), one checkpoint,
                       and small trimmed DNS arrays for fast validation
reproduce.sh           full pipeline in dependency order
validate_repository.py fast CPU integrity check of the published results
```

## Installation

```bash
conda env create -f environment.yml      # or: pip install -r requirements.txt
conda activate rgno
```

Tested with Python 3.11, PyTorch 2.12 (CUDA 13.0), NumPy 2.4, SciPy 1.17,
Matplotlib 3.11, and `neuraloperator` 2.0 (used only for the TFNO baseline).

## Quick check (CPU, about one minute)

```bash
python verify_theory.py          # theorem regression checks -> 20/20 PASS
python validate_repository.py    # checksums, published results, spectrum code on trimmed data
```

## Full reproduction (GPU)

```bash
bash reproduce.sh                # PY=/path/to/python bash reproduce.sh to choose the interpreter
```

`reproduce.sh` generates the DNS data sets that are not present, reruns every
experiment, and redraws all figures into `figures/output/`. The full DNS arrays are not
stored in the repository (2-D and 3-D up to 128^3: about 10 GB in `results/data/`;
256^3: 60.4 GB in `studies/three_d_256/data/`). A complete run on one RTX 4090 (24 GB)
takes several days, dominated by the 256^3 DNS; about 80 GB of free disk is required.
The 256^3 study scripts refuse to overwrite completed results; when the 256^3 array is
absent, `reproduce.sh` first moves the published 256^3 results to
`studies/three_d_256/results_published/` so that the regenerated numbers can be compared
with them.

## Where each result comes from

| Paper item | Script | Result file |
|---|---|---|
| Theorem regression checks | `verify_theory.py` | console (20/20) |
| Main 2-D results table, long-rollout stability, rollout spectra (Figs 2-5) | `experiments/run_all.py` | `results/all_results.json`, `results/figdata.npz` |
| Modern TFNO / pushforward-FNO controls, 64/128/256 transfer | `experiments/run_modern_crossres.py` | `results/modern_crossres.json` |
| Spectral-error metrics, seed-cluster dependence, quadratic invariants | `experiments/diagnostics/*.py` | `results/diagnostics/*.json` |
| Reynolds-number robustness (Fig 6) | `experiments/gen_reynolds.py`, `experiments/run_reynolds.py` | `results/reynolds.json` |
| Port-Hamiltonian operator (Fig 7) | `experiments/train_porthamiltonian.py` | `results/porthamiltonian.json` |
| Capacity-stability trade-off | `experiments/run_capacity_stability.py`, `experiments/run_ph_capacity.py` | `results/capacity_stability.json`, `results/ph_capacity.json` |
| Accuracy-stability frontier (Fig 8) | `experiments/run_stability_study.py` | `results/stability_study.json` |
| 3-D 48^3 / 128^3 closure study | `experiments/run_3d.py`, `experiments/run_3d_128.py`, `experiments/run_learned_3d_closure_controls.py` | `results/results3d*.json`, `results/learned_3d_closure_controls.json` |
| 3-D 256^3 extension | `studies/three_d_256/scripts/*.py` (order in `reproduce.sh`) | `studies/three_d_256/results/*.json` |
| Bounded learned 3-D controller, 48^3 -> 128^3 / 256^3 transfer (Figs 9-10) | `experiments/train_bounded_3d_closure.py` | `results/bounded_learned_3d_closure.json`, `results/checkpoints/bounded_learned_3d_closure.pt` |
| Summary of extensions | `experiments/summarize_extensions.py` | `results/extension_summary.json` |
| All figures | `figures/make_figures.py` | `figures/output/` |

## Headline 2-D result (`results/all_results.json`)

Five trained networks per model crossed with the same 12 held-out initial conditions:
60 autoregressive 800-step rollouts per model.

| Model | Params | 1-step rel. L2 | Blow-ups | Rollout spectrum slope |
|---|---:|---:|---:|---:|
| **RG-NO** | 0.27 M | 0.129 | **0/60** | -3.33 |
| RG-NO untied (ablation) | 1.58 M | 0.098 | 15/60 | -3.37 |
| FNO | 6.56 M | 0.147 | 46/60 | -3.12 |
| FNO + dissipation | 6.56 M | 0.205 | 51/60 | -3.89 |
| U-Net | 0.47 M | 0.097 | 55/60 | -2.87 |

Reference DNS slope: -3.65.

## Data

All data are generated by the code in this repository; no external data set is used.
`results/data_trimmed/` holds a few frames of the 2-D 256^2 and 3-D 48^3 data sets
(indices in `trimmed_indices.json`) for the fast check only.

## License

MIT, see [LICENSE](LICENSE).
