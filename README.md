# Robust judgment acquisition for subjective queries

Code and aggregated results for the paper *Beyond Predicate Resolution: Robust Information Acquisition for Subjective Query Processing*.

## Contents
| Path | Content |
|---|---|
| `code/` | All experiment scripts. `acq.py` builds the state space and solves the convex program. `cert_lib.py` computes certified confidence intervals. `exp73_lib.py` encloses the conditional means of an executed plan. |
| `results/` | Plans (`.npz`) and aggregated results (`.csv`). No raw judgments are included. |
| `data_external/` | Instructions for obtaining the four public datasets. |
| `supplement/` | Proof details and the numerical certificate. |

## Setup
Python 3.11. `python -m venv .venv && .venv/bin/pip install -r requirements.txt`. Place the datasets as described in `data_external/README.md`. Run every script from `code/`. `run_all.sh` lists the full order. The evaluation scripts use fixed seeds.

Quick checks that need no dataset:
```
cd code
python exp81_check_cert.py      # certified bounds against 60-digit values
python exp83_runtime_cert.py 36 # interval time up to ten million items
python sum76.py; python sum79.py; python sum80.py   # counts in the paper from results/*.csv
```

## From the paper to the scripts
| Paper | Script | Result |
|---|---|---|
| Figure 2 | `fig2_plan.py` | `fig2_plan.npz` |
| Table 2, Figure 3 (top) | `exp57_error_table.py`, `exp44_twalk_mlmc.py`, `exp51_adaptive_mlmc.py` | `exp57_error_table.csv`, ... |
| ChaosNLI errors in Section 5.2 | `exp59_chaosnli_rmse.py` | `exp59_*.csv` |
| Table 3, Figure 3 (bottom) | `exp63_same_interval.py` | `exp63_*.csv` |
| Table 4 | `exp74_bias_aware.py`, `exp79_strong_baseline.py`, `sum79.py` | `exp74_*.csv`, `exp79_*.csv` |
| Figure 4, Section 5.4 | `exp47_designs.py`, `exp62_certified.py`, `exp76_designs.py`, `exp76_certified_final.py`, `sum76.py` | `exp76_*.csv` |
| Certified recomputation | `exp82_all_certified.py` | `exp82_*.csv` |
| Exact coverage of the rounded interval | `exp77_exact_coverage.py` | `exp77_exact_coverage.csv` |
| Sample size from the planned cost | `exp80_planned_budget.py`, `sum80.py` | `exp80_*.csv` |
| Table 5, correction gain, true planning distribution | `exp70_labels_fpc_oracle.py` | `exp70_*.csv` |
| Table 6 | `exp66b_depth_and_queries.py`, `exp72_random_depth_oracle.py` | `exp66b_*.csv` |
| Table 7 | `exp46_ablation_cost.py` | `exp46_*.csv` |
| Figure 5 | `exp42_edge_relative.py`, `exp64b_price_bound_norm.py`; grid check `exp65_price_grid.py` | `exp64b_*.csv`, `exp65_price_grid.csv` |
| Table 8 | `exp65_runtime.py` and `exp84_planning_total.py` (planning), `exp83_runtime_cert.py` (inference) | printed |
| Figure 1 | `fig1_overview_v9.py OUTDIR` (needs matplotlib and Times New Roman) | PDF, PNG |
| Figures 2-5 | `fig_paper_v8.py OUTDIR 2,3,4,5` | PDF, PNG |

Queries are named `majority`, `agree75` (strong agreement), and `contested`.

## Compared methods
CrowdScreen, the methods of Lee and Valiant, and multilevel Monte Carlo are our own implementations for finite panels. They are not the original authors' code.

## License
The code is released under the MIT License. The datasets are not part of this repository and keep the licenses of their providers (see `data_external/README.md`). The files in `results/` are plans and aggregated statistics computed from these datasets.
