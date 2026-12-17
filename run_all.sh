#!/bin/sh
# Full order. Every line can take minutes to hours; lines inside one block are independent and can run in parallel.
set -e
cd "$(dirname "$0")/code"; PY=${PY:-python}
for q in majority agree75 contested; do $PY exp47_designs.py $q; done
$PY exp45_ballot.py; $PY exp48_lottery.py; $PY exp57_error_table.py; $PY exp44_twalk_mlmc.py; $PY exp51_adaptive_mlmc.py; $PY exp46_ablation_cost.py; $PY exp60_lv_coverage.py; $PY exp42_edge_relative.py; $PY exp64b_price_bound_norm.py; $PY exp65_price_grid.py; $PY exp66b_depth_and_queries.py; $PY exp72_random_depth_oracle.py; $PY fig2_plan.py
for q in majority agree75 contested; do
  $PY exp58_fullscan.py $q; $PY exp59_chaosnli_rmse.py $q; $PY exp62_certified.py chaosnli $q
  for d in persona chaosnli; do $PY exp63_same_interval.py $d $q; $PY exp74_bias_aware.py $d $q; done
done
for d in dices cifar; do $PY exp76_designs.py $d agree75; for q in majority contested; do $PY exp62_certified.py $d $q; done; done
for q in majority agree75 contested; do for d in persona chaosnli dices cifar; do
  $PY exp76_certified_final.py $d $q; $PY exp80_planned_budget.py $d $q; $PY exp82_all_certified.py $d $q
done; for d in persona chaosnli; do $PY exp79_strong_baseline.py $d $q; done; done
for q in majority contested; do $PY exp70_labels_fpc_oracle.py labels $q; done
for q in majority agree75 contested; do $PY exp70_labels_fpc_oracle.py oracle $q; done
mkdir -p ../figures; $PY fig1_overview_v9.py ../figures; $PY fig_paper_v8.py ../figures 2,3,4,5
$PY exp77_exact_coverage.py; $PY exp73_check.py; $PY exp78_new_residual.py; $PY exp81_check_cert.py
for M in 12 36 50 100 123; do $PY exp65_runtime.py $M; done; $PY exp83_runtime_cert.py 36
$PY sum76.py; $PY sum79.py; $PY sum80.py
