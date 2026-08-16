#!/usr/bin/env bash
set -euo pipefail

# SLA-budget sensitivity reported for the non-predictive R-CRL rows.
python run_sla_budget_sweep_cpu.py --steps 20000 --train-seeds 3 --eval-seeds 5 --episode-steps 150 --budgets 0.10 0.12 0.15 0.20

# Static-action SLA envelope.
mkdir -p results_feasibility_v6
python feasibility_envelope.py --seeds 1500 1501 1502 --episode-steps 80 --out results_feasibility_v6/feasibility_envelope.csv

# Zero-shot 19-cell transfer for each core learned checkpoint.
mkdir -p results_scalability_v6
for method in residual_ppo residual_crl; do
  for seed in 0 1 2 3 4; do
    python evaluate_scalability.py \
      --checkpoint results_full_cpu_v6/${method}_seed${seed}/model.pt \
      --method ${method} --eval-seeds 10 --episode-steps 150 \
      --out results_scalability_v6/${method}_seed${seed}.csv
  done
done

# Inference benchmark used in the manuscript: slightly larger predictive checkpoint.
mkdir -p results_inference_v6
python benchmark_inference.py \
  --checkpoint results_full_cpu_v6/predictive_residual_crl_seed0/model.pt \
  --runs 5000 --threads 1 --out results_inference_v6/cpu_inference.json
