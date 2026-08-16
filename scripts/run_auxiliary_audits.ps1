$ErrorActionPreference = "Stop"

python run_sla_budget_sweep_cpu.py --steps 20000 --train-seeds 3 --eval-seeds 5 --episode-steps 150 --budgets 0.10 0.12 0.15 0.20

New-Item -ItemType Directory -Force -Path results_feasibility_v6 | Out-Null
python feasibility_envelope.py --seeds 1500 1501 1502 --episode-steps 80 --out results_feasibility_v6/feasibility_envelope.csv

New-Item -ItemType Directory -Force -Path results_scalability_v6 | Out-Null
foreach ($method in @("residual_ppo", "residual_crl")) {
  foreach ($seed in 0..4) {
    python evaluate_scalability.py `
      --checkpoint "results_full_cpu_v6/${method}_seed${seed}/model.pt" `
      --method $method --eval-seeds 10 --episode-steps 150 `
      --out "results_scalability_v6/${method}_seed${seed}.csv"
  }
}

New-Item -ItemType Directory -Force -Path results_inference_v6 | Out-Null
python benchmark_inference.py `
  --checkpoint results_full_cpu_v6/predictive_residual_crl_seed0/model.pt `
  --runs 5000 --threads 1 --out results_inference_v6/cpu_inference.json
