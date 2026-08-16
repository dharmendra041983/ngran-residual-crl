# NG-RAN Residual Constrained Reinforcement Learning

Code for a domain-guided residual reinforcement-learning controller for multi-cell NG-RAN mobility optimization. The controller combines a state-adaptive load-aware A3-like anchor with a shared per-cell residual PPO policy. The constrained variant tracks separate SLA, tail-service, ping-pong, and handover-failure costs.

This repository is intentionally **code-only**. It does not contain the manuscript, LaTeX source, submitted PDF, trained checkpoints, or generated experiment results.

## Contents

- `mobility_crl/` - simulator, configuration, PPO/CRL implementation, baselines, and evaluation utilities
- `train.py` - train one learned controller
- `evaluate.py` / `evaluate_action.py` - learned-policy and static-action evaluation
- `run_full_cpu.py` - main multi-seed experiment driver
- `run_sla_budget_sweep_cpu.py` - SLA-budget sensitivity retraining
- `evaluate_scalability.py` - zero-shot 19-cell evaluation
- `feasibility_envelope.py` - exhaustive static-action SLA envelope
- `benchmark_inference.py` - CPU forward-pass latency and parameter-count benchmark
- `sensitivity_prediction.py` - optional prediction-error sensitivity
- `audit_results.py` - hierarchical-bootstrap and numerical-result audit from regenerated outputs
- `scripts/` - convenience commands matching the reported CPU experiments

## Environment

Python 3.10+ is recommended.

```bash
python -m pip install -r requirements.txt
```

The required packages are NumPy, pandas, PyTorch, SciPy, and Matplotlib.

## Quick validation

```bash
python smoke_test.py
```

The smoke test is only a code/integration check and is not used as paper evidence.

## Main experiment

The reported main study uses 60,000 AI control decisions, five independent training seeds, ten evaluation seeds per training seed/scenario, and 150 control decisions per 60-s episode:

```bash
python run_full_cpu.py --steps 60000 --train-seeds 5 --eval-seeds 10 --episode-steps 150
```

On Windows PowerShell, the same command is provided in:

```text
scripts/run_main_cpu.ps1
```

The main driver trains these learned variants:

- `residual_ppo`
- `predictive_residual_ppo`
- `residual_crl`
- `predictive_residual_crl`

and evaluates fixed A3, load-aware A3, and held-out tuned A3 baselines.

## Auxiliary audits

The exact commands for the reported SLA-budget sweep, static-action feasibility envelope, zero-shot 19-cell evaluation, and CPU inference benchmark are collected in:

```text
scripts/run_auxiliary_audits.sh
scripts/run_auxiliary_audits.ps1
```

The main paper uses the **non-predictive** `residual_crl` versus `residual_ppo` comparison as the core learned-method comparison. Predictive variants are optional ablations.

## Numerical audit

After regenerating the main and auxiliary result folders, the hierarchical-bootstrap and summary audit can be run with:

```bash
python audit_results.py \
  --full results_full_cpu_v6/all_eval.csv \
  --sweep results_sla_budget_sweep_v6/budget_sweep_eval.csv \
  --scalability-dir results_scalability_v6 \
  --feasibility results_feasibility_v6/feasibility_envelope.csv \
  --inference results_inference_v6/cpu_inference.json
```

The audit uses 100,000 hierarchical bootstrap replicates and analysis RNG seed `20260816` for the nominal paired R-CRL versus R-PPO intervals.

## Reproducibility notes

- RRM simulation step: 40 ms
- AI control interval: 400 ms
- Main topology: 7 cells / 100 UEs
- Zero-shot topology: 19 cells / 280 UEs
- Shared actor-critic: two 128-unit tanh hidden layers
- Main learned-controller training: five train seeds x 60,000 control decisions
- Evaluation: ten environment seeds per train seed and scenario
- Core constraints: SLA violation, worst-10% normalized service shortfall, ping-pong rate, and handover-failure rate

Generated result folders and model checkpoints are ignored by `.gitignore` so they are not accidentally committed.
