#!/usr/bin/env python3
"""Audit the principal numerical claims from regenerated V6 CSV outputs.

Pass paths to the regenerated V6 result folders.
This script does not retrain models; it only audits saved evaluation outputs.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

SCENARIOS = [
    'nominal','hotspot','capacity_imbalance','high_speed','high_load',
    'high_density','dense_layout','sparse_layout','unseen_combo'
]


def hierarchical_bootstrap(df: pd.DataFrame, scenario: str, metric: str,
                           reps: int = 100_000, seed: int = 20260816):
    d = df[(df.scenario == scenario) & df.method.isin(['residual_ppo','residual_crl'])]
    p = d.pivot(index=['train_seed','seed'], columns='method', values=metric).dropna()
    p['diff'] = p['residual_crl'] - p['residual_ppo']
    train_seeds = sorted(p.index.get_level_values('train_seed').unique())
    by_train = {ts: p.xs(ts, level='train_seed')['diff'].to_numpy() for ts in train_seeds}
    rng = np.random.default_rng(seed)
    boot = np.empty(reps)
    for b in range(reps):
        sampled_train = rng.choice(train_seeds, size=len(train_seeds), replace=True)
        vals = []
        for ts in sampled_train:
            x = by_train[ts]
            vals.extend(rng.choice(x, size=len(x), replace=True))
        boot[b] = np.mean(vals)
    return float(p['diff'].mean()), tuple(float(x) for x in np.quantile(boot, [0.025, 0.975]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full', required=True, help='Path to results_full_cpu_v6/all_eval.csv')
    ap.add_argument('--sweep', required=True, help='Path to results_sla_budget_sweep_v6/budget_sweep_eval.csv')
    ap.add_argument('--scalability-dir', required=True, help='Directory containing 19-cell scalability CSVs')
    ap.add_argument('--feasibility', required=True, help='Path to feasibility_envelope.csv')
    ap.add_argument('--inference', required=True, help='Path to cpu_inference.json')
    args = ap.parse_args()

    df = pd.read_csv(args.full)
    means = df[df.method.isin(['residual_ppo','residual_crl'])].groupby(['scenario','method']).mean(numeric_only=True)
    rel = []
    for sc in SCENARIOS:
        p = means.loc[(sc,'residual_ppo')]
        c = means.loc[(sc,'residual_crl')]
        rel.append({
            'scenario': sc,
            'throughput_pct': 100*(c.throughput_mbps/p.throughput_mbps-1),
            'pp_pct': 100*(c.pingpong_per_ue_min/p.pingpong_per_ue_min-1),
            'hof_pct': 100*(c.ho_failure_per_ue_min/p.ho_failure_per_ue_min-1),
            'fairness_abs': c.fairness-p.fairness,
            'heterogeneous_fraction': c.heterogeneous_cell_decision_fraction,
            'dominant_action_fraction': c.dominant_action_fraction,
        })
    rel_df = pd.DataFrame(rel)

    print('=== Across-nine-scenario mean relative R-CRL vs R-PPO ===')
    print(f"throughput: {rel_df.throughput_pct.mean():.6f}%")
    print(f"PP:         {rel_df.pp_pct.mean():.6f}%")
    print(f"HOF:        {rel_df.hof_pct.mean():.6f}%")
    print(f"max |fairness change|: {rel_df.fairness_abs.abs().max():.7f}")
    print('\n=== Per-scenario relative changes ===')
    print(rel_df.to_string(index=False, float_format=lambda x: f'{x:.6f}'))

    print('\n=== Nominal hierarchical paired bootstrap: R-CRL - R-PPO ===')
    for metric in ['throughput_mbps','pingpong_per_ue_min','ho_failure_per_ue_min','sla_violation']:
        m, ci = hierarchical_bootstrap(df, 'nominal', metric)
        print(f'{metric:25s} mean={m:.7f} 95%CI=[{ci[0]:.7f},{ci[1]:.7f}]')

    print('\n=== Main table means ===')
    for sc in ['nominal','hotspot','unseen_combo']:
        x = df[(df.scenario==sc) & df.method.isin(['tuned_a3','load_aware','residual_ppo','residual_crl'])]
        cols=['throughput_mbps','sla_violation','tail_shortfall','pingpong_per_ue_min','ho_failure_per_ue_min','all_constraints_feasible']
        print(f'\n[{sc}]')
        print(x.groupby('method')[cols].mean().to_string(float_format=lambda z:f'{z:.6f}'))

    sw = pd.read_csv(args.sweep)
    sw = sw[(sw.method=='residual_crl') & (sw.scenario=='nominal')]
    cols=['sla_violation','pingpong_per_ue_min','ho_failure_per_ue_min','tail_shortfall','throughput_mbps']
    print('\n=== Non-predictive R-CRL SLA-budget sweep (nominal) ===')
    print(sw.groupby('sla_budget_train')[cols].mean().to_string(float_format=lambda z:f'{z:.6f}'))

    scale_files = sorted(Path(args.scalability_dir).glob('residual_crl_seed*.csv')) + sorted(Path(args.scalability_dir).glob('residual_ppo_seed*.csv'))
    sdfs = [pd.read_csv(p) for p in scale_files]
    sdf = pd.concat(sdfs, ignore_index=True)
    cols=['throughput_mbps','sla_violation','tail_shortfall','pingpong_per_ue_min','ho_failure_per_ue_min','all_constraints_feasible','heterogeneous_cell_decision_fraction']
    print('\n=== 19-cell zero-shot means ===')
    print(sdf.groupby('method')[cols].mean().to_string(float_format=lambda z:f'{z:.6f}'))

    feas = pd.read_csv(args.feasibility)
    print('\n=== Static SLA feasibility checkpoints ===')
    for ue, load in [(100,1.0),(100,1.25),(160,1.0)]:
        r = feas[(feas.ue_count==ue) & np.isclose(feas.demand_scale,load)].iloc[0]
        print(f'UE={ue}, load={load:.2f}: min static SLA={r.best_achievable_sla:.6f}')

    inf = json.loads(Path(args.inference).read_text())
    print('\n=== Recorded inference benchmark ===')
    print(f"checkpoint: {inf['checkpoint']}")
    print(f"parameters: {inf['parameters']}")
    print(f"7-cell p99 ms:  {inf['7_cells']['latency_ms_p99']:.6f}")
    print(f"19-cell p99 ms: {inf['19_cells']['latency_ms_p99']:.6f}")

if __name__ == '__main__':
    main()
