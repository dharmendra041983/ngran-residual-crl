import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(); p.add_argument('--results',default='results_pilot_cpu_v6'); a=p.parse_args()
R=Path(a.results); F=R/'figures'; F.mkdir(exist_ok=True)
for method in ['residual_crl','predictive_residual_crl']:
    path=R/f'{method}_seed0'/'training_log.csv'
    if not path.exists(): continue
    d=pd.read_csv(path)
    for cost in ['sla','tail','pingpong','ho_failure']:
        plt.figure(figsize=(6.4,4.0)); plt.plot(d['global_step'],d[f'{cost}_cost_ema'],label='EMA cost'); plt.plot(d['global_step'],d[f'{cost}_limit'],label='budget')
        plt.xlabel('AI control decisions'); plt.ylabel(cost.replace('_',' ').title()); plt.legend(); plt.tight_layout(); plt.savefig(F/f'{method}_{cost}_constraint.png',dpi=220); plt.close()
    plt.figure(figsize=(6.4,4.0))
    for cost in ['sla','tail','pingpong','ho_failure']: plt.plot(d['global_step'],d[f'lambda_{cost}'],label=cost.replace('_',' '))
    plt.xlabel('AI control decisions'); plt.ylabel('Lagrange multiplier'); plt.legend(); plt.tight_layout(); plt.savefig(F/f'{method}_lambdas.png',dpi=220); plt.close()
    plt.figure(figsize=(6.4,4.0)); plt.plot(d['global_step'],d['greedy_dominant_action_fraction'],label='dominant joint action'); plt.plot(d['global_step'],d['greedy_unique_actions']/48.0,label='unique joint actions / 48')
    if 'greedy_dominant_hys_fraction' in d: plt.plot(d['global_step'],d['greedy_dominant_hys_fraction'],label='dominant Hys')
    if 'greedy_dominant_ttt_fraction' in d: plt.plot(d['global_step'],d['greedy_dominant_ttt_fraction'],label='dominant TTT')
    if 'greedy_dominant_bias_fraction' in d: plt.plot(d['global_step'],d['greedy_dominant_bias_fraction'],label='dominant bias')
    plt.xlabel('AI control decisions'); plt.ylabel('Policy diversity'); plt.legend(); plt.tight_layout(); plt.savefig(F/f'{method}_policy_diversity.png',dpi=220); plt.close()
print('Saved figures to',F)
