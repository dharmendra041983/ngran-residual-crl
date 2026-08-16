"""CPU pilot v6 residual-safe for the factorized shared per-cell mobility controller.

Default settings are the recommended scientific pilot. CLI overrides exist only so the
package can be smoke-tested quickly; do not use tiny overrides as paper evidence.
"""
from pathlib import Path
import argparse, subprocess, sys, pandas as pd

p=argparse.ArgumentParser()
p.add_argument('--steps',type=int,default=8000)
p.add_argument('--episode-steps',type=int,default=100)
p.add_argument('--eval-seeds',type=int,default=5)
p.add_argument('--grid-episode-steps',type=int,default=80)
p.add_argument('--threads',type=int,default=1)
p.add_argument('--scenarios',nargs='+',default=['nominal','hotspot','capacity_imbalance','high_speed','high_load','high_density','dense_layout','sparse_layout','unseen_combo'])
a=p.parse_args()

ROOT=Path(__file__).resolve().parent
R=ROOT/'results_pilot_cpu_v6'; R.mkdir(exist_ok=True)
train_seed=0
methods=['residual_ppo','predictive_residual_ppo','residual_crl','predictive_residual_crl']

for method in methods:
    subprocess.check_call([
        sys.executable,str(ROOT/'train.py'),'--method',method,
        '--scenario','train_mixed','--steps',str(a.steps),'--seed',str(train_seed),
        '--device','cpu','--threads',str(a.threads),'--episode-steps',str(a.episode_steps),
        '--rollout-steps','256','--control-interval-ms','400','--outdir',str(R)
    ])

grid=R/'grid_search_a3.csv'
subprocess.check_call([
    sys.executable,str(ROOT/'grid_search_baseline.py'),'--scenario','nominal',
    '--seeds','900','901','902','--episode-steps',str(a.grid_episode_steps),'--out',str(grid)
])
best_action=int(pd.read_csv(grid).iloc[0]['action'])

frames=[]
eval_seeds=[str(100+i) for i in range(a.eval_seeds)]
for scenario in a.scenarios:
    for method in ['fixed_a3','load_aware']:
        out=R/f'eval_{method}_{scenario}.csv'
        subprocess.check_call([
            sys.executable,str(ROOT/'evaluate.py'),'--method',method,'--scenario',scenario,
            '--seeds',*eval_seeds,'--episode-steps',str(a.episode_steps),'--out',str(out)
        ])
        frames.append(pd.read_csv(out))

    out=R/f'eval_tuned_a3_{scenario}.csv'
    subprocess.check_call([
        sys.executable,str(ROOT/'evaluate_action.py'),'--action',str(best_action),'--scenario',scenario,
        '--seeds',*eval_seeds,'--episode-steps',str(a.episode_steps),'--out',str(out)
    ])
    frames.append(pd.read_csv(out))

    for method in methods:
        ckpt=R/f'{method}_seed{train_seed}'/'model.pt'
        out=R/f'eval_{method}_{scenario}.csv'
        subprocess.check_call([
            sys.executable,str(ROOT/'evaluate.py'),'--method',method,'--checkpoint',str(ckpt),
            '--scenario',scenario,'--seeds',*eval_seeds,'--episode-steps',str(a.episode_steps),'--out',str(out)
        ])
        frames.append(pd.read_csv(out))

all_df=pd.concat(frames,ignore_index=True)
all_df.to_csv(R/'all_eval.csv',index=False)
print('\nPILOT V6 COMPLETE:',R)
print('Best tuned A3 action:',best_action)
print('\nCritical factorized adaptive-policy diagnostics (means across scenarios/seeds):')
cols=['unique_actions_used','dominant_action_fraction','heterogeneous_cell_decision_fraction',
      'mean_unique_actions_per_decision','cell_action_switch_fraction']
print(all_df[all_df.method.isin(methods)].groupby('method')[cols].mean().to_string())
