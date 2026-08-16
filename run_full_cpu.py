"""Full CPU experiment for v6 residual shared per-cell controller.

Default: 5 independent train seeds x 12k AI decisions x four learned ablations,
then 10 disjoint evaluation seeds. Optional zero-shot 19-cell transfer.
"""
from pathlib import Path
import argparse, subprocess, sys, pandas as pd

p=argparse.ArgumentParser()
p.add_argument('--steps',type=int,default=12000)
p.add_argument('--train-seeds',type=int,default=5)
p.add_argument('--eval-seeds',type=int,default=10)
p.add_argument('--threads',type=int,default=0)
p.add_argument('--episode-steps',type=int,default=150)
p.add_argument('--include-19',action='store_true')
a=p.parse_args()

ROOT=Path(__file__).resolve().parent
R=ROOT/'results_full_cpu_v6'; R.mkdir(exist_ok=True)
methods=['residual_ppo','predictive_residual_ppo','residual_crl','predictive_residual_crl']

for seed in range(a.train_seeds):
    for method in methods:
        subprocess.check_call([
            sys.executable,str(ROOT/'train.py'),'--method',method,'--scenario','train_mixed',
            '--steps',str(a.steps),'--seed',str(seed),'--device','cpu','--threads',str(a.threads),
            '--episode-steps',str(a.episode_steps),'--rollout-steps','256','--control-interval-ms','400',
            '--outdir',str(R)
        ])

grid_path=R/'grid_search_a3.csv'
subprocess.check_call([
    sys.executable,str(ROOT/'grid_search_baseline.py'),'--scenario','nominal',
    '--seeds','900','901','902','903','904','--episode-steps','100','--out',str(grid_path)
])
best_action=int(pd.read_csv(grid_path).iloc[0]['action'])

frames=[]
eval_seed_list=[str(1000+i) for i in range(a.eval_seeds)]
scenarios=['nominal','hotspot','capacity_imbalance','high_speed','high_load','high_density','dense_layout','sparse_layout','unseen_combo']
if a.include_19: scenarios.append('topology_19')

for scenario in scenarios:
    for method in ['fixed_a3','load_aware']:
        out=R/f'eval_{method}_{scenario}.csv'
        subprocess.check_call([
            sys.executable,str(ROOT/'evaluate.py'),'--method',method,'--scenario',scenario,
            '--seeds',*eval_seed_list,'--episode-steps',str(a.episode_steps),'--out',str(out)
        ])
        d=pd.read_csv(out); d['train_seed']=pd.NA; frames.append(d)

    out=R/f'eval_tuned_a3_{scenario}.csv'
    subprocess.check_call([
        sys.executable,str(ROOT/'evaluate_action.py'),'--action',str(best_action),'--scenario',scenario,
        '--seeds',*eval_seed_list,'--episode-steps',str(a.episode_steps),'--out',str(out)
    ])
    d=pd.read_csv(out); d['train_seed']=pd.NA; frames.append(d)

    for method in methods:
        for trseed in range(a.train_seeds):
            ckpt=R/f'{method}_seed{trseed}'/'model.pt'
            out=R/f'eval_{method}_tr{trseed}_{scenario}.csv'
            subprocess.check_call([
                sys.executable,str(ROOT/'evaluate.py'),'--method',method,'--checkpoint',str(ckpt),
                '--scenario',scenario,'--seeds',*eval_seed_list,'--episode-steps',str(a.episode_steps),'--out',str(out)
            ])
            d=pd.read_csv(out); d['train_seed']=trseed; frames.append(d)

all_df=pd.concat(frames,ignore_index=True)
all_df.to_csv(R/'all_eval.csv',index=False)
print('FULL V6 RUN COMPLETE:',R/'all_eval.csv')
print('Best tuned A3 action:',best_action)
