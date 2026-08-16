"""Retrain CRL under multiple SLA budgets to trace the safety/performance frontier."""
from pathlib import Path
import argparse, subprocess, sys, pandas as pd
p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=8000); p.add_argument('--train-seeds',type=int,default=3); p.add_argument('--eval-seeds',type=int,default=5); p.add_argument('--budgets',nargs='+',type=float,default=[0.10,0.15,0.20,0.25]); p.add_argument('--episode-steps',type=int,default=150); a=p.parse_args()
ROOT=Path(__file__).resolve().parent; R=ROOT/'results_sla_budget_sweep_v6'; R.mkdir(exist_ok=True); frames=[]
methods=['residual_crl','predictive_residual_crl']; eval_seeds=[str(1300+i) for i in range(a.eval_seeds)]
for budget in a.budgets:
    tag=str(budget).replace('.','p')
    for seed in range(a.train_seeds):
        for method in methods:
            outdir=R/f'b{tag}'
            subprocess.check_call([sys.executable,str(ROOT/'train.py'),'--method',method,'--scenario','train_mixed','--steps',str(a.steps),'--seed',str(seed),'--device','cpu','--episode-steps',str(a.episode_steps),'--sla-budget',str(budget),'--outdir',str(outdir)])
            ckpt=outdir/f'{method}_seed{seed}'/'model.pt'
            for scenario in ['nominal','high_load','unseen_combo']:
                out=R/f'eval_{method}_b{tag}_tr{seed}_{scenario}.csv'
                subprocess.check_call([sys.executable,str(ROOT/'evaluate.py'),'--method',method,'--checkpoint',str(ckpt),'--scenario',scenario,'--seeds',*eval_seeds,'--episode-steps',str(a.episode_steps),'--out',str(out)])
                d=pd.read_csv(out); d['train_seed']=seed; d['sla_budget_train']=budget; frames.append(d)
pd.concat(frames,ignore_index=True).to_csv(R/'budget_sweep_eval.csv',index=False); print('Saved',R/'budget_sweep_eval.csv')
