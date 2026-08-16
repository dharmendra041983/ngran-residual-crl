"""Zero-shot 7 -> 19 cell transfer without changing or retraining shared policy."""
import argparse
from pathlib import Path
import pandas as pd
from mobility_crl.eval import eval_policy

p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--method',required=True,choices=['residual_ppo','predictive_residual_ppo','residual_crl','predictive_residual_crl']); p.add_argument('--eval-seeds',type=int,default=10); p.add_argument('--episode-steps',type=int,default=150); p.add_argument('--out',default='scalability_19cell.csv'); a=p.parse_args()
seeds=range(1400,1400+a.eval_seeds)
df=eval_policy(a.method,seeds,'topology_19',a.checkpoint,episode_steps=a.episode_steps)
Path(a.out).parent.mkdir(parents=True,exist_ok=True); df.to_csv(a.out,index=False)
print(df.mean(numeric_only=True).to_string()); print('\nSaved',a.out)
