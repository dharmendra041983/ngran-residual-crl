import argparse
from pathlib import Path
import pandas as pd
from mobility_crl.eval import eval_policy

p=argparse.ArgumentParser()
p.add_argument('--crl-checkpoint',required=True)
p.add_argument('--ppo-checkpoint',default=None)
p.add_argument('--scenario',default='unseen_combo')
p.add_argument('--eval-seeds',type=int,default=10)
p.add_argument('--episode-steps',type=int,default=150)
p.add_argument('--out',default='prediction_sensitivity.csv')
a=p.parse_args()
frames=[]; seeds=range(1200,1200+a.eval_seeds)
for err in [0.0,2.0,5.0,10.0,20.0,40.0,80.0]:
    d=eval_policy('predictive_residual_crl',seeds,a.scenario,a.crl_checkpoint,predictive=True,
                  prediction_error_std_m=err,episode_steps=a.episode_steps)
    d['controller']='predictive_residual_crl'; frames.append(d)
    if a.ppo_checkpoint:
        d=eval_policy('predictive_residual_ppo',seeds,a.scenario,a.ppo_checkpoint,predictive=True,
                      prediction_error_std_m=err,episode_steps=a.episode_steps)
        d['controller']='predictive_residual_ppo'; frames.append(d)
df=pd.concat(frames,ignore_index=True)
Path(a.out).parent.mkdir(parents=True,exist_ok=True); df.to_csv(a.out,index=False)
print(df.groupby(['controller','prediction_error_std_m'])[
    ['throughput_mbps','sla_violation','tail_shortfall','pingpong_per_ue_min','ho_failure_per_ue_min',
     'dominant_action_fraction','heterogeneous_cell_decision_fraction']].mean().to_string())
