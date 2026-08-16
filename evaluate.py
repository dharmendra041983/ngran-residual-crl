import argparse
from pathlib import Path
from mobility_crl.eval import eval_policy

p=argparse.ArgumentParser()
p.add_argument('--method',required=True,choices=['fixed_a3','load_aware','unconstrained_ppo','predictive_ppo','crl','predictive_crl','residual_ppo','predictive_residual_ppo','residual_crl','predictive_residual_crl'])
p.add_argument('--checkpoint',default=None)
p.add_argument('--scenario',default='nominal')
p.add_argument('--seeds',nargs='+',type=int,default=[100,101,102])
p.add_argument('--episode-steps',type=int,default=150)
p.add_argument('--prediction-error-std-m',type=float,default=None)
p.add_argument('--stochastic',action='store_true')
p.add_argument('--out',default='eval.csv')
a=p.parse_args()
df=eval_policy(a.method,a.seeds,a.scenario,a.checkpoint,
               predictive=a.method in ('predictive_ppo','predictive_crl','predictive_residual_ppo','predictive_residual_crl'),episode_steps=a.episode_steps,
               prediction_error_std_m=a.prediction_error_std_m,deterministic=not a.stochastic)
Path(a.out).parent.mkdir(parents=True,exist_ok=True)
df.to_csv(a.out,index=False)
print(df.to_string(index=False)); print('\nSaved',a.out)
