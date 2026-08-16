import argparse
from pathlib import Path
from mobility_crl.eval import eval_policy
from mobility_crl.config import make_env_config
from mobility_crl.env import MobilityEnv

p=argparse.ArgumentParser()
p.add_argument('--action',type=int,required=True)
p.add_argument('--scenario',default='nominal')
p.add_argument('--seeds',nargs='+',type=int,default=[100,101,102])
p.add_argument('--episode-steps',type=int,default=150)
p.add_argument('--out',default='eval_tuned_a3.csv')
a=p.parse_args()
df=eval_policy('tuned_a3',a.seeds,a.scenario,episode_steps=a.episode_steps,fixed_action=a.action)
probe=MobilityEnv(make_env_config(a.scenario,episode_steps=a.episode_steps),a.seeds[0])
h,t,b=probe.decode_action(a.action)
df['action']=a.action; df['hysteresis_db']=h; df['ttt_ms']=t; df['load_bias_db']=b
df['method']='tuned_a3'
Path(a.out).parent.mkdir(parents=True,exist_ok=True); df.to_csv(a.out,index=False)
print(df.to_string(index=False)); print('\nSaved',a.out)
