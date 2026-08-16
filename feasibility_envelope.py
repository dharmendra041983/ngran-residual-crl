"""Audit SLA reachability within the tested static mobility-action grid.

This is not used to tune the learned policy. It sweeps offered-load/density conditions
with disjoint audit seeds and reports the best achieved SLA/tail values across every
static (Hys, TTT, bias) action. Failure of all tested tuples does not establish universal
physical infeasibility; it only characterizes the tested static-action envelope.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from mobility_crl.config import make_env_config
from mobility_crl.env import MobilityEnv

p=argparse.ArgumentParser(); p.add_argument('--seeds',nargs='+',type=int,default=[1500,1501,1502]); p.add_argument('--episode-steps',type=int,default=80); p.add_argument('--out',default='feasibility_envelope.csv'); a=p.parse_args()
rows=[]
for ue_count in [70,100,130,160]:
    for demand_scale in [0.75,1.0,1.25,1.5]:
        cfg=make_env_config('nominal',ue_count=ue_count,demand_scale=demand_scale,episode_steps=a.episode_steps)
        probe=MobilityEnv(cfg,a.seeds[0])
        action_rows=[]
        for action,(hys,ttt,bias) in enumerate(probe.action_table):
            vals=[]
            for seed in a.seeds:
                env=MobilityEnv(cfg,seed); obs=env.reset(seed); done=False; avec=np.full(cfg.n_cells,action,dtype=np.int64)
                while not done: obs,_,_,done,info=env.step(avec)
                vals.append(info['episode_summary'])
            action_rows.append({'action':action,'hys':hys,'ttt':ttt,'bias':bias,
                                'sla':float(np.mean([v['sla_violation'] for v in vals])),
                                'tail':float(np.mean([v['tail_shortfall'] for v in vals])),
                                'reward':float(np.mean([v['reward'] for v in vals]))})
        adf=pd.DataFrame(action_rows)
        best_sla=adf.sort_values(['sla','tail','reward'],ascending=[True,True,False]).iloc[0]
        rows.append({'ue_count':ue_count,'demand_scale':demand_scale,'sla_budget':cfg.sla_budget,
                     'best_achievable_sla':best_sla.sla,'best_achievable_tail':best_sla.tail,
                     'feasible_any_static_action':float(best_sla.sla<=cfg.sla_budget),
                     'best_action':int(best_sla.action),'best_hys_db':best_sla.hys,
                     'best_ttt_ms':best_sla.ttt,'best_bias_db':best_sla.bias})
df=pd.DataFrame(rows); Path(a.out).parent.mkdir(parents=True,exist_ok=True); df.to_csv(a.out,index=False)
print(df.to_string(index=False)); print('\nSaved',a.out)
