"""Measure CPU inference cost and parameter count for 7- and 19-cell deployments."""
import argparse, time, json
from pathlib import Path
import numpy as np
import torch
from mobility_crl.ppo import load_policy
from mobility_crl.config import make_env_config
from mobility_crl.env import MobilityEnv

p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--runs',type=int,default=3000); p.add_argument('--threads',type=int,default=1); p.add_argument('--out',default='inference_benchmark.json'); a=p.parse_args()
if a.threads>0: torch.set_num_threads(a.threads)
net,ckpt=load_policy(a.checkpoint,'cpu')
predictive=bool(ckpt['env_config'].get('predictive_state',False))
out={'checkpoint':a.checkpoint,'parameters':int(sum(p.numel() for p in net.parameters())),'cpu_threads':a.threads,'runs':a.runs,'architecture':'shared_per_cell_factorized'}
for scenario in ['nominal','topology_19']:
    cfg=make_env_config(scenario,predictive=predictive,episode_steps=10)
    env=MobilityEnv(cfg,seed=777); obs=env.reset(777); x=torch.as_tensor(obs,dtype=torch.float32)
    with torch.no_grad():
        for _ in range(100): net(x)
    lat=[]
    with torch.no_grad():
        for _ in range(a.runs):
            t0=time.perf_counter_ns(); net(x); lat.append((time.perf_counter_ns()-t0)/1e6)
    lat=np.asarray(lat)
    out[f'{cfg.n_cells}_cells']={'latency_ms_mean':float(lat.mean()),'latency_ms_median':float(np.median(lat)),'latency_ms_p95':float(np.percentile(lat,95)),'latency_ms_p99':float(np.percentile(lat,99))}
Path(a.out).parent.mkdir(parents=True,exist_ok=True)
with open(a.out,'w') as f: json.dump(out,f,indent=2)
print(json.dumps(out,indent=2))
