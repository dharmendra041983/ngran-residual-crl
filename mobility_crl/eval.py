from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.distributions import Categorical

from .config import make_env_config
from .env import MobilityEnv
from .ppo import load_policy
from .baselines import FixedA3Policy, LoadAwarePolicy


def eval_policy(method: str, seeds, scenario="nominal", checkpoint=None, predictive=False,
                episode_steps=None, prediction_error_std_m=None, deterministic=True,
                fixed_action=None):
    rows=[]
    net=None; ckpt=None; training_env={}
    if checkpoint:
        net,ckpt=load_policy(checkpoint,"cpu")
        training_env=ckpt.get("env_config",{})
        predictive=bool(training_env.get("predictive_state",False))
    overrides={}
    if episode_steps is not None: overrides["episode_steps"]=episode_steps
    if prediction_error_std_m is not None: overrides["prediction_position_error_std_m"]=prediction_error_std_m
    for key in ["sla_service_ratio","sla_budget","tail_budget","cvar_alpha",
                "pingpong_budget_per_ue_min","ho_failure_budget_per_ue_min",
                "rrm_step_ms","control_interval_ms","local_credit_weight"]:
        if key in training_env: overrides[key]=training_env[key]

    for seed in seeds:
        cfg=make_env_config(scenario,predictive=predictive,**overrides)
        env=MobilityEnv(cfg,seed=seed)
        obs=env.reset(seed)
        fixed=FixedA3Policy(env)
        load=LoadAwarePolicy()
        done=False; last_info={}
        while not done:
            if fixed_action is not None:
                a=np.full(cfg.n_cells,int(fixed_action),dtype=np.int64)
            elif method=="fixed_a3": a=fixed(obs,env)
            elif method=="load_aware": a=load(obs,env)
            elif net is not None:
                with torch.no_grad():
                    x=torch.as_tensor(obs,dtype=torch.float32)
                    logits,_,_=net(x)
                    if isinstance(logits, (tuple, list)):
                        if deterministic:
                            fa=np.stack([torch.argmax(z,dim=-1).cpu().numpy() for z in logits],axis=1)
                        else:
                            fa=np.stack([Categorical(logits=z).sample().cpu().numpy() for z in logits],axis=1)
                        if bool(ckpt.get("residual", False)) or "residual" in str(ckpt.get("architecture", "")):
                            anchor_joint=load(obs,env)
                            anchor_fa=env.joint_to_factorized(anchor_joint)
                            abs_fa=anchor_fa+(fa-1)
                            for j,dim in enumerate(env.factor_action_dims):
                                abs_fa[:,j]=np.clip(abs_fa[:,j],0,dim-1)
                            a=env.factorized_to_joint(abs_fa)
                        else:
                            a=env.factorized_to_joint(fa)
                    else:
                        if deterministic:
                            a=torch.argmax(logits,dim=-1).cpu().numpy().astype(np.int64)
                        else:
                            a=Categorical(logits=logits).sample().cpu().numpy().astype(np.int64)
            else:
                raise ValueError("checkpoint required for learned method")
            obs,_,_,done,last_info=env.step(a)
        row=dict(last_info["episode_summary"])
        row.update({
            "method":method,"scenario":scenario,"seed":seed,
            "prediction_error_std_m": prediction_error_std_m if prediction_error_std_m is not None else cfg.prediction_position_error_std_m,
            "sla_budget":cfg.sla_budget,"tail_budget":cfg.tail_budget,
            "pingpong_budget_per_ue_min":cfg.pingpong_budget_per_ue_min,
            "ho_failure_budget_per_ue_min":cfg.ho_failure_budget_per_ue_min,
            "n_cells":cfg.n_cells,"ue_count":cfg.ue_count,"isd_m":cfg.inter_site_distance_m,
            "rrm_step_ms":cfg.rrm_step_ms,"control_interval_ms":cfg.control_interval_ms,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def grid_search_a3(calibration_seeds=(900,901,902), scenario="nominal", episode_steps=100):
    cfg=make_env_config(scenario,predictive=False,episode_steps=episode_steps)
    probe=MobilityEnv(cfg,seed=calibration_seeds[0])
    rows=[]
    for action,(hys,ttt,bias) in enumerate(probe.action_table):
        vals=[]
        for seed in calibration_seeds:
            env=MobilityEnv(cfg,seed=seed); obs=env.reset(seed); done=False
            avec=np.full(cfg.n_cells,action,dtype=np.int64)
            while not done:
                obs,_,_,done,info=env.step(avec)
            vals.append(info["episode_summary"])
        r={k:float(np.mean([v[k] for v in vals])) for k in vals[0]}
        feasible=bool(r["sla_violation"]<=cfg.sla_budget and
                      r["tail_shortfall"]<=cfg.tail_budget and
                      r["pingpong_per_ue_min"]<=cfg.pingpong_budget_per_ue_min and
                      r["ho_failure_per_ue_min"]<=cfg.ho_failure_budget_per_ue_min)
        score=(r["reward"]
               -4.0*max(0.0,r["sla_violation"]-cfg.sla_budget)
               -1.5*max(0.0,r["tail_shortfall"]-cfg.tail_budget)
               -0.05*max(0.0,r["pingpong_per_ue_min"]-cfg.pingpong_budget_per_ue_min)
               -0.10*max(0.0,r["ho_failure_per_ue_min"]-cfg.ho_failure_budget_per_ue_min))
        rows.append({"action":action,"hysteresis_db":hys,"ttt_ms":ttt,"load_bias_db":bias,
                     "feasible":feasible,"score":score,**r})
    return pd.DataFrame(rows).sort_values(["feasible","score"],ascending=[False,False])
