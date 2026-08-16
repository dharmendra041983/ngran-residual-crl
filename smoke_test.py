from pathlib import Path
import shutil
import numpy as np
from mobility_crl.config import make_env_config, TrainConfig
from mobility_crl.env import MobilityEnv
from mobility_crl.ppo import PPOTrainer, load_policy
from mobility_crl.eval import eval_policy

out=Path('_smoke_v6')
if out.exists(): shutil.rmtree(out)

for predictive in [False,True]:
    cfg=make_env_config('train_mixed',predictive=predictive,episode_steps=20,control_interval_ms=200)
    env=MobilityEnv(cfg,seed=0)
    obs=env.reset(0)
    assert obs.shape==(cfg.n_cells,env.local_state_dim)
    actions=np.arange(cfg.n_cells)%env.action_dim
    nxt,r,cost,done,info=env.step(actions)
    assert nxt.shape==obs.shape and cost.shape==(4,)
    assert info['agent_rewards'].shape==(cfg.n_cells,)
    assert info['agent_costs'].shape==(cfg.n_cells,4)

cfg=make_env_config('train_mixed',predictive=True,episode_steps=20,control_interval_ms=200)
trainer=PPOTrainer(
    MobilityEnv(cfg,0),
    TrainConfig(total_steps=128,rollout_steps=64,update_epochs=2,minibatch_size=128,seed=0),
    constrained=True,residual=True,
)
ckpt=trainer.train(out/'predictive_residual_crl_seed0')
net,meta=load_policy(ckpt)
assert 'residual' in meta['architecture'] and bool(meta.get('residual',False))
d=eval_policy('predictive_residual_crl',[100,101],'hotspot',ckpt,episode_steps=20)
assert len(d)==2
print(d[['throughput_mbps','sla_violation','unique_actions_used','dominant_action_fraction','heterogeneous_cell_decision_fraction']].to_string(index=False))
print('SMOKE TEST PASSED')
