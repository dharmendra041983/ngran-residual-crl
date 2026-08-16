import argparse
from pathlib import Path
from mobility_crl.config import make_env_config, TrainConfig
from mobility_crl.env import MobilityEnv
from mobility_crl.ppo import PPOTrainer

p=argparse.ArgumentParser()
p.add_argument('--method',choices=['unconstrained_ppo','predictive_ppo','crl','predictive_crl','residual_ppo','predictive_residual_ppo','residual_crl','predictive_residual_crl'],default='residual_crl')
p.add_argument('--scenario',default='train_mixed')
p.add_argument('--steps',type=int,default=12000,help='AI control decisions, not 40-ms RRM substeps')
p.add_argument('--seed',type=int,default=0)
p.add_argument('--device',default='cpu')
p.add_argument('--threads',type=int,default=0)
p.add_argument('--episode-steps',type=int,default=150,help='AI decisions per episode; 150 = 60 s at 400 ms')
p.add_argument('--rollout-steps',type=int,default=256)
p.add_argument('--control-interval-ms',type=int,default=400)
p.add_argument('--outdir',default='results')
p.add_argument('--sla-budget',type=float,default=None)
p.add_argument('--tail-budget',type=float,default=None)
p.add_argument('--pingpong-budget-per-ue-min',type=float,default=None)
p.add_argument('--ho-failure-budget-per-ue-min',type=float,default=None)
p.add_argument('--prediction-error-std-m',type=float,default=None)
p.add_argument('--dual-lr',type=float,default=None)
p.add_argument('--initial-lambda',type=float,default=None)
args=p.parse_args()

predictive=args.method in ('predictive_ppo','predictive_crl','predictive_residual_ppo','predictive_residual_crl')
constrained=args.method in ('crl','predictive_crl','residual_crl','predictive_residual_crl')
residual=args.method in ('residual_ppo','predictive_residual_ppo','residual_crl','predictive_residual_crl')
overrides={'episode_steps':args.episode_steps,'control_interval_ms':args.control_interval_ms}
if args.sla_budget is not None: overrides['sla_budget']=args.sla_budget
if args.tail_budget is not None: overrides['tail_budget']=args.tail_budget
if args.pingpong_budget_per_ue_min is not None: overrides['pingpong_budget_per_ue_min']=args.pingpong_budget_per_ue_min
if args.ho_failure_budget_per_ue_min is not None: overrides['ho_failure_budget_per_ue_min']=args.ho_failure_budget_per_ue_min
if args.prediction_error_std_m is not None: overrides['prediction_position_error_std_m']=args.prediction_error_std_m

env_cfg=make_env_config(args.scenario,predictive=predictive,**overrides)
train_kwargs=dict(total_steps=args.steps,seed=args.seed,device=args.device,torch_threads=args.threads,rollout_steps=args.rollout_steps)
if args.dual_lr is not None: train_kwargs['dual_lr']=args.dual_lr
if args.initial_lambda is not None: train_kwargs['initial_lambda']=args.initial_lambda
train_cfg=TrainConfig(**train_kwargs)
out=Path(args.outdir)/f'{args.method}_seed{args.seed}'
print(f'Training {args.method} on {args.device}, scenario={args.scenario}; output={out}')
print(f'Architecture={"shared_per_cell_residual_factorized" if residual else "shared_per_cell_factorized"}, cells={env_cfg.n_cells}, RRM={env_cfg.rrm_step_ms} ms, control={env_cfg.control_interval_ms} ms')
trainer=PPOTrainer(MobilityEnv(env_cfg,args.seed),train_cfg,constrained=constrained,residual=residual)
trainer.train(out)
print('Saved',out/'model.pt')
