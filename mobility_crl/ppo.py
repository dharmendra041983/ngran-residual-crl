from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from .config import TrainConfig, config_to_dict
from .env import MobilityEnv
from .baselines import LoadAwarePolicy

COST_NAMES = list(MobilityEnv.COST_NAMES)


class SharedCellFactorizedActorCritic(nn.Module):
    """Shared per-cell actor with separate Hys/TTT/load-bias heads.

    The factorized parameterization preserves the 48 joint configurations but replaces
    one 48-way classification problem with three smaller decisions (4 x 4 x 3). This is
    easier to optimize and lets the analysis show which mobility-control dimension adapts.
    """

    def __init__(self, local_state_dim: int, action_dims=(4, 4, 3), hidden: int = 128, n_costs: int = 4):
        super().__init__()
        self.action_dims = tuple(int(x) for x in action_dims)
        self.trunk = nn.Sequential(
            nn.Linear(local_state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.policy_hys = nn.Linear(hidden, self.action_dims[0])
        self.policy_ttt = nn.Linear(hidden, self.action_dims[1])
        self.policy_bias = nn.Linear(hidden, self.action_dims[2])
        self.value = nn.Linear(hidden, 1)
        self.cost_values = nn.Linear(hidden, n_costs)

    def forward(self, x):
        h = self.trunk(x)
        logits = (
            self.policy_hys(h),
            self.policy_ttt(h),
            self.policy_bias(h),
        )
        return logits, self.value(h).squeeze(-1), self.cost_values(h)


def _factor_distributions(logits):
    return tuple(Categorical(logits=z) for z in logits)


def _joint_log_prob(dists, factor_actions):
    return sum(d.log_prob(factor_actions[..., j]) for j, d in enumerate(dists))


def _joint_entropy(dists):
    # Entropy of the independent product distribution = sum of marginal entropies.
    return sum(d.entropy() for d in dists)


class PPOTrainer:
    """Factorized parameter-sharing PPO with normalized primal-dual updates."""

    def __init__(self, env: MobilityEnv, cfg: TrainConfig, constrained: bool = True, residual: bool = False):
        self.env = env
        self.cfg = cfg
        self.constrained = constrained
        self.residual = residual
        self.anchor_policy = LoadAwarePolicy() if residual else None
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if cfg.torch_threads > 0:
            torch.set_num_threads(cfg.torch_threads)
        self.device = torch.device(cfg.device)
        self.n_costs = len(env.cost_limits)
        policy_dims = (3, 3, 3) if residual else env.factor_action_dims
        self.policy_action_dims = tuple(policy_dims)
        self.net = SharedCellFactorizedActorCritic(
            env.local_state_dim, self.policy_action_dims, cfg.hidden_size, n_costs=self.n_costs
        ).to(self.device)
        self.opt = optim.Adam(self.net.parameters(), lr=cfg.learning_rate)
        init = cfg.initial_lambda if constrained else 0.0
        self.lambdas = np.full(self.n_costs, init, dtype=np.float32)
        self.cost_limits = env.cost_limits.copy()
        self.cost_ema = self.cost_limits.copy()

    def _entropy_coef(self, step: int) -> float:
        frac = min(1.0, step / max(1.0, self.cfg.total_steps * self.cfg.entropy_anneal_fraction))
        return float(self.cfg.entropy_coef + frac * (self.cfg.entropy_coef_final - self.cfg.entropy_coef))

    def act(self, obs, deterministic=False):
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            logits, v, cv = self.net(x)
            dists = _factor_distributions(logits)
            if deterministic:
                fa = torch.stack([torch.argmax(z, dim=-1) for z in logits], dim=-1)
            else:
                fa = torch.stack([d.sample() for d in dists], dim=-1)
            lp = _joint_log_prob(dists, fa)
            fa_np = fa.cpu().numpy().astype(np.int64)
            if self.residual:
                anchor_joint = self.anchor_policy(obs, self.env)
                anchor_fa = self.env.joint_to_factorized(anchor_joint)
                delta = fa_np - 1
                abs_fa = anchor_fa + delta
                for j, dim in enumerate(self.env.factor_action_dims):
                    abs_fa[:, j] = np.clip(abs_fa[:, j], 0, dim-1)
                joint = self.env.factorized_to_joint(abs_fa)
            else:
                joint = self.env.factorized_to_joint(fa_np)
            return (
                joint.astype(np.int64),
                fa_np,
                lp.cpu().numpy().astype(np.float32),
                v.cpu().numpy().astype(np.float32),
                cv.cpu().numpy().astype(np.float32),
            )

    @staticmethod
    def _gae_matrix(rewards, values, dones, last_value, gamma, lam):
        T, C = rewards.shape
        adv = np.zeros((T, C), dtype=np.float32)
        last = np.zeros(C, dtype=np.float32)
        for t in reversed(range(T)):
            next_nonterminal = 1.0 - dones[t]
            next_value = last_value if t == T - 1 else values[t + 1]
            delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
            last = delta + gamma * lam * next_nonterminal * last
            adv[t] = last
        return adv, adv + values

    @staticmethod
    def _standardize(x):
        return (x - x.mean()) / (x.std() + 1e-8)

    def train(self, outdir: str | Path):
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        obs = self.env.reset(self.cfg.seed)
        step = 0
        update = 0
        logs = []
        episode_logs = []

        while step < self.cfg.total_steps:
            n = min(self.cfg.rollout_steps, self.cfg.total_steps - step)
            O=[]; FA=[]; LP=[]; AR=[]; AC=[]; GC=[]; D=[]; V=[]; CV=[]; GREW=[]

            for _ in range(n):
                joint_a, factor_a, lp, v, cv = self.act(obs, deterministic=False)
                nxt, global_r, global_costs, done, info = self.env.step(joint_a)
                O.append(obs)
                FA.append(factor_a)
                LP.append(lp)
                AR.append(np.asarray(info["agent_rewards"], dtype=np.float32))
                AC.append(np.asarray(info["agent_costs"], dtype=np.float32))
                GC.append(global_costs)
                GREW.append(global_r)
                D.append(float(done))
                V.append(v)
                CV.append(cv)
                obs = nxt
                step += 1
                if done:
                    if "episode_summary" in info:
                        ep = dict(info["episode_summary"])
                        ep.update({"global_step": step, "update": update, "scenario": self.env.cfg.scenario_name})
                        episode_logs.append(ep)
                    obs = self.env.reset(self.cfg.seed + 100000 + step)

            with torch.no_grad():
                x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
                _, last_v_t, last_cv_t = self.net(x)
                last_v = last_v_t.cpu().numpy().astype(np.float32)
                last_cv = last_cv_t.cpu().numpy().astype(np.float32)

            O = np.asarray(O, np.float32)                 # [T,C,D]
            FA = np.asarray(FA, np.int64)                # [T,C,3]
            LP = np.asarray(LP, np.float32)              # [T,C]
            AR = np.asarray(AR, np.float32)              # [T,C]
            AC = np.asarray(AC, np.float32)              # [T,C,K]
            GC = np.asarray(GC, np.float32)              # [T,K]
            D = np.asarray(D, np.float32)
            V = np.asarray(V, np.float32)
            CV = np.asarray(CV, np.float32)
            GREW = np.asarray(GREW, np.float32)

            adv_r, ret_r = self._gae_matrix(AR, V, D, last_v, self.cfg.gamma, self.cfg.gae_lambda)
            adv_c = np.zeros_like(AC)
            ret_c = np.zeros_like(AC)
            for j in range(self.n_costs):
                acj, rcj = self._gae_matrix(
                    AC[:, :, j], CV[:, :, j], D, last_cv[:, j], self.cfg.gamma, self.cfg.gae_lambda
                )
                adv_c[:, :, j] = acj
                ret_c[:, :, j] = rcj

            reward_adv = self._standardize(adv_r.reshape(-1)).reshape(adv_r.shape)
            cost_adv = np.zeros_like(adv_c)
            for j in range(self.n_costs):
                cost_adv[:, :, j] = self._standardize(
                    adv_c[:, :, j].reshape(-1)
                ).reshape(adv_c.shape[:2])

            combined = reward_adv.copy()
            if self.constrained:
                combined -= np.tensordot(cost_adv, self.lambdas, axes=([2],[0]))
            combined = self._standardize(combined.reshape(-1)).reshape(combined.shape)

            T, C, Ddim = O.shape
            flat_obs = O.reshape(T*C, Ddim)
            flat_fa = FA.reshape(T*C, 3)
            flat_oldlp = LP.reshape(T*C)
            flat_adv = combined.reshape(T*C)
            flat_ret = ret_r.reshape(T*C)
            flat_cret = ret_c.reshape(T*C, self.n_costs)

            tensors = {
                "obs": torch.as_tensor(flat_obs, dtype=torch.float32, device=self.device),
                "fa": torch.as_tensor(flat_fa, dtype=torch.long, device=self.device),
                "oldlp": torch.as_tensor(flat_oldlp, dtype=torch.float32, device=self.device),
                "adv": torch.as_tensor(flat_adv, dtype=torch.float32, device=self.device),
                "ret": torch.as_tensor(flat_ret, dtype=torch.float32, device=self.device),
                "cret": torch.as_tensor(flat_cret, dtype=torch.float32, device=self.device),
            }

            N = T*C
            losses=[]; ents=[]; pol_losses=[]; v_losses=[]; cv_losses=[]
            ent_coef = self._entropy_coef(step)
            for _ in range(self.cfg.update_epochs):
                idx = np.random.permutation(N)
                for st in range(0, N, self.cfg.minibatch_size):
                    mb = idx[st:st+self.cfg.minibatch_size]
                    logits, v, cv = self.net(tensors["obs"][mb])
                    dists = _factor_distributions(logits)
                    lp = _joint_log_prob(dists, tensors["fa"][mb])
                    ratio = torch.exp(lp - tensors["oldlp"][mb])
                    s1 = ratio * tensors["adv"][mb]
                    s2 = torch.clamp(
                        ratio, 1-self.cfg.clip_ratio, 1+self.cfg.clip_ratio
                    ) * tensors["adv"][mb]
                    pol = -torch.min(s1, s2).mean()
                    vloss = (v - tensors["ret"][mb]).pow(2).mean()
                    cvloss = (cv - tensors["cret"][mb]).pow(2).mean()
                    ent = _joint_entropy(dists).mean()
                    loss = (
                        pol
                        + self.cfg.value_coef*vloss
                        + self.cfg.cost_value_coef*cvloss
                        - ent_coef*ent
                    )
                    self.opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                    self.opt.step()
                    losses.append(float(loss.item()))
                    ents.append(float(ent.item()))
                    pol_losses.append(float(pol.item()))
                    v_losses.append(float(vloss.item()))
                    cv_losses.append(float(cvloss.item()))

            mean_costs = GC.mean(axis=0)
            beta = self.cfg.dual_ema_beta
            self.cost_ema = beta*self.cost_ema + (1.0-beta)*mean_costs
            if self.constrained:
                relative_violation = self.cost_ema / np.maximum(self.cost_limits, 1e-8) - 1.0
                self.lambdas = np.clip(
                    self.lambdas + self.cfg.dual_lr*relative_violation,
                    0.0, self.cfg.max_lambda,
                ).astype(np.float32)
            else:
                self.lambdas[:] = 0.0
                relative_violation = np.zeros_like(self.lambdas)

            # Deterministic state-conditioning diagnostics on rollout observations.
            with torch.no_grad():
                logits, _, _ = self.net(torch.as_tensor(flat_obs, dtype=torch.float32, device=self.device))
                greedy_fa = np.stack(
                    [torch.argmax(z, dim=-1).cpu().numpy() for z in logits], axis=1
                )
                if self.residual:
                    anchor_joint = self.anchor_policy(flat_obs, self.env)
                    anchor_fa = self.env.joint_to_factorized(anchor_joint)
                    abs_fa = anchor_fa + (greedy_fa - 1)
                    for j, dim in enumerate(self.env.factor_action_dims):
                        abs_fa[:, j] = np.clip(abs_fa[:, j], 0, dim-1)
                    greedy_joint = self.env.factorized_to_joint(abs_fa)
                    greedy_abs_fa = abs_fa
                else:
                    greedy_joint = self.env.factorized_to_joint(greedy_fa)
                    greedy_abs_fa = greedy_fa
                counts = np.bincount(greedy_joint, minlength=self.env.action_dim)
                dominant = float(counts.max()/max(1, counts.sum()))
                unique = int(np.sum(counts > 0))
                probs = counts[counts>0]/max(1, counts.sum())
                greedy_entropy = float(-np.sum(probs*np.log(probs))) if probs.size else 0.0
                head_unique = [int(np.unique(greedy_abs_fa[:,j]).size) for j in range(3)]
                head_dom = []
                for j, dim in enumerate(self.env.factor_action_dims):
                    cc=np.bincount(greedy_abs_fa[:,j],minlength=dim)
                    head_dom.append(float(cc.max()/max(1,cc.sum())))

            row = {
                "update": update,
                "global_step": step,
                "mean_global_reward": float(GREW.mean()),
                "mean_agent_reward": float(AR.mean()),
                "loss": float(np.mean(losses)),
                "policy_loss": float(np.mean(pol_losses)),
                "value_loss": float(np.mean(v_losses)),
                "cost_value_loss": float(np.mean(cv_losses)),
                "entropy": float(np.mean(ents)),
                "entropy_coef": ent_coef,
                "greedy_unique_actions": unique,
                "greedy_dominant_action_fraction": dominant,
                "greedy_action_entropy": greedy_entropy,
                "greedy_unique_hys": head_unique[0],
                "greedy_unique_ttt": head_unique[1],
                "greedy_unique_bias": head_unique[2],
                "greedy_dominant_hys_fraction": head_dom[0],
                "greedy_dominant_ttt_fraction": head_dom[1],
                "greedy_dominant_bias_fraction": head_dom[2],
            }
            for j, name in enumerate(COST_NAMES[:self.n_costs]):
                row[f"{name}_cost"] = float(mean_costs[j])
                row[f"{name}_cost_ema"] = float(self.cost_ema[j])
                row[f"{name}_limit"] = float(self.cost_limits[j])
                row[f"{name}_relative_violation"] = float(relative_violation[j])
                row[f"lambda_{name}"] = float(self.lambdas[j])
            logs.append(row)
            update += 1

        import pandas as pd
        pd.DataFrame(logs).to_csv(outdir/"training_log.csv", index=False)
        pd.DataFrame(episode_logs).to_csv(outdir/"episode_log.csv", index=False)
        ckpt = {
            "state_dict": self.net.state_dict(),
            "architecture": "shared_per_cell_residual_factorized" if self.residual else "shared_per_cell_factorized",
            "local_state_dim": self.env.local_state_dim,
            "state_dim": self.env.local_state_dim,
            "action_dim": self.env.action_dim,
            "factor_action_dims": list(self.policy_action_dims),
            "environment_factor_action_dims": list(self.env.factor_action_dims),
            "residual": self.residual,
            "n_costs": self.n_costs,
            "cost_names": COST_NAMES[:self.n_costs],
            "lambdas": self.lambdas.tolist(),
            "constrained": self.constrained,
            "env_config": config_to_dict(self.env.cfg),
            "train_config": config_to_dict(self.cfg),
        }
        torch.save(ckpt, outdir/"model.pt")
        with open(outdir/"config.json", "w") as f:
            json.dump({
                "env": config_to_dict(self.env.cfg),
                "train": config_to_dict(self.cfg),
                "architecture": "shared_per_cell_residual_factorized" if self.residual else "shared_per_cell_factorized",
                "factor_action_dims": list(self.policy_action_dims),
            "environment_factor_action_dims": list(self.env.factor_action_dims),
            "residual": self.residual,
                "constrained": self.constrained,
                "final_lambdas": self.lambdas.tolist(),
            }, f, indent=2)
        return outdir/"model.pt"


def load_policy(path: str | Path, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    n_costs = int(ckpt.get("n_costs", len(ckpt.get("lambdas", [0,0,0,0]))))
    local_dim = int(ckpt.get("local_state_dim", ckpt.get("state_dim")))
    action_dims = tuple(ckpt.get("factor_action_dims", (4,4,3)))
    net = SharedCellFactorizedActorCritic(
        local_dim,
        action_dims,
        ckpt["train_config"].get("hidden_size", 128),
        n_costs=n_costs,
    )
    net.load_state_dict(ckpt["state_dict"])
    net.to(device)
    net.eval()
    return net, ckpt
