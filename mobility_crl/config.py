from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from typing import Dict


@dataclass
class EnvConfig:
    # Network / radio
    n_cells: int = 7
    ue_count: int = 100
    inter_site_distance_m: float = 500.0
    carrier_ghz: float = 3.5
    bandwidth_mhz: float = 100.0
    tx_power_dbm: float = 46.0
    noise_figure_db: float = 7.0
    bs_height_m: float = 25.0
    ue_height_m: float = 1.5
    spectral_efficiency_factor: float = 0.65
    max_spectral_efficiency_bps_hz: float = 7.4

    # Two time scales: RRM/measurement dynamics and slower AI control.
    rrm_step_ms: int = 40
    control_interval_ms: int = 400
    # Number of AI control decisions per episode. 150 => 60 s at 400 ms.
    episode_steps: int = 150

    # Mobility
    speed_min_mps: float = 0.8
    speed_max_mps: float = 8.0
    direction_jitter_std_rad: float = 0.03
    shadowing_sigma_db: float = 4.0
    shadowing_rho: float = 0.97

    # Traffic: bounded, temporally-correlated per-UE demand.
    demand_min_mbps: float = 0.5
    demand_max_mbps: float = 6.0
    demand_scale: float = 1.0
    demand_rho: float = 0.985
    demand_noise_std_frac: float = 0.025
    capacity_scale_std: float = 0.08

    # SLA / safety budgets. Experimental service objectives, not 3GPP mandates.
    sla_service_ratio: float = 0.90
    sla_budget: float = 0.15
    tail_budget: float = 0.50
    cvar_alpha: float = 0.10
    pingpong_budget_per_ue_min: float = 2.0
    ho_failure_budget_per_ue_min: float = 0.15

    # Handover action space.
    hysteresis_db_choices: tuple = (1.0, 2.0, 3.0, 4.0)
    ttt_ms_choices: tuple = (40, 80, 160, 320)
    load_bias_db_choices: tuple = (0.0, 1.5, 3.0)
    pingpong_window_s: float = 5.0
    ho_failure_sinr_db: float = -6.0
    # Service interruption makes mobility instability visible in the SLA/throughput
    # objective instead of only as an auxiliary event counter.
    ho_interruption_ms: int = 80
    ho_failure_recovery_ms: int = 200

    # Predictive-RRM abstraction: constant-velocity extrapolation with controlled error.
    predictive_state: bool = False
    prediction_horizon_s: float = 0.8
    prediction_position_error_std_m: float = 5.0

    # Domain-randomized training.
    domain_randomization: bool = False
    dr_speed_scale_min: float = 0.8
    dr_speed_scale_max: float = 2.4
    dr_demand_scale_min: float = 0.80
    dr_demand_scale_max: float = 1.45
    dr_capacity_std_min: float = 0.03
    dr_capacity_std_max: float = 0.15
    dr_shadow_sigma_min_db: float = 3.0
    dr_shadow_sigma_max_db: float = 6.0
    dr_prediction_error_min_m: float = 0.0
    dr_prediction_error_max_m: float = 20.0

    # Spatial heterogeneity used only when explicitly enabled (e.g., train_mixed/hotspot).
    hotspot_probability: float = 0.0
    hotspot_ue_fraction: float = 0.25
    hotspot_radius_m: float = 120.0
    hotspot_demand_multiplier: float = 1.25
    # Optional episode-level capacity shock creates simultaneously weak/strong cells.
    capacity_shock_probability: float = 0.0
    capacity_shock_low_scale: float = 0.65
    capacity_shock_high_scale: float = 1.20

    # Local/global credit assignment for parameter-sharing agents.
    local_credit_weight: float = 0.75
    # Small load-imbalance term makes the controlled load-bias parameter identifiable.
    load_imbalance_reward_weight: float = 0.12

    scenario_name: str = "nominal"


@dataclass
class TrainConfig:
    # total_steps counts AI control decisions, not 40-ms RRM substeps.
    total_steps: int = 12_000
    rollout_steps: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    clip_ratio: float = 0.20
    entropy_coef: float = 0.015
    entropy_coef_final: float = 0.003
    entropy_anneal_fraction: float = 0.80
    value_coef: float = 0.5
    cost_value_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 6
    minibatch_size: int = 512
    hidden_size: int = 128

    # Normalized projected dual ascent.
    dual_lr: float = 0.05
    max_lambda: float = 20.0
    initial_lambda: float = 0.05
    dual_ema_beta: float = 0.85

    seed: int = 0
    device: str = "cpu"
    torch_threads: int = 0


SCENARIOS: Dict[str, Dict] = {
    "nominal": {},
    # Feasibility-aware randomized training envelope. The final evaluation deliberately
    # includes harsher out-of-envelope cases; those are reported with feasibility labels.
    "train_mixed": {
        "domain_randomization": True,
        "dr_speed_scale_min": 0.8,
        "dr_speed_scale_max": 1.8,
        "dr_demand_scale_min": 0.75,
        "dr_demand_scale_max": 1.15,
        "dr_capacity_std_min": 0.03,
        "dr_capacity_std_max": 0.12,
        "dr_shadow_sigma_min_db": 3.0,
        "dr_shadow_sigma_max_db": 5.5,
        "hotspot_probability": 0.80,
        "hotspot_ue_fraction": 0.30,
        "hotspot_radius_m": 120.0,
        "hotspot_demand_multiplier": 1.40,
        "capacity_shock_probability": 0.55,
        "capacity_shock_low_scale": 0.65,
        "capacity_shock_high_scale": 1.20,
        "local_credit_weight": 0.92,
        "load_imbalance_reward_weight": 0.12,
    },
    "high_speed": {
        "speed_min_mps": 12.0,
        "speed_max_mps": 28.0,
        "direction_jitter_std_rad": 0.05,
    },
    "high_load": {
        "demand_scale": 1.35,
        "demand_max_mbps": 10.0,
    },
    "high_density": {"ue_count": 160},
    "dense_layout": {"inter_site_distance_m": 350.0},
    "sparse_layout": {"inter_site_distance_m": 700.0},
    "topology_19": {"n_cells": 19, "ue_count": 280},
    "unseen_combo": {
        "ue_count": 160,
        "speed_min_mps": 12.0,
        "speed_max_mps": 30.0,
        "direction_jitter_std_rad": 0.07,
        "demand_scale": 1.45,
        "demand_max_mbps": 10.0,
        "capacity_scale_std": 0.12,
        "shadowing_sigma_db": 6.0,
    },
    "low_load": {"demand_scale": 0.75, "demand_max_mbps": 6.0},
    "hotspot": {
        "hotspot_probability": 1.0,
        "hotspot_ue_fraction": 0.45,
        "hotspot_radius_m": 100.0,
        "hotspot_demand_multiplier": 1.50,
    },
    "capacity_imbalance": {
        "capacity_scale_std": 0.18,
        "capacity_shock_probability": 1.0,
        "capacity_shock_low_scale": 0.55,
        "capacity_shock_high_scale": 1.30,
    },
}


def make_env_config(scenario: str = "nominal", predictive: bool = False, **overrides) -> EnvConfig:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Choices: {list(SCENARIOS)}")
    cfg = EnvConfig(predictive_state=predictive, scenario_name=scenario)
    cfg = replace(cfg, **SCENARIOS[scenario])
    if overrides:
        cfg = replace(cfg, **overrides)
    if cfg.control_interval_ms % cfg.rrm_step_ms != 0:
        raise ValueError("control_interval_ms must be an integer multiple of rrm_step_ms")
    return cfg


def config_to_dict(cfg):
    return asdict(cfg)
