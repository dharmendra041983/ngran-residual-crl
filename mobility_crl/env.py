from __future__ import annotations

import itertools
import math
from collections import deque
from typing import Dict

import numpy as np

from .config import EnvConfig


class MobilityEnv:
    """CPU-friendly multi-cell mobility simulator with a shared per-cell policy interface.

    The learned controller acts once every ``control_interval_ms``. Inside each control
    decision the simulator advances several ``rrm_step_ms`` measurement/HO substeps,
    keeping the selected per-cell mobility parameters fixed. This separates fast RRM
    dynamics from slower AI control and preserves TTT semantics in milliseconds.

    Observation shape: [n_cells, local_state_dim].
    Environment action shape: [n_cells], one joint (Hys, TTT, load-bias) index per source
    cell. The v5 learned policy factorizes this joint choice into three categorical heads
    and maps them back to the same joint action table before stepping the environment.
    The same actor network can therefore be evaluated on 7 or 19 cells without changing
    its parameter count.
    """

    COST_NAMES = ("sla", "tail", "pingpong", "ho_failure")

    def __init__(self, cfg: EnvConfig, seed: int = 0):
        self.cfg = cfg
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.rrm_dt = cfg.rrm_step_ms / 1000.0
        self.control_dt = cfg.control_interval_ms / 1000.0
        self.control_substeps = cfg.control_interval_ms // cfg.rrm_step_ms
        self.cell_xy = self._make_cell_layout(cfg.n_cells, cfg.inter_site_distance_m)
        self.action_table = list(itertools.product(
            cfg.hysteresis_db_choices, cfg.ttt_ms_choices, cfg.load_bias_db_choices
        ))
        self.action_dim = len(self.action_table)
        self.factor_action_dims = (
            len(cfg.hysteresis_db_choices),
            len(cfg.ttt_ms_choices),
            len(cfg.load_bias_db_choices),
        )
        # v5 adds target-specific load-headroom and near-A3 features; predictive state
        # additionally includes future-margin trend/crossing features.
        self.base_local_state_dim = 29
        self.local_state_dim = self.base_local_state_dim + (6 if cfg.predictive_state else 0)
        # Backward-compatible alias used by utility scripts/checkpoints.
        self.state_dim = self.local_state_dim
        self.reset(seed)

    @staticmethod
    def _make_cell_layout(n_cells: int, isd: float) -> np.ndarray:
        """Hexagonal cell-center layout using axial coordinates."""
        if n_cells <= 1:
            return np.array([[0.0, 0.0]], dtype=np.float32)
        radius = 0
        coords = []
        while len(coords) < n_cells:
            coords = []
            for q in range(-radius, radius + 1):
                for r in range(-radius, radius + 1):
                    s = -q - r
                    if max(abs(q), abs(r), abs(s)) <= radius:
                        ring = max(abs(q), abs(r), abs(s))
                        coords.append((ring, q, r))
            radius += 1
        coords.sort(key=lambda z: (z[0], z[1], z[2]))
        pts = []
        for _, q, r in coords[:n_cells]:
            x = isd * (q + 0.5 * r)
            y = isd * (math.sqrt(3.0) / 2.0 * r)
            pts.append([x, y])
        return np.asarray(pts, dtype=np.float32)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.seed = int(seed)
            self.rng = np.random.default_rng(self.seed)
        c = self.cfg
        self.t = 0  # AI control-decision index
        self.rrm_t = 0

        if c.domain_randomization:
            self.episode_speed_scale = float(self.rng.uniform(c.dr_speed_scale_min, c.dr_speed_scale_max))
            self.episode_demand_scale = float(self.rng.uniform(c.dr_demand_scale_min, c.dr_demand_scale_max))
            self.episode_capacity_std = float(self.rng.uniform(c.dr_capacity_std_min, c.dr_capacity_std_max))
            self.episode_shadow_sigma = float(self.rng.uniform(c.dr_shadow_sigma_min_db, c.dr_shadow_sigma_max_db))
            self.episode_prediction_error_std_m = float(
                self.rng.uniform(c.dr_prediction_error_min_m, c.dr_prediction_error_max_m)
            ) if c.predictive_state else c.prediction_position_error_std_m
        else:
            self.episode_speed_scale = 1.0
            self.episode_demand_scale = c.demand_scale
            self.episode_capacity_std = c.capacity_scale_std
            self.episode_shadow_sigma = c.shadowing_sigma_db
            self.episode_prediction_error_std_m = c.prediction_position_error_std_m

        span = c.inter_site_distance_m * (1.55 if c.n_cells <= 7 else 0.65)
        self.xy_min = self.cell_xy.min(axis=0) - span * 0.55
        self.xy_max = self.cell_xy.max(axis=0) + span * 0.55
        self.ue_xy = self.rng.uniform(self.xy_min, self.xy_max, size=(c.ue_count, 2)).astype(np.float32)

        # Optional spatial hotspot creates simultaneous cell-level heterogeneity. It is
        # enabled in the randomized training envelope and in the dedicated hotspot test,
        # but disabled in the nominal baseline scenario.
        self.hotspot_mask = np.zeros(c.ue_count, dtype=bool)
        self.hotspot_cell = -1
        if c.hotspot_probability > 0.0 and self.rng.random() < c.hotspot_probability:
            self.hotspot_cell = int(self.rng.integers(0, c.n_cells))
            n_hot = max(1, int(round(c.hotspot_ue_fraction * c.ue_count)))
            idx_hot = self.rng.choice(c.ue_count, size=n_hot, replace=False)
            self.hotspot_mask[idx_hot] = True
            center = self.cell_xy[self.hotspot_cell]
            self.ue_xy[idx_hot] = self.rng.normal(
                loc=center,
                scale=max(10.0, c.hotspot_radius_m / 2.0),
                size=(n_hot, 2),
            )
            self.ue_xy[idx_hot] = np.clip(self.ue_xy[idx_hot], self.xy_min, self.xy_max)

        speed = self.rng.uniform(c.speed_min_mps, c.speed_max_mps, size=c.ue_count) * self.episode_speed_scale
        angle = self.rng.uniform(-math.pi, math.pi, size=c.ue_count)
        self.ue_v = np.c_[speed * np.cos(angle), speed * np.sin(angle)].astype(np.float32)

        base_demand = self.rng.uniform(c.demand_min_mbps, c.demand_max_mbps, size=c.ue_count)
        self.demand_anchor_mbps = (base_demand * self.episode_demand_scale).astype(np.float32)
        if np.any(self.hotspot_mask):
            self.demand_anchor_mbps[self.hotspot_mask] *= c.hotspot_demand_multiplier
        self.demand_mbps = self.demand_anchor_mbps.copy()
        self.demand_upper_mbps = max(c.demand_min_mbps, c.demand_max_mbps * self.episode_demand_scale)

        self.cell_capacity_scale = np.clip(
            self.rng.normal(1.0, self.episode_capacity_std, size=c.n_cells), 0.65, 1.35
        ).astype(np.float32)
        if c.capacity_shock_probability > 0.0 and self.rng.random() < c.capacity_shock_probability:
            weak = int(self.rng.integers(0, c.n_cells))
            strong_choices = [i for i in range(c.n_cells) if i != weak]
            strong = int(self.rng.choice(strong_choices)) if strong_choices else weak
            self.cell_capacity_scale[weak] = min(self.cell_capacity_scale[weak], c.capacity_shock_low_scale)
            self.cell_capacity_scale[strong] = max(self.cell_capacity_scale[strong], c.capacity_shock_high_scale)
        self.shadowing = self.rng.normal(
            0.0, self.episode_shadow_sigma, size=(c.ue_count, c.n_cells)
        ).astype(np.float32)

        init_pl = self._pathloss_uma(self.ue_xy)
        init_rsrp = c.tx_power_dbm - init_pl + self.shadowing
        self.serving = np.argmax(init_rsrp, axis=1).astype(np.int32)

        self.a3_counter = np.zeros(c.ue_count, dtype=np.int32)
        self.a3_target = np.full(c.ue_count, -1, dtype=np.int32)
        self.last_ho_rrm_step = np.full(c.ue_count, -10**9, dtype=np.int32)
        self.last_source_cell = np.full(c.ue_count, -1, dtype=np.int32)
        # Remaining RRM substeps during which the UE is service-blocked due to HO
        # interruption or recovery after a failed HO attempt.
        self.outage_remaining = np.zeros(c.ue_count, dtype=np.int32)

        default_action = self._nearest_action_index(3.0, 160, 1.5)
        self.current_actions = np.full(c.n_cells, default_action, dtype=np.int64)
        self.previous_actions = self.current_actions.copy()

        hist_len = max(1, int(round(1.0 / self.rrm_dt)))
        self.recent_ho_by_cell = deque(maxlen=hist_len)
        self.recent_pp_by_cell = deque(maxlen=hist_len)
        self.recent_hof_by_cell = deque(maxlen=hist_len)

        self.action_counts = np.zeros(self.action_dim, dtype=np.int64)
        self.hys_action_counts = np.zeros(self.factor_action_dims[0], dtype=np.int64)
        self.ttt_action_counts = np.zeros(self.factor_action_dims[1], dtype=np.int64)
        self.bias_action_counts = np.zeros(self.factor_action_dims[2], dtype=np.int64)
        self.episode = {
            "reward_sum": 0.0,
            "throughput_sum": 0.0,
            "p5_throughput_sum": 0.0,
            "fairness_sum": 0.0,
            "sla_sum": 0.0,
            "tail_sum": 0.0,
            "ho_count": 0.0,
            "pp_count": 0.0,
            "hof_count": 0.0,
            "hys_sum": 0.0,
            "ttt_sum": 0.0,
            "bias_sum": 0.0,
            "cell_action_switches": 0.0,
            "cell_action_decisions": 0.0,
            "heterogeneous_decisions": 0.0,
            "unique_actions_sum": 0.0,
        }

        rsrp, sinr = self._radio(self.ue_xy, update_shadowing=False)
        thr, loads = self._throughput(sinr)
        return self._local_state(rsrp, sinr, loads, thr)

    def _nearest_action_index(self, h, ttt, bias):
        vals = np.array([(abs(a[0]-h), abs(a[1]-ttt), abs(a[2]-bias)) for a in self.action_table])
        score = vals[:, 0] + vals[:, 1] / 80.0 + vals[:, 2]
        return int(np.argmin(score))

    def decode_action(self, action: int):
        return self.action_table[int(action)]

    def decode_actions(self, actions: np.ndarray):
        a = np.asarray(actions, dtype=np.int64)
        h = np.asarray([self.action_table[int(x)][0] for x in a], dtype=np.float32)
        t = np.asarray([self.action_table[int(x)][1] for x in a], dtype=np.float32)
        b = np.asarray([self.action_table[int(x)][2] for x in a], dtype=np.float32)
        return h, t, b

    def factorized_to_joint(self, factor_actions: np.ndarray) -> np.ndarray:
        """Map [cell,3] indices (hys, TTT, bias) to joint action-table indices."""
        fa = np.asarray(factor_actions, dtype=np.int64)
        if fa.ndim == 1:
            fa = fa.reshape(1, 3)
        nh, nt, nb = self.factor_action_dims
        h = np.clip(fa[:, 0], 0, nh - 1)
        t = np.clip(fa[:, 1], 0, nt - 1)
        b = np.clip(fa[:, 2], 0, nb - 1)
        return (h * (nt * nb) + t * nb + b).astype(np.int64)

    def joint_to_factorized(self, actions: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`factorized_to_joint`."""
        a = np.asarray(actions, dtype=np.int64).reshape(-1)
        nh, nt, nb = self.factor_action_dims
        h = a // (nt * nb)
        rem = a % (nt * nb)
        t = rem // nb
        b = rem % nb
        return np.stack([h, t, b], axis=1).astype(np.int64)

    def _move(self):
        c = self.cfg
        angles = np.arctan2(self.ue_v[:, 1], self.ue_v[:, 0])
        speeds = np.linalg.norm(self.ue_v, axis=1)
        angles += self.rng.normal(0.0, c.direction_jitter_std_rad, size=c.ue_count)
        self.ue_v[:, 0] = speeds * np.cos(angles)
        self.ue_v[:, 1] = speeds * np.sin(angles)
        self.ue_xy += self.ue_v * self.rrm_dt
        for d in (0, 1):
            low = self.ue_xy[:, d] < self.xy_min[d]
            high = self.ue_xy[:, d] > self.xy_max[d]
            hit = low | high
            self.ue_v[hit, d] *= -1.0
            self.ue_xy[:, d] = np.clip(self.ue_xy[:, d], self.xy_min[d], self.xy_max[d])

    def _pathloss_uma(self, ue_xy: np.ndarray) -> np.ndarray:
        """TR 38.901-inspired UMa LOS/NLOS expected pathloss; fc GHz, d m."""
        c = self.cfg
        dx = ue_xy[:, None, :] - self.cell_xy[None, :, :]
        d2d = np.linalg.norm(dx, axis=2)
        d2d = np.clip(d2d, 10.0, 5000.0)
        d3d = np.sqrt(d2d**2 + (c.bs_height_m - c.ue_height_m)**2)
        fc = c.carrier_ghz
        c0 = 3e8
        dbp = 4.0 * (c.bs_height_m - 1.0) * (c.ue_height_m - 1.0) * (fc * 1e9) / c0
        pl1 = 28.0 + 22.0 * np.log10(d3d) + 20.0 * np.log10(fc)
        pl2 = 28.0 + 40.0 * np.log10(d3d) + 20.0 * np.log10(fc) \
              - 9.0 * np.log10(dbp**2 + (c.bs_height_m - c.ue_height_m)**2)
        pl_los = np.where(d2d <= dbp, pl1, pl2)
        pl_nlos = 13.54 + 39.08 * np.log10(d3d) + 20.0 * np.log10(fc) \
                  - 0.6 * (c.ue_height_m - 1.5)
        p_los = np.minimum(18.0 / d2d, 1.0) * (1.0 - np.exp(-d2d / 63.0)) + np.exp(-d2d / 63.0)
        return p_los * pl_los + (1.0 - p_los) * np.maximum(pl_los, pl_nlos)

    def _radio(self, ue_xy: np.ndarray, update_shadowing: bool = True):
        c = self.cfg
        if update_shadowing:
            eps = self.rng.normal(0.0, self.episode_shadow_sigma, size=self.shadowing.shape)
            self.shadowing = (
                c.shadowing_rho * self.shadowing
                + math.sqrt(max(1e-9, 1-c.shadowing_rho**2)) * eps
            ).astype(np.float32)
        pl = self._pathloss_uma(ue_xy)
        rsrp = c.tx_power_dbm - pl + self.shadowing
        rx_mw = 10.0 ** (rsrp / 10.0)
        signal = rx_mw[np.arange(c.ue_count), self.serving]
        interf = rx_mw.sum(axis=1) - signal
        noise_dbm = -174.0 + 10.0 * math.log10(c.bandwidth_mhz * 1e6) + c.noise_figure_db
        noise_mw = 10.0 ** (noise_dbm / 10.0)
        sinr = signal / np.maximum(interf + noise_mw, 1e-30)
        sinr_db = 10.0 * np.log10(np.maximum(sinr, 1e-12))
        return rsrp.astype(np.float32), sinr_db.astype(np.float32)

    def _throughput(self, sinr_db: np.ndarray):
        c = self.cfg
        sinr_lin = 10.0 ** (sinr_db / 10.0)
        se = np.minimum(
            np.log2(1.0 + sinr_lin) * c.spectral_efficiency_factor,
            c.max_spectral_efficiency_bps_hz,
        )
        thr = np.zeros(c.ue_count, dtype=np.float32)
        loads = np.zeros(c.n_cells, dtype=np.float32)
        for cell in range(c.n_cells):
            idx = np.where(self.serving == cell)[0]
            if idx.size == 0:
                continue
            per_ue_bw_hz = c.bandwidth_mhz * 1e6 / idx.size
            cap_mbps = per_ue_bw_hz * se[idx] / 1e6 * self.cell_capacity_scale[cell]
            thr[idx] = np.minimum(self.demand_mbps[idx], cap_mbps).astype(np.float32)
            aggregate_cap = max(1e-6, float(np.sum(cap_mbps)))
            loads[cell] = min(2.0, float(np.sum(self.demand_mbps[idx])) / aggregate_cap)
        # HO execution/recovery interruption is modeled as temporary zero service.
        blocked = self.outage_remaining > 0
        if np.any(blocked):
            thr[blocked] = 0.0
        return thr, loads

    def _update_traffic(self):
        c = self.cfg
        noise = self.rng.normal(
            0.0,
            c.demand_noise_std_frac * np.maximum(self.demand_anchor_mbps, 0.1),
            size=c.ue_count,
        )
        self.demand_mbps = (
            c.demand_rho * self.demand_mbps
            + (1.0 - c.demand_rho) * self.demand_anchor_mbps
            + noise
        )
        self.demand_mbps = np.clip(
            self.demand_mbps,
            c.demand_min_mbps * 0.5,
            self.demand_upper_mbps,
        ).astype(np.float32)

    def _predicted_positions(self):
        c = self.cfg
        pred = self.ue_xy + self.ue_v * c.prediction_horizon_s
        pred += self.rng.normal(0.0, self.episode_prediction_error_std_m, size=pred.shape)
        return np.clip(pred, self.xy_min, self.xy_max)

    def _handover(self, rsrp: np.ndarray, loads: np.ndarray):
        """A3-like HO using the mobility tuple selected by each UE's source cell."""
        c = self.cfg
        hys_cell, ttt_cell, bias_cell = self.decode_actions(self.current_actions)
        src = self.serving.copy()
        hys_u = hys_cell[src]
        ttt_steps_u = np.maximum(1, np.rint(ttt_cell[src] / c.rrm_step_ms).astype(np.int32))
        bias_u = bias_cell[src]

        serving_rsrp = rsrp[np.arange(c.ue_count), self.serving]
        # Load-aware offset uses source-target load *difference*: an overloaded source
        # gets a positive CIO-like incentive toward a less-loaded neighbor, while a
        # more-loaded target is discouraged. This makes load bias physically actionable.
        src_load = loads[self.serving]
        load_delta = src_load[:, None] - loads[None, :]
        scores = rsrp + bias_u[:, None] * np.clip(load_delta, -1.0, 1.0)
        scores[np.arange(c.ue_count), self.serving] = -1e9
        target = np.argmax(scores, axis=1)
        target_score = scores[np.arange(c.ue_count), target]
        cond = target_score > (serving_rsrp + hys_u)

        changed_target = target != self.a3_target
        self.a3_counter[~cond] = 0
        self.a3_target[~cond] = -1
        restart = cond & changed_target
        self.a3_counter[restart] = 1
        self.a3_target[restart] = target[restart]
        continuing = cond & ~changed_target
        self.a3_counter[continuing] += 1
        trigger = cond & (self.a3_counter >= ttt_steps_u)

        ho_by = np.zeros(c.n_cells, dtype=np.int32)
        pp_by = np.zeros(c.n_cells, dtype=np.int32)
        hof_by = np.zeros(c.n_cells, dtype=np.int32)
        if np.any(trigger):
            idxs = np.where(trigger)[0]
            rx_mw = 10.0 ** (rsrp / 10.0)
            total = rx_mw.sum(axis=1)
            noise_dbm = -174.0 + 10.0 * math.log10(c.bandwidth_mhz * 1e6) + c.noise_figure_db
            noise_mw = 10.0 ** (noise_dbm / 10.0)
            window_steps = int(round(c.pingpong_window_s / self.rrm_dt))
            for u in idxs:
                source = int(self.serving[u])
                dst = int(target[u])
                sig = rx_mw[u, dst]
                sinr_t = 10.0 * math.log10(max(sig / max(total[u]-sig+noise_mw, 1e-30), 1e-12))
                if sinr_t < c.ho_failure_sinr_db:
                    hof_by[source] += 1
                    self.outage_remaining[u] = max(
                        self.outage_remaining[u],
                        int(math.ceil(c.ho_failure_recovery_ms / max(1, c.rrm_step_ms))),
                    )
                    self.a3_counter[u] = 0
                    self.a3_target[u] = -1
                    continue
                is_pp = (
                    self.last_source_cell[u] == dst
                    and (self.rrm_t - self.last_ho_rrm_step[u]) <= window_steps
                )
                if is_pp:
                    pp_by[source] += 1
                self.last_source_cell[u] = source
                self.serving[u] = dst
                self.last_ho_rrm_step[u] = self.rrm_t
                self.outage_remaining[u] = max(
                    self.outage_remaining[u],
                    int(math.ceil(c.ho_interruption_ms / max(1, c.rrm_step_ms))),
                )
                self.a3_counter[u] = 0
                self.a3_target[u] = -1
                ho_by[source] += 1

        # Recent event features are normalized by total UEs; local state additionally
        # rescales by current cell occupancy when needed.
        self.recent_ho_by_cell.append(ho_by.astype(np.float32) / max(1, c.ue_count))
        self.recent_pp_by_cell.append(pp_by.astype(np.float32) / max(1, c.ue_count))
        self.recent_hof_by_cell.append(hof_by.astype(np.float32) / max(1, c.ue_count))
        return ho_by, pp_by, hof_by

    @staticmethod
    def _jain(x: np.ndarray) -> float:
        if len(x) == 0:
            return 0.0
        s = float(np.sum(x))
        ss = float(np.sum(x*x))
        if ss <= 1e-12:
            return 0.0
        return (s*s) / (len(x) * ss)

    @staticmethod
    def _tail_shortfall(shortfall: np.ndarray, alpha: float) -> float:
        if shortfall.size == 0:
            return 0.0
        k = max(1, int(math.ceil(alpha * shortfall.size)))
        return float(np.mean(np.partition(shortfall, -k)[-k:]))

    def _recent_cell_mean(self, dq: deque) -> np.ndarray:
        if not dq:
            return np.zeros(self.cfg.n_cells, dtype=np.float32)
        return np.mean(np.stack(list(dq), axis=0), axis=0).astype(np.float32)

    def _local_state(self, rsrp, sinr_db, loads, thr):
        c = self.cfg
        sat = thr / np.maximum(self.demand_mbps, 1e-6)
        serving_rsrp = rsrp[np.arange(c.ue_count), self.serving]
        tmp = rsrp.copy()
        tmp[np.arange(c.ue_count), self.serving] = -1e9
        best_neighbor_idx = np.argmax(tmp, axis=1)
        best_neighbor = tmp[np.arange(c.ue_count), best_neighbor_idx]
        margin = best_neighbor - serving_rsrp
        speed = np.linalg.norm(self.ue_v, axis=1)

        recent_ho = self._recent_cell_mean(self.recent_ho_by_cell)
        recent_pp = self._recent_cell_mean(self.recent_pp_by_cell)
        recent_hof = self._recent_cell_mean(self.recent_hof_by_cell)
        hys_cell, ttt_cell, bias_cell = self.decode_actions(self.current_actions)

        pred_margin = None
        if c.predictive_state:
            pred_xy = self._predicted_positions()
            pred_pl = self._pathloss_uma(pred_xy)
            pred_rsrp = c.tx_power_dbm - pred_pl + self.shadowing
            ps = pred_rsrp[np.arange(c.ue_count), self.serving]
            ptmp = pred_rsrp.copy()
            ptmp[np.arange(c.ue_count), self.serving] = -1e9
            pred_margin = np.max(ptmp, axis=1) - ps

        obs = np.zeros((c.n_cells, self.local_state_dim), dtype=np.float32)
        global_load_mean = float(np.mean(loads))
        for cell in range(c.n_cells):
            idx = np.where(self.serving == cell)[0]
            n = idx.size
            other_loads = np.delete(loads, cell) if c.n_cells > 1 else np.asarray([loads[cell]])
            if n > 0:
                cell_sinr = sinr_db[idx]
                cell_margin = margin[idx]
                cell_sat = sat[idx]
                cell_thr = thr[idx]
                local_sla = float(np.mean(cell_sat < c.sla_service_ratio))
                local_short = np.maximum(c.sla_service_ratio - cell_sat, 0.0) / max(c.sla_service_ratio, 1e-6)
                local_tail = self._tail_shortfall(local_short, c.cvar_alpha)

                # Candidate-neighbor headroom for UEs currently served by this cell.
                cand_load = loads[best_neighbor_idx[idx]]
                load_headroom = loads[cell] - cand_load
                mean_load_headroom = float(np.mean(load_headroom))
                lower_load_candidate_frac = float(np.mean(load_headroom > 0.05))
                near_a3_frac = float(np.mean(np.abs(cell_margin) <= 3.0))

                vals = [
                    loads[cell],
                    n / max(1, c.ue_count),
                    np.mean(cell_sinr) / 20.0,
                    np.percentile(cell_sinr, 10) / 20.0,
                    np.mean(serving_rsrp[idx] + 100.0) / 30.0,
                    np.mean(cell_margin) / 10.0,
                    np.percentile(cell_margin, 90) / 10.0,
                    np.mean(cell_margin > 0.0),
                    np.mean(speed[idx]) / 30.0,
                    np.mean(self.demand_mbps[idx]) / 10.0,
                    np.mean(cell_sat),
                    np.percentile(cell_sat, 10),
                    local_sla,
                    local_tail,
                    self._jain(cell_thr),
                    recent_ho[cell] * c.ue_count / max(1, n),
                    recent_pp[cell] * c.ue_count / max(1, n),
                    recent_hof[cell] * c.ue_count / max(1, n),
                    hys_cell[cell] / max(c.hysteresis_db_choices),
                    ttt_cell[cell] / max(c.ttt_ms_choices),
                    bias_cell[cell] / max(max(c.load_bias_db_choices), 1e-6),
                    loads[cell] - global_load_mean,
                    self.cell_capacity_scale[cell],
                    float(np.mean(other_loads)),
                    float(np.min(other_loads)),
                    float(np.max(other_loads)),
                    mean_load_headroom,
                    lower_load_candidate_frac,
                    near_a3_frac,
                ]
                if c.predictive_state:
                    pm = pred_margin[idx]
                    trend = pm - cell_margin
                    vals += [
                        np.mean(pm) / 10.0,
                        np.percentile(pm, 90) / 10.0,
                        np.mean(pm > 1.0),
                        self.episode_prediction_error_std_m / 40.0,
                        np.mean(trend) / 10.0,
                        np.mean((cell_margin <= 0.0) & (pm > 1.0)),
                    ]
            else:
                vals = [
                    loads[cell], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    np.mean(speed) / 30.0,
                    np.mean(self.demand_mbps) / 10.0,
                    0.0, 0.0, 0.0, 0.0, 0.0,
                    recent_ho[cell], recent_pp[cell], recent_hof[cell],
                    hys_cell[cell] / max(c.hysteresis_db_choices),
                    ttt_cell[cell] / max(c.ttt_ms_choices),
                    bias_cell[cell] / max(max(c.load_bias_db_choices), 1e-6),
                    loads[cell] - global_load_mean,
                    self.cell_capacity_scale[cell],
                    float(np.mean(other_loads)),
                    float(np.min(other_loads)),
                    float(np.max(other_loads)),
                    0.0, 0.0, 0.0,
                ]
                if c.predictive_state:
                    vals += [0.0, 0.0, 0.0, self.episode_prediction_error_std_m / 40.0, 0.0, 0.0]
            obs[cell] = np.asarray(vals, dtype=np.float32)
        return obs

    def _metrics_and_agent_signal(self, thr, loads, ho_by, pp_by, hof_by):
        """Global metrics plus local+global blended per-cell learning signals.

        v5 couples mobility decisions to service quality through explicit HO interruption
        and adds a small load-imbalance term so the controlled load bias has a measurable,
        state-dependent objective.
        """
        c = self.cfg
        sat = thr / np.maximum(self.demand_mbps, 1e-6)
        sla = float(np.mean(sat < c.sla_service_ratio))
        short = np.maximum(c.sla_service_ratio - sat, 0.0) / max(c.sla_service_ratio, 1e-6)
        tail = self._tail_shortfall(short, c.cvar_alpha)
        fairness = self._jain(thr)
        ho_rate = float(np.sum(ho_by)) / max(1, c.ue_count)
        pp_rate = float(np.sum(pp_by)) / max(1, c.ue_count)
        hof_rate = float(np.sum(hof_by)) / max(1, c.ue_count)
        load_imbalance = float(np.std(loads))
        global_reward = (
            1.50 * float(np.mean(np.minimum(sat, 1.0)))
            + 0.35 * fairness
            + 0.10 * float(np.mean(np.log1p(thr)))
            - 0.20 * ho_rate
            - 0.60 * pp_rate
            - 0.80 * hof_rate
            - c.load_imbalance_reward_weight * load_imbalance
        )
        global_cost = np.asarray([sla, tail, pp_rate, hof_rate], dtype=np.float32)

        local_rewards = np.zeros(c.n_cells, dtype=np.float32)
        local_costs = np.zeros((c.n_cells, 4), dtype=np.float32)
        w = float(np.clip(c.local_credit_weight, 0.0, 1.0))
        for cell in range(c.n_cells):
            idx = np.where(self.serving == cell)[0]
            n = idx.size
            if n > 0:
                csat = sat[idx]
                cshort = short[idx]
                cthr = thr[idx]
                other_loads = np.delete(loads, cell) if c.n_cells > 1 else np.asarray([loads[cell]])
                excess_load = max(0.0, float(loads[cell] - np.mean(other_loads)))
                lr = (
                    1.50 * float(np.mean(np.minimum(csat, 1.0)))
                    + 0.35 * self._jain(cthr)
                    + 0.10 * float(np.mean(np.log1p(cthr)))
                    - 0.20 * (ho_by[cell] / max(1, n))
                    - 0.60 * (pp_by[cell] / max(1, n))
                    - 0.80 * (hof_by[cell] / max(1, n))
                    - c.load_imbalance_reward_weight * excess_load
                )
                lc = np.asarray([
                    float(np.mean(csat < c.sla_service_ratio)),
                    self._tail_shortfall(cshort, c.cvar_alpha),
                    pp_by[cell] / max(1, n),
                    hof_by[cell] / max(1, n),
                ], dtype=np.float32)
                local_rewards[cell] = w * lr + (1.0-w) * global_reward
                local_costs[cell] = w * lc + (1.0-w) * global_cost
            else:
                local_rewards[cell] = global_reward
                local_costs[cell] = global_cost
        return global_reward, global_cost, local_rewards, local_costs, sla, tail, fairness

    def step(self, actions):
        c = self.cfg
        actions = np.asarray(actions, dtype=np.int64).reshape(-1)
        if actions.size == 1:
            actions = np.full(c.n_cells, int(actions[0]), dtype=np.int64)
        if actions.size != c.n_cells:
            raise ValueError(f"Expected {c.n_cells} cell actions, got {actions.size}")
        actions = np.clip(actions, 0, self.action_dim-1)

        self.previous_actions = self.current_actions.copy()
        self.current_actions = actions.copy()
        switches = np.sum(self.current_actions != self.previous_actions)
        self.episode["cell_action_switches"] += float(switches)
        self.episode["cell_action_decisions"] += float(c.n_cells)
        u = np.unique(self.current_actions)
        self.episode["heterogeneous_decisions"] += float(len(u) > 1)
        self.episode["unique_actions_sum"] += float(len(u))
        for a in self.current_actions:
            self.action_counts[int(a)] += 1
        fa = self.joint_to_factorized(self.current_actions)
        for x in fa[:, 0]: self.hys_action_counts[int(x)] += 1
        for x in fa[:, 1]: self.ttt_action_counts[int(x)] += 1
        for x in fa[:, 2]: self.bias_action_counts[int(x)] += 1

        # Aggregate fast RRM dynamics over one slower AI control interval.
        g_reward = 0.0
        g_cost = np.zeros(4, dtype=np.float32)
        a_reward = np.zeros(c.n_cells, dtype=np.float32)
        a_cost = np.zeros((c.n_cells, 4), dtype=np.float32)
        metric_acc = {
            "throughput": 0.0, "p5": 0.0, "fairness": 0.0, "sla": 0.0, "tail": 0.0,
            "ho": 0.0, "pp": 0.0, "hof": 0.0, "loads_mean": 0.0, "loads_max": 0.0,
        }
        last_rsrp = last_sinr = last_loads = last_thr = None

        for _ in range(self.control_substeps):
            self._move()
            self._update_traffic()
            rsrp, sinr_pre = self._radio(self.ue_xy, update_shadowing=True)
            _, loads_pre = self._throughput(sinr_pre)
            ho_by, pp_by, hof_by = self._handover(rsrp, loads_pre)
            rsrp, sinr = self._radio(self.ue_xy, update_shadowing=False)
            thr, loads = self._throughput(sinr)

            gr, gc, ar, ac, sla, tail, fairness = self._metrics_and_agent_signal(thr, loads, ho_by, pp_by, hof_by)
            g_reward += gr
            g_cost += gc
            a_reward += ar
            a_cost += ac
            metric_acc["throughput"] += float(np.mean(thr))
            metric_acc["p5"] += float(np.percentile(thr, 5))
            metric_acc["fairness"] += fairness
            metric_acc["sla"] += sla
            metric_acc["tail"] += tail
            metric_acc["ho"] += float(np.sum(ho_by))
            metric_acc["pp"] += float(np.sum(pp_by))
            metric_acc["hof"] += float(np.sum(hof_by))
            metric_acc["loads_mean"] += float(np.mean(loads))
            metric_acc["loads_max"] += float(np.max(loads))
            # Consume one service-blocked RRM substep after throughput has been measured.
            self.outage_remaining = np.maximum(self.outage_remaining - 1, 0).astype(np.int32)
            self.rrm_t += 1
            last_rsrp, last_sinr, last_loads, last_thr = rsrp, sinr, loads, thr

        inv = 1.0 / self.control_substeps
        g_reward *= inv
        g_cost *= inv
        a_reward *= inv
        a_cost *= inv
        for k in metric_acc:
            metric_acc[k] *= inv if k not in ("ho", "pp", "hof") else 1.0

        self.episode["reward_sum"] += g_reward
        self.episode["throughput_sum"] += metric_acc["throughput"]
        self.episode["p5_throughput_sum"] += metric_acc["p5"]
        self.episode["fairness_sum"] += metric_acc["fairness"]
        self.episode["sla_sum"] += metric_acc["sla"]
        self.episode["tail_sum"] += metric_acc["tail"]
        self.episode["ho_count"] += metric_acc["ho"]
        self.episode["pp_count"] += metric_acc["pp"]
        self.episode["hof_count"] += metric_acc["hof"]
        hys, ttt, bias = self.decode_actions(self.current_actions)
        self.episode["hys_sum"] += float(np.mean(hys))
        self.episode["ttt_sum"] += float(np.mean(ttt))
        self.episode["bias_sum"] += float(np.mean(bias))

        self.t += 1
        done = self.t >= c.episode_steps
        obs = self._local_state(last_rsrp, last_sinr, last_loads, last_thr)
        info: Dict = {
            "mean_throughput_mbps": metric_acc["throughput"],
            "p5_throughput_mbps": metric_acc["p5"],
            "fairness": metric_acc["fairness"],
            "sla_violation": metric_acc["sla"],
            "tail_shortfall": metric_acc["tail"],
            "ho": metric_acc["ho"],
            "pingpong": metric_acc["pp"],
            "ho_failure": metric_acc["hof"],
            "loads_mean": metric_acc["loads_mean"],
            "loads_max": metric_acc["loads_max"],
            "agent_rewards": a_reward.copy(),
            "agent_costs": a_cost.copy(),
            "cell_actions": self.current_actions.copy(),
            "cell_action_switches": int(switches),
        }

        if done:
            n = c.episode_steps
            duration_min = n * self.control_dt / 60.0
            total_action_decisions = max(1.0, self.episode["cell_action_decisions"])
            action_probs = self.action_counts / max(1, np.sum(self.action_counts))
            nz = action_probs[action_probs > 0]
            action_entropy = float(-np.sum(nz * np.log(nz))) if nz.size else 0.0
            dominant_fraction = float(np.max(action_probs)) if action_probs.size else 1.0
            used_actions = int(np.sum(self.action_counts > 0))
            hys_probs = self.hys_action_counts / max(1, np.sum(self.hys_action_counts))
            ttt_probs = self.ttt_action_counts / max(1, np.sum(self.ttt_action_counts))
            bias_probs = self.bias_action_counts / max(1, np.sum(self.bias_action_counts))
            summary = {
                "reward": self.episode["reward_sum"] / n,
                "throughput_mbps": self.episode["throughput_sum"] / n,
                "p5_throughput_mbps": self.episode["p5_throughput_sum"] / n,
                "fairness": self.episode["fairness_sum"] / n,
                "sla_violation": self.episode["sla_sum"] / n,
                "tail_shortfall": self.episode["tail_sum"] / n,
                "ho_per_ue_min": self.episode["ho_count"] / c.ue_count / duration_min,
                "pingpong_per_ue_min": self.episode["pp_count"] / c.ue_count / duration_min,
                "ho_failure_per_ue_min": self.episode["hof_count"] / c.ue_count / duration_min,
                "mean_hysteresis_db": self.episode["hys_sum"] / n,
                "mean_ttt_ms": self.episode["ttt_sum"] / n,
                "mean_load_bias_db": self.episode["bias_sum"] / n,
                "cell_action_switches_per_cell_min": self.episode["cell_action_switches"] / c.n_cells / duration_min,
                "cell_action_switch_fraction": self.episode["cell_action_switches"] / total_action_decisions,
                "heterogeneous_cell_decision_fraction": self.episode["heterogeneous_decisions"] / n,
                "mean_unique_actions_per_decision": self.episode["unique_actions_sum"] / n,
                "unique_actions_used": used_actions,
                "dominant_action_fraction": dominant_fraction,
                "empirical_action_entropy": action_entropy,
                "unique_hys_used": int(np.sum(self.hys_action_counts > 0)),
                "unique_ttt_used": int(np.sum(self.ttt_action_counts > 0)),
                "unique_bias_used": int(np.sum(self.bias_action_counts > 0)),
                "dominant_hys_fraction": float(np.max(hys_probs)),
                "dominant_ttt_fraction": float(np.max(ttt_probs)),
                "dominant_bias_fraction": float(np.max(bias_probs)),
                "sla_feasible": float((self.episode["sla_sum"] / n) <= c.sla_budget),
                "tail_feasible": float((self.episode["tail_sum"] / n) <= c.tail_budget),
                "pingpong_feasible": float((self.episode["pp_count"] / c.ue_count / duration_min) <= c.pingpong_budget_per_ue_min),
                "ho_failure_feasible": float((self.episode["hof_count"] / c.ue_count / duration_min) <= c.ho_failure_budget_per_ue_min),
            }
            summary["all_constraints_feasible"] = float(
                summary["sla_feasible"] and summary["tail_feasible"]
                and summary["pingpong_feasible"] and summary["ho_failure_feasible"]
            )
            info["episode_summary"] = summary
        return obs, float(g_reward), g_cost.astype(np.float32), done, info

    @property
    def cost_limits(self):
        # Event costs are per RRM substep fractions; convert per-UE-minute budgets.
        pp_step = self.cfg.pingpong_budget_per_ue_min * self.rrm_dt / 60.0
        hof_step = self.cfg.ho_failure_budget_per_ue_min * self.rrm_dt / 60.0
        return np.asarray([
            self.cfg.sla_budget,
            self.cfg.tail_budget,
            pp_step,
            hof_step,
        ], dtype=np.float32)
