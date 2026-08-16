from __future__ import annotations

import numpy as np


class FixedA3Policy:
    def __init__(self, env, hys_db=3.0, ttt_ms=160, load_bias_db=0.0):
        self.action = env._nearest_action_index(hys_db, ttt_ms, load_bias_db)
    def __call__(self, obs, env):
        return np.full(env.cfg.n_cells, self.action, dtype=np.int64)


class LoadAwarePolicy:
    """Per-cell deterministic heuristic using local load, margin and instability."""
    def __call__(self, obs, env):
        actions=[]
        for x in np.asarray(obs):
            load=float(x[0]); margin90=float(x[6])*10.0; recent_pp=float(x[16]); recent_hof=float(x[17])
            rel_load=float(x[21])
            if recent_hof > 0.005 or recent_pp > 0.01:
                hys,ttt,bias=4.0,320,1.5
            elif load > 1.05 or rel_load > 0.20:
                hys,ttt,bias=2.0,80,3.0
            elif margin90 > 4.0:
                hys,ttt,bias=2.0,80,1.5
            else:
                hys,ttt,bias=3.0,160,1.5
            actions.append(env._nearest_action_index(hys,ttt,bias))
        return np.asarray(actions,dtype=np.int64)
