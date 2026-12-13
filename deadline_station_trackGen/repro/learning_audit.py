"""
Learning audit: does the pilot's performance come from training, or from the hand-designed action decoding?

Every policy drives with the same decoding as method 2 (cosine shaper, eco governor, MPC, unshielded):
  zero      : action (0, 0, 0) = naive pace, centre rates
  random    : untrained network (three initialisations, mean)
  constant  : best constant action of a grid, chosen on the 30 tuning journeys (seeds 5000 + 29k)
  rule      : best hand-written rule on the planner hint (speed command = kinematic hint + offset, constant rates),
              chosen on the tuning journeys
  trained   : the deployed PPO pilots (seeds 42, 7, 77)
and is scored on the 30 held-out synthetic journeys (seeds 9000 + 29k, the synthetic benchmark suite).

    python repro/learning_audit.py OUT.json
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))
os.chdir(PROJ)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import dynamic_railroad_mpc as D  # noqa: E402
from railroad_corridor import generate_multi_station_scenario  # noqa: E402

V_AUTH = 3.80          # m/s of speed command per unit of action[0] (decode_rl_action)
A0_GRID = (-0.5, -0.25, 0.0, 0.25, 0.5)
A12_GRID = (-1.0, 0.0, 1.0)
OFFSETS = (-1.0, -0.5, 0.0, 0.5, 1.0)   # m/s added to the kinematic hint


class Constant:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32)

    def get_action_and_value(self, obs, deterministic=True):
        return self.a.copy(), 0.0, 0.0


class HintRule:
    """Speed command = kinematic planner hint + offset; departure and landing rates constant."""

    def __init__(self, offset, a1, a2):
        self.offset, self.a1, self.a2 = float(offset), float(a1), float(a2)

    def get_action_and_value(self, obs, deterministic=True):
        v_naive, v_hint = 18.0 * float(obs[4]), 18.0 * float(obs[5])
        a0 = float(np.clip((v_hint + self.offset - v_naive) / V_AUTH, -1.0, 1.0))
        return np.array([a0, self.a1, self.a2], dtype=np.float32), 0.0, 0.0


def scenarios(base):
    return [generate_multi_station_scenario(seed=base + 29 * ep, n_legs=0, wind_mode="mixed",
                                            allow_infeasible_breaks=(ep > 0), extreme_noise=(ep % 2 == 1))
            for ep in range(30)]


def score(pilot, scens, emu):
    rs = [D.evaluate_multi_station_journey("audit", sc, "RL_LEARNED", rl_policy=pilot, shield_mode=None, emulator=emu)
          for sc in scens]
    return float(np.mean([r["multi_obj_score"] for r in rs])), float(np.mean([r["abs_sched_err_s"] for r in rs]))


def main():
    out = sys.argv[1]
    emu = D.LearnedLinearizationModel(hidden_dim=64)
    emu.load_state_dict(torch.load("checkpoints/best_emulator.pt", map_location="cpu"))
    emu.eval()
    tune, held = scenarios(5000), scenarios(9000)
    res = {}

    res["zero"] = score(Constant((0, 0, 0)), held, emu)
    rnd = []
    for s in (0, 1, 2):
        torch.manual_seed(s)
        p = D.CosineTrajectoryRLPolicy(obs_dim=18, act_dim=3, hidden_dim=64)
        p.actor_mean[-2].reset_parameters()   # the output layer is zero-initialised for training: randomise it too
        p.eval()
        p._refresh_actor_views()
        rnd.append(score(p, held, emu))
    res["random"] = (float(np.mean([r[0] for r in rnd])), float(np.mean([r[1] for r in rnd])))

    best = min(((score(Constant(a), tune, emu)[0], a) for a in itertools.product(A0_GRID, A12_GRID, A12_GRID)))
    res["constant"] = score(Constant(best[1]), held, emu) + (best[0], list(best[1]))
    best = min(((score(HintRule(*c), tune, emu)[0], c) for c in itertools.product(OFFSETS, A12_GRID, A12_GRID)))
    res["rule"] = score(HintRule(*best[1]), held, emu) + (best[0], list(best[1]))

    tr = []
    for ck in ("best_ppo_cosine_pilot.pt", "best_base_cos_s7.pt", "best_base_cos_s77.pt"):
        p = D.CosineTrajectoryRLPolicy(obs_dim=18, act_dim=3, hidden_dim=64)
        p.load_state_dict(torch.load(f"checkpoints/{ck}", map_location="cpu"))
        p.eval()
        if hasattr(p, "_refresh_actor_views"):
            p._refresh_actor_views()
        tr.append(score(p, held, emu))
    res["trained_seeds"] = tr
    res["trained"] = (float(np.mean([r[0] for r in tr])), float(np.mean([r[1] for r in tr])))
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
