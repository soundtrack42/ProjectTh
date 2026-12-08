"""Calibrate LANDING_FB_LEAD_S on the tuning journeys (seeds 5000+29k), landing feedback OFF, current plant.
python cal.py SEEDIDX OUT.json   -> per-leg c = arrival time - (mid-landing time + landing time the curve still had)."""
import os, sys, json
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
i, out = int(sys.argv[1]), sys.argv[2]
os.environ["LIT_CKPT_SUFFIX"] = ["", "", "_r2", "_r3"][i]
os.chdir(SRC); sys.path[:0] = [SRC, os.path.dirname(SRC), os.path.join(os.path.dirname(SRC), "core")]
import numpy as np, torch; torch.set_num_threads(1)
import cosine_trajectory_shaper as CS
CS.LANDING_FB_LEAD_S = None
import dynamic_railroad_mpc as D
from literature_baselines import load_literature_pilots
emu = D.LearnedLinearizationModel(hidden_dim=64); emu.load_state_dict(torch.load("checkpoints/best_emulator.pt", map_location="cpu")); emu.eval()
ck = {1: "best_ppo_cosine_pilot.pt", 2: "best_base_cos_s7.pt", 3: "best_base_cos_s77.pt"}[i]
pol = D.CosineTrajectoryRLPolicy(obs_dim=18, act_dim=3, hidden_dim=64); pol.load_state_dict(torch.load(f"checkpoints/{ck}", map_location="cpu")); pol.eval()
lit = load_literature_pilots(emu, train_if_missing=False, log=lambda *a, **k: None); srl = [k for k in lit if "SRL" in k][0]
legs = []
orig = D.MPCTransitionRailroadEnv.step
def step(self, *a, **k):
    o = orig(self, *a, **k)
    if o[2]:
        err = float(o[3]["schedule_error_s"]); mid = getattr(self.shaper, "_mid", None)
        if mid:
            legs.append((self.corridor.deadline_s + err - mid[0]) - mid[1])
        self.shaper._mid = 0
    return o
D.MPCTransitionRailroadEnv.step = step
scs = [D.generate_multi_station_scenario(seed=5000 + 29 * ep, n_legs=0, wind_mode="mixed", allow_infeasible_breaks=(ep > 0),
                                         extreme_noise=(ep % 2 == 1)) for ep in range(30)]
res = {}
for name, mode, sh in (("SRL", "LIT_PILOT", None), ("m2", "RL_LEARNED", None), ("m4", "RL_LEARNED", "cbf_opt"), ("m5", "RL_LEARNED", "mps_rollout")):
    legs.clear()
    for sc in scs:
        D.evaluate_multi_station_journey(name, sc, mode, rl_policy=pol, shield_mode=sh, emulator=emu,
                                         lit_pilot=lit[srl]() if mode == "LIT_PILOT" else None)
    res[name] = list(legs)
json.dump(res, open(out, "w")); print("done", out, {k: (round(float(np.mean(v)), 3), round(float(np.std(v)), 3), len(v)) for k, v in res.items()})
