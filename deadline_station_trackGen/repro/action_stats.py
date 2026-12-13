"""
Action statistics of the cosine pilots on the 30 tuning journeys (unshielded, open decoding loop as in training):
standard deviation of the speed command action and share of decisions at its bound (|a0| > 0.99).
Ours (PPO checkpoints) vs. the MASA-Safe-RL exports of data/masa_study/runs.

    python repro/action_stats.py OUT.json
"""
import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(PROJ / "masa_rail"))
os.chdir(PROJ)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import dynamic_railroad_mpc as D  # noqa: E402
from eval_pilots import load_pilot  # noqa: E402
from railroad_corridor import RailroadCorridor, generate_multi_station_scenario  # noqa: E402

emu = D.LearnedLinearizationModel(hidden_dim=64)
emu.load_state_dict(torch.load("checkpoints/best_emulator.pt", map_location="cpu"))
emu.eval()
scens = [generate_multi_station_scenario(seed=5000 + 29 * ep, n_legs=0, wind_mode="mixed", allow_infeasible_breaks=(ep > 0),
                                         extreme_noise=(ep % 2 == 1)) for ep in range(30)]
pilots = [("ours", s, f"checkpoints/{c}") for s, c in ((42, "best_ppo_cosine_pilot.pt"), (7, "best_base_cos_s7.pt"),
                                                       (77, "best_base_cos_s77.pt"))]
pilots += [(alg, s, f"data/masa_study/runs/cos_{alg}_s{s}/{alg}_pilot.npz") for alg in ("PPO", "A2C", "TRPO") for s in (42, 7, 77)]
res = {}
for name, seed, path in pilots:
    p = load_pilot(path)
    env = D.MPCTransitionRailroadEnv(corridor=RailroadCorridor(), traj_shield=None, emulator=emu, use_cosine_shaper=True)
    env.a_start_center = 0.96
    env.coast_enabled = False
    env.comfort_action_bound = D.COMFORT_ACTION_BOUND
    A = []
    for sc in scens:
        for leg in sc["legs"]:
            obs = env.reset(corridor_override=leg["corridor"], wind_profile=leg["wind_profile"])
            done = False
            while not done:
                a, _, _ = p.get_action_and_value(obs, deterministic=True)
                A.append(np.array(a, dtype=float).copy())
                obs, _, done, _ = env.step(a, record_micro=False)
    A = np.array(A)
    res[f"{name}_s{seed}"] = dict(sd=float(A[:, 0].std()), at_bound_pct=float(100 * np.mean(np.abs(A[:, 0]) > 0.99)))
    print(name, seed, res[f"{name}_s{seed}"], flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
