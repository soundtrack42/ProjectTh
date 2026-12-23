"""Train one learned method on the current plant and training journeys:  train_one.py KIND ARG
  KIND pilot_cos / pilot_free : ARG = seed (cos 42/7/77, free 177/107/142) -> best_base_{cos|free}_s{seed}.pt
  KIND lit                    : ARG = NAME:TAG (TAG 1/2/3; same seeds and protocol as the 11-25 / 11-28 runs)
"""
import os, sys, json
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC); sys.path[:0] = [SRC, os.path.dirname(SRC), os.path.join(os.path.dirname(SRC), "core")]
import torch; torch.set_num_threads(1)
import dynamic_railroad_mpc as D, literature_baselines as L
from railroad_corridor import RailroadCorridor
kind, arg = sys.argv[1], sys.argv[2]
emu = D.LearnedLinearizationModel(hidden_dim=64)
emu.load_state_dict(torch.load("checkpoints/best_emulator.pt", map_location="cpu")); emu.eval()
P = L.CKPT_DIR
if kind.startswith("pilot_"):
    pilot, seed = kind.split("_")[1], int(arg)
    prefix = f"base_{pilot}_s{seed}" + os.environ.get("ELECT_CKPT_TAG", "")
    ontrack_w = float(os.environ.get("ELECT_ONTRACK_W", "0.08"))
    ontrack_band = float(os.environ.get("ELECT_ONTRACK_BAND", "1.5"))
    bounded_t = bool(int(os.environ.get("ELECT_BOUNDED_TIME_OBS", "1")))
    _, hist = D.train_pure_ppo_cosine_pilot(
        RailroadCorridor(), emulator=emu, epochs=400, wind_mode="mixed", seed=seed,
        checkpoint_prefix=prefix, use_cosine_shaper=(pilot == "cos"), comfort_bound=True,
        ontrack_w=ontrack_w, ontrack_band_s=ontrack_band, bounded_time_obs=bounded_t,
    )
    os.makedirs(os.path.join(SRC, "checkpoints", "history"), exist_ok=True)
    json.dump(hist, open(os.path.join(SRC, "checkpoints", "history", f"hist_{prefix}.json"), "w"))
else:
    name, tag = arg.split(":"); tag = int(tag)
    suf = "" if tag == 1 else f"_r{tag}"; off = 100 * (tag - 1); js = {1: 42, 2: 7, 3: 77}[tag]
    if name == "eitop":
        D.train_pure_ppo_cosine_pilot(RailroadCorridor(), emulator=emu, epochs=400, wind_mode="mixed", seed=js,
                                      checkpoint_prefix=f"lit_eitop{suf}", pilot_filter=L.eitop_expert_filter)
    elif name == "sppo":
        D.train_pure_ppo_cosine_pilot(RailroadCorridor(), emulator=emu, epochs=400, wind_mode="mixed", seed=js,
                                      checkpoint_prefix=f"lit_sppo{suf}", pilot_filter=L.sppo_safe_rechoose,
                                      reward_fn=L.SPPOReward())
    elif name in ("cdq", "shield_sarsa"):
        cls = L.CDQPilot if name == "cdq" else L.ShieldSARSAPilot
        pil, _ = L.train_tabular(cls() if tag == 1 else cls(seed=tag), emu, seed=11 + off, journeys_seed=js)
        torch.save(pil.state_dict(), str(P / f"lit_{name}{suf}.pt"))
    elif name == "srl_ietto":
        act, _ = L.train_ddpg(L.LIT_METHOD_NAMES[5], emu, seed=21 + off, supervised=True, binary_goal=True, journeys_seed=js)
        torch.save(act.state_dict(), str(P / f"lit_srl_ietto{suf}.pt"))
    elif name == "ssa_drl":
        act, _ = L.train_ddpg(L.LIT_METHOD_NAMES[6], emu, seed=21 + off, shield_fn=L.ssa_tree_shield, journeys_seed=js)
        torch.save(act.state_dict(), str(P / f"lit_ssa_drl{suf}.pt"))
    elif name == "esmedrl":
        act, _ = L.train_esmedrl(L.EXTRA_LIT_NAMES[1], emu, seed=31 + off, journeys_seed=js)
        torch.save(act.state_dict(), str(P / f"lit_esmedrl{suf}.pt"))
    elif name == "ga_ddpg":
        act, _ = L.train_ga_ddpg(L.EXTRA_LIT_NAMES[2], emu, seed=41 + off, journeys_seed=js)
        torch.save(act.state_dict(), str(P / f"lit_ga_ddpg{suf}.pt"))
    elif name == "bpddpg":
        act, _ = L.train_bpddpg(L.BPDDPG_NAME, emu, seed=51 + off, journeys_seed=js)
        torch.save(act.state_dict(), str(P / f"lit_bpddpg{suf}.pt"))
    else:
        raise SystemExit(f"unknown {name}")
print("done", kind, arg, flush=True)
