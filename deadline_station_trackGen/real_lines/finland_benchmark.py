"""
Real-world benchmark (Digitraffic journeys + measured weather) on the real Finnish track (finland_lines.py).

Same journeys, dates, historic extreme days, weather, masses and seeds as the real-world suite
(--real-data --train-date 2026-11-16 --historic-suite historic_extreme_suite.json); only the track changes: every leg
runs on the surveyed grade / curves / speed limits from its real departure station toward its real next station.
dynamic_railroad_mpc.py is not edited: this script wraps fetch_real_world_multi_station_scenario and the physics sync.

Usage (from deadline_station_trackGen/):
    python real_lines/finland_benchmark.py --check          # route every leg, print the track found (no simulation)
    python real_lines/finland_benchmark.py                  # full benchmark -> data_real_lines/FI_digitraffic/
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(PROJ.parent / "core"))

import finland_lines as fl                 # noqa: E402
import vaquero_track_benchmark as vtb      # noqa: E402

OUT = PROJ / "data_real_lines" / "FI_digitraffic"
REAL_ARGS = {"--train-date": "2026-11-16", "--historic-suite": str(PROJ / "historic_extreme_suite.json")}


def _check(argv: list[str], v_cap: float) -> None:
    import json
    import real_world_rail_weather as rw
    hist = {int(h["ep"]): h for h in json.load(open(argv[argv.index("--historic-suite") + 1]))}
    fetch = fl.make_fetch_wrapper(rw.fetch_real_world_multi_station_scenario, v_cap=v_cap)
    n_eval = int(argv[argv.index("--eval-runs") + 1])
    n_legs = int(argv[argv.index("--n-legs") + 1])
    tot = real = 0
    for ep in range(n_eval):
        h = hist.get(ep)
        if h is not None:
            scen = fetch(date_str=h["date"], train_number=int(h["train_number"]), n_legs_max=n_legs, seed=int(h["seed"]),
                         ep_idx=0, harsh_weather_mode="historic")
        else:
            scen = fetch(date_str=argv[argv.index("--train-date") + 1], train_number=8311, n_legs_max=n_legs,
                         seed=9000 + ep * 29, ep_idx=ep, harsh_weather_mode="mixed")
        for leg in scen["legs"]:
            tot += 1
            rt = leg.get("real_track")
            real += rt is not None
            print(f"ep {ep:>2} leg {leg['leg_idx']}: {leg['corridor'].route_name[:110]}"
                  + (f" | grade {leg['grade_min_permille']:+.1f}/{leg['grade_max_permille']:+.1f} min R {leg['min_radius_m']:.0f} "
                     f"v_min {leg['v_limit_min_mps'] * 3.6:.0f} km/h dT {leg['deadline_shift_s']:+.1f} s" if rt else " | SYNTHETIC (no route)"))
    print(f"{real}/{tot} legs on real track")


def main() -> None:
    argv = sys.argv[1:]
    check_only = vtb._pop_flag(argv, "--check")
    v_cap = float(vtb._pop_opt(argv, "--v-cap", str(fl.vq.DEFAULT_V_CAP_MPS)))
    out = Path(vtb._pop_opt(argv, "--out", str(OUT)))
    vtb.DEFAULT_ARGS.update({"--data-dir": str(out), "--plot": str(out / "fi_rl_cosine_mpc.png"),
                             "--dual-plot": str(out / "fi_wind_trajectory_shield_dual_axis.png")})
    vtb.DEFAULT_ARGS.pop("--harsh-weather", None)              # real-data default (mixed), as the real-world suite
    argv = vtb._with_defaults(argv)
    given = {a.split("=", 1)[0] for a in argv}
    if "--real-data" not in argv:
        argv.append("--real-data")
    for k, v in REAL_ARGS.items():
        if k not in given:
            argv += [k, v]
    if not (fl.FI_DIR / "raiteet_0.json").exists():
        sys.exit(f"[finland] snapshot missing in {fl.FI_DIR}")
    if check_only:
        _check(argv, v_cap)
        return
    problems = [p for p in vtb.preflight(argv) if not p.startswith("dataset missing")]
    for p in problems:
        print(f"[finland] {p}")
    if problems:
        sys.exit("[finland] refusing to run; fix the problems above.")
    Path(argv[argv.index("--data-dir") + 1]).mkdir(parents=True, exist_ok=True)
    import dynamic_railroad_mpc as drm
    fl.vq.install_env_hook(drm.MPCTransitionRailroadEnv)
    drm.fetch_real_world_multi_station_scenario = fl.make_fetch_wrapper(drm.fetch_real_world_multi_station_scenario, v_cap=v_cap)
    print(f"[finland] real track: {fl.SOURCE} | speed cap {v_cap} m/s")
    sys.argv = [str(PROJ / "dynamic_railroad_mpc.py")] + argv
    drm.main()


if __name__ == "__main__":
    main()
