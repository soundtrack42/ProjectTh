"""
Benchmark on one real line of the library (real_lines.py), exactly as vaquero_track_benchmark.py does for the
Vaquero line: the unchanged dynamic_railroad_mpc.py benchmark (all methods, pre-trained models, no training) on
the synthetic-suite journeys moved onto the real grade / curve / speed-limit profile.

Usage (from deadline_station_trackGen/):
    python real_lines/real_lines.py --install
    python real_lines/real_lines_benchmark.py --line CN_Songjiazhuang_Yizhuang --check
    python real_lines/real_lines_benchmark.py --line CN_Songjiazhuang_Yizhuang
Outputs go to data_real_lines/<line>/ (CSV) unless --data-dir is given.  Other options go to dynamic_railroad_mpc.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(PROJ.parent / "core"))

import real_lines as rl                    # noqa: E402
import vaquero_track_benchmark as vtb      # noqa: E402  (same defaults, checkpoint preflight, arg helpers)


def main() -> None:
    argv = sys.argv[1:]
    check_only = vtb._pop_flag(argv, "--check")
    line_id = vtb._pop_opt(argv, "--line", "CN_Songjiazhuang_Yizhuang")
    v_cap = float(vtb._pop_opt(argv, "--v-cap", str(rl.vq.DEFAULT_V_CAP_MPS)))
    if "--real-data" in argv:
        sys.exit("--real-data selects the Digitraffic suite; the real-line suites build on the synthetic journeys.")
    out = PROJ / "data_real_lines" / line_id
    vtb.DEFAULT_ARGS.update({
        "--data-dir": str(out),
        "--plot": str(out / f"{line_id}_rl_cosine_mpc.png"),
        "--dual-plot": str(out / f"{line_id}_wind_trajectory_shield_dual_axis.png"),
    })
    argv = vtb._with_defaults(argv)
    problems = [p for p in vtb.preflight(argv) if not p.startswith("dataset missing")]
    if not rl.npz_path(line_id).exists():
        problems.append("dataset missing: run `python real_lines/real_lines.py --install`")
    for p in problems:
        print(f"[real_lines] {p}")
    if check_only:
        if rl.npz_path(line_id).exists():
            rl.summary(line_id, int(argv[argv.index("--eval-runs") + 1]), int(argv[argv.index("--n-legs") + 1]), v_cap)
        print("[real_lines] check done (no simulation run).", "Problems above." if problems else "Ready to run.")
        sys.exit(1 if problems else 0)
    if problems:
        sys.exit("[real_lines] refusing to run; fix the problems above.")

    Path(argv[argv.index("--data-dir") + 1]).mkdir(parents=True, exist_ok=True)
    import dynamic_railroad_mpc as drm
    line = rl.use_line(line_id)
    rl.vq.install_env_hook(drm.MPCTransitionRailroadEnv)
    drm.generate_multi_station_scenario = rl.make_scenario_generator(drm.generate_multi_station_scenario, line, v_cap=v_cap)
    print(f"[real_lines] line {line_id}: {line.source} | curves {'yes' if line.has_curves else 'no'} | speed cap {v_cap} m/s")
    sys.argv = [str(PROJ / "dynamic_railroad_mpc.py")] + argv
    drm.main()


if __name__ == "__main__":
    main()
