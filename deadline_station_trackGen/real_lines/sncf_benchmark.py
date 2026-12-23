"""
Benchmark on one French SNCF Open Data real line (sncf_lines.py), using the exact same protocol as
real_lines_benchmark.py (all 20 methods, pre-trained checkpoints, no retraining, measured Open-Meteo ERA5 weather).

Usage (from deadline_station_trackGen/):
    python real_lines/sncf_lines.py --install
    python real_lines/sncf_benchmark.py --line FR_Mezidon_Trouville --check
    python real_lines/sncf_benchmark.py --line FR_Mezidon_Trouville
    python real_lines/sncf_benchmark.py --line FR_Gap_Chorges
Outputs go to data_real_lines/<line>/ (CSV) unless --data-dir is given.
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
import sncf_gtfs as sg                     # noqa: E402
import sncf_lines as sl                    # noqa: E402
import vaquero_track_benchmark as vtb      # noqa: E402


def main() -> None:
    argv = sys.argv[1:]
    check_only = vtb._pop_flag(argv, "--check")
    syn_tt = vtb._pop_flag(argv, "--synthetic-timetable")
    line_id = vtb._pop_opt(argv, "--line", "FR_Mezidon_Trouville")
    v_cap = float(vtb._pop_opt(argv, "--v-cap", str(rl.vq.DEFAULT_V_CAP_MPS)))
    if "--real-data" in argv:
        sys.exit("--real-data selects the Digitraffic suite; the SNCF suites build on the real-line protocol.")
    out = PROJ / "data_real_lines" / line_id
    vtb.DEFAULT_ARGS.update({
        "--data-dir": str(out),
        "--plot": str(out / f"{line_id}_rl_cosine_mpc.png"),
        "--dual-plot": str(out / f"{line_id}_wind_trajectory_shield_dual_axis.png"),
    })
    argv = vtb._with_defaults(argv)
    problems = [p for p in vtb.preflight(argv) if not p.startswith("dataset missing")]
    if not sl.npz_path(line_id).exists():
        problems.append("dataset missing: run `python real_lines/sncf_lines.py --install`")
    for p in problems:
        print(f"[sncf] {p}")
    if check_only:
        if sl.npz_path(line_id).exists():
            if syn_tt:
                sl.summary(line_id, int(argv[argv.index("--eval-runs") + 1]), int(argv[argv.index("--n-legs") + 1]), v_cap)
            else:
                sg.summary(line_id, int(argv[argv.index("--eval-runs") + 1]), v_cap)
        print("[sncf] check done (no simulation run).", "Problems above." if problems else "Ready to run.")
        sys.exit(1 if problems else 0)
    if problems:
        sys.exit("[sncf] refusing to run; fix the problems above.")

    Path(argv[argv.index("--data-dir") + 1]).mkdir(parents=True, exist_ok=True)
    import dynamic_railroad_mpc as drm
    line = sl.use_line(line_id)
    rl.vq.install_env_hook(drm.MPCTransitionRailroadEnv)
    if syn_tt:
        drm.generate_multi_station_scenario = rl.make_scenario_generator(drm.generate_multi_station_scenario, line, v_cap=v_cap)
        tt_mode = "synthetic timetable"
    else:
        drm.generate_multi_station_scenario = sg.make_sncf_gtfs_scenario_generator(line_id, v_cap=v_cap)
        tt_mode = "real SNCF GTFS timetable"
    print(f"[sncf] line {line_id} ({tt_mode}): {line.source} | curves {'yes' if line.has_curves else 'no'} | speed cap {v_cap} m/s")
    sys.argv = [str(PROJ / "dynamic_railroad_mpc.py")] + argv
    drm.main()


if __name__ == "__main__":
    main()
