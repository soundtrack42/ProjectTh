"""
Check of the along-route weather in the real benchmark scripts (first two journeys of a suite, all 18 methods).

Runs the suite's benchmark with ELECT_ALONG_ROUTE_WX as set by the caller and records, per method:
  requests  : weather-service requests the controller sent (once a minute while driving)
  failed    : requests that failed (last value kept)
  applied   : service answers that changed the controller's weather
  plant_dT  : largest temperature change of the true weather along a leg (plant side)

    python repro/check_along_route_wx.py SUITE OUT_DIR      (SUITE: syn, real, FI or a TTOBench line id)
"""
import json
import os
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJ), str(PROJ / "real_lines")]
os.chdir(PROJ)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
suite, out = sys.argv[1], Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402

import dynamic_railroad_mpc as D  # noqa: E402

STATS, CUR = {}, {"m": "?"}
_eval, _tick = D.evaluate_multi_station_journey, D.MPCTransitionRailroadEnv._weather_tick


def evaluate(label, scenario, *a, **k):
    CUR["m"] = str(label)
    r = _eval(label, scenario, *a, **k)
    s = STATS.setdefault(CUR["m"], {"requests": 0, "failed": 0, "applied": 0, "plant_dT": 0.0, "legs": 0})
    for leg in scenario["legs"]:
        p = getattr(leg["corridor"], "slow_weather_profile", None)
        if p is not None:
            s["plant_dT"] = max(s["plant_dT"], float(np.ptp(p["temp_c"])))
    return r


def tick(self):
    r0, f0, u0 = self._wx_req_idx, self.wx_failures, self.wx_updates
    _tick(self)
    s = STATS.setdefault(CUR["m"], {"requests": 0, "failed": 0, "applied": 0, "plant_dT": 0.0, "legs": 0})
    s["requests"] += self._wx_req_idx - r0
    s["failed"] += self.wx_failures - f0
    s["applied"] += self.wx_updates - u0


D.evaluate_multi_station_journey = evaluate
D.MPCTransitionRailroadEnv._weather_tick = tick
ck = ["--load-checkpoint", "best_ppo_cosine_pilot.pt", "--free-checkpoint", "best_ppo_free_pilot.pt", "--no-pin-cpu",
      "--eval-runs", "2", "--n-legs", "0", "--wind-mode", "mixed", "--plot", str(out / "p.png"), "--dual-plot", str(out / "pd.png")]
real = ["--real-data", "--train-date", "2026-11-16", "--historic-suite", "historic_extreme_suite.json"]
try:
    if suite == "syn":
        sys.argv = ["dynamic_railroad_mpc.py", "--harsh-weather", "mixed", "--data-dir", str(out)] + ck
        D.main()
    elif suite == "real":
        sys.argv = ["dynamic_railroad_mpc.py", "--data-dir", str(out)] + real + ck
        D.main()
    elif suite == "FI":
        import finland_benchmark as FB
        sys.argv = ["finland_benchmark.py", "--out", str(out)] + ck
        FB.main()
    else:
        import real_lines_benchmark as LB
        sys.argv = ["real_lines_benchmark.py", "--line", suite, "--data-dir", str(out)] + ck
        LB.main()
finally:
    json.dump({"along_route": D.ALONG_ROUTE_WX, "stats": STATS}, open(out / "wx_stats.json", "w"), indent=1)
