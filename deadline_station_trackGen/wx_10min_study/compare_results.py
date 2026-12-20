"""
Compare 10-minute real-station weather ablation (results/wx_10min_study/<suite>)
against the main hourly Open-Meteo benchmark (results/final_wx/bench4/<suite>/run1)
for all 18 methods (seed 1, paired on the exact same 30 journeys per suite).
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parent.parent
R_HOURLY = PROJ / "results" / "final_wx" / "bench4"
R_10MIN = PROJ / "results" / "wx_10min_study"

SUITES = [
    ("FI", "real_world_api"),
    ("CH_StGallen_Wil", "synthetic"),
    ("CH_Fribourg_Bern", "synthetic"),
]


def load_metrics(folder: Path, prefix: str) -> dict[str, dict[str, float]]:
    rows_by_m: dict[str, list[dict]] = defaultdict(list)
    for split in ("baseline", "extreme"):
        p = folder / f"{prefix}_{split}_metrics.csv"
        if not p.exists():
            raise FileNotFoundError(p)
        with p.open() as f:
            for r in csv.DictReader(f):
                rows_by_m[r["method"]].append(r)
    out = {}
    for m, rs in rows_by_m.items():
        out[m] = {
            "n": len(rs),
            "loss": float(np.mean([float(r["multi_obj_score"]) for r in rs])),
            "unsafe": float(np.mean([float(r["state_unsafe_phys_steps"]) for r in rs])),
            "late": float(np.mean([float(r["state_unsafe_deadline"]) for r in rs])),
            "energy": float(np.mean([float(r["spec_energy_wh_tkm"]) for r in rs])),
            "time_err": float(np.mean([float(r["abs_sched_err_s"]) for r in rs])),
            "stop_mm": float(np.mean([float(r["abs_stop_err_m"]) * 1000.0 for r in rs])),
        }
    return out


def sort_key(name: str) -> int:
    try:
        return int(name.split(".", 1)[0])
    except Exception:
        return 999


def main() -> None:
    print("=== PHYSICAL WEATHER DIFFERENCE (10-min station vs hourly ERA5, per leg) ===")
    for suite, _ in SUITES:
        dp = R_10MIN / suite / "wx_diag.json"
        if not dp.exists():
            print(f"  {suite}: missing wx_diag.json")
            continue
        diag = json.loads(dp.read_text())
        dT_abs = [abs(d["T_10"] - d["T_h"]) for d in diag]
        dws_abs = [abs(d["ws_10"] - d["ws_h"]) for d in diag]
        dwg_abs = [abs(d["wg_10"] - d["wg_h"]) for d in diag]
        in_dT = [d["dT_10"] for d in diag]
        in_dws = [d["dws_10"] for d in diag]
        in_dwg = [d["dwg_10"] for d in diag]
        print(
            f"  {suite:17s} (n={len(diag):2d} legs) | "
            f"|T10-Th| mean={np.mean(dT_abs):.2f} max={np.max(dT_abs):.2f} C | "
            f"|ws10-wsh| mean={np.mean(dws_abs):.2f} max={np.max(dws_abs):.2f} m/s | "
            f"|wg10-wgh| mean={np.mean(dwg_abs):.2f} max={np.max(dwg_abs):.2f} m/s | "
            f"within-leg med dT={np.median(in_dT):.2f}C dws={np.median(in_dws):.2f} dwg={np.median(in_dwg):.2f} m/s"
        )

    all_h: dict[str, list[dict]] = defaultdict(list)
    all_10: dict[str, list[dict]] = defaultdict(list)

    for suite, prefix in SUITES:
        mh = load_metrics(R_HOURLY / suite / "run1", prefix)
        m10 = load_metrics(R_10MIN / suite, prefix)
        print(f"\n=== {suite} (seed 1, 30 journeys) ===")
        print(f"{'Method':42s} | {'Loss_h':>6s} {'Loss_10':>7s} {'dLoss':>7s} | {'Uns_h':>6s} {'Uns_10':>6s} {'dUns':>6s} | {'Late_h':>6s} {'Late_10':>7s}")
        print("-" * 112)
        for m in sorted(set(mh) & set(m10), key=sort_key):
            h, t = mh[m], m10[m]
            all_h[m].append(h)
            all_10[m].append(t)
            print(
                f"{m[:42]:42s} | {h['loss']:6.3f} {t['loss']:7.3f} {t['loss']-h['loss']:+7.3f} | "
                f"{h['unsafe']:6.2f} {t['unsafe']:6.2f} {t['unsafe']-h['unsafe']:+6.2f} | "
                f"{h['late']:6.2f} {t['late']:7.2f}"
            )

    print("\n=== MEAN ACROSS ALL 3 SUITES (FI + StGallen + Fribourg, seed 1) ===")
    print(f"{'Method':42s} | {'Loss_h':>6s} {'Loss_10':>7s} {'dLoss':>7s} | {'Uns_h':>6s} {'Uns_10':>6s} {'dUns':>6s} | {'Late_h':>6s} {'Late_10':>7s}")
    print("-" * 112)
    for m in sorted(set(all_h) & set(all_10), key=sort_key):
        hl = np.mean([x["loss"] for x in all_h[m]])
        tl = np.mean([x["loss"] for x in all_10[m]])
        hu = np.mean([x["unsafe"] for x in all_h[m]])
        tu = np.mean([x["unsafe"] for x in all_10[m]])
        ha = np.mean([x["late"] for x in all_h[m]])
        ta = np.mean([x["late"] for x in all_10[m]])
        print(
            f"{m[:42]:42s} | {hl:6.3f} {tl:7.3f} {tl-hl:+7.3f} | "
            f"{hu:6.2f} {tu:6.2f} {tu-hu:+6.2f} | "
            f"{ha:6.2f} {ta:7.2f}"
        )


if __name__ == "__main__":
    main()
