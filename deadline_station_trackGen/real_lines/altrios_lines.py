"""
Real US rail corridor extracted directly from NREL's open-source ALTRIOS simulator
(https://github.com/NatLabRockies/altrios, BSD-3-Clause; Taconite-NoBalloon.yaml + demo_data/link_path.csv).

Extracts a 55 km contiguous stretch (offset 130.0..185.0 km) of the Minnesota Taconite corridor that contains:
  - 377 surveyed grade segments (-25.7 to +33.6 permille),
  - surveyed horizontal curves (clamping single-vertex OSM heading spikes to |R| >= 120 m),
  - two real 6.7056 m/s (15 mph / 24.1 km/h) speed restriction zones well below the 17.5 m/s cap,
and converts it to the 1 m NPZ format used by vaquero_line.py / real_lines.py.

Measured weather along the northern Minnesota corridor (Hibbing / Virginia -> Two Harbors area, ~47.4°N, -92.5°W)
is fetched from Open-Meteo ERA5 using the exact same protocol as line_weather.py.

Usage (from deadline_station_trackGen/):
    python real_lines/altrios_lines.py --install
    python real_lines/altrios_lines.py --summary
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
ROOT = PROJ.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(ROOT / "core"))

import vaquero_line as vq     # noqa: E402
import real_lines as rl       # noqa: E402
import line_weather as lw     # noqa: E402

ALTRIOS_PY = ROOT / "Env" / "altrios_py310" / "bin" / "python"
ALTRIOS_REF = "NREL ALTRIOS 1.1.0 (github.com/NatLabRockies/altrios, BSD-3-Clause; Taconite-NoBalloon.yaml)"

DATA_DIR = PROJ / "data" / "real_lines"
RAW_DIR = DATA_DIR / "altrios"
LINE_ID = "US_Taconite"
SLICE_START_M = 130000
SLICE_END_M = 185000
STRAIGHT = 1e15
MIN_VALID_R_M = 120.0         # clamp single-vertex OSM heading spikes noted in Taconite.yaml header

# Northern Minnesota Taconite rail corridor endpoints for Open-Meteo ERA5 weather
WX_META = dict(
    a=("Mountain Iron / Virginia MN", 47.523, -92.536),
    b=("Two Harbors / Lake Superior MN", 47.023, -91.671),
    utc=-6,
)


def _register_weather() -> None:
    if LINE_ID not in lw.LINES:
        lw.LINES[LINE_ID] = WX_META


_register_weather()


def _extract_taconite_raw() -> dict:
    """Calls ALTRIOS 1.1.0 in Env/altrios_py310 to build PathTpc from Taconite-NoBalloon.yaml."""
    if not ALTRIOS_PY.exists():
        raise FileNotFoundError(f"ALTRIOS Python 3.10 venv not found at {ALTRIOS_PY}")
    code = r"""
import json, altrios as alt
network = alt.Network.from_file(alt.resources_root() / "networks/Taconite-NoBalloon.yaml")
link_path = alt.LinkPath.from_csv_file(alt.resources_root() / "demo_data/link_path.csv")
rail_v = alt.RailVehicle.from_file(alt.resources_root() / "rolling_stock/Manifest_Loaded.yaml")
tc = alt.TrainConfig(rail_vehicles=[rail_v], n_cars_by_type={"Manifest_Loaded": 4},
                     train_length_meters=80.0, train_mass_kilograms=85000.0)
edrv = alt.ElectricDrivetrain(pwr_out_frac_interp=[0.0, 1.0], eta_interp=[0.92, 0.92],
                              pwr_out_max_watts=2.5e6, save_interval=1)
res = alt.ReversibleEnergyStorage.from_file(
    alt.resources_root() / "powertrains/reversible_energy_storages/Kokam_NMC_75Ah_flx_drive.yaml")
bel = alt.Locomotive.from_pydict({
    "loco_type": {"BatteryElectricLoco": {"res": res.to_pydict(), "edrv": edrv.to_pydict()}},
    "pwr_aux_offset_watts": 8.55e3, "pwr_aux_traction_coeff": 540e-6,
    "force_max_newtons": 170e3, "mass_kilograms": 15000.0, "save_interval": 1,
})
tsb = alt.TrainSimBuilder(train_id="emu", train_config=tc, loco_con=alt.Consist([bel], 1))
st = alt.SpeedTrace(time_seconds=[0.0, 1.0], speed_meters_per_second=[0.0, 0.0])
sim = tsb.make_set_speed_train_sim(network=network, link_path=link_path, speed_trace=st, save_interval=1)
ptpc = sim.to_pydict()["path_tpc"]
out = {
    "altrios_version": "1.1.0",
    "grades": [[p["offset_meters"], p["res_coeff"]] for p in ptpc["grades"]],
    "curves": [[p["offset_meters"], p["res_coeff"]] for p in ptpc["curves"]],
    "speed_points": [[p["offset_meters"], p["speed_limit_meters_per_second"]] for p in ptpc["speed_points"]],
    "rail_vehicle": rail_v.to_pydict(),
}
print(json.dumps(out))
"""
    res = subprocess.run([str(ALTRIOS_PY), "-c", code], capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def _step_profile(pairs: list[list[float]], s0: int, s1: int, scale: float = 1.0) -> np.ndarray:
    n = s1 - s0 + 1
    out = np.zeros(n, dtype=np.float64)
    # Piecewise constant: pair[k] holds from pair[k][0] until pair[k+1][0]
    for k, (pos, val) in enumerate(pairs):
        a = int(math.floor(float(pos)))
        b = int(math.floor(float(pairs[k + 1][0]))) if k + 1 < len(pairs) else s1 + 1
        lo = max(0, a - s0)
        hi = min(n, b - s0)
        if hi > lo:
            out[lo:hi] = float(val) * scale
    return out


def install(force: bool = False, skip_weather: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    _register_weather()
    npz = DATA_DIR / f"{LINE_ID}.npz"
    raw_path = RAW_DIR / f"{LINE_ID}.json"
    if force or not npz.exists():
        print(f"[altrios_lines] extracting {LINE_ID} from NREL ALTRIOS 1.1.0...", flush=True)
        raw = _extract_taconite_raw()
        raw_path.write_text(json.dumps(raw))
        n = SLICE_END_M - SLICE_START_M + 1
        grade = _step_profile(raw["grades"], SLICE_START_M, SLICE_END_M, scale=1000.0)
        # ALTRIOS curve res_coeff = (specific curve force / weight) ~ 0.0004 * deg_per_100ft ~ 0.698 / R_m.
        # Map back to equivalent radius R_m = 0.65 / res_coeff (consistent with Vaquero/Roeckl 6.3/(g*R) ~ 0.642/R),
        # clamping the single-vertex OSM heading spikes noted in Taconite.yaml to R >= MIN_VALID_R_M.
        c_coeff = _step_profile(raw["curves"], SLICE_START_M, SLICE_END_M, scale=1.0)
        with np.errstate(divide="ignore"):
            r_raw = np.where(c_coeff > 1e-6, 0.642 / np.maximum(c_coeff, 1e-9), STRAIGHT)
        radius = np.where(r_raw < STRAIGHT * 0.5, np.maximum(r_raw, MIN_VALID_R_M), STRAIGHT)
        vmax = _step_profile(raw["speed_points"], SLICE_START_M, SLICE_END_M, scale=1.0)
        vmax = np.where(vmax <= 0.1, 20.0, vmax)
        stops = np.array([0.0, float(SLICE_END_M - SLICE_START_M)], dtype=np.float64)
        sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()[:12]
        src = (f"{LINE_ID} (PK {SLICE_START_M/1000:.1f}-{SLICE_END_M/1000:.1f} km) | "
               f"{ALTRIOS_REF} | sha256 {sha}")
        np.savez_compressed(
            npz,
            pk_m=np.arange(n, dtype=np.float64),
            grade_permille=grade,
            radius_m=radius,
            vmax_stop_mps=vmax,
            vmax_nonstop_mps=vmax.copy(),
            stops_m=stops,
            has_curves=np.array(True),
            source=np.array(src),
            altrios_offset0_m=np.array(float(SLICE_START_M)),
        )
        print(f"[altrios_lines] {LINE_ID}: {n/1000:.1f} km, grade {grade.min():+.1f}..{grade.max():+.1f} permille, "
              f"min |R| {radius[radius < STRAIGHT*0.5].min():.0f} m, "
              f"v {vmax.min()*3.6:.1f}-{vmax.max()*3.6:.1f} km/h -> {npz}", flush=True)
    else:
        print(f"[altrios_lines] {LINE_ID}: already installed ({npz})")

    wx_path = lw.WX_DIR / f"{LINE_ID}.json"
    if not skip_weather and (force or not wx_path.exists()):
        print(f"[altrios_lines] fetching Open-Meteo ERA5 measured weather for {LINE_ID}...", flush=True)
        lw.select(LINE_ID)
    elif wx_path.exists():
        print(f"[altrios_lines] {LINE_ID}: weather cache ready ({wx_path})")

    (RAW_DIR / "SOURCE.txt").write_text(
        f"{ALTRIOS_REF}\n"
        f"Corridor slice: {SLICE_START_M}..{SLICE_END_M} m of Taconite-NoBalloon.yaml + demo_data/link_path.csv.\n"
        "Weather: Open-Meteo ERA5 archive (Minnesota corridor, ordinary day 2026-11-16 + 15 historic extreme days).\n"
    )


def npz_path() -> Path:
    return DATA_DIR / f"{LINE_ID}.npz"


def use_line(service: str = "nonstop") -> vq.VaqueroLine:
    _register_weather()
    p = npz_path()
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python real_lines/altrios_lines.py --install` first")
    line = vq.VaqueroLine(npz_path=p, service=service)
    d = np.load(p)
    line.line_id = LINE_ID
    line.stops_m = d["stops_m"].astype(float)
    line.has_curves = bool(d["has_curves"])
    vq._LINE_CACHE[service] = line
    return line


def summary(eval_runs: int = 30, n_legs: int = 0, v_cap: float = vq.DEFAULT_V_CAP_MPS) -> None:
    from railroad_corridor import generate_multi_station_scenario
    line = use_line()
    print(f"{LINE_ID}: {line.n/1000:.1f} km | curves yes | {line.source}")
    gen = rl.make_scenario_generator(generate_multi_station_scenario, line, v_cap=v_cap)
    n_leg_tot = dropped = below = 0
    shifts = []
    for ep in range(eval_runs):
        scen = gen(9000 + ep * 29, n_legs=n_legs, wind_mode="mixed",
                   allow_infeasible_breaks=(ep > 0), extreme_noise=(ep % 2 == 1))
        dropped += scen["legs_dropped"]
        for leg in scen["legs"]:
            n_leg_tot += 1
            below += leg["v_limit_min_mps"] < v_cap
            shifts.append(leg["deadline_shift_s"])
    s = np.array(shifts)
    print(f"{n_leg_tot} legs across {eval_runs} journeys ({dropped} dropped); "
          f"deadline shift mean {s.mean():+.1f} s ({s.min():+.1f}..{s.max():+.1f}); "
          f"{below} legs with a real limit below {v_cap} m/s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-weather", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--eval-runs", type=int, default=30)
    ap.add_argument("--n-legs", type=int, default=0)
    ap.add_argument("--v-cap", type=float, default=vq.DEFAULT_V_CAP_MPS)
    a = ap.parse_args()
    if a.install:
        install(force=a.force, skip_weather=a.skip_weather)
    if a.summary:
        summary(a.eval_runs, a.n_legs, a.v_cap)
    if not (a.install or a.summary):
        ap.print_help()


if __name__ == "__main__":
    main()
