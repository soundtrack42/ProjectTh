"""
Library of real railway lines with a published per-section profile (grade, speed limits, stops, and curves where
given), converted to the per-metre format of vaquero_line.py so the same plant hook and journey placement apply.

Source: TTOBench track library (Kouzoupis, Pendharkar & Corman, "TTOBench: a benchmark library for train
trajectory optimization", SN Operations Research Forum 4, 2023; https://github.com/dkouzoup/TTOBench,
BSD 2-Clause), pinned to commit 419fc08b638ebf9af867178a14ee1b7ad8315843.  Only the real tracks are used
(the 00_* files are synthetic test tracks).  Every file is checked against its SHA-256 below.

Per line, the NPZ written to data/real_lines/<id>.npz has the keys VaqueroLine reads:
  pk_m (1 m grid from 0 to the line length), grade_permille (+ = uphill), radius_m (signed; 1e15 = straight;
  clothoids interpolated linearly in curvature), vmax_stop_mps = vmax_nonstop_mps (the published limit),
  stops_m (the real stops), has_curves, source.
Lines without curve data are treated as straight (curve resistance zero); `has_curves` records this.

Journeys (as for the Vaquero suite): each synthetic journey keeps all its draws and runs on a contiguous stretch of
the line with virtual stops; limits are capped at our line speed; each deadline is shifted by the change in
minimum running time.  A journey longer than the line keeps its longest prefix of legs that fits.

Usage (from deadline_station_trackGen/):
    python real_lines/real_lines.py --install            # download, verify, convert all lines
    python real_lines/real_lines.py --list               # catalogue of installed lines
    python real_lines/real_lines.py --summary --line CN_Songjiazhuang_Yizhuang
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent                                     # deadline_station_trackGen/
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(PROJ.parent / "core"))

import vaquero_line as vq                              # noqa: E402  (reused: line model, plant hook, run time)
import line_weather                                   # noqa: E402  (measured weather of the TTOBench lines)
import os                                              # noqa: E402
MEASURED_WEATHER = os.environ.get("REAL_LINE_WEATHER", "measured") != "synthetic"

TTOBENCH_COMMIT = "419fc08b638ebf9af867178a14ee1b7ad8315843"
TTOBENCH_URL = f"https://codeload.github.com/dkouzoup/TTOBench/zip/{TTOBENCH_COMMIT}"
TTOBENCH_REF = ("Kouzoupis, Pendharkar & Corman (2023), TTOBench, SN Oper. Res. Forum 4; "
                f"github.com/dkouzoup/TTOBench@{TTOBENCH_COMMIT[:7]}, BSD 2-Clause")
SHA256 = {
    "LICENSE": "4364b07d1c0b7b59c58bc5b7b9d0989e57ed486c81d6904fe2e484c56ce25180",
    "CH_Fribourg_Bern.json": "d19ddf642d3c026821de0a56fcf8d9681b4340e85eb19fbca62214ef556810a8",
    "CH_StGallen_Wil.json": "2e63c40310159f74a64aae351040c2889998d4f7ea2a81be80d5aa8ad3d54842",
    "CH_Stadelhofen_Altstetten.json": "610603c88135e46a35d48ee5d03b47db5b313b2a4cb9e2ba58417d3ff060eae1",
    "CN_Songjiazhuang_Yizhuang.json": "e891bf74a32013a996a93c6df94a01f173c6a12bc171ce33edb24619a70b092d",
    "SE_Vasteras_Kolback.json": "3a68433c8b7b48cdeedc4027cfbd511453c0b1a93215a4ddbf2f43ec02669c76",
}
LINES = {   # id -> description (country, service type)
    "CN_Songjiazhuang_Yizhuang": "Beijing Subway Yizhuang line, Songjiazhuang-Yizhuang (CN), metro, 14 stops",
    "CH_StGallen_Wil": "St. Gallen-Wil (CH), SBB main line, with curve data",
    "CH_Fribourg_Bern": "Fribourg-Bern (CH), SBB main line",
    "CH_Stadelhofen_Altstetten": "Zurich Stadelhofen-Altstetten (CH), S-Bahn cross-city tunnel, 4 stops",
    "SE_Vasteras_Kolback": "Vasteras-Kolback (SE), Malarbanan main line",
}
DATA_DIR = PROJ / "data" / "real_lines"
RAW_DIR = DATA_DIR / "ttobench"
STRAIGHT = 1e15


# =====================================================================================================
# Install
# =====================================================================================================
def _steps(pairs: list, n: int, scale: float = 1.0) -> np.ndarray:
    """Step profile on the 1 m grid from [[position, value], ...] (value holds until the next position)."""
    out = np.empty(n)
    for k, (p, v) in enumerate(pairs):
        a = int(math.floor(float(p)))
        b = int(math.floor(float(pairs[k + 1][0]))) if k + 1 < len(pairs) else n
        out[max(a, 0):min(b, n)] = float(v) * scale
    return out


def _radius(triples: list | None, n: int) -> np.ndarray:
    """Signed radius on the 1 m grid; clothoids interpolate the curvature linearly."""
    if not triples:
        return np.full(n, STRAIGHT)
    k = np.zeros(n)
    inv = lambda r: 0.0 if (isinstance(r, str) or math.isinf(float(r))) else 1.0 / float(r)  # noqa: E731
    for i, (p, r0, r1) in enumerate(triples):
        a = int(math.floor(float(p)))
        b = int(math.floor(float(triples[i + 1][0]))) if i + 1 < len(triples) else n
        a, b = max(a, 0), min(b, n)
        if b > a:
            k[a:b] = np.linspace(inv(r0), inv(r1), b - a, endpoint=False) if r0 != r1 else inv(r0)
    with np.errstate(divide="ignore"):
        return np.where(np.abs(k) < 1e-12, STRAIGHT, 1.0 / np.where(k == 0, 1.0, k))


def _vals(field):
    return field["values"] if isinstance(field, dict) else field


def convert(track: dict, sha: str) -> dict:
    stops = [float(s) for s in _vals(track["stops"])]
    n = int(math.floor(stops[-1])) + 1
    sl = _vals(track["speed limits"])
    unit = track["speed limits"].get("units", {}).get("velocity", "km/h") if isinstance(track["speed limits"], dict) else "km/h"
    v = _steps(sl, n, 1.0 / 3.6 if unit == "km/h" else 1.0)
    gr = _vals(track["gradients"]) if "gradients" in track else [[0.0, 0.0]]
    curv = _vals(track["curvatures"]) if "curvatures" in track else None
    meta = track["metadata"]
    return dict(pk_m=np.arange(n, dtype=np.float64), grade_permille=_steps(gr, n), radius_m=_radius(curv, n),
                vmax_stop_mps=v, vmax_nonstop_mps=v.copy(), stops_m=np.array(stops), has_curves=np.array(curv is not None),
                source=np.array(f"{meta['id']} | {TTOBENCH_REF} | sha256 {sha[:12]}"))


def install(force: bool = False, zip_path: str | None = None) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not force and all((DATA_DIR / f"{i}.npz").exists() for i in LINES):
        print(f"[real_lines] already installed in {DATA_DIR}")
        return
    if zip_path:
        raw = Path(zip_path).read_bytes()
    else:
        print(f"[real_lines] downloading {TTOBENCH_URL}")
        req = urllib.request.Request(TTOBENCH_URL, headers={"User-Agent": "rail-benchmark-dataset-fetch/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read()
    z = zipfile.ZipFile(io.BytesIO(raw))
    files = {n.split("/")[-1]: n for n in z.namelist()}
    for name, want in SHA256.items():
        b = z.read(files[name])
        got = hashlib.sha256(b).hexdigest()
        if got != want:
            raise RuntimeError(f"SHA-256 mismatch for {name}: got {got}, expected {want}")
        (RAW_DIR / name).write_bytes(b)
    for lid in LINES:
        d = convert(json.loads((RAW_DIR / f"{lid}.json").read_text()), SHA256[f"{lid}.json"])
        np.savez_compressed(DATA_DIR / f"{lid}.npz", **d)
        print(f"[real_lines] {lid}: {d['pk_m'].size / 1000:.1f} km, {len(d['stops_m'])} stops, "
              f"curves {'yes' if d['has_curves'] else 'no'} -> {DATA_DIR / (lid + '.npz')}")
    (RAW_DIR / "SOURCE.txt").write_text(f"{TTOBENCH_REF}\n{TTOBENCH_URL}\nPer-file SHA-256 verified on install.\n")


# =====================================================================================================
# Line access and journeys
# =====================================================================================================
def npz_path(line_id: str) -> Path:
    if line_id not in LINES:
        raise KeyError(f"unknown line {line_id!r}; known: {', '.join(LINES)}")
    return DATA_DIR / f"{line_id}.npz"


def use_line(line_id: str, service: str = "nonstop") -> vq.VaqueroLine:
    """Loads the line and registers it as the real track that vaquero_line's plant hook attaches."""
    p = npz_path(line_id)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python real_lines/real_lines.py --install` first")
    line = vq.VaqueroLine(npz_path=p, service=service)
    d = np.load(p)
    line.line_id = line_id
    line.stops_m = d["stops_m"].astype(float)
    line.has_curves = bool(d["has_curves"])
    vq._LINE_CACHE[service] = line
    return line


def _truncate(scen: dict, max_m: float) -> dict:
    legs, tot = [], 0.0
    for leg in scen["legs"]:
        if tot + float(leg["leg_length_m"]) > max_m:
            break
        legs.append(leg)
        tot += float(leg["leg_length_m"])
    if not legs:
        raise ValueError(f"first leg ({scen['legs'][0]['leg_length_m']:.0f} m) is longer than the line ({max_m:.0f} m)")
    scen["legs_dropped"] = len(scen["legs"]) - len(legs)
    scen["legs"] = legs
    scen["n_legs"] = len(legs)
    scen["total_length_m"] = tot
    scen["has_infeasible_leg"] = any(l.get("is_infeasible", False) for l in legs)
    return scen


def to_real_track(scen: dict, seed: int, line: vq.VaqueroLine, v_cap: float = vq.DEFAULT_V_CAP_MPS) -> dict:
    """Moves a synthetic journey onto `line` (same rules as vaquero_line.to_real_track, whole line usable)."""
    usable = line.pk_end - 600.0                               # last zone runs 500 m past the final stop
    scen = _truncate(scen, usable)
    total = float(scen["total_length_m"])
    rng = np.random.default_rng(seed * 7919 + 17)              # own stream: synthetic draws unchanged
    pk = float(np.round(rng.uniform(0.0, max(0.0, usable - total)) / 10.0) * 10.0)
    shift = 0.0
    wx = line_weather.load(line.line_id) if MEASURED_WEATHER else None   # measured weather of the line (TTOBench)
    ep = (int(seed) - 9000) // 29
    extreme = bool(scen.get("is_extreme_scenario", False))
    for leg in scen["legs"]:
        cor = leg["corridor"]
        L = float(leg["leg_length_m"])
        t_syn = vq.min_running_time_s(cor, vq._leg_physics(cor))
        zones = line.capped_zones(pk, L, v_cap)
        new = copy.copy(cor)
        new.speed_zones = zones
        new.route_name = f"{line.line_id} PK {pk / 1000:.2f}-{(pk + L) / 1000:.2f} km (virtual stops)"
        new.real_track_pk0 = pk
        new.real_track_service = "nonstop"
        d_allow = 0.0
        if wx is not None:
            new.start_time_s = cor.start_time_s + shift
            new.deadline_s = cor.deadline_s + shift
            d_allow = line_weather.apply(leg, new, cor, wx, int(seed), ep, extreme, int(leg["leg_idx"]) - 1,
                                         pk + 0.5 * L, float(line.pk_end))
            leg.update({"wx_line_id": line.line_id, "wx_day": line_weather.journey_departure_utc(wx, ep, extreme)[0],
                        "wx_pk_frac": (pk / float(line.pk_end), (pk + L) / float(line.pk_end))})   # along-route weather
        ph_real = vq._leg_physics(new)
        vq.attach_real_track(ph_real, new)
        d_t = float(np.round((vq.min_running_time_s(new, ph_real) - t_syn) * 2.0) / 2.0) + d_allow
        new.start_time_s = cor.start_time_s + shift
        shift += d_t
        new.deadline_s = cor.deadline_s + shift
        n_need = int(math.ceil((new.deadline_s - new.start_time_s + 150.0) / 0.5)) + 40
        if len(leg["wind_profile"]) < n_need:
            leg["wind_profile"] = np.pad(np.asarray(leg["wind_profile"]), (0, n_need - len(leg["wind_profile"])), mode="edge")
        sig = getattr(new, "anemometer_sigma_mps2", None)
        if sig is not None and len(sig) < n_need:
            new.anemometer_sigma_mps2 = np.pad(np.asarray(sig), (0, n_need - len(sig)), mode="edge")
        i0, i1 = line._idx(pk), line._idx(pk + L)
        r = np.abs(line.radius_m[i0:i1 + 1])
        leg.update({
            "corridor": new, "t_start": new.start_time_s, "deadline_s": new.deadline_s,
            "budget_s": leg["budget_s"] + d_t, "deadline_shift_s": d_t, "pk_start_m": pk, "pk_end_m": pk + L,
            "grade_min_permille": float(line.grade_permille[i0:i1 + 1].min()),
            "grade_max_permille": float(line.grade_permille[i0:i1 + 1].max()),
            "min_radius_m": float(r[r < vq.STRAIGHT_R_M].min()) if np.any(r < vq.STRAIGHT_R_M) else float("inf"),
            "v_limit_min_mps": float(min(z.v_limit_mps for z in zones)),
        })
        pk += L
    scen["total_scheduled_time_s"] = scen["legs"][-1]["deadline_s"] - scen["legs"][0]["t_start"]
    scen["track_source"] = line.source
    scen["track_v_cap_mps"] = v_cap
    return scen


def make_scenario_generator(base_generator, line: vq.VaqueroLine, v_cap: float = vq.DEFAULT_V_CAP_MPS):
    def gen(seed, *a, **kw):
        return to_real_track(base_generator(seed, *a, **kw), int(seed), line, v_cap=v_cap)
    gen.__wrapped__ = base_generator
    return gen


# =====================================================================================================
# CLI
# =====================================================================================================
def catalogue() -> None:
    print(f"{'id':<28} {'km':>5} {'stops':>5} {'grade min/max':>14} {'v km/h':>9} {'curves':>6}  description")
    for lid, desc in LINES.items():
        p = npz_path(lid)
        if not p.exists():
            print(f"{lid:<28} (not installed)")
            continue
        d = np.load(p)
        v = d["vmax_nonstop_mps"] * 3.6
        print(f"{lid:<28} {d['pk_m'].size / 1000:>5.1f} {len(d['stops_m']):>5} {d['grade_permille'].min():>+6.1f}/{d['grade_permille'].max():>+6.1f}"
              f" {v.min():>4.0f}-{v.max():<4.0f} {'yes' if d['has_curves'] else 'no':>6}  {desc}")


def summary(line_id: str, eval_runs: int, n_legs: int, v_cap: float) -> None:
    from railroad_corridor import generate_multi_station_scenario
    line = use_line(line_id)
    print(f"{line_id}: {line.n / 1000:.1f} km | curves {'yes' if line.has_curves else 'no (straight)'} | {line.source}")
    gen = make_scenario_generator(generate_multi_station_scenario, line, v_cap=v_cap)
    n_leg_tot = dropped = below = 0
    shifts = []
    for ep in range(eval_runs):
        scen = gen(9000 + ep * 29, n_legs=n_legs, wind_mode="mixed", allow_infeasible_breaks=(ep > 0),
                   extreme_noise=(ep % 2 == 1))
        dropped += scen["legs_dropped"]
        for leg in scen["legs"]:
            n_leg_tot += 1
            below += leg["v_limit_min_mps"] < v_cap
            shifts.append(leg["deadline_shift_s"])
        print(f"  ep {ep:>2}: {scen['n_legs']} legs (-{scen['legs_dropped']}), {scen['total_length_m'] / 1000:5.1f} km from PK "
              f"{scen['legs'][0]['pk_start_m'] / 1000:5.2f} km, grade {min(l['grade_min_permille'] for l in scen['legs']):+.1f}/"
              f"{max(l['grade_max_permille'] for l in scen['legs']):+.1f}")
    s = np.array(shifts)
    print(f"{n_leg_tot} legs ({dropped} dropped as too long for the line); deadline shift {s.mean():+.1f} s "
          f"({s.min():+.1f}..{s.max():+.1f}); {below} legs with a real limit below the {v_cap} m/s cap")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--zip", default="", help="local copy of the pinned TTOBench zip")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--line", default="CN_Songjiazhuang_Yizhuang")
    ap.add_argument("--eval-runs", type=int, default=30)
    ap.add_argument("--n-legs", type=int, default=0)
    ap.add_argument("--v-cap", type=float, default=vq.DEFAULT_V_CAP_MPS)
    a = ap.parse_args()
    if a.install:
        install(force=a.force, zip_path=a.zip or None)
    if a.list:
        catalogue()
    if a.summary:
        summary(a.line, a.eval_runs, a.n_legs, a.v_cap)
    if not (a.install or a.list or a.summary):
        ap.print_help()


if __name__ == "__main__":
    main()
