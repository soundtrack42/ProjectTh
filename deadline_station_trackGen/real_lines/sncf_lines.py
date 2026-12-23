"""
French national railway (SNCF Réseau) real-track benchmark library from SNCF Open Data
(https://ressources.data.sncf.com, Licence Ouverte 2.0 / Etalab).

Combines four official open datasets per line onto the 1 m grid used by vaquero_line.py / real_lines.py:
  - caracteristique-des-voies-et-declivite : surveyed signed gradients (mm/m = permille) by PK
  - vitesse-maximale-nominale-sur-ligne    : nominal line speed limits (km/h) by PK
  - formes-des-lignes-du-rfn               : surveyed track polyline (WGS84 -> local metric projection ->
                                             60 m heading-change curvature radius, same rule as finland_lines.py)
  - liste-des-gares                        : passenger station PKs and coordinates

Measured weather along each line is fetched from the Open-Meteo ERA5 archive using the same protocol as
line_weather.py (ordinary day 2026-11-16 + 15 historic extreme days across Storm/Rain/Snow/Cold/Heat, 2017-2026).

Usage (from deadline_station_trackGen/):
    python real_lines/sncf_lines.py --install            # download SNCF tracks + measured weather caches
    python real_lines/sncf_lines.py --list               # print installed French lines
    python real_lines/sncf_lines.py --summary --line FR_Mezidon_Trouville
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(PROJ.parent / "core"))

import vaquero_line as vq     # noqa: E402
import real_lines as rl       # noqa: E402
import line_weather as lw     # noqa: E402

API_BASE = "https://ressources.data.sncf.com/api/explore/v2.1/catalog/datasets"
SNCF_REF = "SNCF Reseau Open Data (ressources.data.sncf.com, Licence Ouverte 2.0)"

DATA_DIR = PROJ / "data" / "real_lines"
RAW_DIR = DATA_DIR / "sncf"
STRAIGHT = 1e15
R_STRAIGHT_M = 20000.0

# Contiguous surveyed corridors with 100% gradient coverage, speed limits, surveyed geometry, and passenger stops.
LINES = {
    "FR_Mezidon_Trouville": dict(
        code_ligne="379000",
        nom_voie="379000-1-UNIQUE",
        pk_start_m=27900,
        pk_end_m=49362,
        desc="Dives-Cabourg-Trouville-Deauville (FR), SNCF 379000 Normandy hilly regional line, 100% grade + curves",
        a=("Dives-Cabourg", 49.289, -0.105),
        b=("Trouville-Deauville", 49.360, 0.084),
        utc=1,
    ),
    "FR_Gap_Chorges": dict(
        code_ligne="915000",
        nom_voie="915000-1-UNIQUE",
        pk_start_m=267060,
        pk_end_m=282020,
        desc="Gap-Chorges (FR), SNCF 915000 Veynes-Briancon Hautes-Alpes mountain line, 100% grade + curves",
        a=("Gap", 44.563, 6.086),
        b=("Chorges", 44.544, 6.277),
        utc=1,
    ),
}


def _register_weather_lines() -> None:
    for lid, cfg in LINES.items():
        if lid not in lw.LINES:
            lw.LINES[lid] = dict(a=cfg["a"], b=cfg["b"], utc=cfg["utc"])


_register_weather_lines()


def _parse_pk_m(s) -> int | None:
    if not s:
        return None
    s = str(s).strip()
    if "+" in s:
        a, b = s.split("+", 1)
        return int(a) * 1000 + int(b)
    if "-" in s:
        a, b = s.split("-", 1)
        return int(a) * 1000 - int(b)
    return int(round(float(s) * 1000.0))


def _fetch_all(dataset: str, where: str) -> list[dict]:
    out: list[dict] = []
    offset = 0
    while True:
        qs = urllib.parse.urlencode({"where": where, "limit": 100, "offset": offset})
        url = f"{API_BASE}/{dataset}/records?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "elect-sncf-benchmark/1.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            d = json.load(resp)
        res = d.get("results", [])
        out.extend(res)
        if len(out) >= int(d.get("total_count", 0)) or not res:
            break
        offset += 100
    return out


def _wgs84_to_local_xy(coords: list[list[float]]) -> np.ndarray:
    """Equirectangular local projection in metres around the polyline's mean latitude."""
    arr = np.asarray(coords, dtype=np.float64)
    lon = arr[:, 0]
    lat = arr[:, 1]
    lat0 = math.radians(float(np.mean(lat)))
    r_earth = 6371000.0
    x = np.radians(lon - lon[0]) * r_earth * math.cos(lat0)
    y = np.radians(lat - lat[0]) * r_earth
    return np.column_stack([x, y])


def _extract_curvature_1m(formes: list[dict], pk0: int, pk1: int) -> np.ndarray:
    """Computes signed curve radius (1 m grid) from SNCF surveyed LineString geometry over [pk0, pk1]."""
    n = pk1 - pk0 + 1
    # Pick the EXPLOITE segment covering [pk0, pk1]
    best = None
    for f in formes:
        fa = _parse_pk_m(f.get("pk_debut_r"))
        fb = _parse_pk_m(f.get("pk_fin_r"))
        if fa is None or fb is None:
            continue
        lo, hi = min(fa, fb), max(fa, fb)
        overlap = max(0, min(hi, pk1) - max(lo, pk0))
        if overlap > 0:
            geom = (f.get("geo_shape") or {}).get("geometry") or {}
            coords = geom.get("coordinates") or []
            if geom.get("type") == "MultiLineString":
                coords = [pt for part in coords for pt in part]
            if len(coords) >= 4:
                cand = (overlap, lo, hi, coords)
                if best is None or cand[0] > best[0]:
                    best = cand
    if best is None:
        return np.full(n, STRAIGHT, dtype=np.float64)

    _, lo, hi, coords = best
    P = _wgs84_to_local_xy(coords)
    keep = np.concatenate([[True], np.hypot(*np.diff(P, axis=0).T) > 0.5])
    P = P[keep]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    if s[-1] < 100.0:
        return np.full(n, STRAIGHT, dtype=np.float64)

    # Map arc-length linearly onto [lo, hi] (checked monotonic along the corridor)
    pk_pts = lo + (s / s[-1]) * float(hi - lo)
    # 5 m uniform resampling + 60 m heading-change window (same rule as finland_lines.py)
    s_u = np.arange(0.0, s[-1], 5.0)
    x = np.interp(s_u, s, P[:, 0])
    y = np.interp(s_u, s, P[:, 1])
    hd = np.unwrap(np.arctan2(np.diff(y), np.diff(x)))
    w = 6
    k = np.zeros(hd.size, dtype=np.float64)
    for i in range(hd.size):
        a, b = max(0, i - w), min(hd.size - 1, i + w)
        if b > a:
            k[i] = -(hd[b] - hd[a]) / ((b - a) * 5.0)
    k = np.where(np.abs(k) < 1.0 / R_STRAIGHT_M, 0.0, k)
    pk_k = lo + ((np.arange(hd.size) * 5.0 + 2.5) / s[-1]) * float(hi - lo)
    pk_grid = np.arange(pk0, pk1 + 1, dtype=np.float64)
    kq = np.interp(pk_grid, pk_k, k) if hd.size else np.zeros(n)
    return np.where(np.abs(kq) < 1e-12, STRAIGHT, 1.0 / np.where(kq == 0.0, 1.0, kq))


def _build_npz(line_id: str, raw: dict) -> dict:
    cfg = LINES[line_id]
    pk0, pk1 = int(cfg["pk_start_m"]), int(cfg["pk_end_m"])
    n = pk1 - pk0 + 1

    # 1. Signed gradients (permille, + = uphill / RAMPE in increasing PK)
    grade = np.full(n, np.nan, dtype=np.float64)
    for r in raw["declivite"]:
        if r.get("nom_voie") != cfg["nom_voie"]:
            continue
        a, b = _parse_pk_m(r.get("pkd")), _parse_pk_m(r.get("pkf"))
        if a is None or b is None:
            continue
        lo, hi = min(a, b), max(a, b)
        if hi <= pk0 or lo >= pk1:
            continue
        t = str(r.get("type", "")).upper()
        val = float(r.get("valeur", 0.0))
        g = -val if t == "PENTE" else (0.0 if t == "PALIER" else val)
        i0 = max(0, lo - pk0)
        i1 = min(n, hi - pk0 + 1)
        grade[i0:i1] = g
    valid_g = ~np.isnan(grade)
    if not valid_g.any():
        raise RuntimeError(f"{line_id}: no gradient segments inside PK {pk0}..{pk1}")
    cov_g = float(np.mean(valid_g))
    idx = np.arange(n)
    grade = np.interp(idx, idx[valid_g], grade[valid_g])

    # 2. Speed limits (m/s)
    vmax = np.full(n, np.nan, dtype=np.float64)
    for r in raw["vmax"]:
        a, b = _parse_pk_m(r.get("pkd")), _parse_pk_m(r.get("pkf"))
        if a is None or b is None or not r.get("v_max"):
            continue
        try:
            v_mps = float(r["v_max"]) / 3.6
        except ValueError:
            continue
        lo, hi = min(a, b), max(a, b)
        if hi <= pk0 or lo >= pk1:
            continue
        i0 = max(0, lo - pk0)
        i1 = min(n, hi - pk0 + 1)
        # conservative if overlapping segments exist
        cur = vmax[i0:i1]
        vmax[i0:i1] = np.where(np.isnan(cur), v_mps, np.minimum(cur, v_mps))
    valid_v = ~np.isnan(vmax)
    if not valid_v.any():
        raise RuntimeError(f"{line_id}: no speed-limit segments inside PK {pk0}..{pk1}")
    vmax = np.interp(idx, idx[valid_v], vmax[valid_v])

    # 3. Curvature radius from surveyed track polyline
    radius = _extract_curvature_1m(raw["formes"], pk0, pk1)
    has_curves = bool(np.any(np.abs(radius) < STRAIGHT * 0.5))

    # 4. Passenger stops relative to pk0
    stops = [0.0]
    for r in raw["gares"]:
        p = _parse_pk_m(r.get("pk"))
        if p is not None and pk0 < p < pk1:
            stops.append(float(p - pk0))
    stops.append(float(pk1 - pk0))
    stops = sorted(set(stops))

    raw_sha = hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()[:12]
    src = (f"{line_id} (SNCF {cfg['code_ligne']}, PK {pk0/1000:.2f}-{pk1/1000:.2f} km, "
           f"grade cov {100*cov_g:.1f}%) | {SNCF_REF} | sha256 {raw_sha}")
    return dict(
        pk_m=np.arange(n, dtype=np.float64),
        grade_permille=grade,
        radius_m=radius,
        vmax_stop_mps=vmax,
        vmax_nonstop_mps=vmax.copy(),
        stops_m=np.array(stops, dtype=np.float64),
        has_curves=np.array(has_curves),
        source=np.array(src),
    )


def install(force: bool = False, skip_weather: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    _register_weather_lines()
    for lid, cfg in LINES.items():
        npz = DATA_DIR / f"{lid}.npz"
        raw_path = RAW_DIR / f"{lid}.json"
        if force or not npz.exists():
            code = cfg["code_ligne"]
            print(f"[sncf_lines] downloading SNCF Open Data for {lid} (code_ligne={code})...", flush=True)
            raw = dict(
                code_ligne=code,
                declivite=_fetch_all("caracteristique-des-voies-et-declivite", f'code_ligne="{code}"'),
                vmax=_fetch_all("vitesse-maximale-nominale-sur-ligne", f'code_ligne="{code}"'),
                formes=_fetch_all("formes-des-lignes-du-rfn", f'code_ligne="{code}"'),
                gares=_fetch_all("liste-des-gares", f'code_ligne="{code}" AND voyageurs="O"'),
            )
            raw_path.write_text(json.dumps(raw, ensure_ascii=False))
            d = _build_npz(lid, raw)
            np.savez_compressed(npz, **d)
            r = np.abs(d["radius_m"])
            min_r = float(r[r < STRAIGHT * 0.5].min()) if np.any(r < STRAIGHT * 0.5) else float("inf")
            print(f"[sncf_lines] {lid}: {d['pk_m'].size/1000:.2f} km, {len(d['stops_m'])} stops, "
                  f"grade {d['grade_permille'].min():+.1f}..{d['grade_permille'].max():+.1f} permille, "
                  f"min |R| {min_r:.0f} m, v {d['vmax_nonstop_mps'].min()*3.6:.0f}-{d['vmax_nonstop_mps'].max()*3.6:.0f} km/h -> {npz}",
                  flush=True)
        else:
            print(f"[sncf_lines] {lid}: already installed ({npz})")

        wx_path = lw.WX_DIR / f"{lid}.json"
        if not skip_weather and (force or not wx_path.exists()):
            print(f"[sncf_lines] fetching Open-Meteo ERA5 measured weather for {lid}...", flush=True)
            lw.select(lid)
        elif wx_path.exists():
            print(f"[sncf_lines] {lid}: weather cache ready ({wx_path})")

    (RAW_DIR / "SOURCE.txt").write_text(
        f"{SNCF_REF}\n"
        f"API: {API_BASE}\n"
        "Datasets: caracteristique-des-voies-et-declivite, vitesse-maximale-nominale-sur-ligne, "
        "formes-des-lignes-du-rfn, liste-des-gares.\n"
        "Weather: Open-Meteo ERA5 archive (ordinary day 2026-11-16 + 15 historic extreme days 2017-2026).\n"
    )


def npz_path(line_id: str) -> Path:
    if line_id not in LINES:
        raise KeyError(f"unknown SNCF line {line_id!r}; known: {', '.join(LINES)}")
    return DATA_DIR / f"{line_id}.npz"


def use_line(line_id: str, service: str = "nonstop") -> vq.VaqueroLine:
    _register_weather_lines()
    p = npz_path(line_id)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python real_lines/sncf_lines.py --install` first")
    line = vq.VaqueroLine(npz_path=p, service=service)
    d = np.load(p)
    line.line_id = line_id
    line.stops_m = d["stops_m"].astype(float)
    line.has_curves = bool(d["has_curves"])
    vq._LINE_CACHE[service] = line
    return line


def catalogue() -> None:
    print(f"{'id':<24} {'km':>5} {'stops':>5} {'grade min/max':>14} {'min |R|':>8} {'v km/h':>9}  description")
    for lid, cfg in LINES.items():
        p = npz_path(lid)
        if not p.exists():
            print(f"{lid:<24} (not installed)")
            continue
        d = np.load(p)
        v = d["vmax_nonstop_mps"] * 3.6
        r = np.abs(d["radius_m"])
        min_r = float(r[r < STRAIGHT * 0.5].min()) if np.any(r < STRAIGHT * 0.5) else float("inf")
        print(f"{lid:<24} {d['pk_m'].size/1000:>5.1f} {len(d['stops_m']):>5} "
              f"{d['grade_permille'].min():>+6.1f}/{d['grade_permille'].max():>+6.1f} "
              f"{min_r:>8.0f} {v.min():>4.0f}-{v.max():<4.0f}  {cfg['desc']}")


def summary(line_id: str, eval_runs: int, n_legs: int, v_cap: float) -> None:
    from railroad_corridor import generate_multi_station_scenario
    line = use_line(line_id)
    print(f"{line_id}: {line.n/1000:.2f} km | curves {'yes' if line.has_curves else 'no'} | {line.source}")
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
    print(f"{n_leg_tot} legs across {eval_runs} journeys ({dropped} dropped as too long); "
          f"deadline shift mean {s.mean():+.1f} s ({s.min():+.1f}..{s.max():+.1f}); "
          f"{below} legs with a real limit below {v_cap} m/s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-weather", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--line", default="FR_Mezidon_Trouville")
    ap.add_argument("--eval-runs", type=int, default=30)
    ap.add_argument("--n-legs", type=int, default=0)
    ap.add_argument("--v-cap", type=float, default=vq.DEFAULT_V_CAP_MPS)
    a = ap.parse_args()
    if a.install:
        install(force=a.force, skip_weather=a.skip_weather)
    if a.list:
        catalogue()
    if a.summary:
        summary(a.line, a.eval_runs, a.n_legs, a.v_cap)
    if not (a.install or a.list or a.summary):
        ap.print_help()


if __name__ == "__main__":
    main()
