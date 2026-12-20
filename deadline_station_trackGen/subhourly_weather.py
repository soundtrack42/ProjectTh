"""
Sub-hourly real-station meteorological observations for ELECT's real-weather benchmarks:
  - Finland (Digitraffic, Finland track): FMI Open Data WFS, 10-minute observations (CC BY 4.0)
  - Switzerland (St. Gallen-Wil, Fribourg-Bern): MeteoSwiss OGD SwissMetNet, 10-minute CSVs (CC BY 4.0)
  - Sweden (Vasteras-Kolback): IEM ASOS/METAR station ESOW, 30-minute reports
  - China (Beijing Yizhuang): IEM ASOS/METAR station ZBAA, 30-minute reports

All series are read from local caches in data/wx_subhourly/ (no network access during simulation).
Set ELECT_SUBHOURLY_WX=0 to fall back to the legacy hourly Open-Meteo ERA5 archive.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

import railroad_corridor as RC

PROJ = Path(__file__).resolve().parent
WX_SUB_DIR = PROJ / "data" / "wx_subhourly"
ENABLED = os.environ.get("ELECT_SUBHOURLY_WX", "1") != "0"

_FMI_BY_DATE: dict[str, dict[str, dict[str, list]]] | None = None
_LINE_CACHE: dict[str, dict] = {}

LINE_FILES = {
    "CH_StGallen_Wil": ("CH_StGallen_Wil_10min.json", 10),
    "CH_Fribourg_Bern": ("CH_Fribourg_Bern_10min.json", 10),
    "SE_Vasteras_Kolback": ("SE_Vasteras_Kolback_30min.json", 30),
    "CN_Songjiazhuang_Yizhuang": ("CN_Songjiazhuang_Yizhuang_30min.json", 30),
}


def _km(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> float:
    return 6371.0 * math.hypot(
        math.radians(b_lat - a_lat),
        math.radians(b_lon - a_lon) * math.cos(math.radians(0.5 * (a_lat + b_lat))),
    )


def _interp_1d(ts_all: list[int], vals: list[float | None], t_query: np.ndarray, default: float) -> tuple[np.ndarray, bool]:
    pts = [(t, v) for t, v in zip(ts_all, vals) if v is not None]
    if not pts:
        return np.full_like(t_query, default, dtype=np.float64), False
    tx = np.array([p[0] for p in pts], dtype=np.float64)
    vy = np.array([p[1] for p in pts], dtype=np.float64)
    return np.interp(t_query, tx, vy), True


def _interp_dir(ts_all: list[int], vals: list[float | None], t_query: np.ndarray, default: float) -> tuple[np.ndarray, bool]:
    pts = [(t, v) for t, v in zip(ts_all, vals) if v is not None]
    if not pts:
        return np.full_like(t_query, default, dtype=np.float64), False
    tx = np.array([p[0] for p in pts], dtype=np.float64)
    rad = np.radians(np.array([p[1] for p in pts], dtype=np.float64))
    cx = np.interp(t_query, tx, np.cos(rad))
    sx = np.interp(t_query, tx, np.sin(rad))
    return np.degrees(np.arctan2(sx, cx)) % 360.0, True


def _blend_dir(d_a: np.ndarray, d_b: np.ndarray, w_b: np.ndarray) -> np.ndarray:
    ra, rb = np.radians(d_a), np.radians(d_b)
    cx = (1.0 - w_b) * np.cos(ra) + w_b * np.cos(rb)
    sx = (1.0 - w_b) * np.sin(ra) + w_b * np.sin(rb)
    return np.degrees(np.arctan2(sx, cx)) % 360.0


def _load_fmi_by_date() -> dict[str, dict[str, dict[str, list]]]:
    global _FMI_BY_DATE
    if _FMI_BY_DATE is not None:
        return _FMI_BY_DATE
    p = WX_SUB_DIR / "fmi_10min_full.json"
    if not p.exists():
        _FMI_BY_DATE = {}
        return _FMI_BY_DATE
    raw = json.loads(p.read_text())
    by_date: dict[str, dict[str, dict[str, dict[int, float]]]] = {}
    for entry in raw.values():
        d = entry["date"]
        dmap = by_date.setdefault(d, {})
        for sk, pmap in entry.get("stations", {}).items():
            smap = dmap.setdefault(sk, {})
            for param, pairs in pmap.items():
                pm = smap.setdefault(param, {})
                for ts, val in pairs:
                    pm[int(ts)] = float(val)
    # Sort each station-param time series once
    out: dict[str, dict[str, dict[str, list]]] = {}
    for d, dmap in by_date.items():
        out[d] = {}
        for sk, smap in dmap.items():
            out[d][sk] = {
                param: [[t, pm[t]] for t in sorted(pm.keys())]
                for param, pm in smap.items()
            }
    _FMI_BY_DATE = out
    return _FMI_BY_DATE


def _load_line(line_id: str) -> tuple[dict | None, int]:
    if line_id not in LINE_FILES:
        return None, 60
    fn, res_min = LINE_FILES[line_id]
    if line_id not in _LINE_CACHE:
        p = WX_SUB_DIR / fn
        if not p.exists():
            return None, 60
        _LINE_CACHE[line_id] = json.loads(p.read_text())
    return _LINE_CACHE[line_id], res_min


def get_fmi_leg_series(
    date_str: str,
    lat_a: float,
    lon_a: float,
    lat_b: float,
    lon_b: float,
    t_leg0_utc: float,
    t_sched_s: float,
    n: int,
    dt_s: float,
) -> dict | None:
    """Return 10-minute FMI station series interpolated in time & space for one Finnish leg."""
    if not ENABLED:
        return None
    stations = _load_fmi_by_date().get(date_str)
    if not stations:
        return None

    t_query = t_leg0_utc + np.arange(n, dtype=np.float64) * dt_s
    t_end = float(t_query[-1])
    frac = np.minimum(1.0, (np.arange(n, dtype=np.float64) * dt_s) / max(dt_s, t_sched_s))

    def _nearest(lat: float, lon: float, param: str, default: float, is_dir: bool = False):
        cands = []
        for sk, pmap in stations.items():
            pairs = pmap.get(param)
            if not pairs:
                continue
            # Prefer stations with observations spanning the leg window
            in_win = sum(1 for ts, _ in pairs if t_leg0_utc - 1800 <= ts <= t_end + 1800)
            if in_win == 0:
                continue
            slat, slon = map(float, sk.split(","))
            cands.append((_km(lat, lon, slat, slon), pairs))
        if not cands:
            return np.full(n, default, dtype=np.float64), False
        _, pairs = min(cands, key=lambda x: x[0])
        ts_all = [p[0] for p in pairs]
        vs_all = [p[1] for p in pairs]
        if is_dir:
            return _interp_dir(ts_all, vs_all, t_query, default)
        return _interp_1d(ts_all, vs_all, t_query, default)

    Ta, ok_ta = _nearest(lat_a, lon_a, "t2m", 6.0)
    Tb, ok_tb = _nearest(lat_b, lon_b, "t2m", 6.0)
    wsa, ok_wa = _nearest(lat_a, lon_a, "ws_10min", 4.5)
    wsb, ok_wb = _nearest(lat_b, lon_b, "ws_10min", 4.5)
    if not (ok_ta or ok_tb) or not (ok_wa or ok_wb):
        return None
    wga, _ = _nearest(lat_a, lon_a, "wg_10min", float(np.mean(wsa) * 1.4))
    wgb, _ = _nearest(lat_b, lon_b, "wg_10min", float(np.mean(wsb) * 1.4))
    wda, _ = _nearest(lat_a, lon_a, "wd_10min", 245.0, is_dir=True)
    wdb, _ = _nearest(lat_b, lon_b, "wd_10min", 245.0, is_dir=True)
    ra, _ = _nearest(lat_a, lon_a, "ri_10min", 0.0)
    rb, _ = _nearest(lat_b, lon_b, "ri_10min", 0.0)

    T = (1.0 - frac) * Ta + frac * Tb
    ws = np.maximum(0.0, (1.0 - frac) * wsa + frac * wsb)
    wg = np.maximum(ws, (1.0 - frac) * wga + frac * wgb)
    wd = _blend_dir(wda, wdb, frac)
    precip = np.maximum(0.0, (1.0 - frac) * ra + frac * rb)  # FMI ri_10min is mm/h
    rain = np.where(T > 0.5, precip, 0.0)
    snow = np.where(T <= 0.5, precip, 0.0)
    return {
        "T": T, "ws": ws, "wg": wg, "wd": wd, "rain": rain, "snow": snow,
        "source": "FMI Open Data WFS (10-min)", "resolution_min": 10,
    }


def get_line_leg_series(
    line_id: str,
    t_leg0_utc: float,
    t_sched_s: float,
    f0: float,
    f1: float,
    n: int,
    dt_s: float,
) -> dict | None:
    """Return 10-min (CH) or 30-min (SE, CN) station series interpolated in time & space for one TTOBench leg."""
    if not ENABLED:
        return None
    wx, res_min = _load_line(line_id)
    if wx is None:
        return None

    t_query = t_leg0_utc + np.arange(n, dtype=np.float64) * dt_s
    frac = np.clip(f0 + (f1 - f0) * np.minimum(1.0, (np.arange(n, dtype=np.float64) * dt_s) / max(dt_s, t_sched_s)), 0.0, 1.0)
    st_list = list(wx["stations"].values())

    def _eval_st(st: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ts = st["ts"]
        T, _ = _interp_1d(ts, st["t2m"], t_query, 6.0)
        ws, _ = _interp_1d(ts, st["ws"], t_query, 4.5)
        wg, _ = _interp_1d(ts, st["wg"], t_query, 8.5)
        wd, _ = _interp_dir(ts, st["wd"], t_query, 245.0)
        ws = np.maximum(0.0, ws)
        wg = np.maximum(ws, wg)
        if "r10" in st:
            # MeteoSwiss: mm per 10 min -> *6 mm/h, split by temperature at 0.5 C
            r10, _ = _interp_1d(ts, st["r10"], t_query, 0.0)
            p_mmh = np.maximum(0.0, r10) * 6.0
            rain = np.where(T > 0.5, p_mmh, 0.0)
            snow = np.where(T <= 0.5, p_mmh, 0.0)
        else:
            rain, _ = _interp_1d(ts, st["rain"], t_query, 0.0)
            snow, _ = _interp_1d(ts, st["snow"], t_query, 0.0)
            rain = np.maximum(0.0, rain)
            snow = np.maximum(0.0, snow)
        return T, ws, wg, wd, rain, snow

    if len(st_list) == 1:
        T, ws, wg, wd, rain, snow = _eval_st(st_list[0])
    else:
        Ta, wsa, wga, wda, ra, sa = _eval_st(st_list[0])
        Tb, wsb, wgb, wdb, rb, sb = _eval_st(st_list[1])
        T = (1.0 - frac) * Ta + frac * Tb
        ws = (1.0 - frac) * wsa + frac * wsb
        wg = np.maximum(ws, (1.0 - frac) * wga + frac * wgb)
        wd = _blend_dir(wda, wdb, frac)
        rain = (1.0 - frac) * ra + frac * rb
        snow = (1.0 - frac) * sa + frac * sb

    return {
        "T": T, "ws": ws, "wg": wg, "wd": wd, "rain": rain, "snow": snow,
        "source": wx.get("source", f"Sub-hourly ({res_min}-min)"),
        "resolution_min": res_min,
    }


def build_subhourly_wind_profile(
    total_duration_s: float,
    dt_s: float,
    track_bearing_deg: float,
    ws_series: np.ndarray,
    wg_series: np.ndarray,
    wd_series: np.ndarray,
    temp_0: float,
    rain_0: float,
    snow_0: float,
    source_tag: str,
    seed: int = 42,
    regime_drag_mult: float = 1.0,
    is_harsh: bool = False,
    car_scale: float = 1.0,
) -> tuple[np.ndarray, str, list[tuple[float, float, float]], np.ndarray]:
    """Build 0.5 s longitudinal wind disturbance profile driven by time-varying 10/30-min (ws, wg, wd),
    plus the same sub-minute Gaussian gust fronts and band-limited OU turbulence as the hourly builder."""
    import real_world_rail_weather as RW

    rng = np.random.default_rng(seed)
    n_steps = len(ws_series)
    t_grid = np.arange(n_steps, dtype=np.float64) * dt_s

    v_wind = np.clip(ws_series, 0.0, 24.0)
    v_gust = np.clip(np.maximum(v_wind, wg_series), 0.0, RC.MAX_WIND_SPEED_MPS)
    rho_ratio = 293.15 / max(250.0, 273.15 + temp_0)

    angle_rad = np.radians(wd_series - track_bearing_deg)
    head_proj = np.cos(angle_rad)
    cross_proj = np.abs(np.sin(angle_rad))
    w_head_sus = v_wind * head_proj
    w_cross = v_wind * cross_proj
    w_head = w_head_sus.copy()

    sign_primary = 1.0 if float(np.mean(head_proj)) >= -0.15 else -1.0
    n_gusts = 3 if is_harsh else 2
    for f_i in range(n_gusts):
        frac_lo = 0.14 + (0.24 if is_harsh else 0.30) * f_i
        frac_hi = min(0.86, frac_lo + (0.15 if is_harsh else 0.18))
        center_s = float(rng.uniform(frac_lo, frac_hi) * total_duration_s)
        width_s = float(rng.uniform(16.0, 26.0) if is_harsh else rng.uniform(20.0, 32.0))
        sign = sign_primary if (f_i % 2 == 0) else -sign_primary
        scale = float(rng.uniform(0.88, 1.0))
        target = sign * v_gust * scale
        w_head += (target - w_head_sus) * np.exp(-0.5 * ((t_grid - center_s) / width_s) ** 2)

    ti = 0.12 if is_harsh else 0.08
    phi_ou = math.exp(-dt_s / (4.8 if is_harsh else 5.8))
    alpha_lp = dt_s / ((3.2 if is_harsh else 4.2) + dt_s)
    ou_stage1 = 0.0
    ou_smooth = np.zeros(n_steps, dtype=np.float64)
    v_gust_ref = float(np.mean(v_gust))
    for k in range(8, n_steps):
        ou_stage1 = phi_ou * ou_stage1 + ti * v_gust_ref * math.sqrt(1.0 - phi_ou * phi_ou) * float(rng.normal())
        ou_smooth[k] = (1.0 - alpha_lp) * ou_smooth[k - 1] + alpha_lp * ou_stage1
    ou_smooth = RW._drop_ou_warmup(ou_smooth, 8)
    w_head = np.clip(w_head + ou_smooth, -RC.MAX_WIND_SPEED_MPS, RC.MAX_WIND_SPEED_MPS)

    w_profile = RC.wind_speed_series_to_accel_profile(
        w_head, float(w_head_sus[0]), w_cross=w_cross, dt=dt_s, rho_ratio=rho_ratio,
        drag_mult=regime_drag_mult, car_scale=car_scale,
    )
    event_meta, _ = RW._extract_wind_events(w_profile, dt_s, thresh=0.06)
    desc = (
        f"{source_tag}: Wind={float(v_wind[0]):.1f}m/s (Gust={float(v_gust[0]):.1f}m/s @ {float(wd_series[0]):.0f}deg vs "
        f"Track={track_bearing_deg:.0f}deg), T={temp_0:.1f}C, "
        f"Rain={rain_0:.1f}mm/h, Snow={snow_0:.1f}cm/h, "
        f"d in [{w_profile.min():+.2f},{w_profile.max():+.2f}]m/s^2"
    )
    anem_sig = RC.anemometer_sigma_series(
        w_head, w_cross=float(w_cross[0]), dt=dt_s, rho_ratio=rho_ratio,
        drag_mult=regime_drag_mult, car_scale=car_scale,
    )
    return w_profile, desc, event_meta, anem_sig
