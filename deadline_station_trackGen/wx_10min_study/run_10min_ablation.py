"""
Non-invasive 10-minute real-station weather ablation runner (all 18 methods, pre-trained checkpoints).
Does NOT modify dynamic_railroad_mpc.py, real_world_rail_weather.py, along_route_weather.py,
or results/final_wx/.

Replaces hourly Open-Meteo ERA5 weather on each leg with 10-minute real station observations:
  - FI               : FMI Open Data WFS (data/wx_10min/fmi_10min_full.json)
  - CH_StGallen_Wil  : MeteoSwiss SwissMetNet STG/TAE (data/wx_10min/CH_StGallen_Wil_10min.json)
  - CH_Fribourg_Bern : MeteoSwiss SwissMetNet GRA/BER (data/wx_10min/CH_Fribourg_Bern_10min.json)

For every leg:
  1. Interpolates 10-min (T, ws, wg, wd [circular], precip) in time and linearly in space between
     departure-end and arrival-end stations across the full 0.5 s simulation grid.
  2. Sets departure weather (temp, grip, station wind sensor, anemometer sigma) and attaches
     corridor.slow_weather_profile (so along_route_weather.attach() keeps the 10-min profile).
  3. Builds the 0.5 s wind acceleration profile with the time-varying 10-min (ws, wg, wd)
     projected onto the track bearing, plus the EXACT same sub-minute Gaussian gust fronts
     and Ornstein-Uhlenbeck turbulence (same seed & parameters) as build_directional_wind_acceleration_profile.
  4. Keeps timetable deadlines, masses, speed zones, and track geometry strictly identical to
     the main benchmark.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path[:0] = [str(PROJ), str(PROJ / "real_lines"), str(PROJ.parent / "core")]

import railroad_corridor as RC  # noqa: E402
import real_world_rail_weather as RW  # noqa: E402

WX10_DIR = PROJ / "data" / "wx_10min"
LEGS_PATH = PROJ / "results" / "final_wx" / "wx_fmi_check" / "legs.json"

WX_DIAG: list[dict] = []


def _km(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> float:
    return 6371.0 * math.hypot(
        math.radians(b_lat - a_lat),
        math.radians(b_lon - a_lon) * math.cos(math.radians(0.5 * (a_lat + b_lat))),
    )


def _precip_to_rain_snow(temp_c: np.ndarray, precip_mmh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Same convention as results/final_wx/wx_fmi_check/analyze.py (1 mm liquid ~ 1 cm snow at T <= 0.5 C)
    p = np.maximum(0.0, precip_mmh)
    rain = np.where(temp_c > 0.5, p, 0.0)
    snow = np.where(temp_c <= 0.5, p, 0.0)
    return rain, snow


def _interp_1d_nonnull(ts_all: list[int], vals: list[float | None], t_query: np.ndarray, default: float) -> tuple[np.ndarray, bool]:
    pts = [(t, v) for t, v in zip(ts_all, vals) if v is not None]
    if not pts:
        return np.full_like(t_query, default, dtype=np.float64), False
    tx = np.array([p[0] for p in pts], dtype=np.float64)
    vy = np.array([p[1] for p in pts], dtype=np.float64)
    return np.interp(t_query, tx, vy), True


def _interp_dir_deg(ts_all: list[int], vals: list[float | None], t_query: np.ndarray, default: float) -> tuple[np.ndarray, bool]:
    pts = [(t, v) for t, v in zip(ts_all, vals) if v is not None]
    if not pts:
        return np.full_like(t_query, default, dtype=np.float64), False
    tx = np.array([p[0] for p in pts], dtype=np.float64)
    rad = np.radians(np.array([p[1] for p in pts], dtype=np.float64))
    cx = np.interp(t_query, tx, np.cos(rad))
    sx = np.interp(t_query, tx, np.sin(rad))
    return np.degrees(np.arctan2(sx, cx)) % 360.0, True


def _blend_dir_deg(d_a: np.ndarray, d_b: np.ndarray, w_b: np.ndarray) -> np.ndarray:
    ra, rb = np.radians(d_a), np.radians(d_b)
    cx = (1.0 - w_b) * np.cos(ra) + w_b * np.cos(rb)
    sx = (1.0 - w_b) * np.sin(ra) + w_b * np.sin(rb)
    return np.degrees(np.arctan2(sx, cx)) % 360.0


def _build_10min_wind_profile(
    t_grid: np.ndarray,
    dt_s: float,
    total_duration_s: float,
    ws_series: np.ndarray,
    wg_series: np.ndarray,
    wd_series: np.ndarray,
    temp_0: float,
    track_bearing_deg: float,
    seed: int,
    regime_drag_mult: float,
    is_harsh: bool,
    car_scale: float,
) -> tuple[np.ndarray, np.ndarray, list]:
    """Same sub-minute gust + OU turbulence formula as RW.build_directional_wind_acceleration_profile,
    driven by the time-varying 10-minute measured (ws, wg, wd) series."""
    rng = np.random.default_rng(seed)
    n_steps = len(t_grid)
    v_wind = np.clip(ws_series, 0.0, 24.0)
    v_gust = np.clip(np.maximum(v_wind, wg_series), 0.0, RC.MAX_WIND_SPEED_MPS)
    rho_ratio = 293.15 / max(250.0, 273.15 + temp_0)

    angle_rad = np.radians(wd_series - track_bearing_deg)
    head_proj = np.cos(angle_rad)
    cross_proj = np.abs(np.sin(angle_rad))
    w_head_sus = v_wind * head_proj
    w_cross = v_wind * cross_proj
    w_head = w_head_sus.copy()

    # Sub-minute gust fronts anchored to the local 10-min peak gust envelope v_gust(t)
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
    anem_sig = RC.anemometer_sigma_series(
        w_head, w_cross=float(w_cross[0]), dt=dt_s, rho_ratio=rho_ratio,
        drag_mult=regime_drag_mult, car_scale=car_scale,
    )
    return w_profile, anem_sig, event_meta


def _apply_series_to_leg(
    leg: dict,
    suite: str,
    ep: int,
    seed: int,
    leg_i: int,
    T: np.ndarray,
    ws: np.ndarray,
    wg: np.ndarray,
    wd: np.ndarray,
    precip_mmh: np.ndarray,
    sec_of_day: float,
    dist_km: float,
    source_tag: str,
) -> None:
    cor = leg["corridor"]
    dt_s = float(cor.dt)
    n = len(leg["wind_profile"])
    t_grid = np.arange(n, dtype=np.float64) * dt_s
    dur = max(float(cor.deadline_s - cor.start_time_s) + 200.0, 0.5 * n)

    rain, snow = _precip_to_rain_snow(T, precip_mmh)
    raw0 = {
        "temp_c": float(T[0]),
        "rain_mm": float(rain[0]),
        "snow_cm": float(snow[0]),
        "wind_speed_ms": float(ws[0]),
        "wind_gust_ms": float(max(ws[0], wg[0])),
        "wind_dir_deg": float(wd[0]),
        "source": source_tag,
    }
    w_name, mu0, drag0 = RW._classify_raw_weather(raw0)
    mu_series = np.array([
        RW._classify_raw_weather({"temp_c": float(a), "rain_mm": float(r), "snow_cm": float(s)})[1]
        for a, r, s in zip(T, rain, snow)
    ], dtype=np.float64)
    mu_series = np.clip(mu_series, 0.55, 1.0)

    is_harsh = bool(leg.get("is_harsh_injected", getattr(cor, "is_extreme_scenario", False)))
    bearing = float(leg.get("track_bearing_deg", 0.0))
    car_scale = float(getattr(cor, "car_scale", 1.0))

    w_prof, anem_sig, w_meta = _build_10min_wind_profile(
        t_grid, dt_s, dur, ws, wg, wd, float(T[0]), bearing,
        seed=seed * 31 + leg_i, regime_drag_mult=drag0, is_harsh=is_harsh, car_scale=car_scale,
    )
    rng_anem = np.random.default_rng(seed * 7919 + 101 + leg_i)

    # Record diagnostic comparison vs original hourly weather
    old_raw = leg.get("real_weather_raw") or leg.get("weather_effective") or {}
    WX_DIAG.append({
        "suite": suite, "ep": ep, "leg_i": leg_i, "extreme": is_harsh,
        "dist_km": round(dist_km, 2), "source": source_tag,
        "T_h": round(float(old_raw.get("temp_c", cor.temp_celsius)), 2),
        "T_10": round(float(T[0]), 2), "dT_10": round(float(np.ptp(T)), 2),
        "ws_h": round(float(old_raw.get("wind_speed_ms", 0.0)), 2),
        "ws_10": round(float(ws[0]), 2), "dws_10": round(float(np.ptp(ws)), 2),
        "wg_h": round(float(old_raw.get("wind_gust_ms", 0.0)), 2),
        "wg_10": round(float(wg[0]), 2), "dwg_10": round(float(np.ptp(wg)), 2),
        "mu_h": round(float(cor.adhesion_mu_factor), 3),
        "mu_10": round(float(mu0), 3), "dmu_10": round(float(np.ptp(mu_series)), 3),
        "w_h_max": round(float(np.max(np.abs(leg["wind_profile"]))), 4),
        "w_10_max": round(float(np.max(np.abs(w_prof))), 4),
    })

    cor.weather_condition = w_name
    cor.adhesion_mu_factor = float(mu0)
    cor.temp_celsius = float(T[0])
    cor.station_wind_sensor_mps2 = float(w_prof[0] + anem_sig[0] * rng_anem.normal(0.0, 1.0))
    cor.anemometer_sigma_mps2 = anem_sig
    cor.slow_weather_profile = {"temp_c": T.copy(), "mu": mu_series}
    cor.wx_clock_offset_s = float(sec_of_day) - float(cor.start_time_s)

    leg.update({
        "weather": w_name,
        "adhesion_mu": float(mu0),
        "temp_c": float(T[0]),
        "wind_profile": w_prof,
        "event_meta": w_meta,
        "real_weather_raw": raw0,
        "weather_effective": raw0,
    })


def _install_swiss_hook(line_id: str, drm, rl, v_cap: float) -> None:
    wx10 = json.loads((WX10_DIR / f"{line_id}_10min.json").read_text())
    st_keys = list(wx10["stations"].keys())
    st_a, st_b = wx10["stations"][st_keys[0]], wx10["stations"][st_keys[1]]
    base_gen = drm.generate_multi_station_scenario
    orig_line_gen = rl.make_scenario_generator(base_gen, rl.use_line(line_id), v_cap=v_cap)

    import line_weather as LW
    base_wx = LW.load(line_id)

    def wrapped_gen(*args, **kwargs):
        scen = orig_line_gen(*args, **kwargs)
        s_int = int(kwargs.get("seed", args[0] if args else scen.get("scenario_id", 42)))
        ep = (s_int - 9000) // 29
        extreme = bool(scen.get("is_extreme_scenario", False))
        # Only override evaluation journeys (0..29)
        if not (0 <= ep < 30 and s_int == 9000 + ep * 29):
            return scen
        _, t_dep = LW.journey_departure_utc(base_wx, ep, extreme)
        t_dep_ts = t_dep.replace(tzinfo=dt.timezone.utc).timestamp()
        for leg in scen["legs"]:
            leg_i = int(leg["leg_idx"]) - 1
            cor = leg["corridor"]
            n = len(leg["wind_profile"])
            dt_s = float(cor.dt)
            t_leg0 = t_dep_ts + float(cor.start_time_s)
            t_query = t_leg0 + np.arange(n, dtype=np.float64) * dt_s
            t_sched = max(dt_s, float(cor.deadline_s - cor.start_time_s))
            f0, f1 = leg.get("wx_pk_frac", (0.0, 1.0))
            frac = np.clip(f0 + (f1 - f0) * np.minimum(1.0, (np.arange(n) * dt_s) / t_sched), 0.0, 1.0)

            old = leg.get("real_weather_raw") or {}
            Ta, _ = _interp_1d_nonnull(st_a["ts"], st_a["t2m"], t_query, float(old.get("temp_c", 6.0)))
            Tb, _ = _interp_1d_nonnull(st_b["ts"], st_b["t2m"], t_query, float(old.get("temp_c", 6.0)))
            wsa, _ = _interp_1d_nonnull(st_a["ts"], st_a["ws"], t_query, float(old.get("wind_speed_ms", 4.5)))
            wsb, _ = _interp_1d_nonnull(st_b["ts"], st_b["ws"], t_query, float(old.get("wind_speed_ms", 4.5)))
            wga, _ = _interp_1d_nonnull(st_a["ts"], st_a["wg"], t_query, float(old.get("wind_gust_ms", 8.5)))
            wgb, _ = _interp_1d_nonnull(st_b["ts"], st_b["wg"], t_query, float(old.get("wind_gust_ms", 8.5)))
            wda, _ = _interp_dir_deg(st_a["ts"], st_a["wd"], t_query, float(old.get("wind_dir_deg", 245.0)))
            wdb, _ = _interp_dir_deg(st_b["ts"], st_b["wd"], t_query, float(old.get("wind_dir_deg", 245.0)))
            ra, _ = _interp_1d_nonnull(st_a["ts"], st_a["r10"], t_query, 0.0)
            rb, _ = _interp_1d_nonnull(st_b["ts"], st_b["r10"], t_query, 0.0)

            T = (1.0 - frac) * Ta + frac * Tb
            ws = (1.0 - frac) * wsa + frac * wsb
            wg = (1.0 - frac) * wga + frac * wgb
            wd = _blend_dir_deg(wda, wdb, frac)
            precip_mmh = ((1.0 - frac) * ra + frac * rb) * 6.0  # mm/10min -> mm/h

            t_dt0 = dt.datetime.fromtimestamp(t_leg0, dt.timezone.utc)
            sod = t_dt0.hour * 3600.0 + t_dt0.minute * 60.0 + t_dt0.second
            _apply_series_to_leg(
                leg, line_id, ep, s_int, leg_i, T, ws, wg, wd, precip_mmh,
                sod, 0.0, f"MeteoSwiss 10-min ({st_keys[0].upper()}/{st_keys[1].upper()})",
            )
        return scen

    drm.generate_multi_station_scenario = wrapped_gen


def _install_fmi_hook(drm, fl, v_cap: float) -> None:
    fmi = json.loads((WX10_DIR / "fmi_10min_full.json").read_text())
    hist = {int(h["seed"]): int(h["ep"]) for h in json.loads((PROJ / "historic_extreme_suite.json").read_text())}
    orig_fi_fetch = fl.make_fetch_wrapper(drm.fetch_real_world_multi_station_scenario, v_cap=v_cap)

    def _nearest_series(stations: dict, lat: float, lon: float, param: str, t_query: np.ndarray, default: float, is_dir: bool = False):
        cands = []
        for sk, pmap in stations.items():
            pairs = pmap.get(param)
            if not pairs:
                continue
            slat, slon = map(float, sk.split(","))
            cands.append((_km(lat, lon, slat, slon), pairs))
        if not cands:
            return np.full_like(t_query, default, dtype=np.float64), 999.0
        dist, pairs = min(cands, key=lambda x: x[0])
        pairs_s = sorted(pairs, key=lambda x: x[0])
        ts_all = [p[0] for p in pairs_s]
        vs_all = [p[1] for p in pairs_s]
        if is_dir:
            arr, _ = _interp_dir_deg(ts_all, vs_all, t_query, default)
        else:
            arr, _ = _interp_1d_nonnull(ts_all, vs_all, t_query, default)
        return arr, dist

    def wrapped_fetch(*args, **kwargs):
        scen = orig_fi_fetch(*args, **kwargs)
        seed = int(kwargs.get("seed", scen.get("scenario_id", 42)))
        if seed in hist:
            ep = hist[seed]
        elif (seed - 9000) % 29 == 0 and 0 <= (seed - 9000) // 29 < 30:
            ep = (seed - 9000) // 29
        else:
            return scen
        entry = fmi.get(str(ep))
        if not entry or not entry.get("stations"):
            return scen
        stations = entry["stations"]
        for leg in scen["legs"]:
            leg_i = int(leg["leg_idx"]) - 1
            cor = leg["corridor"]
            n = len(leg["wind_profile"])
            dt_s = float(cor.dt)
            if "dep_utc_s" in leg:
                t_leg0 = float(leg["dep_utc_s"])
            else:
                mid = dt.datetime.fromisoformat(str(leg["date_str"])).replace(tzinfo=dt.timezone.utc).timestamp()
                t_leg0 = mid + float(leg.get("hour_utc", 12)) * 3600.0
            t_query = t_leg0 + np.arange(n, dtype=np.float64) * dt_s
            t_sched = max(dt_s, float(cor.deadline_s - cor.start_time_s))
            frac = np.minimum(1.0, (np.arange(n, dtype=np.float64) * dt_s) / t_sched)
            la, loa = float(leg["lat_a"]), float(leg["lon_a"])
            lb, lob = float(leg["lat_b"]), float(leg["lon_b"])
            old = leg.get("real_weather_raw") or {}

            Ta, dta = _nearest_series(stations, la, loa, "t2m", t_query, float(old.get("temp_c", 6.0)))
            Tb, dtb = _nearest_series(stations, lb, lob, "t2m", t_query, float(old.get("temp_c", 6.0)))
            wsa, dwa = _nearest_series(stations, la, loa, "ws_10min", t_query, float(old.get("wind_speed_ms", 4.5)))
            wsb, dwb = _nearest_series(stations, lb, lob, "ws_10min", t_query, float(old.get("wind_speed_ms", 4.5)))
            wga, _ = _nearest_series(stations, la, loa, "wg_10min", t_query, float(old.get("wind_gust_ms", 8.5)))
            wgb, _ = _nearest_series(stations, lb, lob, "wg_10min", t_query, float(old.get("wind_gust_ms", 8.5)))
            wda, _ = _nearest_series(stations, la, loa, "wd_10min", t_query, float(old.get("wind_dir_deg", 245.0)), is_dir=True)
            wdb, _ = _nearest_series(stations, lb, lob, "wd_10min", t_query, float(old.get("wind_dir_deg", 245.0)), is_dir=True)
            ra, _ = _nearest_series(stations, la, loa, "ri_10min", t_query, 0.0)
            rb, _ = _nearest_series(stations, lb, lob, "ri_10min", t_query, 0.0)

            T = (1.0 - frac) * Ta + frac * Tb
            ws = (1.0 - frac) * wsa + frac * wsb
            wg = (1.0 - frac) * wga + frac * wgb
            wd = _blend_dir_deg(wda, wdb, frac)
            precip_mmh = (1.0 - frac) * ra + frac * rb  # FMI ri_10min is already mm/h

            t_dt0 = dt.datetime.fromtimestamp(t_leg0, dt.timezone.utc)
            sod = t_dt0.hour * 3600.0 + t_dt0.minute * 60.0 + t_dt0.second
            dist_km = 0.5 * (min(dta, 200.0) + min(dtb, 200.0))
            _apply_series_to_leg(
                leg, "FI", ep, seed, leg_i, T, ws, wg, wd, precip_mmh,
                sod, dist_km, "FMI 10-min WFS",
            )
        return scen

    drm.fetch_real_world_multi_station_scenario = wrapped_fetch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["FI", "CH_StGallen_Wil", "CH_Fribourg_Bern"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed-idx", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--pin-core", type=int, default=-1)
    ap.add_argument("--eval-runs", type=int, default=30)
    args = ap.parse_args()

    os.chdir(PROJ)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    suf = ["", "", "_r2", "_r3"][args.seed_idx]
    cos = ["", "best_ppo_cosine_pilot.pt", "best_base_cos_s7.pt", "best_base_cos_s77.pt"][args.seed_idx]
    free = ["", "best_ppo_free_pilot.pt", "best_base_free_s107.pt", "best_base_free_s142.pt"][args.seed_idx]
    os.environ["LIT_CKPT_SUFFIX"] = suf

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    import dynamic_railroad_mpc as drm
    import vaquero_line as vq

    vq.install_env_hook(drm.MPCTransitionRailroadEnv)
    v_cap = float(vq.DEFAULT_V_CAP_MPS)

    if args.suite == "FI":
        import finland_lines as fl
        _install_fmi_hook(drm, fl, v_cap)
        argv = [
            "dynamic_railroad_mpc.py",
            "--real-data", "--train-date", "2026-11-16",
            "--historic-suite", str(PROJ / "historic_extreme_suite.json"),
            "--eval-runs", str(args.eval_runs), "--n-legs", "0", "--wind-mode", "mixed",
            "--load-checkpoint", cos, "--free-checkpoint", free,
            "--data-dir", str(out), "--plot", str(out / "p.png"), "--dual-plot", str(out / "pd.png"),
        ]
    else:
        import real_lines as rl
        _install_swiss_hook(args.suite, drm, rl, v_cap)
        argv = [
            "dynamic_railroad_mpc.py",
            "--harsh-weather", "mixed",
            "--eval-runs", str(args.eval_runs), "--n-legs", "0", "--wind-mode", "mixed",
            "--load-checkpoint", cos, "--free-checkpoint", free,
            "--data-dir", str(out), "--plot", str(out / "p.png"), "--dual-plot", str(out / "pd.png"),
        ]

    if args.pin_core >= 0:
        argv += ["--pin-core", str(args.pin_core)]
    else:
        argv += ["--no-pin-cpu"]

    print(f"[wx10] starting {args.suite} seed={args.seed_idx} -> {out}", flush=True)
    sys.argv = argv
    try:
        drm.main()
    finally:
        (out / "wx_diag.json").write_text(json.dumps(WX_DIAG, indent=1))
        print(f"[wx10] wrote {len(WX_DIAG)} leg weather diagnostics to {out / 'wx_diag.json'}", flush=True)


if __name__ == "__main__":
    main()
