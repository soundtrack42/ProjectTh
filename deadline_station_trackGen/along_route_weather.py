"""
Along-route slow weather of the benchmark legs (temperature and rail grip), shared by all methods.

The plant follows the measured weather along every leg; the controller learns it through the weather service
(dynamic_railroad_mpc.WX_POLICY "online": one request per minute, 0.3-3 s answer, 20% failures -> last value kept).

  * Digitraffic legs (synthetic and Finnish track): Open-Meteo hourly data at the departure and arrival stations,
    interpolated in time (from the scheduled departure) and in space (linearly along the scheduled run).
  * TTOBench lines: the line's Open-Meteo hourly data at its three points (both ends and midpoint), interpolated
    in time and along the line position of the leg.
  * Synthetic journeys: no along-route data, so the weather stays at its station value (the requests still run).

Every profile is relative to the departure value, so the leg's station weather is unchanged; only its change along
the route is added. The hourly station series are cached on disk (data/along_route_wx_cache.json) so that every run
uses the same data.
"""
from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path

import numpy as np

import real_world_rail_weather as RW

CACHE_PATH = Path(__file__).resolve().parent / "data" / "along_route_wx_cache.json"
_LOCK = threading.Lock()
_DISK: dict | None = None
STATS = {"measured": 0, "constant": 0, "missing": 0}


def _disk() -> dict:
    global _DISK
    if _DISK is None:
        _DISK = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}
    return _DISK


def _station_hourly(lat: float, lon: float, date_str: str) -> dict | None:
    key = f"{round(float(lat), 2)}:{round(float(lon), 2)}:{date_str}"
    with _LOCK:
        c = _disk().get(key)
        if c is not None:
            return c
        RW.fetch_open_meteo_corridor_weather(lat, lon, date_str=date_str, hour_utc=12)
        h = RW._WEATHER_CACHE.get((round(float(lat), 2), round(float(lon), 2), date_str))
        if h is None:
            return None
        h = {k: h[0].get(k) for k in ("temperature_2m", "rain", "snowfall")}
        _disk()[key] = h
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(_disk()))
        tmp.replace(CACHE_PATH)
        return h


def _interp(arr, hour_f: float, dflt: float) -> float:
    a = [dflt if v is None else float(v) for v in (arr or [])] or [dflt]
    i0 = int(np.clip(np.floor(hour_f), 0, len(a) - 1))
    i1 = min(i0 + 1, len(a) - 1)
    f = float(np.clip(hour_f - i0, 0.0, 1.0))
    return (1.0 - f) * a[i0] + f * a[i1]


def _wx(h: dict, hour_f: float) -> dict:
    return {"temp_c": _interp(h.get("temperature_2m"), hour_f, 6.0), "rain_mm": _interp(h.get("rain"), hour_f, 0.0),
            "snow_cm": _interp(h.get("snowfall"), hour_f, 0.0)}


def _mix(a: dict, b: dict, f: float) -> dict:
    return {k: (1.0 - f) * a[k] + f * b[k] for k in a}


def _profile_digitraffic(leg: dict, n: int, d_t: float):
    ha = _station_hourly(leg["lat_a"], leg["lon_a"], leg["date_str"])
    hb = _station_hourly(leg["lat_b"], leg["lon_b"], leg["date_str"])
    if ha is None or hb is None:
        return None
    midnight = dt.datetime.fromisoformat(leg["date_str"]).replace(tzinfo=dt.timezone.utc).timestamp()
    h0 = (float(leg["dep_utc_s"]) - midnight) / 3600.0
    t_sched = max(d_t, float(leg["deadline_s"] - leg["t_start"]))
    w = [_mix(_wx(ha, h0 + k * d_t / 3600.0), _wx(hb, h0 + k * d_t / 3600.0), min(1.0, k * d_t / t_sched))
         for k in range(n)]
    return w, float(leg["dep_utc_s"]) - midnight


def _profile_line(leg: dict, n: int, d_t: float):
    from real_lines import line_weather
    wx = line_weather.load(leg["wx_line_id"])
    day = leg["wx_day"]
    pts = wx["hourly"][day]                      # three points: line start, midpoint, end; days d-1..d+1
    t0 = dt.datetime.fromisoformat(leg["weather_date_utc"])
    base = dt.datetime.fromisoformat(pts[0]["time"][0])
    h0 = (t0 - base).total_seconds() / 3600.0
    t_sched = max(d_t, float(leg["deadline_s"] - leg["t_start"]))
    f0, f1 = leg["wx_pk_frac"]
    out = []
    for k in range(n):
        hf = h0 + k * d_t / 3600.0
        x = f0 + (f1 - f0) * min(1.0, k * d_t / t_sched)       # position along the line (0..1)
        p = [_wx({"temperature_2m": q["temperature_2m"], "rain": q["rain"], "snowfall": q["snowfall"]}, hf) for q in pts]
        out.append(_mix(p[0], p[1], x / 0.5) if x <= 0.5 else _mix(p[1], p[2], (x - 0.5) / 0.5))
    sod = (t0 - t0.replace(hour=0, minute=0, second=0, microsecond=0)).total_seconds()
    return out, sod


def attach(scenario: dict) -> None:
    """Gives every leg of the scenario its along-route weather profile (idempotent)."""
    for leg in scenario["legs"]:
        cor = leg["corridor"]
        if getattr(cor, "slow_weather_profile", None) is not None:
            STATS["measured"] += 1
            continue
        n, d_t = len(leg["wind_profile"]), float(cor.dt)
        res = None
        try:
            if all(k in leg for k in ("lat_a", "lat_b", "date_str", "dep_utc_s")):
                res = _profile_digitraffic(leg, n, d_t)
                STATS["measured" if res else "missing"] += 1
            elif "wx_line_id" in leg:
                res = _profile_line(leg, n, d_t)
                STATS["measured" if res else "missing"] += 1
            else:
                STATS["constant"] += 1
        except Exception as e:  # noqa: BLE001
            print(f"[along_route_weather] leg without along-route data ({type(e).__name__}: {e})", flush=True)
            STATS["missing"] += 1
        T = np.full(n, float(cor.temp_celsius))
        mu = np.full(n, float(cor.adhesion_mu_factor))
        if res is not None:
            w, sec_of_day = res
            Tr = np.array([x["temp_c"] for x in w])
            mur = np.array([RW._classify_raw_weather(x)[1] for x in w])
            T = T + (Tr - Tr[0])
            mu = mu * mur / max(1e-6, mur[0])
            cor.wx_clock_offset_s = float(sec_of_day) - float(cor.start_time_s)   # service slots on the real clock
        else:
            seed = int(getattr(cor, "sensor_noise_seed", 0))
            cor.wx_clock_offset_s = float(np.random.default_rng((seed, 992)).uniform(0.0, 900.0))
        mu0 = float(cor.adhesion_mu_factor)
        cor.slow_weather_profile = {"temp_c": T, "mu": np.clip(mu, min(0.55, mu0), max(1.0, mu0))}
