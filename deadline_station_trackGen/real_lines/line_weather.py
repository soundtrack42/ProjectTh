"""
Measured weather for the TTOBench real-line suites (Open-Meteo ERA5 archive), with the same protocol as the
Digitraffic suites: the 15 normal journeys take the weather of an ordinary day (2026-11-16), and the 15 extreme
journeys the weather of historic extreme days at the line (3 per regime: storm, rain, snow, cold, heat, 2017-2026),
chosen ONLY by the measured weather (no controller is run).  Each leg takes the hourly weather at the nearest of
three points along the line (both end stations and their midpoint) for the hour the leg starts, and the wind acts
relative to the line's bearing between its end stations.

    python real_lines/line_weather.py --select        # download, select the historic days, write the cache
    python real_lines/line_weather.py --show          # print the selected days

The benchmark reads only the cache in data/real_lines/weather/ (no network access during a run).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ))
import real_world_rail_weather as RW  # noqa: E402
import subhourly_weather as _subwx    # noqa: E402

WX_DIR = PROJ / "data" / "real_lines" / "weather"
ORDINARY_DATE = "2026-11-16"            # the ordinary day of the Digitraffic measured suite
ARCHIVE_FROM, ARCHIVE_TO = "2017-01-01", "2026-11-27"
# PK 0 is the first station (TTOBench start altitude: Fribourg 630 m, St. Gallen 675 m, Vasteras 8 m; Yizhuang
# line: 14 stops from Songjiazhuang).  Coordinates: Open-Meteo geocoding (CH, SE); Beijing stations from the map.
LINES = {
    "CN_Songjiazhuang_Yizhuang": dict(a=("Songjiazhuang", 39.846, 116.428), b=("Yizhuang Railway Station", 39.780, 116.600), utc=8),
    "CH_StGallen_Wil": dict(a=("St. Gallen", 47.424, 9.375), b=("Wil", 47.462, 9.046), utc=1),
    "CH_Fribourg_Bern": dict(a=("Fribourg", 46.802, 7.151), b=("Bern", 46.948, 7.447), utc=1),
    "SE_Vasteras_Kolback": dict(a=("Vasteras", 59.616, 16.553), b=("Kolback", 59.565, 16.230), utc=1),
}
# regime: (daily key, sign, hourly key) -- same regimes and order as historic_suite_select.py
REG = {"Storm": ("wind_gusts_10m_max", +1, "wind_gusts_10m"),
       "Rain": ("rain_sum", +1, "rain"),
       "Snow": ("snowfall_sum", +1, "snowfall"),
       "Cold": ("temperature_2m_min", -1, "temperature_2m"),
       "Heat": ("temperature_2m_max", +1, "temperature_2m")}
HOURLY = "temperature_2m,rain,snowfall,wind_speed_10m,wind_direction_10m,wind_gusts_10m"


def points(line_id: str) -> list[tuple[float, float]]:
    g = LINES[line_id]
    (_, la, lo), (_, lb, lob) = g["a"], g["b"]
    return [(la, lo), (0.5 * (la + lb), 0.5 * (lo + lob)), (lb, lob)]


def bearing_deg(line_id: str) -> float:
    g = LINES[line_id]
    return float(RW.haversine_distance_and_bearing(g["a"][1], g["a"][2], g["b"][1], g["b"][2])[1])


def _get(params: dict) -> dict:
    q = urllib.parse.urlencode(params)
    for k in range(5):
        try:
            return json.load(urllib.request.urlopen("https://archive-api.open-meteo.com/v1/archive?" + q, timeout=60))
        except Exception as e:  # rate limit or network: back off
            print(f"  retry {k + 1}: {e}", flush=True)
            time.sleep(20 * (k + 1))
    raise RuntimeError("Open-Meteo archive not reachable")


def _hourly(lat: float, lon: float, d0: str, d1: str) -> dict:
    return _get(dict(latitude=lat, longitude=lon, start_date=d0, end_date=d1, hourly=HOURLY,
                     wind_speed_unit="ms", timezone="UTC"))["hourly"]


def select(line_id: str) -> dict:
    pts = points(line_id)
    lat, lon = pts[1]
    daily = _get(dict(latitude=lat, longitude=lon, start_date=ARCHIVE_FROM, end_date=ARCHIVE_TO,
                      daily=",".join(v[0] for v in REG.values()), wind_speed_unit="ms", timezone="UTC"))["daily"]
    T = daily["time"]
    used: list[str] = []
    hist = []
    for reg, (dkey, sgn, hkey) in REG.items():
        a = np.array([np.nan if x is None else x for x in daily[dkey]], float) * sgn
        got = 0
        for i in np.argsort(-np.nan_to_num(a, nan=-1e9)):
            d = T[i]
            if any(abs((np.datetime64(d) - np.datetime64(u)).astype(int)) <= 3 for u in used):
                continue
            hh = _hourly(lat, lon, d, d); time.sleep(1.0)
            v = np.array([np.nan if x is None else x for x in hh[hkey]], float) * sgn
            h_pk = int(np.nanargmax(v))
            hist.append(dict(regime=reg, date=d, peak_hour_utc=h_pk, daily_value=float(a[i] * sgn),
                             peak_value=float(v[h_pk] * sgn), metric=hkey))
            used.append(d); got += 1
            print(f"  {line_id} {reg:5s} {d} peak {h_pk:02d} UTC {hkey}={v[h_pk] * sgn:.1f} (daily {a[i] * sgn:.1f})", flush=True)
            if got >= 3:
                break
    # hourly cache: every needed day with its neighbours (a journey may cross midnight UTC), at the three points
    days = sorted({ORDINARY_DATE} | {h["date"] for h in hist})
    cache = {}
    for d in days:
        d0 = (dt.date.fromisoformat(d) - dt.timedelta(days=1)).isoformat()
        d1 = (dt.date.fromisoformat(d) + dt.timedelta(days=1)).isoformat()
        cache[d] = [_hourly(la, lo, d0, d1) for la, lo in pts]
        time.sleep(1.0)
    out = dict(line=line_id, points=pts, bearing_deg=bearing_deg(line_id), utc_offset_h=LINES[line_id]["utc"],
               ordinary_date=ORDINARY_DATE, historic=hist, hourly=cache, source="Open-Meteo ERA5 archive")
    WX_DIR.mkdir(parents=True, exist_ok=True)
    (WX_DIR / f"{line_id}.json").write_text(json.dumps(out))
    return out


_CACHE: dict[str, dict] = {}


def load(line_id: str) -> dict | None:
    if line_id not in LINES:
        return None
    if line_id not in _CACHE:
        p = WX_DIR / f"{line_id}.json"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run `python real_lines/line_weather.py --select` first")
        _CACHE[line_id] = json.loads(p.read_text())
    return _CACHE[line_id]


def journey_departure_utc(wx: dict, ep: int, extreme: bool) -> tuple[str, dt.datetime]:
    """(cache day, departure time in UTC) of benchmark journey `ep` (even = normal, odd = extreme)."""
    if extreme:
        h = wx["historic"][((ep - 1) // 2) % len(wx["historic"])]
        return h["date"], dt.datetime.fromisoformat(h["date"]) + dt.timedelta(hours=h["peak_hour_utc"])
    j = ep // 2
    local_h = 6 + (5 * j) % 16                                   # service hours 06-21 local, spread over the day
    d = wx["ordinary_date"]
    return d, dt.datetime.fromisoformat(d) + dt.timedelta(hours=local_h - wx["utc_offset_h"])


def leg_weather(wx: dict, day: str, t_utc: dt.datetime, pk_frac: float) -> dict:
    """Hourly weather of the hour that contains t_utc, at the nearest of the three points."""
    hh = wx["hourly"][day][int(np.argmin([abs(pk_frac - f) for f in (0.0, 0.5, 1.0)]))]
    key = t_utc.strftime("%Y-%m-%dT%H:00")
    i = hh["time"].index(key)
    g = lambda k, dflt: float(dflt if hh[k][i] is None else hh[k][i])
    return {"temp_c": g("temperature_2m", 6.0), "rain_mm": g("rain", 0.0), "snow_cm": g("snowfall", 0.0),
            "wind_speed_ms": g("wind_speed_10m", 4.5), "wind_gust_ms": g("wind_gusts_10m", 8.5),
            "wind_dir_deg": g("wind_direction_10m", 245.0), "source": f"Open-Meteo ERA5 archive {key}Z"}


def apply(leg: dict, new, cor, wx: dict, seed: int, ep: int, extreme: bool, leg_i: int, pk_mid: float,
          line_len_m: float) -> float:
    """Replaces the leg's synthetic weather by the measured one (sub-hourly station observations when available,
    else hourly Open-Meteo ERA5); returns the change of the leg's grip time allowance."""
    day, t_dep = journey_departure_utc(wx, ep, extreme)
    t_leg = t_dep + dt.timedelta(seconds=float(new.start_time_s))
    dur = max(float(new.deadline_s - new.start_time_s) + 200.0, 0.5 * len(leg["wind_profile"]))
    n_w = int(math.ceil(dur / 0.50)) + 40
    L = float(getattr(cor, "station_x_m", leg.get("leg_length_m", 4000.0)))
    f0 = max(0.0, (pk_mid - 0.5 * L) / max(1.0, line_len_m))
    f1 = min(1.0, (pk_mid + 0.5 * L) / max(1.0, line_len_m))
    t_leg_ts = t_leg.replace(tzinfo=dt.timezone.utc).timestamp()
    t_sched = max(0.5, float(new.deadline_s - new.start_time_s))
    sub = _subwx.get_line_leg_series(wx["line"], t_leg_ts, t_sched, f0, f1, n_w, 0.50) if _subwx.ENABLED else None

    if sub is not None:
        raw = {
            "temp_c": float(sub["T"][0]),
            "rain_mm": float(sub["rain"][0]),
            "snow_cm": float(sub["snow"][0]),
            "wind_speed_ms": float(sub["ws"][0]),
            "wind_gust_ms": float(sub["wg"][0]),
            "wind_dir_deg": float(sub["wd"][0]),
            "source": sub["source"],
        }
    else:
        raw = leg_weather(wx, day, t_leg, pk_mid / max(1.0, line_len_m))

    w_eff, name, mu, drag, is_h = RW.apply_harsh_weather_stress_noise(
        raw, "historic" if extreme else "raw", leg_i, ep, np.random.default_rng(seed * 7 + leg_i))

    if sub is not None:
        w_prof, w_desc, w_meta, anem = _subwx.build_subhourly_wind_profile(
            dur, dt_s=0.50, track_bearing_deg=wx["bearing_deg"],
            ws_series=sub["ws"], wg_series=sub["wg"], wd_series=sub["wd"],
            temp_0=float(w_eff["temp_c"]), rain_0=float(w_eff["rain_mm"]), snow_0=float(w_eff["snow_cm"]),
            source_tag=w_eff["source"], seed=seed * 31 + leg_i, regime_drag_mult=drag, is_harsh=is_h,
            car_scale=float(getattr(cor, "car_scale", 1.0)),
        )
        mu_s = np.array([
            RW._classify_raw_weather({"temp_c": float(a), "rain_mm": float(r), "snow_cm": float(sn)})[1]
            for a, r, sn in zip(sub["T"], sub["rain"], sub["snow"])
        ], dtype=np.float64)
        new.slow_weather_profile = {"temp_c": sub["T"].copy(), "mu": np.clip(mu_s, min(0.55, float(mu)), max(1.0, float(mu)))}
        sod = t_leg.hour * 3600.0 + t_leg.minute * 60.0 + t_leg.second
        new.wx_clock_offset_s = float(sod) - float(new.start_time_s)
    else:
        w_prof, w_desc, w_meta, anem = RW.build_directional_wind_acceleration_profile(
            dur, dt=0.50, track_bearing_deg=wx["bearing_deg"], weather_dict=w_eff, seed=seed * 31 + leg_i,
            regime_drag_mult=drag, is_harsh=is_h, car_scale=float(getattr(cor, "car_scale", 1.0)))

    rng = np.random.default_rng(seed * 7919 + 101 + leg_i)
    new.weather_condition = name
    new.adhesion_mu_factor = float(mu)
    new.temp_celsius = float(w_eff["temp_c"])
    new.station_wind_sensor_mps2 = float(w_prof[0] + anem[0] * rng.normal(0.0, 1.0))
    new.anemometer_sigma_mps2 = anem
    leg.update({"weather": name, "adhesion_mu": float(mu), "temp_c": float(w_eff["temp_c"]), "wind_profile": w_prof,
                "wind_desc": w_desc, "event_meta": w_meta, "real_weather_raw": raw, "weather_effective": w_eff,
                "weather_date_utc": t_leg.isoformat(), "track_bearing_deg": wx["bearing_deg"]})
    return 4.0 * (float(mu) < 0.85) - 4.0 * (float(cor.adhesion_mu_factor) < 0.85)


if __name__ == "__main__":
    if "--select" in sys.argv:
        for lid in LINES:
            if (WX_DIR / f"{lid}.json").exists() and "--force" not in sys.argv:
                continue
            print(f"[line_weather] {lid}", flush=True)
            select(lid)
    for lid in LINES:
        p = WX_DIR / f"{lid}.json"
        if p.exists():
            w = json.loads(p.read_text())
            print(f"{lid}: bearing {w['bearing_deg']:.0f} deg, ordinary day {w['ordinary_date']}")
            for h in w["historic"]:
                print(f"   {h['regime']:5s} {h['date']} {h['peak_hour_utc']:02d}Z {h['metric']}={h['peak_value']:.1f}")
