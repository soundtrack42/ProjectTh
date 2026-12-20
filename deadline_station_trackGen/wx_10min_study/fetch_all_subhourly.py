"""
Populate all local caches needed for 100% offline sub-hourly weather execution:
  1. data/wx_subhourly/fmi_10min_full.json            (Finland, FMI WFS 10-min)
  2. data/wx_subhourly/CH_StGallen_Wil_10min.json     (Switzerland, MeteoSwiss 10-min)
  3. data/wx_subhourly/CH_Fribourg_Bern_10min.json    (Switzerland, MeteoSwiss 10-min)
  4. data/wx_subhourly/SE_Vasteras_Kolback_30min.json (Sweden, IEM METAR ESOW 30-min)
  5. data/wx_subhourly/CN_Songjiazhuang_Yizhuang_30min.json (China, IEM METAR ZBAA 30-min)
  6. data/digitraffic_cache/                          (stations + 16 Digitraffic dates)
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import shutil
import time
import urllib.request
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
OLD_WX10 = PROJ / "data" / "wx_10min"
OUT_WX = PROJ / "data" / "wx_subhourly"
WX_DIR = PROJ / "data" / "real_lines" / "weather"
DT_CACHE = PROJ / "data" / "digitraffic_cache"

UA = {"User-Agent": "ELECT-research-subhourly/1.0"}
DT_HEADERS = {
    "User-Agent": "ELECT-research-subhourly/1.0",
    "Accept": "application/json",
    "Accept-Encoding": "gzip",
    "Digitraffic-User": "RailMPCResearch/1.0",
}

METAR_LINES = {
    "SE_Vasteras_Kolback": ("ESOW", [59.5894, 16.6336]),
    "CN_Songjiazhuang_Yizhuang": ("ZBAA", [40.0801, 116.5846]),
}

KNOT_TO_MPS = 0.514444


def _parse_wxcode_precip(wxcodes: str, temp_c: float | None) -> tuple[float, float]:
    """Map WMO METAR present-weather codes to (rain_mmh, snow_cmh)."""
    if not wxcodes or wxcodes == "M":
        return 0.0, 0.0
    rain = 0.0
    snow = 0.0
    for tok in wxcodes.split():
        heavy = tok.startswith("+")
        light = tok.startswith("-")
        core = tok.lstrip("+-")
        # Freezing rain / sleet / ice pellets -> snow-equivalent (low grip)
        if any(c in core for c in ("FZRA", "FZDZ", "PL", "GR", "GS")):
            snow = max(snow, 3.5 if heavy else (1.0 if light else 2.0))
        elif "SN" in core or "SG" in core:
            snow = max(snow, 6.0 if heavy else (0.8 if light else 2.5))
        elif "RA" in core:
            r_val = 15.0 if heavy else (1.5 if light else 5.0)
            if temp_c is not None and temp_c <= 0.0:
                snow = max(snow, r_val * 0.4)
            else:
                rain = max(rain, r_val)
        elif "DZ" in core:
            rain = max(rain, 1.5 if heavy else (0.3 if light else 0.7))
    return rain, snow


def copy_existing_10min() -> None:
    OUT_WX.mkdir(parents=True, exist_ok=True)
    for fn in ("fmi_10min_full.json", "CH_StGallen_Wil_10min.json", "CH_Fribourg_Bern_10min.json"):
        dst = OUT_WX / fn
        if not dst.exists():
            src = OLD_WX10 / fn
            if not src.exists():
                raise FileNotFoundError(f"Missing {src}")
            shutil.copy2(src, dst)
            print(f"[copy] {dst.name} ({dst.stat().st_size/1024:.1f} KB)", flush=True)
        else:
            print(f"[ok] {dst.name} exists", flush=True)


def fetch_metar_30min() -> None:
    OUT_WX.mkdir(parents=True, exist_ok=True)
    for line_id, (stn, coords) in METAR_LINES.items():
        out_path = OUT_WX / f"{line_id}_30min.json"
        if out_path.exists():
            print(f"[METAR] cache exists: {out_path.name}", flush=True)
            continue
        base_wx = json.loads((WX_DIR / f"{line_id}.json").read_text())
        center_days = sorted({base_wx["ordinary_date"]} | {h["date"] for h in base_wx["historic"]})
        needed_dates: set[str] = set()
        for d in center_days:
            dd = dt.date.fromisoformat(d)
            for off in (-1, 0, 1):
                needed_dates.add((dd + dt.timedelta(days=off)).isoformat())
        print(f"[METAR] fetching {stn} ({line_id}) for {len(needed_dates)} calendar days...", flush=True)
        url = (
            f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?"
            f"station={stn}&data=tmpc&data=sknt&data=gust&data=drct&data=wxcodes"
            f"&year1=2017&month1=1&day1=1&year2=2026&month2=12&day2=1"
            f"&tz=Etc%2FUTC&format=onlycomma&latlon=no"
        )
        recs: dict[int, dict] = {}
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers=UA)
                with urllib.request.urlopen(req, timeout=180) as r:
                    _ = r.readline()
                    for raw in r:
                        parts = raw.decode("utf-8", "replace").strip().split(",")
                        if len(parts) < 7:
                            continue
                        ts_s = parts[1]
                        if ts_s[:10] not in needed_dates:
                            continue
                        t_dt = dt.datetime.strptime(ts_s, "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc)
                        ts_i = int(t_dt.timestamp())

                        def _pf(s: str) -> float | None:
                            if not s or s == "M":
                                return None
                            try:
                                return float(s)
                            except ValueError:
                                return None

                        tmpc = _pf(parts[2])
                        sknt = _pf(parts[3])
                        gust_kt = _pf(parts[4])
                        drct = _pf(parts[5])
                        wxc = parts[6]
                        ws = None if sknt is None else round(sknt * KNOT_TO_MPS, 3)
                        if gust_kt is not None:
                            wg = round(gust_kt * KNOT_TO_MPS, 3)
                        elif ws is not None:
                            # METAR reports gusts only when gust - ws >= 10 kt (5.14 m/s); use modest 1.35x factor
                            wg = round(min(ws + 5.14, max(ws, 1.35 * ws)), 3)
                        else:
                            wg = None
                        rain, snow = _parse_wxcode_precip(wxc, tmpc)
                        recs[ts_i] = {
                            "t2m": tmpc,
                            "ws": ws,
                            "wg": wg,
                            "wd": drct,
                            "rain": rain,
                            "snow": snow,
                        }
                break
            except Exception as e:
                print(f"  [retry {attempt+1}] {stn}: {e}", flush=True)
                time.sleep(5 * (attempt + 1))

        ts_sorted = sorted(recs.keys())
        out = {
            "line": line_id,
            "bearing_deg": base_wx["bearing_deg"],
            "utc_offset_h": base_wx["utc_offset_h"],
            "ordinary_date": base_wx["ordinary_date"],
            "historic": base_wx["historic"],
            "resolution_min": 30,
            "source": f"IEM ASOS/METAR {stn} (30-min)",
            "stations": {
                stn: {
                    "coords": coords,
                    "ts": ts_sorted,
                    "t2m": [recs[t]["t2m"] for t in ts_sorted],
                    "ws": [recs[t]["ws"] for t in ts_sorted],
                    "wg": [recs[t]["wg"] for t in ts_sorted],
                    "wd": [recs[t]["wd"] for t in ts_sorted],
                    "rain": [recs[t]["rain"] for t in ts_sorted],
                    "snow": [recs[t]["snow"] for t in ts_sorted],
                }
            },
        }
        out_path.write_text(json.dumps(out))
        print(f"[METAR] saved {out_path.name}: {len(ts_sorted)} rows ({out_path.stat().st_size/1024:.1f} KB)", flush=True)
        time.sleep(2.0)


def _dt_get_json(url: str, timeout: float = 40.0):
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=DT_HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8"))
        except Exception as e:
            print(f"  [DT retry {attempt+1}] {url}: {e}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Digitraffic fetch failed: {url}")


def fetch_digitraffic_cache() -> None:
    DT_CACHE.mkdir(parents=True, exist_ok=True)
    st_path = DT_CACHE / "stations.json.gz"
    if not st_path.exists():
        data = _dt_get_json("https://rata.digitraffic.fi/api/v1/metadata/stations", timeout=20.0)
        st_path.write_bytes(gzip.compress(json.dumps(data).encode("utf-8")))
        print(f"[DT] cached stations ({len(data)})", flush=True)

    hist = json.loads((PROJ / "historic_extreme_suite.json").read_text())
    dates = sorted({"2026-11-16"} | {h["date"] for h in hist})
    for d in dates:
        tp = DT_CACHE / f"trains_{d}.json.gz"
        cp = DT_CACHE / f"comps_{d}.json.gz"
        if not tp.exists():
            t_data = _dt_get_json(f"https://rata.digitraffic.fi/api/v1/trains/{d}", timeout=45.0)
            tp.write_bytes(gzip.compress(json.dumps(t_data).encode("utf-8")))
            print(f"[DT] cached trains {d} ({len(t_data)} trains, {tp.stat().st_size/1024:.0f} KB)", flush=True)
            time.sleep(0.3)
        if not cp.exists():
            try:
                c_data = _dt_get_json(f"https://rata.digitraffic.fi/api/v1/compositions/{d}", timeout=30.0)
            except Exception:
                c_data = []
            cp.write_bytes(gzip.compress(json.dumps(c_data).encode("utf-8")))
            print(f"[DT] cached comps {d} ({len(c_data) if isinstance(c_data, list) else 0})", flush=True)
            time.sleep(0.3)


if __name__ == "__main__":
    copy_existing_10min()
    fetch_metar_30min()
    fetch_digitraffic_cache()
    print("[ALL CACHES READY]", flush=True)
