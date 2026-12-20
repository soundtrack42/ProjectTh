"""
Fetch and cache real 10-minute meteorological station observations for the ablation study:
  1. Finland (30 Digitraffic journeys, 84 legs): FMI Open Data WFS (CC BY 4.0, no API key),
     parameters: t2m (C), ws_10min (m/s), wg_10min (m/s), wd_10min (deg), ri_10min (mm/h).
  2. Switzerland (CH_StGallen_Wil, CH_Fribourg_Bern; 16 dates x 3-day windows):
     MeteoSwiss OGD SwissMetNet 10-min CSVs via data.geo.admin.ch (CC BY 4.0, no API key),
     parameters: tre200s0 (C), fkl010z0 (m/s), fkl010z1 (m/s gust), dkl010z0 (deg),
     rre150z0 (mm/10min -> *6 mm/h), htoauts0 (cm snow depth).

Writes compact JSON caches to data/wx_10min/ (leaving data/real_lines/weather/ untouched).
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import re
import time
import urllib.request
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
OUT_DIR = PROJ / "data" / "wx_10min"
LEGS_PATH = PROJ / "results" / "final_wx" / "wx_fmi_check" / "legs.json"
WX_DIR = PROJ / "data" / "real_lines" / "weather"

UA = {"User-Agent": "ELECT-research-10min-ablation/1.0"}

SWISS_STATIONS = {
    "CH_StGallen_Wil": ["stg", "tae"],   # St. Gallen (~1.8 km from start), Tänikon (~10.8 km from Wil)
    "CH_Fribourg_Bern": ["gra", "ber"],  # Grangeneuve/Fribourg (~4.5 km), Bern/Zollikofen (~4.9 km)
}


def _iso_utc(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:00Z")


def _http_get(url: str, timeout: int = 90) -> bytes:
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            print(f"  [retry {attempt+1}] {url[:90]}... -> {e}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}")


def fetch_fmi() -> None:
    out_path = OUT_DIR / "fmi_10min_full.json"
    if out_path.exists():
        print(f"[FMI] cache exists: {out_path}", flush=True)
        return
    legs_data = json.loads(LEGS_PATH.read_text())
    out: dict[str, dict] = {}
    row_re = re.compile(
        r"<gml:pos>([\d.\-]+) ([\d.\-]+)\s*</gml:pos>\s*</gml:Point>\s*</BsWfs:Location>\s*"
        r"<BsWfs:Time>([^<]+)</BsWfs:Time>\s*"
        r"<BsWfs:ParameterName>([^<]+)</BsWfs:ParameterName>\s*"
        r"<BsWfs:ParameterValue>([^<]+)</BsWfs:ParameterValue>"
    )
    params = "t2m,ws_10min,wg_10min,wd_10min,ri_10min"
    for s in legs_data:
        ep = str(s["ep"])
        lats = [x for l in s["legs"] for x in (l["lat_a"], l["lat_b"])]
        lons = [x for l in s["legs"] for x in (l["lon_a"], l["lon_b"])]
        t0 = math.floor(min(l["dep"] for l in s["legs"]) / 600) * 600 - 1200
        t1 = math.ceil(max(l["arr"] for l in s["legs"]) / 600) * 600 + 1200
        # Wider bbox so wind stations are always captured
        rows = []
        for pad_lon, pad_lat in ((0.45, 0.30), (0.90, 0.55)):
            url = (
                "https://opendata.fmi.fi/wfs?service=WFS&version=2.0.0&request=getFeature"
                "&storedquery_id=fmi::observations::weather::simple"
                f"&bbox={min(lons)-pad_lon:.3f},{min(lats)-pad_lat:.3f},{max(lons)+pad_lon:.3f},{max(lats)+pad_lat:.3f}"
                f"&starttime={_iso_utc(t0)}&endtime={_iso_utc(t1)}&timestep=10&parameters={params}"
            )
            txt = _http_get(url, timeout=90).decode("utf-8", "replace")
            rows = row_re.findall(txt)
            has_wind = any(p == "ws_10min" and v != "NaN" for _, _, _, p, v in rows)
            has_temp = any(p == "t2m" and v != "NaN" for _, _, _, p, v in rows)
            if has_wind and has_temp:
                break
            time.sleep(0.6)
        # Compact structure: station_key "lat,lon" -> param -> list of [ts_int, val_float]
        stations: dict[str, dict[str, list]] = {}
        for lat, lon, t_str, p, v in rows:
            if v == "NaN":
                continue
            sk = f"{float(lat):.4f},{float(lon):.4f}"
            ts = int(dt.datetime.fromisoformat(t_str.replace("Z", "+00:00")).timestamp())
            stations.setdefault(sk, {}).setdefault(p, []).append([ts, float(v)])
        out[ep] = {"date": s["date"], "stations": stations}
        n_w = sum(1 for st in stations.values() if "ws_10min" in st)
        n_g = sum(1 for st in stations.values() if "wg_10min" in st)
        print(f"[FMI] ep={int(ep):2d} {s['date']} stations={len(stations)} (wind={n_w}, gust={n_g})", flush=True)
        time.sleep(0.5)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out))
    print(f"[FMI] saved {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)


def _fetch_swiss_station_dates(stn: str, needed_dates: set[str]) -> tuple[list[float], dict[str, dict[int, dict]]]:
    """Stream MeteoSwiss OGD 10-min CSVs for `stn` and retain only rows on `needed_dates` (YYYY-MM-DD UTC)."""
    item = json.loads(_http_get(f"https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn/items/{stn}"))
    lon, lat = item["geometry"]["coordinates"][:2]
    years = {int(d[:4]) for d in needed_dates}
    urls = []
    assets = item["assets"]
    for y_lo, y_hi in ((2010, 2019), (2020, 2029)):
        if any(y_lo <= y <= y_hi for y in years):
            k = f"ogd-smn_{stn}_t_historical_{y_lo}-{y_hi}.csv"
            if k in assets:
                urls.append(assets[k]["href"])
    k_rec = f"ogd-smn_{stn}_t_recent.csv"
    if k_rec in assets and 2026 in years:
        urls.append(assets[k_rec]["href"])

    # needed_dates in MeteoSwiss DD.MM.YYYY prefix for ultra-fast line filtering
    ddmmyyyy_to_iso = {f"{d[8:10]}.{d[5:7]}.{d[0:4]}": d for d in needed_dates}
    prefixes = set(ddmmyyyy_to_iso.keys())
    records: dict[int, dict] = {}
    cols_wanted = ("tre200s0", "fkl010z0", "fkl010z1", "dkl010z0", "rre150z0", "htoauts0")

    def _f(val: str) -> float | None:
        if val == "" or val is None:
            return None
        try:
            return float(val)
        except ValueError:
            return None

    for url in urls:
        print(f"  [MeteoSwiss] streaming {url.rsplit('/', 1)[-1]} ...", flush=True)
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers=UA)
                with urllib.request.urlopen(req, timeout=180) as r:
                    text_stream = io.TextIOWrapper(r, encoding="utf-8", errors="replace")
                    header_line = text_stream.readline().strip()
                    cols = header_line.split(";")
                    idx_ts = cols.index("reference_timestamp")
                    idx_map = {c: cols.index(c) for c in cols_wanted if c in cols}
                    matched = 0
                    for line in text_stream:
                        # format: STG;01.01.2026 00:00;...
                        parts = line.split(";")
                        if len(parts) <= idx_ts:
                            continue
                        ts_s = parts[idx_ts]
                        day_key = ts_s[:10]
                        if day_key not in prefixes:
                            continue
                        t_dt = dt.datetime.strptime(ts_s, "%d.%m.%Y %H:%M").replace(tzinfo=dt.timezone.utc)
                        ts_int = int(t_dt.timestamp())
                        rec = {}
                        for c, ci in idx_map.items():
                            v = _f(parts[ci].strip())
                            if v is not None:
                                rec[c] = v
                        records[ts_int] = rec
                        matched += 1
                    print(f"    -> matched {matched} rows", flush=True)
                break
            except Exception as e:
                print(f"    [retry {attempt+1}] {e}", flush=True)
                time.sleep(4 * (attempt + 1))

    return [float(lat), float(lon)], records


def fetch_meteoswiss() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for line_id, stns in SWISS_STATIONS.items():
        out_path = OUT_DIR / f"{line_id}_10min.json"
        if out_path.exists():
            print(f"[MeteoSwiss] cache exists: {out_path}", flush=True)
            continue
        base_wx = json.loads((WX_DIR / f"{line_id}.json").read_text())
        center_days = sorted({base_wx["ordinary_date"]} | {h["date"] for h in base_wx["historic"]})
        needed_dates: set[str] = set()
        for d in center_days:
            dd = dt.date.fromisoformat(d)
            for off in (-1, 0, 1):
                needed_dates.add((dd + dt.timedelta(days=off)).isoformat())
        print(f"[MeteoSwiss] {line_id}: {len(center_days)} benchmark days -> {len(needed_dates)} calendar days", flush=True)
        st_data = {}
        for stn in stns:
            coords, recs = _fetch_swiss_station_dates(stn, needed_dates)
            # Store sorted [ts, t, ws, wg, wd, precip_mm10]
            ts_sorted = sorted(recs.keys())
            st_data[stn] = {
                "coords": coords,
                "ts": ts_sorted,
                "t2m": [recs[t].get("tre200s0") for t in ts_sorted],
                "ws": [recs[t].get("fkl010z0") for t in ts_sorted],
                "wg": [recs[t].get("fkl010z1") for t in ts_sorted],
                "wd": [recs[t].get("dkl010z0") for t in ts_sorted],
                "r10": [recs[t].get("rre150z0") for t in ts_sorted],
            }
            print(f"  [MeteoSwiss] {stn}: {len(ts_sorted)} total 10-min rows", flush=True)
        out = {
            "line": line_id,
            "bearing_deg": base_wx["bearing_deg"],
            "utc_offset_h": base_wx["utc_offset_h"],
            "ordinary_date": base_wx["ordinary_date"],
            "historic": base_wx["historic"],
            "stations": st_data,
            "source": "MeteoSwiss OGD SwissMetNet (10-min)",
        }
        out_path.write_text(json.dumps(out))
        print(f"[MeteoSwiss] saved {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    fetch_fmi()
    fetch_meteoswiss()
