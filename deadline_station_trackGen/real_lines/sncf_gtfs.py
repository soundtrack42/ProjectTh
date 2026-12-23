"""
Real SNCF TER / Intercites GTFS timetable extractor & real-world scenario builder for the
French SNCF Reseau corridors (`FR_Mezidon_Trouville` line 379000, `FR_Gap_Chorges` line 915000).

Combines three 100% real open datasets:
  1. Surveyed track geometry (gradients, speed limits, polyline curves, station PKs) from SNCF Reseau Open Data.
  2. Real passenger train timetables (station stops, departure/arrival times, dwells, train IDs) from
     SNCF Open Data GTFS (`Export_OpenData_SNCF_GTFS_NewTripId.zip`, Licence Ouverte 2.0).
  3. Measured historical weather from Open-Meteo ERA5 (ordinary day + 15 historic extreme days, 2017-2026).

Usage (from deadline_station_trackGen/):
    python real_lines/sncf_gtfs.py --install
    python real_lines/sncf_gtfs.py --summary --line FR_Mezidon_Trouville
    python real_lines/sncf_gtfs.py --summary --line FR_Gap_Chorges
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import io
import json
import math
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(PROJ.parent / "core"))

import finland_lines as fl             # noqa: E402
import line_weather as lw              # noqa: E402
import real_world_rail_weather as RW   # noqa: E402
import sncf_lines as sl                # noqa: E402
import vaquero_line as vq              # noqa: E402
from railroad_corridor import (        # noqa: E402
    RailroadCorridor,
    apply_tail_clearance,
    tail_clearance_time_s,
    train_size_config,
)

GTFS_URL = "https://eu.ftp.opendatasoft.com/sncf/plandata/Export_OpenData_SNCF_GTFS_NewTripId.zip"
GTFS_ZIP = sl.RAW_DIR / "sncf_gtfs.zip"
GTFS_REF = "SNCF Open Data GTFS (Export_OpenData_SNCF_GTFS_NewTripId.zip, Licence Ouverte 2.0)"

# Exact station GTFS stop_name -> position in metres relative to the line's surveyed pk_start_m
LINE_STOPS = {
    "FR_Mezidon_Trouville": {
        "Dives - Cabourg": 0.0,                        # PK 27+900 (surveyed corridor start, 173 m E of buffer)
        "Dives-sur-Mer Port-Guillaume": 532.0,         # PK 28+432
        "Houlgate": 2671.0,                            # PK 30+571
        "Villers-sur-Mer": 11891.0,                    # PK 39+791
        "Blonville-sur-Mer - Benerville": 14477.0,     # PK 42+377
        "Trouville - Deauville": 21462.0,              # PK 49+362
    },
    "FR_Gap_Chorges": {
        "Gap": 0.0,                                    # PK 267+060 (surveyed gradient start)
        "Chorges": 14960.0,                            # PK 282+020 (surveyed gradient end)
    },
}


def _to_sec(hms: str) -> int:
    h, m, s = map(int, hms.split(":"))
    return h * 3600 + m * 60 + s


def trips_cache_path(line_id: str) -> Path:
    return sl.RAW_DIR / f"{line_id}_gtfs_trips.json"


def install_gtfs(force: bool = False) -> None:
    sl.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if force or not GTFS_ZIP.exists():
        print(f"[sncf_gtfs] downloading {GTFS_URL}...", flush=True)
        req = urllib.request.Request(GTFS_URL, headers={"User-Agent": "elect-sncf-gtfs/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            GTFS_ZIP.write_bytes(resp.read())
    if not force and all(trips_cache_path(lid).exists() for lid in LINE_STOPS):
        return

    zf = zipfile.ZipFile(GTFS_ZIP)
    stops = {}
    with io.TextIOWrapper(zf.open("stops.txt"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            stops[r["stop_id"]] = r["stop_name"]
    trips_meta = {}
    with io.TextIOWrapper(zf.open("trips.txt"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            trips_meta[r["trip_id"]] = (r.get("trip_headsign", "").strip(), r.get("trip_short_name", "").strip())

    # Collect stop_times for every line in one streaming pass
    all_names = {nm for m in LINE_STOPS.values() for nm in m}
    by_line = {lid: collections.defaultdict(list) for lid in LINE_STOPS}
    with io.TextIOWrapper(zf.open("stop_times.txt"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            nm = stops.get(r["stop_id"])
            if nm not in all_names:
                continue
            for lid, smap in LINE_STOPS.items():
                if nm in smap:
                    by_line[lid][r["trip_id"]].append((
                        int(r["stop_sequence"]), nm,
                        _to_sec(r["arrival_time"]), _to_sec(r["departure_time"]),
                        r["arrival_time"], r["departure_time"],
                    ))

    for lid, smap in LINE_STOPS.items():
        seen = set()
        extracted = []
        for tid, seq in by_line[lid].items():
            seq.sort()
            if len(seq) < 2:
                continue
            # Require distinct consecutive stops along the corridor
            if any(a[1] == b[1] for a, b in zip(seq, seq[1:])):
                continue
            # Dedup identical timetable patterns (same stops + arrival/departure times)
            sig = tuple((x[1], x[4], x[5]) for x in seq)
            if sig in seen:
                continue
            seen.add(sig)
            head, short = trips_meta.get(tid, ("", ""))
            train_no = head or short or tid[:8]
            dirn = +1 if smap[seq[-1][1]] > smap[seq[0][1]] else -1
            legs = []
            for idx, (a, b) in enumerate(zip(seq, seq[1:])):
                pos_a, pos_b = smap[a[1]], smap[b[1]]
                run_s = max(30, b[2] - a[3])
                dwell_s = max(0, b[3] - b[2]) if idx < len(seq) - 2 else 0
                legs.append({
                    "from_station": a[1],
                    "to_station": b[1],
                    "pk_a_m": pos_a,
                    "pk_b_m": pos_b,
                    "length_m": abs(pos_b - pos_a),
                    "dirn": +1 if pos_b > pos_a else -1,
                    "dep_hms": a[5],
                    "arr_hms": b[4],
                    "dep_s": a[3],
                    "arr_s": b[2],
                    "gtfs_run_s": run_s,
                    "gtfs_dwell_s": dwell_s,
                })
            extracted.append({
                "trip_id": tid,
                "train_number": train_no,
                "dirn": dirn,
                "dep_hms": seq[0][5],
                "arr_hms": seq[-1][4],
                "dep_s": seq[0][3],
                "n_legs": len(legs),
                "legs": legs,
            })
        extracted.sort(key=lambda x: (x["dep_s"], x["train_number"]))
        # Order so eastbound and westbound trips interleave cleanly across the day
        east = [t for t in extracted if t["dirn"] > 0]
        west = [t for t in extracted if t["dirn"] < 0]
        interleaved = []
        for k in range(max(len(east), len(west))):
            if k < len(east):
                interleaved.append(east[k])
            if k < len(west):
                interleaved.append(west[k])
        trips_cache_path(lid).write_text(json.dumps({
            "line_id": lid, "source": GTFS_REF, "n_trips": len(interleaved), "trips": interleaved,
        }, ensure_ascii=False, indent=2))
        print(f"[sncf_gtfs] {lid}: extracted {len(interleaved)} real GTFS trips ({len(east)} E / {len(west)} W)", flush=True)


def load_gtfs_trips(line_id: str) -> list[dict]:
    p = trips_cache_path(line_id)
    if not p.exists():
        install_gtfs()
    return json.loads(p.read_text())["trips"]


def _get_directional_leg_line(line: vq.VaqueroLine, pk_a: float, pk_b: float, key: str) -> fl.ArrayLine:
    if key in vq._LINE_CACHE:
        return vq._LINE_CACHE[key]
    i0 = max(0, min(line.n - 1, int(round(min(pk_a, pk_b)))))
    i1 = max(0, min(line.n - 1, int(round(max(pk_a, pk_b)))))
    if pk_b >= pk_a:
        gr = line.grade_permille[i0:i1 + 1].copy()
        ra = line.radius_m[i0:i1 + 1].copy()
        vm = line.vmax_mps[i0:i1 + 1].copy()
    else:
        gr = -line.grade_permille[i0:i1 + 1][::-1].copy()
        ra = -line.radius_m[i0:i1 + 1][::-1].copy()
        vm = line.vmax_mps[i0:i1 + 1][::-1].copy()
    # Pad 600 m tail buffer (same convention as finland_lines.py) so braking/tail lookups never clip
    pad = 600
    gr = np.pad(gr, (0, pad), mode="edge")
    ra = np.pad(ra, (0, pad), mode="edge")
    vm = np.pad(vm, (0, pad), mode="edge")
    al = fl.ArrayLine(gr, ra, vm, f"{line.line_id} ({'E' if pk_b >= pk_a else 'W'}) | {line.source}")
    vq._LINE_CACHE[key] = al
    return al


def make_sncf_gtfs_scenario_generator(line_id: str, v_cap: float = vq.DEFAULT_V_CAP_MPS):
    """Returns a drop-in replacement for `generate_multi_station_scenario` backed 100% by:
       - Real SNCF Open Data GTFS timetables (real stations, stop sequences, running times, dwells, train IDs)
       - Real SNCF Reseau surveyed track geometry (grades, curves, speed limits, directional reversal)
       - Real Open-Meteo ERA5 historical weather (ordinary day + 15 historic extreme days, 2017-2026)
    """
    sl._register_weather_lines()
    line = sl.use_line(line_id)
    wx = lw.load(line_id)
    if wx is None:
        raise FileNotFoundError(f"Weather cache missing for {line_id}: run `python real_lines/sncf_lines.py --install`")
    trips = load_gtfs_trips(line_id)
    if not trips:
        raise RuntimeError(f"No GTFS trips extracted for {line_id}")

    # For lines with many daily trips (e.g. Gap-Chorges), prefer slower/verbatim-feasible TER/Intercites
    # trips first, interleaved E/W, while still spanning all 30 distinct daily departures.
    if len(trips) > 30:
        east = sorted([t for t in trips if t["dirn"] > 0], key=lambda t: (-t["legs"][0]["gtfs_run_s"], t["dep_s"]))
        west = sorted([t for t in trips if t["dirn"] < 0], key=lambda t: (-t["legs"][0]["gtfs_run_s"], t["dep_s"]))
        ordered = []
        for k in range(max(len(east), len(west))):
            if k < len(east):
                ordered.append(east[k])
            if k < len(west):
                ordered.append(west[k])
        trips = ordered[:30]

    def gen(seed: int, n_legs: int | None = None, wind_mode: str = "mixed",
            allow_infeasible_breaks: bool = True, extreme_noise: bool = False,
            n_cars: float | None = None) -> dict:
        rng = np.random.default_rng(int(seed))
        ep = max(0, (int(seed) - 9000) // 29)
        extreme = bool(extreme_noise)
        trip = trips[ep % len(trips)]

        n_cars_eff, train_len_m, length_fx = train_size_config(n_cars)
        s_car = n_cars_eff / 4.0
        tare_mass_kg = 72000.0 * s_car

        # Departure date & UTC timestamp:
        #   - Ordinary day: real GTFS departure hour on ordinary_date (converted from France UTC+1 to UTC)
        #   - Historic extreme day: historic extreme date at that event's measured peak weather hour
        if extreme:
            h_ev = wx["historic"][((ep - 1) // 2) % len(wx["historic"])]
            wx_day = h_ev["date"]
            t_dep_utc = dt.datetime.fromisoformat(wx_day) + dt.timedelta(hours=int(h_ev["peak_hour_utc"]))
        else:
            wx_day = wx["ordinary_date"]
            dep_local_s = int(trip["dep_s"]) % 86400
            dep_utc_s = dep_local_s - int(wx["utc_offset_h"]) * 3600
            t_dep_utc = dt.datetime.fromisoformat(wx_day) + dt.timedelta(seconds=dep_utc_s)

        dep_hour_local = (int(trip["dep_s"]) // 3600) % 24
        is_rush = (6 <= dep_hour_local <= 9) or (16 <= dep_hour_local <= 19)
        curr_passengers = int(rng.integers(140, 235) if is_rush else rng.integers(80, 165))

        t_clock = 0.0
        cum_x_m = 0.0
        legs = []
        n_verbatim_gtfs = 0

        for idx, gl in enumerate(trip["legs"]):
            L = float(gl["length_m"])
            dirn = int(gl["dirn"])
            pk_a, pk_b = float(gl["pk_a_m"]), float(gl["pk_b_m"])
            leg_key = f"sncf_gtfs:{line_id}:{int(pk_a)}:{int(pk_b)}"
            leg_line = _get_directional_leg_line(line, pk_a, pk_b, leg_key)
            zones = leg_line.capped_zones(0.0, L, v_cap)
            if length_fx:
                zones = apply_tail_clearance(zones, train_len_m)

            # Passenger load & ticket prior
            if idx == 0:
                n_leave, n_join = 0, curr_passengers
            else:
                n_leave = int(rng.integers(15, max(20, min(80, curr_passengers - 15))))
                n_join = int(rng.integers(25, 110 if is_rush else 80))
                curr_passengers = int(np.clip(curr_passengers - n_leave + n_join, 35, 360))
            missed = int(rng.binomial(curr_passengers, 0.11 if extreme else 0.06))
            untracked = int(rng.poisson(24.0 if extreme else 13.0))
            curr_tickets = int(np.clip(curr_passengers + missed - untracked, 30, 360))
            avg_w = float(rng.normal(77.5, 5.5 if extreme else 4.0))
            pax_phys = int(round(curr_passengers * s_car))
            tkt_phys = int(round(curr_tickets * s_car))
            leg_mass_kg = float(np.clip(tare_mass_kg + pax_phys * avg_w, 76000.0 * s_car, 94000.0 * s_car))
            tkt_mass_kg = float(np.clip(tare_mass_kg + tkt_phys * 75.0, 74500.0 * s_car, 96000.0 * s_car))

            # Measured ERA5 weather at leg midpoint & actual leg timestamp; flip bearing for Westbound
            pk_mid_frac = (0.5 * (pk_a + pk_b)) / max(1.0, float(line.pk_end))
            t_leg_utc = t_dep_utc + dt.timedelta(seconds=t_clock)
            raw_wx = lw.leg_weather(wx, wx_day, t_leg_utc, pk_mid_frac)
            w_eff, wx_name, mu_adh, drag_mult, is_harsh = RW.apply_harsh_weather_stress_noise(
                raw_wx, "historic" if extreme else "raw", idx, ep, np.random.default_rng(int(seed) * 7 + idx)
            )
            leg_bearing = float(wx["bearing_deg"]) if dirn > 0 else float((wx["bearing_deg"] + 180.0) % 360.0)

            # Physical minimum running time on the exact surveyed directional track
            tmp_cor = RailroadCorridor(
                route_name="tmp", station_x_m=L, start_time_s=0.0, deadline_s=float(gl["gtfs_run_s"]),
                mass_kg=leg_mass_kg, ticket_estimated_mass_kg=tkt_mass_kg,
                adhesion_mu_factor=float(mu_adh), temp_celsius=float(w_eff["temp_c"]),
                speed_zones=zones, n_cars=n_cars_eff, train_length_m=train_len_m,
            )
            tmp_cor.real_track_pk0 = 0.0
            tmp_cor.real_track_service = leg_key
            ph_real = vq._leg_physics(tmp_cor)
            vq.attach_real_track(ph_real, tmp_cor)
            t_min_real = vq.min_running_time_s(tmp_cor, ph_real)

            raw_gtfs_s = float(gl["gtfs_run_s"])
            est_dur_s = max(t_min_real + 240.0, raw_gtfs_s + 200.0)
            w_prof, w_desc, w_meta, anem_sig = RW.build_directional_wind_acceleration_profile(
                est_dur_s, dt=0.50, track_bearing_deg=leg_bearing, weather_dict=w_eff,
                seed=int(seed) * 31 + idx, regime_drag_mult=drag_mult, is_harsh=is_harsh, car_scale=s_car,
            )

            # Feasibility margin (identical principle to Finland real-timetable protocol):
            # Keep raw GTFS duration VERBATIM whenever physically feasible at v_cap=17.5 m/s;
            # bump minimally only when a faster TER schedule exceeds our 17.5 m/s train's physics.
            mean_head = max(0.0, -float(np.mean(w_prof[: max(10, int(t_min_real * 2.0))])))
            eff_min = (
                t_min_real
                + mean_head * 22.0
                + max(0.0, (leg_mass_kg / s_car - 85000.0) / 2200.0)
                + tail_clearance_time_s(zones, train_len_m)
                + max(0.0, (0.90 - float(mu_adh)) * 38.0)
            )
            min_slack = 14.0 if L < 1000.0 else (18.0 if extreme else 20.0)
            if raw_gtfs_s >= eff_min + min_slack:
                leg_budget_s = float(np.round(raw_gtfs_s * 2.0) / 2.0)
                n_verbatim_gtfs += 1
                d_shift = 0.0
            else:
                slack_extra = float(rng.uniform(16.0, 26.0) if extreme else rng.uniform(18.0, 30.0))
                if L < 1000.0:
                    slack_extra = float(rng.uniform(14.0, 20.0))
                leg_budget_s = float(np.round((eff_min + slack_extra) * 2.0) / 2.0)
                d_shift = leg_budget_s - raw_gtfs_s

            leg_deadline_s = t_clock + leg_budget_s
            dwell_s = float(gl["gtfs_dwell_s"]) if idx < len(trip["legs"]) - 1 else 0.0
            n_need = int(math.ceil((leg_budget_s + 200.0) / 0.5)) + 40
            if len(w_prof) < n_need:
                w_prof = np.pad(w_prof, (0, n_need - len(w_prof)), mode="edge")
                anem_sig = np.pad(anem_sig, (0, n_need - len(anem_sig)), mode="edge")

            rng_sens = np.random.default_rng(int(seed) * 7919 + 101 + idx)
            st_wind = float(w_prof[0] + anem_sig[0] * rng_sens.normal(0.0, 1.0))
            speed_noise_std = 0.0025 if extreme else 0.0
            unmodeled_drag = float(rng.uniform(1.03, 1.08)) if extreme else 1.0

            corridor = RailroadCorridor(
                route_name=(
                    f"SNCF TER #{trip['train_number']} Leg {idx + 1} "
                    f"({gl['from_station']} -> {gl['to_station']}, GTFS {gl['dep_hms'][:5]}-{gl['arr_hms'][:5]})"
                ),
                station_x_m=L,
                start_time_s=t_clock,
                deadline_s=leg_deadline_s,
                mass_kg=leg_mass_kg,
                ticket_estimated_mass_kg=tkt_mass_kg,
                passengers=pax_phys,
                sold_tickets=tkt_phys,
                max_capacity=int(round(360 * s_car)),
                weather_condition=wx_name,
                adhesion_mu_factor=float(mu_adh),
                temp_celsius=float(w_eff["temp_c"]),
                station_wind_sensor_mps2=st_wind,
                is_infeasible_challenge=False,
                speed_sensor_noise_mps=speed_noise_std,
                unmodeled_drag_factor=unmodeled_drag,
                sensor_noise_seed=int(seed * 101 + idx * 17),
                anemometer_sigma_mps2=anem_sig,
                is_extreme_scenario=extreme,
                speed_zones=zones,
                n_cars=n_cars_eff,
                train_length_m=train_len_m,
            )
            corridor.real_track_pk0 = 0.0
            corridor.real_track_service = leg_key

            rr = np.abs(leg_line.radius_m[:int(L) + 1])
            cum_x_m += L
            legs.append({
                "leg_idx": idx + 1,
                "station_name": gl["to_station"],
                "corridor": corridor,
                "leg_length_m": L,
                "cum_station_x_m": cum_x_m,
                "t_start": t_clock,
                "deadline_s": leg_deadline_s,
                "budget_s": leg_budget_s,
                "gtfs_raw_s": raw_gtfs_s,
                "deadline_shift_s": d_shift,
                "dwell_s": dwell_s,
                "passengers": pax_phys,
                "sold_tickets": tkt_phys,
                "n_join": n_join,
                "n_leave": n_leave,
                "mass_kg": leg_mass_kg,
                "ticket_mass_kg": tkt_mass_kg,
                "weather": wx_name,
                "adhesion_mu": float(mu_adh),
                "temp_c": float(w_eff["temp_c"]),
                "is_infeasible": False,
                "is_harsh_injected": extreme,
                "speed_sensor_noise_mps": speed_noise_std,
                "unmodeled_drag_factor": unmodeled_drag,
                "wind_profile": w_prof,
                "wind_desc": w_desc,
                "event_meta": w_meta,
                "pk_start_m": pk_a,
                "pk_end_m": pk_b,
                "grade_min_permille": float(leg_line.grade_permille[:int(L) + 1].min()),
                "grade_max_permille": float(leg_line.grade_permille[:int(L) + 1].max()),
                "min_radius_m": float(rr[rr < vq.STRAIGHT_R_M].min()) if np.any(rr < vq.STRAIGHT_R_M) else float("inf"),
                "v_limit_min_mps": float(min(z.v_limit_mps for z in zones)),
                "wx_line_id": line_id,
                "wx_day": wx_day,
                "wx_pk_frac": (pk_a / max(1.0, float(line.pk_end)), pk_b / max(1.0, float(line.pk_end))),
                "real_weather_raw": raw_wx,
                "weather_effective": w_eff,
                "weather_date_utc": t_leg_utc.isoformat(),
                "track_bearing_deg": leg_bearing,
            })
            t_clock = leg_deadline_s + dwell_s

        return {
            "scenario_id": int(seed),
            "train_number": trip["train_number"],
            "date_str": wx_day,
            "data_source": f"SNCF GTFS + SNCF Reseau + Open-Meteo ERA5 ({line_id})",
            "n_legs": len(legs),
            "legs_dropped": 0,
            "total_length_m": cum_x_m,
            "total_scheduled_time_s": legs[-1]["deadline_s"] - legs[0]["t_start"],
            "has_infeasible_leg": False,
            "is_weather_disturbed": True,
            "is_harsh_injected": extreme,
            "is_extreme_scenario": extreme,
            "n_verbatim_gtfs_legs": n_verbatim_gtfs,
            "track_source": f"{line.source} | {GTFS_REF}",
            "track_v_cap_mps": v_cap,
            "legs": legs,
        }

    return gen


def summary(line_id: str, eval_runs: int = 30, v_cap: float = vq.DEFAULT_V_CAP_MPS) -> None:
    gen = make_sncf_gtfs_scenario_generator(line_id, v_cap=v_cap)
    tot_legs = verb = 0
    tot_km = 0.0
    shifts = []
    for ep in range(eval_runs):
        sc = gen(9000 + ep * 29, extreme_noise=(ep % 2 == 1))
        tot_legs += sc["n_legs"]
        verb += sc["n_verbatim_gtfs_legs"]
        tot_km += sc["total_length_m"] / 1000.0
        for l in sc["legs"]:
            shifts.append(l["deadline_shift_s"])
        if ep < 6:
            print(f"  ep {ep:>2} ({'EXT' if sc['is_extreme_scenario'] else 'ORD'} {sc['date_str']}): "
                  f"TER #{sc['train_number']:>6s} | {sc['n_legs']} legs ({sc['n_verbatim_gtfs_legs']} verbatim GTFS) | "
                  f"{sc['total_length_m']/1000:5.2f} km | {sc['total_scheduled_time_s']/60:4.1f} min")
    s = np.array(shifts)
    print(f"[sncf_gtfs] {line_id}: {eval_runs} journeys, {tot_legs} real legs ({verb}/{tot_legs} = {100*verb/tot_legs:.1f}% verbatim GTFS), "
          f"{tot_km:.1f} km total | shift mean {s.mean():+.1f}s (max {s.max():+.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--line", default="FR_Mezidon_Trouville")
    ap.add_argument("--eval-runs", type=int, default=30)
    ap.add_argument("--v-cap", type=float, default=vq.DEFAULT_V_CAP_MPS)
    a = ap.parse_args()
    if a.install:
        install_gtfs(force=a.force)
    if a.summary:
        summary(a.line, a.eval_runs, a.v_cap)


if __name__ == "__main__":
    main()
