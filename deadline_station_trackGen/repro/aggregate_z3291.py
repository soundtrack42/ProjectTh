#!/usr/bin/env python3
"""Aggregate all 3-seed z=3.291 (99.9% band) results across 7 real tracks + NREL ALTRIOS,
plus paired bootstrap CIs, weight sensitivity, shield activation, noreffilter ablation, and Rust audit.
Emits JSON + LaTeX fragments in results/paper_tex_parts_z3291/.
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import re
from pathlib import Path

import numpy as np

PROJ = Path("/home/giorge/Desktop/ProjectTh/deadline_station_trackGen")
Z3291_B = PROJ / "results/final_subhourly_z3291/bench4"
Z3291_AB = PROJ / "results/final_subhourly_z3291_ab/bench4"
NOREF_B = PROJ / "results/noreffilter_subhourly_z3291_ab/bench4"
BASE_B = PROJ / "results/final_subhourly/bench4"
REAL_D = PROJ / "data_real_lines"
OUT_JSON = PROJ / "results/paper_real7_altrios_z3291_agg.json"
OUT_TEX = PROJ / "results/paper_tex_parts_z3291"
OUT_TEX.mkdir(parents=True, exist_ok=True)

# Raw CSV method id -> Paper method id
RAW_TO_PAPER = {
    1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6,
    19: 7, 20: 8, 7: 9,
    8: 10, 9: 11, 10: 12, 11: 13, 12: 14, 13: 15, 14: 16, 15: 17, 16: 18, 17: 19, 18: 20,
}

PAPER_NAMES = {
    1: "Greedy Cosine + MPC",
    2: "ELECT-Cos (Unsh.)",
    3: "ELECT-Cos + Switch MPS",
    4: "ELECT-Cos + 1-Step DCBF",
    5: "ELECT-Cos + UCB-DMPS",
    6: "ELECT-Herm (Unsh.)",
    7: "ELECT-Herm + Switch MPS",
    8: "ELECT-Herm + 1-Step DCBF",
    9: "ELECT-Herm + UCB-DMPS",
    10: r"Bilbao (2025) \cite{bilbao2025}",
    11: r"Xiao (2023) \cite{xiao2023}",
    12: r"Zhong (2022) \cite{zhong2022}",
    13: r"CDQ (2025) \cite{chen2025cdq}",
    14: r"Shield SARSA (2023) \cite{zhao2023shieldsarsa}",
    15: r"EITOP (2025) \cite{huang2025eitop}",
    16: r"SRL-IETTO (2023) \cite{li2023srlietto}",
    17: r"SSA-DRL (2025) \cite{zhao2025ssadrl}",
    18: r"S-PPO (2024) \cite{cheng2024sppo}",
    19: r"ES-MEDRL (2024) \cite{wang2024esmedrl}",
    20: r"GA-DDPG (2025) \cite{tan2025}",
}

PAPER_SHORT_NAMES = {
    1: "Greedy Cosine + MPC",
    2: "ELECT-Cos (Unsh.)",
    3: "ELECT-Cos + Switch MPS",
    4: "ELECT-Cos + 1-Step DCBF",
    5: "ELECT-Cos + UCB-DMPS",
    6: "ELECT-Herm (Unsh.)",
    7: "ELECT-Herm + Switch MPS",
    8: "ELECT-Herm + 1-Step DCBF",
    9: "ELECT-Herm + UCB-DMPS",
    10: r"Bilbao (2025)~\cite{bilbao2025}",
    11: r"Xiao (2023)~\cite{xiao2023}",
    12: r"Zhong (2022)~\cite{zhong2022}",
    13: r"CDQ (2025)~\cite{chen2025cdq}",
    14: r"Shield SARSA (2023)~\cite{zhao2023shieldsarsa}",
    15: r"EITOP (2025)~\cite{huang2025eitop}",
    16: r"SRL-IETTO (2023)~\cite{li2023srlietto}",
    17: r"SSA-DRL (2025)~\cite{zhao2025ssadrl}",
    18: r"S-PPO (2024)~\cite{cheng2024sppo}",
    19: r"ES-MEDRL (2024)~\cite{wang2024esmedrl}",
    20: r"GA-DDPG (2025)~\cite{tan2025}",
}

SUITES = [
    ("FI", "Finland track", ["real_world_api_baseline", "real_world_api_extreme"],
     lambda i: Z3291_AB / "FI" / f"run{i}", lambda i: BASE_B / "FI" / f"run{i}"),
    ("CN", "Beijing Yizhuang", ["synthetic_baseline", "synthetic_extreme"],
     lambda i: Z3291_AB / "CN_Songjiazhuang_Yizhuang" / f"run{i}", lambda i: BASE_B / "CN_Songjiazhuang_Yizhuang" / f"run{i}"),
    ("SG", r"St.\,Gallen--Wil", ["synthetic_baseline", "synthetic_extreme"],
     lambda i: Z3291_AB / "CH_StGallen_Wil" / f"run{i}", lambda i: BASE_B / "CH_StGallen_Wil" / f"run{i}"),
    ("FB", "Fribourg--Bern", ["synthetic_baseline", "synthetic_extreme"],
     lambda i: Z3291_AB / "CH_Fribourg_Bern" / f"run{i}", lambda i: BASE_B / "CH_Fribourg_Bern" / f"run{i}"),
    ("SE", r"V\"aster\aa s--Kolb\"ack", ["synthetic_baseline", "synthetic_extreme"],
     lambda i: Z3291_AB / "SE_Vasteras_Kolback" / f"run{i}", lambda i: BASE_B / "SE_Vasteras_Kolback" / f"run{i}"),
    ("FR_MT", r"M\'ezidon--Trouville", ["synthetic_baseline", "synthetic_extreme"],
     lambda i: Z3291_AB / "FR_Mezidon_Trouville_gtfs" / f"run{i}", lambda i: Z3291_B / "FR_Mezidon_Trouville_gtfs" / f"run{i}"),
    ("FR_GC", "Gap--Chorges", ["synthetic_baseline", "synthetic_extreme"],
     lambda i: Z3291_AB / "FR_Gap_Chorges_gtfs" / f"run{i}", lambda i: Z3291_B / "FR_Gap_Chorges_gtfs" / f"run{i}"),
    ("US_AL", "ALTRIOS Taconite (sim-to-sim)", ["synthetic_baseline", "synthetic_extreme"],
     lambda i: REAL_D / "US_Taconite_altrios_z3p291_ab" / f"run{i}", lambda i: REAL_D / "US_Taconite_altrios" / f"run{i}"),
]
REAL7 = ["FI", "CN", "SG", "FB", "SE", "FR_MT", "FR_GC"]
TTO4 = ["CN", "SG", "FB", "SE"]
SNCF2 = ["FR_MT", "FR_GC"]


def read_run_rows(d: Path, files: list[str]) -> dict[int, list[dict]]:
    by_p = collections.defaultdict(list)
    for f in files:
        p = d / f"{f}_metrics.csv"
        with open(p) as fh:
            for r in csv.DictReader(fh):
                raw_m = int(r["method"].split(".")[0])
                pm = RAW_TO_PAPER[raw_m]
                by_p[pm].append(r)
    return by_p


def compute_run_stats(rs: list[dict]) -> dict:
    g = lambda k: np.array([float(r[k]) for r in rs], dtype=float)
    steps = float(g("n_micro_steps").sum())
    return {
        "T": float(g("abs_sched_err_s").mean()),
        "S": float(g("abs_stop_err_m").mean()),
        "Sm": float(g("step_smooth_cost").mean()),
        "E": float(g("spec_energy_wh_tkm").mean()),
        "L": float(g("multi_obj_score").mean()),
        "Lmed": float(np.median(g("multi_obj_score"))),
        "U": float(g("state_unsafe_phys_steps").mean()),
        "Us": float(g("state_unsafe_speed").mean()),
        "Ua": float(g("state_unsafe_accel").mean()),
        "Uj": float(g("state_unsafe_jerk").mean()),
        "Ud": float(g("state_unsafe_deadline").mean()),
        "EV": float(g("model_evals").sum() / max(1.0, steps)),
        "sh": float(g("shield_rate_pct").mean()),
        "n": len(rs),
        "legs": float(g("n_legs").sum()),
        "km": float(g("total_length_km").sum()),
        "steps": steps,
        "L_arr": [float(r["multi_obj_score"]) for r in rs],
        "scen_ids": [r["scenario_id"] for r in rs],
    }


def load_merged_suite(files, z_fn, b_fn):
    per_seed = []
    for i in (1, 2, 3):
        zr = read_run_rows(z_fn(i), files)
        br = read_run_rows(b_fn(i), files)
        merged = {}
        for pm in range(1, 21):
            # ELECT + Greedy + Bilbao (1..10) from z=3.291; literature baselines (11..20) from base 3-seed runs
            src = zr[pm] if pm <= 10 else br[pm]
            assert len(src) == 30, f"Expected 30 rows for pm={pm}, got {len(src)}"
            merged[pm] = compute_run_stats(src)
        per_seed.append(merged)
    agg = {}
    for pm in range(1, 21):
        keys = [k for k in per_seed[0][pm] if k not in ("L_arr", "scen_ids")]
        d = {k: float(np.mean([per_seed[s][pm][k] for s in range(3)])) for k in keys}
        d["sdL"] = float(np.std([per_seed[s][pm]["L"] for s in range(3)], ddof=1))
        all_L = [x for s in range(3) for x in per_seed[s][pm]["L_arr"]]
        d["Lmed_all"] = float(np.median(all_L))
        d["L_by_seed"] = [per_seed[s][pm]["L_arr"] for s in range(3)]
        agg[pm] = d
    return agg


def spearman_np(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den > 0 else 0.0


def paired_bootstrap_ci(prop_seeds, base_seeds, n_draws=20000, rng=None):
    # prop_seeds, base_seeds: shape (3, N)
    if rng is None:
        rng = np.random.default_rng(12345)
    P = np.asarray(prop_seeds, dtype=float)
    B = np.asarray(base_seeds, dtype=float)
    n_j = P.shape[1]
    lead = float(B.mean() - P.mean())
    diffs = np.empty(n_draws, dtype=float)
    for k in range(n_draws):
        j_idx = rng.integers(0, n_j, size=n_j)
        s_p = rng.integers(0, 3, size=3)
        s_b = rng.integers(0, 3, size=3)
        diffs[k] = B[s_b][:, j_idx].mean() - P[s_p][:, j_idx].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return lead, float(lo), float(hi), float((diffs <= 0).mean())


def parse_shield_log(log_path: Path):
    if not log_path.exists():
        return None
    txt = log_path.read_text(errors="replace")
    steps = 0
    km = 0.0
    rmse_w = 0.0
    p99_max = 0.0
    contain_min = 100.0
    t_spd = t_acc = t_jrk = t_ddl = 0
    c1 = c2 = c3 = 0
    r1 = r2 = r3 = 0.0
    diag_re = re.compile(
        r"HIERARCHICAL DIFFERENTIAL & CONTRACT SHIELD DIAGNOSTICS .*?\((\d+) SCENARIOS, ([0-9.]+) KM TOTAL, (\d+) STEPS\) \| "
        r"Emu-to-Real RMSE = ([0-9.]+) m/s \| Emp 99th-Pct = ([0-9.]+) m/s \| Physical Tube Containment: ([0-9.]+)%"
    )
    trig_re = re.compile(
        r"TOTAL CONTRACT INTERVENTIONS BY PROPERTY .*?Speed\(d=1\): (\d+) \| SmoothAccel\(d=2\): (\d+) \| Jerk\(d=3\): (\d+) \| Energy: \d+ \| DeadlineCone: (\d+)"
    )
    mix_re = re.compile(r"UCB RECOVERY CONTRACT MIX .*?C1\(Speed\): (\d+) \| C2\(Smooth/Jerk\): (\d+) \| C3\(Deadline\): (\d+)")
    rho_re = re.compile(r"PEAK DERIVATIVE PRESSURES .*?rho_1\(Vel\)=([0-9.]+) \| rho_2\(Acc\)=([0-9.]+) \| rho_3\(Jerk\)=([0-9.]+)")
    for m in diag_re.finditer(txt):
        st = int(m.group(3))
        steps += st
        km += float(m.group(2))
        rmse_w += st * (float(m.group(4)) ** 2)
        p99_max = max(p99_max, float(m.group(5)))
        contain_min = min(contain_min, float(m.group(6)))
    for m in trig_re.finditer(txt):
        t_spd += int(m.group(1))
        t_acc += int(m.group(2))
        t_jrk += int(m.group(3))
        t_ddl += int(m.group(4))
    for m in mix_re.finditer(txt):
        c1 += int(m.group(1))
        c2 += int(m.group(2))
        c3 += int(m.group(3))
    for m in rho_re.finditer(txt):
        r1 = max(r1, float(m.group(1)))
        r2 = max(r2, float(m.group(2)))
        r3 = max(r3, float(m.group(3)))
    if steps == 0:
        return None
    return {
        "steps": steps, "km": km, "rmse": float(np.sqrt(rmse_w / steps)), "p99": p99_max,
        "contain": contain_min, "t_spd": t_spd, "t_acc": t_acc, "t_jrk": t_jrk, "t_ddl": t_ddl,
        "c1": c1, "c2": c2, "c3": c3, "kept": max(0, (t_spd + t_acc + t_jrk + t_ddl) - (c1 + c2 + c3)),
        "r1": r1, "r2": r2, "r3": r3,
    }


def main():
    agg = {}
    for key, label, files, z_fn, b_fn in SUITES:
        agg[key] = load_merged_suite(files, z_fn, b_fn)

    # Family averages for the 7 real tracks (3 families: Finland, TTOBench mean, SNCF mean)
    def fam_avg(pm: int, metric: str):
        fi = agg["FI"][pm][metric]
        tto = float(np.mean([agg[k][pm][metric] for k in TTO4]))
        sncf = float(np.mean([agg[k][pm][metric] for k in SNCF2]))
        return fi, tto, sncf, float(np.mean([fi, tto, sncf]))

    # Paired bootstrap CIs (7 real suites + TTOBench + SNCF + Mean of 3 families)
    rng = np.random.default_rng(2026)
    ci_rows = []
    for key, label, *_ in SUITES:
        if key == "US_AL":
            continue
        best_p = min(range(2, 10), key=lambda m: agg[key][m]["L"])
        best_b = min(range(10, 21), key=lambda m: agg[key][m]["L"])
        lead, lo, hi, pval = paired_bootstrap_ci(agg[key][best_p]["L_by_seed"], agg[key][best_b]["L_by_seed"], rng=rng)
        ci_rows.append({"suite": key, "label": label, "n": 30, "prop": best_p, "base": best_b,
                        "lead": lead, "lo": lo, "hi": hi, "pval": pval})
    # TTOBench pooled (120)
    best_p_tto = min(range(2, 10), key=lambda m: np.mean([agg[k][m]["L"] for k in TTO4]))
    best_b_tto = min(range(10, 21), key=lambda m: np.mean([agg[k][m]["L"] for k in TTO4]))
    p_tto = [[x for k in TTO4 for x in agg[k][best_p_tto]["L_by_seed"][s]] for s in range(3)]
    b_tto = [[x for k in TTO4 for x in agg[k][best_b_tto]["L_by_seed"][s]] for s in range(3)]
    lead, lo, hi, pval = paired_bootstrap_ci(p_tto, b_tto, rng=rng)
    ci_rows.append({"suite": "TTO", "label": "TTOBench (4 lines)", "n": 120, "prop": best_p_tto, "base": best_b_tto,
                    "lead": lead, "lo": lo, "hi": hi, "pval": pval})
    # SNCF pooled (60)
    best_p_fr = min(range(2, 10), key=lambda m: np.mean([agg[k][m]["L"] for k in SNCF2]))
    best_b_fr = min(range(10, 21), key=lambda m: np.mean([agg[k][m]["L"] for k in SNCF2]))
    p_fr = [[x for k in SNCF2 for x in agg[k][best_p_fr]["L_by_seed"][s]] for s in range(3)]
    b_fr = [[x for k in SNCF2 for x in agg[k][best_b_fr]["L_by_seed"][s]] for s in range(3)]
    lead, lo, hi, pval = paired_bootstrap_ci(p_fr, b_fr, rng=rng)
    ci_rows.append({"suite": "SNCF", "label": "SNCF France (2 lines)", "n": 60, "prop": best_p_fr, "base": best_b_fr,
                    "lead": lead, "lo": lo, "hi": hi, "pval": pval})
    # Mean of 3 families (equal family weight via weighted bootstrap or pooled 210 — match previous script's 3-family mean!)
    best_p_all = min(range(2, 10), key=lambda m: fam_avg(m, "L")[3])
    best_b_all = min(range(10, 21), key=lambda m: fam_avg(m, "L")[3])
    # Equal family weighting: resample 30 journeys from FI, 120 from TTO, 60 from SNCF
    P_fi = np.asarray(agg["FI"][best_p_all]["L_by_seed"])
    B_fi = np.asarray(agg["FI"][best_b_all]["L_by_seed"])
    P_tt = np.asarray([[x for k in TTO4 for x in agg[k][best_p_all]["L_by_seed"][s]] for s in range(3)])
    B_tt = np.asarray([[x for k in TTO4 for x in agg[k][best_b_all]["L_by_seed"][s]] for s in range(3)])
    P_fr = np.asarray([[x for k in SNCF2 for x in agg[k][best_p_all]["L_by_seed"][s]] for s in range(3)])
    B_fr = np.asarray([[x for k in SNCF2 for x in agg[k][best_b_all]["L_by_seed"][s]] for s in range(3)])
    diffs = np.empty(20000)
    for k in range(20000):
        sp = rng.integers(0, 3, size=3); sb = rng.integers(0, 3, size=3)
        j1 = rng.integers(0, 30, size=30); j2 = rng.integers(0, 120, size=120); j3 = rng.integers(0, 60, size=60)
        d1 = B_fi[sb][:, j1].mean() - P_fi[sp][:, j1].mean()
        d2 = B_tt[sb][:, j2].mean() - P_tt[sp][:, j2].mean()
        d3 = B_fr[sb][:, j3].mean() - P_fr[sp][:, j3].mean()
        diffs[k] = (d1 + d2 + d3) / 3.0
    lead_all = float(fam_avg(best_b_all, "L")[3] - fam_avg(best_p_all, "L")[3])
    lo_all, hi_all = np.percentile(diffs, [2.5, 97.5])
    ci_rows.append({"suite": "MEAN", "label": "Mean (3 real-track families)", "n": 210, "prop": best_p_all, "base": best_b_all,
                    "lead": lead_all, "lo": float(lo_all), "hi": float(hi_all), "pval": float((diffs <= 0).mean())})

    # Weight sensitivity across 7 real tracks (methods 2..20)
    w_rows = []
    nom_w = np.array([1.0, 15.0, 2.0, 0.025])
    for key, label, *_ in SUITES:
        if key == "US_AL":
            continue
        M = np.array([[agg[key][m]["T"], agg[key][m]["S"], agg[key][m]["Sm"], agg[key][m]["E"]] for m in range(2, 21)])
        nom_s = M @ nom_w
        top8 = np.argsort(nom_s)[:8]
        tr = np.ptp(M[top8] * nom_w, axis=0)
        res_w = {"suite": key, "label": label, "tr": [float(x) for x in tr]}
        for tag, hi_f in [("4", 4.0), ("10", 10.0)]:
            facs = np.exp(rng.uniform(-np.log(hi_f), np.log(hi_f), size=(20000, 4)))
            scores = M @ (nom_w * facs).T  # (19, 20000)
            winners = np.argmin(scores, axis=0)  # 0..7 => methods 2..9
            prop_win = float((winners < 8).mean() * 100.0)
            rhos = [spearman_np(nom_s, scores[:, j]) for j in range(0, 20000, 20)]
            res_w[f"p{tag}"] = prop_win
            res_w[f"sp{tag}_mean"] = float(np.mean(rhos))
            res_w[f"sp{tag}_min"] = float(np.min(rhos))
        w_rows.append(res_w)

    # Noreffilter ablation across 7 real tracks
    noref_rows = {}
    for pm in (3, 4, 5, 7, 8, 9):
        with_L, no_L = [], []
        with_U, no_U = [], []
        with_J, no_J = [], []
        with_A, no_A = [], []
        for fam in (["FI"], TTO4, SNCF2):
            wl = nl = wu = nu = wj = nj = wa = na = 0.0
            for key in fam:
                files = [s[2] for s in SUITES if s[0] == key][0]
                bname = {"FI": "FI", "CN": "CN_Songjiazhuang_Yizhuang", "SG": "CH_StGallen_Wil",
                         "FB": "CH_Fribourg_Bern", "SE": "SE_Vasteras_Kolback",
                         "FR_MT": "FR_Mezidon_Trouville_gtfs", "FR_GC": "FR_Gap_Chorges_gtfs"}[key]
                nf_stats = []
                for i in (1, 2, 3):
                    rr = read_run_rows(NOREF_B / bname / f"run{i}", files)
                    nf_stats.append(compute_run_stats(rr[pm]))
                wl += agg[key][pm]["L"]; nl += np.mean([x["L"] for x in nf_stats])
                wu += agg[key][pm]["U"]; nu += np.mean([x["U"] for x in nf_stats])
                wj += agg[key][pm]["Uj"]; nj += np.mean([x["Uj"] for x in nf_stats])
                wa += agg[key][pm]["Ua"]; na += np.mean([x["Ua"] for x in nf_stats])
            k_n = len(fam)
            with_L.append(wl / k_n); no_L.append(nl / k_n)
            with_U.append(wu / k_n); no_U.append(nu / k_n)
            with_J.append(wj / k_n); no_J.append(nj / k_n)
            with_A.append(wa / k_n); no_A.append(na / k_n)
        noref_rows[pm] = {
            "L_w": float(np.mean(with_L)), "L_n": float(np.mean(no_L)),
            "U_w": float(np.mean(with_U)), "U_n": float(np.mean(no_U)),
            "J_w": float(np.mean(with_J)), "J_n": float(np.mean(no_J)),
            "A_w": float(np.mean(with_A)), "A_n": float(np.mean(no_A)),
        }

    # Shield activation logs (method 5 summed over 3 seeds)
    sh_rows = []
    log_dirs = {
        "FI": [Z3291_AB / "FI" / f"run{i}.log" for i in (1, 2, 3)],
        "CN": [Z3291_AB / "CN_Songjiazhuang_Yizhuang" / f"run{i}.log" for i in (1, 2, 3)],
        "SG": [Z3291_AB / "CH_StGallen_Wil" / f"run{i}.log" for i in (1, 2, 3)],
        "FB": [Z3291_AB / "CH_Fribourg_Bern" / f"run{i}.log" for i in (1, 2, 3)],
        "SE": [Z3291_AB / "SE_Vasteras_Kolback" / f"run{i}.log" for i in (1, 2, 3)],
        "FR_MT": [Z3291_AB / "FR_Mezidon_Trouville_gtfs" / f"run{i}.log" for i in (1, 2, 3)],
        "FR_GC": [Z3291_AB / "FR_Gap_Chorges_gtfs" / f"run{i}.log" for i in (1, 2, 3)],
        "US_AL": [REAL_D / "US_Taconite_altrios_z3p291_ab" / f"run{i}" / f"run{i}.log" for i in (1, 2, 3)],
    }
    for key, label, *_ in SUITES:
        parsed = [parse_shield_log(p) for p in log_dirs[key]]
        parsed = [x for x in parsed if x is not None]
        rates = []
        for i in (1, 2, 3):
            z_fn = [s[3] for s in SUITES if s[0] == key][0]
            files = [s[2] for s in SUITES if s[0] == key][0]
            rr = read_run_rows(z_fn(i), files)[5]
            rates.append(float(np.mean([float(r["shield_rate_pct"]) for r in rr])))
        if parsed:
            sh_rows.append({
                "suite": key, "label": label.replace(" (sim-to-sim)", ""),
                "n_logs": len(parsed),
                "steps": int(round(np.mean([x["steps"] for x in parsed]))),
                "km": float(np.mean([x["km"] for x in parsed])),
                "t_spd": sum(x["t_spd"] for x in parsed),
                "t_acc": sum(x["t_acc"] for x in parsed),
                "t_jrk": sum(x["t_jrk"] for x in parsed),
                "t_ddl": sum(x["t_ddl"] for x in parsed),
                "c1": sum(x["c1"] for x in parsed),
                "c2": sum(x["c2"] for x in parsed),
                "c3": sum(x["c3"] for x in parsed),
                "kept": sum(x["kept"] for x in parsed),
                "rate_mean": float(np.mean(rates)),
                "rate_min": float(np.min(rates)),
                "rate_max": float(np.max(rates)),
                "r1": max(x["r1"] for x in parsed),
                "r2": max(x["r2"] for x in parsed),
                "r3": max(x["r3"] for x in parsed),
                "rmse": float(np.mean([x["rmse"] for x in parsed])),
                "p99": max(x["p99"] for x in parsed),
                "contain": min(x["contain"] for x in parsed),
            })

    # Rust audit merge (3 seeds = 30 journeys/method)
    rust = {}
    for pm in range(1, 21):
        ok = tot = 0
        enets, pks = [], []
        for i in (1, 2, 3):
            src_dir = (REAL_D / "US_Taconite_altrios_z3p291_ab" / f"run{i}") if pm <= 10 else (REAL_D / "US_Taconite_altrios" / f"run{i}")
            rp = src_dir / "altrios_rust_audit.csv"
            if not rp.exists():
                continue
            with open(rp) as fh:
                for r in csv.DictReader(fh):
                    if not r["method"][0].isdigit():
                        continue
                    rm = int(r["method"].split(".")[0])
                    if RAW_TO_PAPER.get(rm) == pm:
                        tot += 1
                        if int(r["ok"]) == 1:
                            ok += 1
                            enets.append(float(r["elec_net_wh_tkm"]))
                            pks.append(float(r["peak_pwr_kw"]))
        rust[pm] = {
            "ok": ok, "tot": tot,
            "elec_net": float(np.mean(enets)) if enets else float("nan"),
            "peak_kw": float(np.mean(pks)) if pks else float("nan"),
        }

    # Win-rates vs Bilbao on ALTRIOS (90 runs)
    bilbao_L = np.asarray(agg["US_AL"][10]["L_by_seed"])
    win_vs_bilbao = {}
    for pm in (2, 3, 4, 5, 6, 7, 8, 9, 15, 17, 20):
        arr = np.asarray(agg["US_AL"][pm]["L_by_seed"])
        wins = int((arr < bilbao_L).sum())
        win_vs_bilbao[pm] = {"wins": wins, "pct": 100.0 * wins / 90.0}

    # Save JSON
    save_agg = {k: {str(pm): {kk: vv for kk, vv in v.items() if kk != "L_by_seed"} for pm, v in d.items()} for k, d in agg.items()}
    OUT_JSON.write_text(json.dumps({
        "agg": save_agg, "ci": ci_rows, "weights": w_rows,
        "noref": {str(k): v for k, v in noref_rows.items()},
        "shield_act": sh_rows, "rust": {str(k): v for k, v in rust.items()},
        "win_vs_bilbao": {str(k): v for k, v in win_vs_bilbao.items()},
    }, indent=2))

    # ---- PRINT SUMMARY ----
    print("=== 7 REAL TRACKS (z=3.291, 99.9%) ===")
    print(f"{'Method':32s} | {'FI L':>6s} {'U':>5s} | {'TTO L':>6s} {'U':>5s} | {'SNCF L':>6s} {'U':>5s} | {'MEAN L':>6s} {'U':>5s} {'Lt':>5s} | {'AL L':>7s} {'Med':>6s} {'U':>5s} {'Ov':>4s} {'Lt':>5s}")
    for pm in range(2, 21):
        fl, tl, sl, ml = fam_avg(pm, "L")
        fu, tu, su, mu = fam_avg(pm, "U")
        _, _, _, mlt = fam_avg(pm, "Ud")
        al = agg["US_AL"][pm]
        nm = PAPER_NAMES[pm].split(r"\cite")[0].strip()
        print(f"{pm:2d}. {nm:28s} | {fl:6.3f} {fu:5.2f} | {tl:6.3f} {tu:5.2f} | {sl:6.3f} {su:5.2f} | {ml:6.3f} {mu:5.2f} {mlt:5.2f} | {al['L']:7.3f} {al['Lmed_all']:6.3f} {al['U']:5.2f} {al['Us']:4.2f} {al['Ud']:5.2f}")

    print("\n=== PAIRED 95% CIs ===")
    for r in ci_rows:
        print(f"  {r['label']:28s}: m{r['prop']} vs m{r['base']} lead={r['lead']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] p={r['pval']:.4f}")

    print("\n=== WIN VS BILBAO ON ALTRIOS (90 runs) ===")
    for pm, w in win_vs_bilbao.items():
        print(f"  m{pm:2d}: {w['wins']}/90 ({w['pct']:.1f}%)")

    print("\n=== NOREFFILTER (z=3.291, 7 real tracks) ===")
    for pm, r in noref_rows.items():
        print(f"  m{pm:2d}: L {r['L_w']:.3f}->{r['L_n']:.3f} | U {r['U_w']:.2f}->{r['U_n']:.2f} | J {r['J_w']:.2f}->{r['J_n']:.2f} | A {r['A_w']:.2f}->{r['A_n']:.2f}")

    print("\n=== WEIGHT SENSITIVITY ===")
    for r in w_rows:
        print(f"  {r['label']:22s}: 4x={r['p4']:.1f}% ({r['sp4_mean']:.2f}/{r['sp4_min']:.2f}) | 10x={r['p10']:.1f}% ({r['sp10_mean']:.2f}/{r['sp10_min']:.2f})")

    print("\n=== SHIELD ACT (Method 5) ===")
    for r in sh_rows:
        print(f"  {r['label']:22s} ({r['n_logs']} logs): ddl={r['t_ddl']} C={r['c1']}/{r['c2']}/{r['c3']} kept={r['kept']} rate={r['rate_mean']:.2f}% ({r['rate_min']:.2f}-{r['rate_max']:.2f}) rmse={r['rmse']:.4f} p99={r['p99']:.4f} cont={r['contain']:.2f}%")

    # ---- EMIT LATEX FRAGMENTS ----
    # 1. Combined main table (7 real tracks + compact ALTRIOS) OR separate light ALTRIOS table
    def fmt_bold(val, best_val, fmt, tol=5e-4):
        s = fmt.format(val)
        return rf"\textbf{{{s}}}" if abs(val - best_val) <= tol else s

    # Main 7-real-track rows (Finland, TTOBench, SNCF, Mean)
    best_real = {}
    for col_i, metric in enumerate(("L", "U", "Ud")):
        for fam_i in range(4):
            vals = [fam_avg(pm, metric)[fam_i] for pm in range(2, 21)]
            best_real[(fam_i, metric)] = min(vals)

    # Also build combined 7-real + ALTRIOS table AND separate compact ALTRIOS table so we can pick cleanest
    al_best_L = min(agg["US_AL"][pm]["L"] for pm in range(2, 21))
    al_best_M = min(agg["US_AL"][pm]["Lmed_all"] for pm in range(2, 21))
    al_best_U = min(agg["US_AL"][pm]["U"] for pm in range(2, 21))
    al_best_Ov = min(agg["US_AL"][pm]["Us"] for pm in range(2, 21))
    al_best_Lt = min(agg["US_AL"][pm]["Ud"] for pm in range(2, 21))

    rows_combined = []
    rows_unified13 = []
    rows_real_only = []
    rows_al_light = []
    rows_al_full = []

    best_en = min(rust[pm]["elec_net"] for pm in range(2, 21))
    best_pk = min(rust[pm]["peak_kw"] for pm in range(2, 21))

    for pm in range(2, 21):
        fl, tl, sl, ml = fam_avg(pm, "L")
        fu, tu, su, mu = fam_avg(pm, "U")
        fd, td, sd, md = fam_avg(pm, "Ud")
        al = agg["US_AL"][pm]
        nm = f"{pm}. {PAPER_NAMES[pm]}"

        real_cells = [
            fmt_bold(fl, best_real[(0, "L")], "{:.3f}"), fmt_bold(fu, best_real[(0, "U")], "{:.2f}", 5e-3), fmt_bold(fd, best_real[(0, "Ud")], "{:.2f}", 5e-3),
            fmt_bold(tl, best_real[(1, "L")], "{:.3f}"), fmt_bold(tu, best_real[(1, "U")], "{:.2f}", 5e-3), fmt_bold(td, best_real[(1, "Ud")], "{:.2f}", 5e-3),
            fmt_bold(sl, best_real[(2, "L")], "{:.3f}"), fmt_bold(su, best_real[(2, "U")], "{:.2f}", 5e-3), fmt_bold(sd, best_real[(2, "Ud")], "{:.2f}", 5e-3),
            fmt_bold(ml, best_real[(3, "L")], "{:.3f}"), fmt_bold(mu, best_real[(3, "U")], "{:.2f}", 5e-3), fmt_bold(md, best_real[(3, "Ud")], "{:.2f}", 5e-3),
        ]
        real_compact_cells = [
            fmt_bold(fl, best_real[(0, "L")], "{:.3f}"), fmt_bold(fu, best_real[(0, "U")], "{:.2f}", 5e-3),
            fmt_bold(tl, best_real[(1, "L")], "{:.3f}"), fmt_bold(tu, best_real[(1, "U")], "{:.2f}", 5e-3),
            fmt_bold(sl, best_real[(2, "L")], "{:.3f}"), fmt_bold(su, best_real[(2, "U")], "{:.2f}", 5e-3),
            fmt_bold(ml, best_real[(3, "L")], "{:.3f}"), fmt_bold(mu, best_real[(3, "U")], "{:.2f}", 5e-3), fmt_bold(md, best_real[(3, "Ud")], "{:.2f}", 5e-3),
        ]
        al_light_cells = [
            fmt_bold(al["L"], al_best_L, "{:.3f}"),
            fmt_bold(al["Lmed_all"], al_best_M, "{:.3f}"),
            fmt_bold(al["U"], al_best_U, "{:.2f}", 5e-3),
            fmt_bold(al["Us"], al_best_Ov, "{:.2f}", 5e-3),
        ]
        rows_real_only.append(nm + " & " + " & ".join(real_cells) + r" \\")
        rows_combined.append(nm + " & " + " & ".join(real_cells + al_light_cells) + r" \\")
        rows_unified13.append(nm + " & " + " & ".join(real_compact_cells + al_light_cells) + r" \\")
        rows_al_light.append(nm + " & " + " & ".join(al_light_cells + [fmt_bold(al["Ud"], al_best_Lt, "{:.2f}", 5e-3)]) + r" \\")

        rinfo = rust[pm]
        L_sd = f"{fmt_bold(al['L'], al_best_L, '{:.3f}')}\\,{{\\scriptsize$\\pm$\\,{al['sdL']:.3f}}}"
        rows_al_full.append(
            f"{nm} & {L_sd} & {fmt_bold(al['Lmed_all'], al_best_M, '{:.3f}')} & "
            f"{fmt_bold(al['U'], al_best_U, '{:.2f}', 5e-3)} & {fmt_bold(al['Us'], al_best_Ov, '{:.2f}', 5e-3)} & "
            f"{fmt_bold(al['Ud'], al_best_Lt, '{:.2f}', 5e-3)} & {rinfo['ok']}/{rinfo['tot']} & "
            f"{fmt_bold(rinfo['elec_net'], best_en, '{:.2f}', 5e-3)} & {fmt_bold(rinfo['peak_kw'], best_pk, '{:.1f}', 5e-2)} \\\\"
        )
        if pm == 9:
            rows_real_only.append(r"\midrule")
            rows_combined.append(r"\midrule")
            rows_unified13.append(r"\midrule")
            rows_al_light.append(r"\midrule")
            rows_al_full.append(r"\midrule")

    (OUT_TEX / "tab_real_only_rows.tex").write_text("\n".join(rows_real_only))
    (OUT_TEX / "tab_combined_rows.tex").write_text("\n".join(rows_combined))
    (OUT_TEX / "tab_unified13_rows.tex").write_text("\n".join(rows_unified13))
    (OUT_TEX / "tab_al_light_rows.tex").write_text("\n".join(rows_al_light))
    (OUT_TEX / "tab_al_full_rows.tex").write_text("\n".join(rows_al_full))

    # Finland + SNCF appendix table rows
    fi_sncf_rows = []
    b_fs = {}
    for k in ("FI", "FR_MT", "FR_GC"):
        b_fs[(k, "L")] = min(agg[k][pm]["L"] for pm in range(2, 21))
        b_fs[(k, "U")] = min(agg[k][pm]["U"] for pm in range(2, 21))
    for pm in range(2, 21):
        nm = f"{pm}. {PAPER_NAMES[pm]}"
        cs = []
        for k in ("FI", "FR_MT", "FR_GC"):
            a = agg[k][pm]
            L = fmt_bold(a["L"], b_fs[(k, "L")], "{:.3f}") + f"\\,{{\\scriptsize$\\pm$\\,{a['sdL']:.3f}}}"
            U = fmt_bold(a["U"], b_fs[(k, "U")], "{:.2f}", 5e-3)
            cs += [L, U, f"{a['Ud']:.2f}"]
        fi_sncf_rows.append(nm + " & " + " & ".join(cs) + r" \\")
        if pm == 9:
            fi_sncf_rows.append(r"\midrule")
    (OUT_TEX / "tab_fi_sncf_rows.tex").write_text("\n".join(fi_sncf_rows))

    # TTOBench appendix table rows
    tto_rows = []
    b_tto = {}
    for k in TTO4:
        b_tto[(k, "L")] = min(agg[k][pm]["L"] for pm in range(2, 21))
        b_tto[(k, "U")] = min(agg[k][pm]["U"] for pm in range(2, 21))
    for pm in range(2, 21):
        nm = f"{pm}. {PAPER_NAMES[pm]}"
        cs = []
        for k in TTO4:
            a = agg[k][pm]
            L = fmt_bold(a["L"], b_tto[(k, "L")], "{:.3f}") + f"\\,{{\\scriptsize$\\pm$\\,{a['sdL']:.3f}}}"
            U = fmt_bold(a["U"], b_tto[(k, "U")], "{:.2f}", 5e-3)
            cs += [L, U, f"{a['Ud']:.2f}"]
        tto_rows.append(nm + " & " + " & ".join(cs) + r" \\")
        if pm == 9:
            tto_rows.append(r"\midrule")
    (OUT_TEX / "tab_tto_rows.tex").write_text("\n".join(tto_rows))

    # Per-method tables m1..m20
    pm_blocks = []
    for pm in range(1, 21):
        nm = f"{pm}. {PAPER_SHORT_NAMES[pm]}"
        lines = [
            r"\begin{table}[tbp]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{1.8pt}",
            rf"\caption{{Method {nm}: results on every real-track suite and on the ALTRIOS sim-to-sim benchmark.}}",
            rf"\label{{tab:m{pm}}}",
            r"\fitwidth{%",
            r"\begin{tabular}{lccccccccccc}",
            r"\toprule",
            r"\textbf{Suite} & \textbf{$|\text{Time}|$} & \textbf{$|\text{Stop}|$} & \textbf{Smooth} & \textbf{Energy} & \textbf{LossScore} & \textbf{Unsafe} & \textbf{Spd} & \textbf{Acc} & \textbf{Jrk} & \textbf{Late} & \textbf{Evals} \\",
            r"\midrule",
        ]
        for key, label, *_ in SUITES:
            if key == "US_AL":
                lines.append(r"\midrule")
            a = agg[key][pm]
            lines.append(
                f"{label} & {a['T']:.2f}\\,s & {a['S']:.3f}\\,m & {a['Sm']:.3f} & {a['E']:.2f} & "
                f"{a['L']:.3f} $\\pm$ {a['sdL']:.3f} & {a['U']:.2f} & {a['Us']:.1f} & {a['Ua']:.1f} & "
                f"{a['Uj']:.1f} & {a['Ud']:.1f} & {a['EV']:.1f} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
        pm_blocks.append("\n".join(lines))
    (OUT_TEX / "tab_per_method.tex").write_text("\n".join(pm_blocks))
    print(f"\nWrote JSON -> {OUT_JSON} and LaTeX fragments -> {OUT_TEX}")


if __name__ == "__main__":
    main()
