"""Report tables from the benchmark in results/: main LossScore/Unsafe table (real suites) and one appendix table per method.
Run 1 = quiet re-run (seed pair 1, <= 6 runs on separate cores) when present, runs 2-3 from the full benchmark."""
import csv, collections, json, os, sys
import numpy as np
import os as _os
R = _os.environ.get("ELECT_RESULTS", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "results"))
B, Q = os.environ.get("BENCH", R + "/bench4"), R + "/none"
SYN = ["synthetic_baseline", "synthetic_extreme"]
SUITES = [  # key, label (short), bench dir, run subdir pattern, files
    ("SYN", "Synthetic", "syn", "run{i}_syn", SYN),
    ("MEAS", "Real, measured", "real", "run{i}_real", ["real_world_api_baseline"]),
    ("EXT", "Real, extreme", "real", "run{i}_real", ["real_world_api_extreme"]),
    ("FI", "Finland track", "FI", "run{i}", ["real_world_api_baseline", "real_world_api_extreme"]),
    ("CN", "Beijing Yizhuang", "CN_Songjiazhuang_Yizhuang", "run{i}", SYN),
    ("SG", "St.\\,Gallen--Wil", "CH_StGallen_Wil", "run{i}", SYN),
    ("FB", "Fribourg--Bern", "CH_Fribourg_Bern", "run{i}", SYN),
    ("SE", "V\\\"aster\\aa s--Kolb\\\"ack", "SE_Vasteras_Kolback", "run{i}", SYN),
    ("VAQ", "Vaquero track", "vaq", "run{i}", SYN),
]
MAIN = ["MEAS", "EXT", "FI", "CN", "SG", "FB", "SE"]
NAMES = {1: "Greedy Cosine + MPC", 2: "ELECT-Cos (Unsh.)", 3: "ELECT-Cos + Switch MPS", 4: "ELECT-Cos + 1-Step DCBF",
         5: "ELECT-Cos + UCB-DMPS", 6: "ELECT-Herm (Unsh.)", 7: "ELECT-Herm + UCB-DMPS", 8: "Bilbao (2025)",
         9: "Xiao (2023)", 10: "Zhong (2022)", 11: "CDQ (2025)", 12: "Shield SARSA (2023)", 13: "EITOP (2025)",
         14: "SRL-IETTO (2023)", 15: "SSA-DRL (2025)", 16: "S-PPO (2024)", 17: "ES-MEDRL (2024)", 18: "GA-DDPG (2025)"}
CITE = {8: "bilbao2025", 9: "xiao2023", 10: "zhong2022", 11: "chen2025cdq", 12: "zhao2023shieldsarsa", 13: "huang2025eitop",
        14: "li2023srlietto", 15: "zhao2025ssadrl", 16: "cheng2024sppo", 17: "wang2024esmedrl", 18: "tan2025"}


def run_dir(bdir, pat, i, files):
    if i == 1 and all(os.path.exists(f"{Q}/{bdir}/{pat.format(i=1)}/{f}_metrics.csv") for f in files) and os.environ.get("NOQUIET") is None:
        return f"{Q}/{bdir}/{pat.format(i=1)}"
    return f"{B}/{bdir}/{pat.format(i=i)}"


def stats(rs):
    g = lambda k: np.array([float(r[k]) for r in rs]); steps = g('n_micro_steps').sum()
    return dict(T=g('abs_sched_err_s').mean(), S=g('abs_stop_err_m').mean(), Sm=g('step_smooth_cost').mean(),
                E=g('spec_energy_wh_tkm').mean(), L=g('multi_obj_score').mean(), lm=g('mean_total_us').mean(),
                lx=g('max_total_us').max(), p99=g('p99_total_us').max(), U=g('state_unsafe_phys_steps').mean(),
                Us=g('state_unsafe_speed').mean(), Ua=g('state_unsafe_accel').mean(), Uj=g('state_unsafe_jerk').mean(),
                Ud=g('state_unsafe_deadline').mean(), ov=g('state_overspeed_max_mps').max(), EV=g('model_evals').sum() / steps,
                sh=g('shield_rate_pct').mean(), wsp=g('wsp_steps').mean(), gmae=g('grip_mae').mean(),
                n=len(rs), km=g('total_length_km').sum(), legs=g('n_legs').sum())


res = {}
for key, lab, bdir, pat, files in SUITES:
    st = []
    for i in (1, 2, 3):
        d = run_dir(bdir, pat, i, files); print(key, i, d, file=sys.stderr) if i == 1 else None; rows = collections.defaultdict(list)
        for f in files:
            for r in csv.DictReader(open(f"{d}/{f}_metrics.csv")):
                rows[int(r['method'].split('.')[0])].append(r)
        st.append({m: stats(v) for m, v in rows.items()})
        if i == 1:   # latency: minimum over run 1 and its timing repeats (identical configuration)
            for tag in ("t2", "t3"):
                dt_ = f"{B}/{bdir}/{pat.replace('run{i}', 'run1_' + tag)}"
                if not all(os.path.exists(f"{dt_}/{f}_metrics.csv") for f in files):
                    continue
                rt = collections.defaultdict(list)
                for f in files:
                    for r in csv.DictReader(open(f"{dt_}/{f}_metrics.csv")):
                        rt[int(r['method'].split('.')[0])].append(r)
                for m, v in rt.items():
                    sv = stats(v)
                    for k in ("lm", "p99", "lx"):
                        st[0][m][k] = min(st[0][m][k], sv[k])
    res[key] = {m: {"run1": st[0][m], "mean": {k: float(np.mean([s[m][k] for s in st])) for k in st[0][m]},
                    "sdL": float(np.std([s[m]['L'] for s in st], ddof=1)), "Lruns": [s[m]['L'] for s in st]} for m in st[0]}
json.dump(res, open(B + "_agg.json", "w"), default=float, indent=0)

lab = {k: l for k, l, *_ in SUITES}
out = []
# ---------- main table
best = {k: (min(range(1, 19), key=lambda m: res[k][m]["mean"]["L"]), min(res[k][m]["mean"]["U"] for m in range(1, 19))) for k in MAIN}
out.append("% ---- MAIN TABLE ----")
hdr = " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{lab[k]}}}}}" for k in MAIN)
out.append("\\textbf{Method} & " + hdr + " \\\\")
out.append(" ".join(f"\\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}" for j in range(len(MAIN))))
out.append(" & " + " & ".join(["LossScore & Unsafe"] * len(MAIN)) + " \\\\")
out.append("\\midrule")
for m in range(1, 19):
    cells = []
    for k in MAIN:
        a = res[k][m]; L = f"{a['mean']['L']:.3f}\\,{{\\scriptsize$\\pm$\\,{a['sdL']:.3f}}}"
        if best[k][0] == m: L = f"\\textbf{{{a['mean']['L']:.3f}}}\\,{{\\scriptsize$\\pm$\\,{a['sdL']:.3f}}}"
        U = f"{a['mean']['U']:.2f}"; U = f"\\textbf{{{U}}}" if abs(a['mean']['U'] - best[k][1]) < 5e-3 else U
        cells += [L, U]
    nm = f"{m}. {NAMES[m]}" + (f" \\cite{{{CITE[m]}}}" if m in CITE else "")
    out.append(nm + " & " + " & ".join(cells) + " \\\\")
    if m in (7,): out.append("\\midrule")
# ---------- per-method tables
out.append("\n% ---- PER-METHOD TABLES ----")
for m in range(1, 19):
    nm = f"{m}. {NAMES[m]}" + (f"~\\cite{{{CITE[m]}}}" if m in CITE else "")
    out.append("\\begin{table}[H]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}")
    out.append(f"\\caption{{Method {nm}: results on every suite.}}")
    out.append(f"\\label{{tab:m{m}}}")
    out.append("\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lccccccccccc}\n\\toprule")
    out.append("\\textbf{Suite} & \\textbf{$|\\text{Time}|$} & \\textbf{$|\\text{Stop}|$} & \\textbf{Smooth} & \\textbf{Energy} & "
               "\\textbf{LossScore} & \\textbf{Unsafe} & \\textbf{Spd} & \\textbf{Acc} & \\textbf{Jrk} & \\textbf{Late} & "
               "\\textbf{Evals} \\\\\n\\midrule")
    for k, l, *_ in SUITES:
        a, s1, sd = res[k][m]["mean"], res[k][m]["run1"], res[k][m]["sdL"]
        out.append(f"{l} & {a['T']:.2f}\\,s & {a['S']:.3f}\\,m & {a['Sm']:.3f} & {a['E']:.2f} & {a['L']:.3f} $\\pm$ {sd:.3f} & "
                   f"{a['U']:.2f} & {a['Us']:.1f} & {a['Ua']:.1f} & {a['Uj']:.1f} & {a['Ud']:.1f} & {a['EV']:.1f} \\\\")
    out.append("\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n")
open(B + "_tables.tex", "w").write("\n".join(out))
# ---------- console summary
for k, l, *_ in SUITES:
    a1 = res[k][1]['run1']
    print(f"== {k}: journeys {a1['n']} legs {a1['legs']:.0f} km {a1['km']:.1f} | maxlat2-7 {max(res[k][m]['run1']['lx'] for m in range(2, 8)):.0f} "
          f"p99 {max(res[k][m]['run1']['p99'] for m in range(2, 8)):.0f}")
    order = sorted(range(1, 19), key=lambda m: res[k][m]['mean']['L'])
    for m in order:
        a = res[k][m]['mean']
        print(f"  {m:2d} L {a['L']:.3f}±{res[k][m]['sdL']:.3f} T {a['T']:.2f} E {a['E']:.2f} U {a['U']:.2f} (s{a['Us']:.1f} a{a['Ua']:.1f} j{a['Uj']:.1f} late{a['Ud']:.1f}) "
              f"sh {a['sh']:.2f} EV {a['EV']:.1f} wsp {a['wsp']:.2f} gmae {a['gmae']:.3f} ov {a['ov']:.2f}")
