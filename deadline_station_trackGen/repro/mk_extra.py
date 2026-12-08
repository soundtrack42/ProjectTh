"""Shield activation (method 5, run 1 logs), eco governor on/off (methods 2-7), LossScore weight sensitivity: LaTeX rows + console summary."""
import csv, collections, os, re, sys, json
import numpy as np
import os as _os
R = _os.environ.get("ELECT_RESULTS", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "results"))
B = os.environ.get("BENCH", R + "/bench4"); OFF = os.environ.get("OFF", R + "/off4")
sys.path.insert(0, R)
SYN = ["synthetic_baseline", "synthetic_extreme"]
SUITES = [("SYN", "Synthetic", "syn", "run{i}_syn", SYN, "syn/run1.log", None),
          ("MEAS", "Real, measured", "real", "run{i}_real", ["real_world_api_baseline"], "real/run1.log", "BASELINE"),
          ("EXT", "Real, extreme", "real", "run{i}_real", ["real_world_api_extreme"], "real/run1.log", "EXTREME"),
          ("FI", "Finland track", "FI", "run{i}", ["real_world_api_baseline", "real_world_api_extreme"], "FI/run1.log", None),
          ("CN", "Beijing Yizhuang", "CN_Songjiazhuang_Yizhuang", "run{i}", SYN, "CN_Songjiazhuang_Yizhuang/run1.log", None),
          ("SG", "St.\\,Gallen--Wil", "CH_StGallen_Wil", "run{i}", SYN, "CH_StGallen_Wil/run1.log", None),
          ("FB", "Fribourg--Bern", "CH_Fribourg_Bern", "run{i}", SYN, "CH_Fribourg_Bern/run1.log", None),
          ("SE", "V\\\"aster\\aa s--Kolb\\\"ack", "SE_Vasteras_Kolback", "run{i}", SYN, "SE_Vasteras_Kolback/run1.log", None),
          ("VAQ", "Vaquero track", "vaq", "run{i}", SYN, "vaq/run1.log", None)]
out = []
# ---------------- shield activation
num = r"([0-9.]+)"
def blocks(txt):
    res = []
    for m in re.finditer(r"CONTRACT SHIELD DIAGNOSTICS \[(\w+)[^\]]*\] \((\d+) SCENARIOS, ([0-9.]+) KM TOTAL, (\d+) STEPS\) \| Emu-to-Real RMSE = ([0-9.]+) m/s \| Emp 99th-Pct = ([0-9.]+) m/s \| Physical Tube Containment: ([0-9.]+)%", txt):
        seg = txt[m.end():m.end() + 1500]
        g = lambda pat: [float(x) for x in re.search(pat, seg).groups()]
        tr = g(r"Speed\(d=1\): (\d+) \| SmoothAccel\(d=2\): (\d+) \| Jerk\(d=3\): (\d+) \| Energy: (\d+) \| DeadlineCone: (\d+)")
        cm = g(r"C1\(Speed\): (\d+) \| C2\(Smooth/Jerk\): (\d+) \| C3\(Deadline\): (\d+) \| C4\(Eco/Gravity\): (\d+)")
        pk = g(r"rho_1\(Vel\)=([0-9.]+) \| rho_2\(Acc\)=([0-9.]+) \| rho_3\(Jerk\)=([0-9.]+) \| rho_E\(Energy\)=([0-9.]+)")
        res.append(dict(sub=m.group(1), km=float(m.group(3)), steps=int(m.group(4)), rmse=float(m.group(5)), p99=float(m.group(6)),
                        cont=float(m.group(7)), tr=tr, cm=cm, pk=pk))
    return res
agg = json.load(open(B + "_agg.json"))
sa = {}
out.append("% ---- SHIELD ACT ROWS ----")
for key, lab, _, _, _, log, sub in SUITES:
    bl = [b for b in blocks(open(f"{B}/{log}").read()) if sub is None or b["sub"] == sub]
    st = sum(b["steps"] for b in bl); km = sum(b["km"] for b in bl)
    tr = np.sum([b["tr"] for b in bl], 0); cm = np.sum([b["cm"] for b in bl], 0); pk = np.max([b["pk"] for b in bl], 0)
    rmse = np.sqrt(sum(b["rmse"] ** 2 * b["steps"] for b in bl) / st); p99 = max(b["p99"] for b in bl)
    cont = sum(b["cont"] * b["steps"] for b in bl) / st; kept = tr.sum() - cm.sum()
    sa[key] = dict(steps=st, km=km, tr=tr.tolist(), cm=cm.tolist(), kept=kept, pk=pk.tolist(), rmse=rmse, p99=p99, cont=cont,
                   sh=agg[key]["5"]["run1"]["sh"])
    out.append(f"{lab} ({st:,} / {km:.1f}\\,km) & {int(tr[0])} & {int(tr[1])} & {int(tr[2])} & {int(tr[4])} & "
               f"{int(cm[0])} / {int(cm[1])} / {int(cm[2])} & {int(kept)} & {agg[key]['5']['run1']['sh']:.2f}\\% & "
               f"{pk[0]:.3f}, {pk[1]:.3f}, {pk[2]:.3f} & {rmse:.4f} / {p99:.4f}\\,m/s & {cont:.2f}\\% \\\\")
    print(key, "steps", st, "trig", tr, "contracts", cm, "kept", kept, "peak", pk, "rmse %.4f p99 %.4f cont %.2f" % (rmse, p99, cont), "sh%", agg[key]["5"]["run1"]["sh"])
# ---------------- eco on/off (syn, meas, ext)
def suite_means(base, pat, files, methods):
    acc = collections.defaultdict(list)
    for i in (1, 2, 3):
        d = f"{base}/{pat.format(i=i)}"
        rows = collections.defaultdict(list)
        for f in files:
            for r in csv.DictReader(open(f"{d}/{f}_metrics.csv")):
                m = int(r["method"].split(".")[0])
                if m in methods: rows[m].append(r)
        for m, rs in rows.items():
            g = lambda k: np.mean([float(r[k]) for r in rs])
            acc[m].append((g("spec_energy_wh_tkm"), g("abs_sched_err_s"), g("multi_obj_score"), g("state_unsafe_phys_steps")))
    return {m: np.mean(v, 0) for m, v in acc.items()}
out.append("\n% ---- ENERGY ON/OFF ROWS ----")
NM = {2: "2. ELECT-Cos (Unsh.)", 3: "3. ELECT-Cos + Switch MPS", 4: "4. ELECT-Cos + 1-Step DCBF", 5: "5. ELECT-Cos + UCB-DMPS",
      6: "6. ELECT-Herm (Unsh.)", 7: "7. ELECT-Herm + UCB-DMPS"}
EO = {}
for key, files, pat in (("SYN", SYN, "run{i}_syn"), ("MEAS", ["real_world_api_baseline"], "run{i}_real"), ("EXT", ["real_world_api_extreme"], "run{i}_real")):
    on = suite_means(f"{B}/{'syn' if key == 'SYN' else 'real'}", pat, files, range(2, 8)); off = suite_means(OFF, pat, files, range(2, 8))
    EO[key] = {m: (off[m].tolist(), on[m].tolist()) for m in range(2, 8)}
for m in range(2, 8):
    cells = []
    for key in ("SYN", "MEAS", "EXT"):
        o, n = EO[key][m]
        cells += [f"${o[0]:.2f}\\to{n[0]:.2f}$", f"${o[1]:.2f}\\to{n[1]:.2f}$", f"${o[2]:.3f}\\to{n[2]:.3f}$"]
    out.append(NM[m] + " & " + " & ".join(cells) + " \\\\")
for key in EO:
    for m in range(2, 8):
        o, n = EO[key][m]
        print(f"EO {key} m{m}: E {o[0]:.2f}->{n[0]:.2f} ({100*(o[0]-n[0])/o[0]:.1f}%) T {o[1]:.2f}->{n[1]:.2f} L {o[2]:.3f}->{n[2]:.3f} ({n[2]-o[2]:+.3f}) U {o[3]:.2f}->{n[3]:.2f}")
# ---------------- weight sensitivity
W0 = np.array([1.0, 15.0, 2.0, 0.025]); K = ["abs_sched_err_s", "abs_stop_err_m", "step_smooth_cost", "spec_energy_wh_tkm"]
rng = np.random.default_rng(0)
out.append("\n% ---- WEIGHTS ROWS ----")
WS = {}
for key, lab, bdir, pat, files, _, _ in SUITES:
    T = collections.defaultdict(list)
    for i in (1, 2, 3):
        acc = collections.defaultdict(list)
        for f in files:
            for r in csv.DictReader(open(f"{B}/{bdir}/{pat.format(i=i)}/{f}_metrics.csv")):
                acc[int(r["method"].split(".")[0])].append([float(r[k]) for k in K])
        for m, v in acc.items(): T[m].append(np.mean(v, 0))
    names = sorted(T); X = np.array([np.mean(T[m], 0) for m in names]); ours = np.array([m in range(2, 8) for m in names])
    sc = X @ W0; order = np.argsort(sc); contrib = X * W0; top = order[:8]; sp = contrib[top].max(0) - contrib[top].min(0)
    rk0 = np.empty(len(sc)); rk0[order] = np.arange(len(sc))
    def stats(Ws):
        win = 0; taus = []; losers = collections.Counter()
        for w in Ws:
            v = X @ w; o = np.argsort(v); win += ours[o[0]]
            if not ours[o[0]]: losers[names[o[0]]] += 1
            rk = np.empty(len(v)); rk[o] = np.arange(len(v)); taus.append(np.corrcoef(rk, rk0)[0, 1])
        return 100 * win / len(Ws), np.mean(taus), np.min(taus), dict(losers)
    s4 = stats(W0 * np.exp(rng.uniform(np.log(1 / 4), np.log(4), size=(20000, 4))))
    s10 = stats(W0 * np.exp(rng.uniform(np.log(1 / 10), np.log(10), size=(20000, 4))))
    one = []
    for i in range(4):
        for f in (0, 0.25, 0.5, 2, 4):
            w = W0.copy(); w[i] *= f; v = X @ w; o = np.argsort(v)
            one.append((K[i][:8], f, names[o[0]], float(v[ours].min()), float(v[~ours].min()), names[np.where(~ours)[0][np.argmin(v[~ours])]]))
    WS[key] = dict(sp=sp.tolist(), s4=s4[:3], s10=s10[:3], l10=s10[3], one=one, contrib_mean=contrib.mean(0).tolist(),
                   contrib_range=(contrib.max(0) - contrib.min(0)).tolist(), nominal=[names[i] for i in order[:3]])
    fmt = lambda p: f"{p:.0f}\\%" if p == 100 else f"{p:.1f}\\%"
    out.append(f"{lab} & ${sp[0]:.2f}$ & ${sp[1]:.2f}$ & ${sp[2]:.2f}$ & ${sp[3]:.2f}$ & ${fmt(s4[0])}$ & ${s4[1]:.2f}$ / ${s4[2]:.2f}$ & ${fmt(s10[0])}$ & ${s10[1]:.2f}$ / ${s10[2]:.2f}$ \\\\")
    nonwin = [(k, f, b, round(bo, 3), round(bb, 3), bn) for k, f, b, bo, bb, bn in one if b not in range(2, 8)]
    marg = [bb - bo for k, f, b, bo, bb, bn in one if b in range(2, 8)]
    print(f"W {key}: sp8 {np.round(sp,2)} s4 {s4[0]:.1f}% {s4[1]:.2f}/{s4[2]:.2f} s10 {s10[0]:.1f}% {s10[1]:.2f}/{s10[2]:.2f} losers10 {s10[3]} | one-at-a-time non-wins {nonwin} | margins {min(marg):.3f}..{max(marg):.3f} | contrib mean {np.round(contrib.mean(0),2)} range {np.round(contrib.max(0)-contrib.min(0),2)}")
json.dump(dict(sa=sa, eo=EO, ws=WS), open(B + "_extra.json", "w"), default=float, indent=0)
open(B + "_extra.tex", "w").write("\n".join(out))
