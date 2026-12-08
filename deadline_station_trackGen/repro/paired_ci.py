"""Paired 95% bootstrap interval on the LossScore lead of the best proposed method (2-7) over the best
literature baseline (8-18), per suite and per benchmark (Digitraffic, TTOBench, Synthetic) and their mean.

Pairing: the two methods are compared on the same journeys. Each bootstrap draw resamples the journeys of
every suite (with replacement) and, independently for each method, its three runs (training seeds), then
takes the difference of the suite means. Output: ../results/paired_ci.json and a LaTeX table body on stdout.
"""
import csv, collections, json, os
import numpy as np

R = os.environ.get("ELECT_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
B = R + "/bench4"
SYN = ["synthetic_baseline", "synthetic_extreme"]
SUITES = [("SYN", "Synthetic", "syn", "run{i}_syn", SYN),
          ("MEAS", "Digitraffic, ordinary day", "real", "run{i}_real", ["real_world_api_baseline"]),
          ("EXT", "Digitraffic, extreme days", "real", "run{i}_real", ["real_world_api_extreme"]),
          ("FI", "Finland track", "FI", "run{i}", ["real_world_api_baseline", "real_world_api_extreme"]),
          ("CN", "Beijing Yizhuang", "CN_Songjiazhuang_Yizhuang", "run{i}", SYN),
          ("SG", "St.\\,Gallen--Wil", "CH_StGallen_Wil", "run{i}", SYN),
          ("FB", "Fribourg--Bern", "CH_Fribourg_Bern", "run{i}", SYN),
          ("SE", "V\\\"aster\\aa s--Kolb\\\"ack", "SE_Vasteras_Kolback", "run{i}", SYN)]
BENCH = {"Digitraffic": ["MEAS", "EXT", "FI"], "TTOBench": ["CN", "SG", "FB", "SE"], "Synthetic": ["SYN"]}
OURS, LIT = range(2, 8), range(8, 19)
N_BOOT, RNG = 20000, np.random.default_rng(0)


def load(bdir, pat, files):
    """L[method] -> array (runs, journeys) of LossScore, journeys in a fixed order."""
    out = collections.defaultdict(list)
    for i in (1, 2, 3):
        d = f"{B}/{bdir}/{pat.format(i=i)}"
        per = collections.defaultdict(dict)
        for f in files:
            for r in csv.DictReader(open(f"{d}/{f}_metrics.csv")):
                per[int(r["method"].split(".")[0])][(f, r["scenario_num"])] = float(r["multi_obj_score"])
        for m, v in per.items():
            out[m].append([v[k] for k in sorted(v)])
    return {m: np.array(v) for m, v in out.items()}


data = {k: load(b, p, f) for k, _, b, p, f in SUITES}
label = {k: l for k, l, *_ in SUITES}
best = {}
for k, L in data.items():
    mean = {m: L[m].mean() for m in L}
    best[k] = (min(OURS, key=mean.get), min(LIT, key=mean.get))


def draw(k, a, b):
    """One bootstrap draw of mean(L_b) - mean(L_a) on suite k (positive = method a leads)."""
    La, Lb = data[k][a], data[k][b]
    j = RNG.integers(0, La.shape[1], La.shape[1])
    ra, rb = RNG.integers(0, 3, 3), RNG.integers(0, 3, 3)
    return Lb[rb][:, j].mean() - La[ra][:, j].mean()


res = {}
for k in data:
    a, b = best[k]
    pt = data[k][b].mean() - data[k][a].mean()
    bs = np.array([draw(k, a, b) for _ in range(N_BOOT)])
    res[k] = dict(ours=a, lit=b, lead=pt, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p_le0=float((bs <= 0).mean()))

# benchmark level: best method / baseline by the benchmark mean, suites averaged as in the main table
for name, ks in list(BENCH.items()) + [("Mean", None)]:
    groups = list(BENCH.values()) if ks is None else [ks]
    def bmean(m, sample=None):
        return np.mean([np.mean([data[k][m].mean() for k in g]) for g in groups])
    a = min(OURS, key=bmean); b = min(LIT, key=bmean)
    pt = bmean(b) - bmean(a)
    bs = np.array([np.mean([np.mean([draw(k, a, b) for k in g]) for g in groups]) for _ in range(N_BOOT // 4)])
    res[name] = dict(ours=a, lit=b, lead=pt, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p_le0=float((bs <= 0).mean()))

json.dump(res, open(R + "/paired_ci.json", "w"), indent=1, default=float)
for k, v in res.items():
    print(f"{label.get(k, k)} & {v['ours']} vs {v['lit']} & ${v['lead']:.3f}$ & $[{v['lo']:.3f},\\,{v['hi']:.3f}]$ \\\\  % P(lead<=0)={v['p_le0']:.4f}")
