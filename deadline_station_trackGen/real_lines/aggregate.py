# Summarises the three runs of one suite: python real_lines/aggregate.py data_real_lines/<suite>  (writes agg.json there)
# Run folders are <suite>/run{1,2,3} (or run{i}_syn); the metric files are synthetic_* or real_world_api_*.
import csv, collections, glob, os, numpy as np, sys, json
C = sys.argv[1]
_run1 = next(d for d in (f"{C}/run1", f"{C}/run1_syn") if os.path.isdir(d))
_kind = _run1.rsplit("/", 1)[1][len("run1"):]                      # "" or "_syn"
_prefix = "real_world_api" if glob.glob(f"{_run1}/real_world_api_*_metrics.csv") else "synthetic"
SUITES = {"REAL": ([f"{_prefix}_baseline", f"{_prefix}_extreme"], _kind)}
def rows(d, files):
    out = collections.defaultdict(list)
    for f in files:
        for r in csv.DictReader(open(f"{d}/{f}_metrics.csv")): out[int(r['method'].split('.')[0])].append(r)
    return out
def stats(rs):
    g = lambda k: np.array([float(r[k]) for r in rs]); steps = g('n_micro_steps').sum()
    return dict(T=g('abs_sched_err_s').mean(), S=g('abs_stop_err_m').mean(), Sm=g('step_smooth_cost').mean(), E=g('spec_energy_wh_tkm').mean(),
                L=g('multi_obj_score').mean(), lm=g('mean_total_us').mean(), lx=g('max_total_us').max(), p99=g('p99_total_us').max(),
                U=g('state_unsafe_phys_steps').mean(), Us=g('state_unsafe_speed').mean(), Ua=g('state_unsafe_accel').mean(), Uj=g('state_unsafe_jerk').mean(), Ud=g('state_unsafe_deadline').mean(),
                ov=g('state_overspeed_max_mps').max(), EV=g('model_evals').sum() / steps, sh=g('shield_rate_pct').mean())
res={}
for name, (files, kind) in SUITES.items():
    st = [{m: stats(v) for m, v in rows(f"{C}/run{i}{kind}", files).items()} for i in (1, 2, 3)]
    res[name]={'run1':st[0],'mean':{m:{k:float(np.mean([s[m][k] for s in st])) for k in st[0][m]} for m in st[0]},
               'sdL':{m:float(np.std([s[m]['L'] for s in st],ddof=1)) for m in st[0]},'Lruns':{m:[s[m]['L'] for s in st] for m in st[0]},
               'maxlat':max(s[m]['lx'] for s in st for m in range(2,8)),'p99':max(s[m]['p99'] for s in st for m in range(2,8))}
json.dump(res,open(C+'/agg.json','w'),default=float)
for n,r in res.items():
    print('=====',n,'maxlat2-7',round(r['maxlat'],1),'p99',round(r['p99'],1))
    for m in range(1,19):
        a=r['mean'][m]; s1=r['run1'][m]
        print(f"{m:2d} L {a['L']:.3f}±{r['sdL'][m]:.3f} runs {[round(x,3) for x in r['Lruns'][m]]} | r1 T {s1['T']:.2f} S {s1['S']:.3f} Sm {s1['Sm']:.3f} E {s1['E']:.2f} lat {s1['lm']:.1f}/{s1['lx']:.1f} | U {a['U']:.2f} (s{a['Us']:.1f} a{a['Ua']:.1f} j{a['Uj']:.1f} late{a['Ud']:.1f}) ov {a['ov']:.3f} EV {a['EV']:.1f} sh {s1['sh']:.2f}")
