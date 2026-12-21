# Reproducing the benchmark numbers

All paths are relative to this folder; results go to `../results/` (or `$ELECT_RESULTS`).

| Step | Command | Output |
|---|---|---|
| Fetch sub-hourly weather caches (once) | `cd .. && python wx_10min_study/fetch_all_subhourly.py` | `../data/wx_subhourly/`, `../data/digitraffic_cache/` |
| Train our pilots and the learned baselines | `python train_one.py pilot_cos 42` etc. (see the docstring) | `../checkpoints/` |
| Calibrate the landing feedback lead | `python cal.py 1 cal_1.json` (and 2, 3) | per-leg calibration |
| Run each benchmark suite (× 3 seeds) | Run `dynamic_railroad_mpc.py`, `real_lines/finland_benchmark.py`, and `real_lines/real_lines_benchmark.py` from `..` (see seed pairs below) | `../results/bench4/`, `../results/off4/` |
| Report tables | `python mk_report_tables.py` then `python mk_extra.py` | `../results/bench4_tables.tex`, `bench4_extra.tex` |
| Paired 95% intervals on the lead over the best baseline | `python paired_ci.py` | `../results/paired_ci.json` (LaTeX rows on stdout) |
| Appendix audits | `python learning_audit.py`, `python mass_variants.py OUT.json`, `python action_stats.py`, `python check_along_route_wx.py` | console / JSON summaries |
| Fill the generated blocks of the report | `python fill_gen.py` | `../docs/Report.tex` |
| Figures | `cd .. && python generate_paper_figures.py` | `../figures/` (TikZ + data) |

### Seed pairs (runs 1–3)

For each suite, run the three training seed pairs from `deadline_station_trackGen/` (setting `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` and `--pin-core` for clean single-core timing):

| Run | `LIT_CKPT_SUFFIX` | `--load-checkpoint` | `--free-checkpoint` |
|---|---|---|---|
| 1 | `""` | `best_ppo_cosine_pilot.pt` | `best_ppo_free_pilot.pt` |
| 2 | `_r2` | `best_base_cos_s7.pt` | `best_base_free_s107.pt` |
| 3 | `_r3` | `best_base_cos_s77.pt` | `best_base_free_s142.pt` |

For eco-off ablations (`off4/`), add `--no-literature --eco-config off`. For the no-action-bounds ablation, set `ELECT_HARD_BOUNDS=0` and use the `*_nob.pt` checkpoints. Step times in the paper come from single-core pinned runs on an idle machine.
