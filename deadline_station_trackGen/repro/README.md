# Reproducing the report numbers

All paths are relative to this folder; results go to `../results/` (or `$ELECT_RESULTS`).

| Step | Command | Output |
|---|---|---|
| Train our pilots and the learned baselines | `python train_one.py pilot_cos 42` etc. (see the docstring) | `../checkpoints/` |
| Calibrate the landing feedback lead | `python cal.py 1 cal_1.json` (and 2, 3) | per-leg calibration |
| Full benchmark: the 8 paper suites + the Vaquero line, x 3 seeds, 2 timing repeats, eco-off runs | `bash bench4.sh` (6 jobs in parallel, about 3 h) | `../results/bench4/`, `../results/off4/` |
| Report tables | `python mk_report_tables.py` then `python mk_extra.py` | `../results/bench4_tables.tex`, `bench4_extra.tex` |
| Paired 95% intervals on the lead over the best baseline | `python paired_ci.py` | `../results/paired_ci.json` (LaTeX rows on stdout) |
| Fill the generated blocks of the report | `python fill_gen.py` | `../docs/Report.tex` |
| Figures | `cd .. && python generate_paper_figures.py` | `../figures/` (TikZ + data) |

Step times in the report come from the idle-machine timing study (Appendix: Repeatability and Timing Margin), one run pinned to one core; the parallel benchmark is used for every other metric.
