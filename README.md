# ELECT: Safe, Punctual, and Weather-Aware Learned Train Control

ELECT (**E**stimate, **L**earn, **E**conomize, **C**ertify, **T**rack) is an onboard, closed-loop pipeline for automatic train operation (ATO). A learned PPO pilot plans the speed trajectory, a physics-based eco governor removes avoidable drivetrain losses, and a deployment-time Assume-Guarantee contract shield enforces four properties together at runtime: speed limits, comfort acceleration and jerk (IEEE 1474.1 limits), and the arrival deadline, using a learned 99.999% Gaussian speed band ($z = 4.417$). At each departure a shared Kalman filter identifies the total train mass (vehicle, passengers, luggage) from two low-cost wayside anemometers, and a closed-form LTV-MPC tracks the certified smooth reference.

## How it works

The five stages act in order on every command:

1. **Estimate.** At each departure, a Kalman filter jointly identifies the train mass and initial wind disturbance by fusing measured speed with two wayside ultrasonic anemometers (10 m apart). Along the open line, wind is tracked continuously by a disturbance observer; temperature and precipitation are updated from sub-hourly meteorological observations along the route, and wheel–rail grip starts from the weather prior and is corrected online from wheel slip.
2. **Learn.** Every 4 s (one macro step of eight 0.5 s control steps, or earlier on an early-wake disturbance trigger), a PPO pilot observes 18 features and outputs a target cruise speed, an acceleration rate, and a braking firmness.
3. **Economize.** A threshold-free, physics-based eco governor sits between the pilot and the shield. Recomputed online from the vehicle datasheet, identified mass, and wind, it applies two rules whenever the train still arrives on time with 99% confidence and predicted drivetrain loss does not increase: (i) lowering departure acceleration toward the energy-optimal rate $a_{\text{eco}} \approx 0.68\text{ m/s}^2$, and (ii) keeping cruise speed above the motor field-weakening knee ($13.4\text{ m/s}$) only as far as the deadline requires.
4. **Certify.** An Assume-Guarantee contract shield predicts, with a learned heteroscedastic 99.999% speed band ($z = 4.417$), whether the command keeps safe margins on speed, acceleration, jerk, and deadline. If any margin fails, a backup policy is selected via Switch MPS, one-step DCBF, or a Discounted-UCB contract search tree (UCB-DMPS). A per-step reference safety filter protects transitions between shield checks.
5. **Track.** The certified command shapes a $C^2$ speed reference (half-cosine or Hermite polynomial) with distance-locked landing feedback. A closed-form LTV-MPC, with its state augmented by the first-order drivetrain lag, tracks that reference in $\approx 10\ \mu\text{s}$ per step.

The plant is a longitudinal point-mass train model with weather-dependent running resistance (Davis formula), air density, wheel–rail adhesion, continuous welded rail (CWR) thermal curve drag, and wind bounded at Beaufort 10 (gusts $\le 30\text{ m/s}$).

## Benchmark

We evaluate **20 methods** under a shared 1,200-journey training budget, plant, estimation, and tracking layer (except Bilbao's standalone controller):

- **1** is an unranked greedy reference (drives at the speed limit and arrives early).
- **2–9** are eight ELECT variants: half-cosine (**ELECT-Cos**, 2–5) and Hermite polynomial (**ELECT-Herm**, 6–9), each unshielded or paired with Switch MPS, one-step DCBF, or UCB-DMPS.
- **10–20** are eleven literature baselines re-implemented on the same plant and shared layers so that only trajectory generation differs.

The methods run on **seven suites** grouped into **three benchmarks** (30 multi-station journeys per suite: 15 ordinary/normal + 15 extreme weather):

| Benchmark | Suites | Timetable | Weather | Track |
|---|---|---|---|---|
| Digitraffic | Digitraffic (synthetic track), Finland track | **real** (Finnish Digitraffic) | **real** 10-min FMI Open Data (ordinary day 16 Nov 2026 + historic extreme days 2017–2026) | synthetic / **real** Finnish network (Fintraffic) |
| TTOBench | Beijing Yizhuang, St. Gallen–Wil, Fribourg–Bern, Västerås–Kolbäck | synthetic | **real** sub-hourly station data (10-min MeteoSwiss in CH; 30-min IEM ASOS/METAR for Beijing `ZBAA` and Sweden `ESOW`) | **real** lines from TTOBench |
| Synthetic | Synthetic | synthetic | synthetic (15 normal + 15 extreme regimes) | synthetic |

**LossScore** $= |\text{TimeErr}| + 15\cdot|\text{StopErr}|_{\text{m}} + 2\cdot\text{SmoothLoss} + 0.025\cdot\text{SpecEnergy}$ (lower is better). **Unsafe** counts the 0.5 s control steps per journey on which actual motion breaks a speed, acceleration, or jerk limit; **Late** counts steps after the scheduled arrival ($1\text{ s} = 2\text{ steps}$). Values are means over three runs (three training seeds for learned methods).

| Method | Digitraffic | TTOBench | Synthetic | Mean LossScore | Mean Unsafe | Mean Late |
|---|---|---|---|---|---|---|
| 1. Greedy cosine + MPC *(unranked ref.)* | 2.923 | 1.859 | 5.677 | 3.486 | 7.23 | 0.00 |
| **2. ELECT-Cos (Unsh.)** | **1.174** | **0.969** | 1.417 | **1.187** | 2.40 | 0.24 |
| 3. ELECT-Cos + Switch MPS | 1.221 | 1.052 | 1.408 | 1.227 | 0.85 | 0.19 |
| **4. ELECT-Cos + 1-Step DCBF** | 1.209 | 0.993 | 1.449 | 1.217 | 0.50 | 0.30 |
| 5. ELECT-Cos + UCB-DMPS | 1.222 | 1.047 | **1.404** | 1.224 | 0.69 | 0.18 |
| 6. ELECT-Herm (Unsh.) | 1.532 | 1.404 | 1.777 | 1.571 | 6.93 | 0.79 |
| 7. ELECT-Herm + Switch MPS | 2.044 | 2.370 | 1.746 | 2.054 | **0.39** | 0.29 |
| 8. ELECT-Herm + 1-Step DCBF | 1.815 | 1.861 | 1.774 | 1.817 | 0.47 | 0.66 |
| 9. ELECT-Herm + UCB-DMPS | 2.048 | 2.374 | 1.761 | 2.061 | 0.43 | 0.24 |
| 10. Bilbao (2025), CBTC-ATO | 4.262 | 2.661 | 5.470 | 4.131 | 36.24 | 12.54 |
| 11. Xiao (2023), convex eco-driving | 6.170 | 9.666 | 2.066 | 5.967 | 5.06 | 26.01 |
| 12. Zhong (2022), pseudospectral MPC | 2.360 | 1.032 | 1.893 | 1.762 | 6.86 | 2.29 |
| 13. CDQ (2025) | 7.566 | 6.231 | 7.056 | 6.951 | 19.69 | 29.17 |
| 14. Shield SARSA (2023) | 13.562 | 12.345 | 12.136 | 12.681 | 12.93 | 61.65 |
| 15. EITOP (2025) | 1.350 | 1.180 | 1.576 | 1.368 | 19.06 | 0.47 |
| 16. SRL-IETTO (2023) | 1.561 | 1.087 | 1.795 | 1.481 | 3.11 | 1.42 |
| 17. SSA-DRL (2025) | 1.278 | 1.056 | 1.451 | 1.262 | 8.46 | **0.05** |
| 18. S-PPO (2024) | 1.494 | 1.067 | 1.685 | 1.415 | 11.87 | 0.90 |
| 19. ES-MEDRL (2024) | 13.650 | 10.072 | 14.848 | 12.857 | 4.35 | 64.29 |
| 20. GA-DDPG (2025) | 1.283 | 1.096 | 1.482 | 1.287 | 11.75 | 0.12 |

Main findings:
- **Best LossScore on every suite.** Unshielded ELECT-Cos achieves the lowest mean LossScore (1.187 vs. 1.262 for SSA-DRL; paired 95% CI [0.024, 0.116]). ELECT-Cos + 1-Step DCBF (1.217) beats all eleven literature baselines on all seven suites while cutting unsafe steps to 0.50/journey ($\times 4.8$ fewer than unshielded ELECT-Cos at 2.40 and $\times 6.2$ fewer than the safest baseline, SRL-IETTO at 3.11).
- **Zero overspeeds and minimal unsafe steps.** All six shielded variants stay within 0.39–0.85 unsafe steps per journey (0.39 for ELECT-Herm + Switch MPS) with zero speed-limit violations. On synthetic track, DCBF cuts unsafe steps from 4.0–4.4 down to 0.5–0.8 per journey.
- **Rare interventions and tight uncertainty tube.** On the cosine pilot, shielding shifts LossScore by at most $-0.013$ to $+0.100$ ($\approx 1$ seed s.d.) and intervenes on $\le 2.4\%$ of shield checks. Using $z = 4.417$ (nominal 99.999% quantile) eliminates all raw-band breaches (0/66,634 synthetic steps across 84/84 legs).
- **Near-optimal traction energy.** The threshold-free eco governor saves 0.5–1.1% traction energy on cosine pilots with unchanged arrival time ($\le 0.01\text{ s}$), keeping shielded energy within $0.37\text{ Wh/t}\cdot\text{km}$ of the most economical baselines arriving within 1 s of schedule (and lower on 5/7 suites for DCBF).
- **Sub-millisecond onboard latency.** Pinned to a single CPU core, LTV-MPC takes $\approx 10\ \mu\text{s}$ per step, amortized step time is 57–58 $\mu\text{s}$, 99.9% of steps finish within 310 $\mu\text{s}$, and worst-case CPU time is 381 $\mu\text{s}$ ($< 0.08\%$ of the 0.5 s control period).
- **Departure mass identification.** On extreme-weather journeys, closed-loop mass MAE falls from 1,088 / 973 kg (ticket prior, real / synthetic) to 185 / 195 kg.
- **Multi-property runtime safety.** ELECT is the only controller in the benchmark enforcing speed, acceleration, jerk, and deadline together at runtime.

## Repository structure

| Path | Contents |
|---|---|
| `core/` | Nonlinear train plant and neural emulator (`havaei_generalizing_rl.py`), closed-form LTV-MPC (`pure_mpc_controller.py`), fuzzy-PID baselines (`fuzzy_pid_controller.py`) |
| `deadline_station_trackGen/dynamic_railroad_mpc.py` | **Main runner**: environment, mass and grip estimation, disturbance observer, PPO training, 20-method benchmark |
| `deadline_station_trackGen/railroad_corridor.py` | Multi-station journey generator, speed zones, passenger mass, wind and weather regimes |
| `deadline_station_trackGen/real_world_rail_weather.py` | Digitraffic timetables, Open-Meteo / sub-hourly weather integration, extreme-weather stress |
| `deadline_station_trackGen/subhourly_weather.py`, `along_route_weather.py` | Sub-hourly real-station weather loader (10-min FMI / MeteoSwiss, 30-min IEM METAR) and along-route slow-weather interpolation |
| `deadline_station_trackGen/historic_suite_select.py`, `historic_extreme_suite.json` | Selection and specification of the 15 historic extreme-weather days |
| `deadline_station_trackGen/wheel_rail_grip.py` | Creep-force contact model and online grid Bayesian grip estimator |
| `deadline_station_trackGen/goodall_trajectory_shield.py`, `safety_shield.py` | Contract shield (99.999% speed band, margins, contract search tree, Switch MPS / 1-Step DCBF / UCB-DMPS) and standalone atomic safety filter |
| `deadline_station_trackGen/eco_governor.py` | Physics-based, threshold-free eco governor |
| `deadline_station_trackGen/cosine_trajectory_shaper.py`, `zone_mix.py` | $C^2$ half-cosine and Hermite reference shapers; speed-zone mix |
| `deadline_station_trackGen/literature_baselines.py`, `bilbao_cbtc_ato.py` | Literature baselines 11–20 and standalone CBTC-ATO baseline 10 |
| `deadline_station_trackGen/benchmark_mass_id.py`, `departure_planner.py`, `eval_counter.py` | Departure mass-identification benchmark, platform departure planner study, and model-evaluation counter |
| `deadline_station_trackGen/weather_update_study.py`, `loss_weight_sensitivity.py` | Appendix studies: weather updates along the route and LossScore weight sensitivity |
| `deadline_station_trackGen/wx_10min_study/` | Sub-hourly weather data fetchers (`fetch_all_subhourly.py`, `fetch_10min_wx.py`) and 10-min weather ablation (`run_10min_ablation.py`, `compare_results.py`) |
| `deadline_station_trackGen/real_lines/` | Finland track (`finland_benchmark.py`, `finland_lines.py`) and TTOBench line suites (`real_lines.py`, `real_lines_benchmark.py`, `line_weather.py`, `aggregate.py`) |
| `deadline_station_trackGen/vaquero_line.py`, `vaquero_track_benchmark.py` | Shared real-line track hooks and Vaquero line benchmark |
| `deadline_station_trackGen/checkpoints/` | Released checkpoints: 3 training seeds for ELECT-Cos, ELECT-Herm, no-bounds ablation, shield emulator, and all 8 learned literature baselines |
| `deadline_station_trackGen/data/real_lines/`, `data/vaquero/` | Cached TTOBench line profiles, Finnish infrastructure metadata, and hourly reference weather |
| `deadline_station_trackGen/repro/` | Python reproduction and analysis scripts: training, calibration, table generation, paired bootstrap CIs, and appendix audits (see `repro/README.md`) |
| `deadline_station_trackGen/masa_rail/` | MASA-Safe-RL pilot-learner comparison study |
| `deadline_station_trackGen/generate_paper_figures.py` | Paper figure data and TikZ generators |
| `experiments/` | Early single-corridor benchmark (`benchmark_central.py`) |
| `external/masa_stubs/` | Minimal stub allowing MASA-Safe-RL import without TensorFlow |

Not tracked by git (see `.gitignore`):
- shell scripts (`*.sh`), LaTeX/PDF paper sources (`docs/`, `*.tex`, `*.pdf`), and generated figures (`figures/`, `*.png`);
- full benchmark outputs (`results/`, `data_real_lines/`, `data_vaquero/`), local sub-hourly/Digitraffic runtime caches (`data/wx_subhourly/`, `data/digitraffic_cache/`), and external virtualenvs (`Env/`, `external/MASA-Safe-RL/`);
- internal/archived local studies (`eco_study/`, `archive/`).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy torch matplotlib
```

Pre-trained checkpoints for all three training seeds (`best_ppo_cosine_pilot.pt`, `best_base_cos_s7.pt`, `best_base_cos_s77.pt`; `best_ppo_free_pilot.pt`, `best_base_free_s107.pt`, `best_base_free_s142.pt`; `best_emulator.pt`; and all learned literature baselines) are already included under `deadline_station_trackGen/checkpoints/`. Without checkpoints, the runner trains the emulator and pilots from scratch.

To populate the local caches for 100% offline sub-hourly weather execution (FMI 10-min, MeteoSwiss 10-min, IEM ASOS/METAR 30-min, and Digitraffic schedules), run once with network access:

```bash
cd deadline_station_trackGen
python wx_10min_study/fetch_all_subhourly.py
```

Set `ELECT_SUBHOURLY_WX=0` to fall back to the cached hourly Open-Meteo ERA5 archive.

## Usage

Run from `deadline_station_trackGen/`.

```bash
cd deadline_station_trackGen
CK="--load-checkpoint best_ppo_cosine_pilot.pt --free-checkpoint best_ppo_free_pilot.pt"

# Synthetic suite (30 journeys, 1-5 stations, half in extreme weather)
python dynamic_railroad_mpc.py --harsh-weather mixed --eval-runs 30 --n-legs 0 --wind-mode mixed $CK

# Digitraffic synthetic-track suite: ordinary day + historic extreme days
python dynamic_railroad_mpc.py --real-data --train-date 2026-11-16 --historic-suite historic_extreme_suite.json \
    --eval-runs 30 --n-legs 0 --wind-mode mixed $CK

# Finland real-track suite
python real_lines/finland_benchmark.py $CK

# TTOBench real-line suites (CN_Songjiazhuang_Yizhuang, CH_StGallen_Wil, CH_Fribourg_Bern, SE_Vasteras_Kolback)
python real_lines/real_lines_benchmark.py --line CH_StGallen_Wil $CK

# Train the emulator and both pilots from scratch
python dynamic_railroad_mpc.py --epochs 220 --eval-runs 30 --n-legs 0 --wind-mode mixed
```

To run the other two training seeds, pass the corresponding checkpoints and set `LIT_CKPT_SUFFIX` (`_r2` with `best_base_cos_s7.pt` / `best_base_free_s107.pt`; `_r3` with `best_base_cos_s77.pt` / `best_base_free_s142.pt`). See `deadline_station_trackGen/repro/README.md` for full multi-seed training, table generation, and paired bootstrap CI scripts. Measure latency on an otherwise idle machine with core pinning (`--pin-core`).

Main CLI options of `dynamic_railroad_mpc.py`:

| Option | Meaning |
|---|---|
| `--eval-runs N`, `--n-legs K` | number of test journeys; stations per journey (`0` = random 1–5) |
| `--wind-mode` | `mixed`, `disjoint`, `continuous`, or `none` |
| `--harsh-weather` | extreme-weather stress: `mixed` (half the journeys), `always`, `raw`/`none` |
| `--real-data`, `--train-date`, `--train-number`, `--historic-suite` | real Digitraffic journeys; ordinary day and historic extreme days |
| `--load-checkpoint`, `--free-checkpoint` | pre-trained cosine / Hermite pilots (looked up in `checkpoints/`) |
| `--no-literature` | skip the literature baselines |
| `--anemometer2-x-m X` | position of the second platform anemometer (default 10 m; `0` = station anemometer only) |
| `--grip-mode` | `slip` (default: grip from wheel slip) or `station` |
| `--weather-update` | slow-weather knowledge: `station`, `online` (default), or `oracle` |
| `--eco-config`, `--eco-mode` | eco governor configuration (`off` disables it); `physical` (default) or `rules` |
| `--train-cars N` | distributed-length train with `N` cars |
| `--pilot-npz`, `--free-pilot-npz` | use a pilot exported by the MASA study |
| `--pin-core C`, `--no-pin-cpu` | CPU core for latency measurements, or disable pinning |
| `--plot`, `--dual-plot`, `--data-dir` | output figure and CSV data paths |

Key environment toggles (for ablations and partial runs):

| Variable | Default | Meaning |
|---|---|---|
| `ELECT_SUBHOURLY_WX` | `1` | use sub-hourly station weather (`0` falls back to hourly Open-Meteo) |
| `ELECT_ALONG_ROUTE_WX` | `1` | interpolate slow weather along the route (`0` holds station weather constant) |
| `ELECT_HARD_BOUNDS` | `1` | apply action bounds before the shield (`0` disables them for ablation) |
| `ELECT_REF_FILTER` | `1` | apply per-step reference safety filter before MPC (`0` disables it for ablation) |
| `ELECT_SHIELD_DEADLINE` | `1` | enforce deadline margin $h_4$ in the shield (`0` disables it for ablation) |
| `ELECT_ONLY_METHODS` | *(unset)* | comma-separated method IDs to run (e.g. `19,20`) |
| `LIT_CKPT_SUFFIX` | `""` | checkpoint suffix for learned literature baselines (`""`, `_r2`, `_r3`) |

### MASA-Safe-RL pilot study

This study uses a separate environment with [MASA-Safe-RL](https://github.com/sacktock/MASA-Safe-RL) (JAX/Flax) installed under `external/`. Run from `deadline_station_trackGen/masa_rail/`:

```bash
python pilot_masa.py --algo TRPO --seed 42 --out OUT_DIR
python eval_pilots.py OUT_DIR/TRPO_pilot.npz result.json
```

## Data sources

- Finnish timetables and railway infrastructure: [Digitraffic](https://www.digitraffic.fi/) / Fintraffic.
- Sub-hourly weather observations: [FMI Open Data](https://en.ilmatieteenlaitto.fi/open-data) (Finland, 10-min, CC BY 4.0), [MeteoSwiss OGD SwissMetNet](https://www.meteoswiss.admin.ch/services-and-publications/service/open-data.html) (Switzerland, 10-min, CC BY 4.0), and [IEM ASOS/METAR](https://mesonet.agron.iastate.edu/request/download.phtml) (Sweden `ESOW` and Beijing `ZBAA`, 30-min).
- Legacy/along-route weather archive: [Open-Meteo](https://open-meteo.com/) (forecast and ERA5 archive).
- Real railway lines: [TTOBench](https://github.com/dkouzoup/TTOBench) (Kouzoupis, Pendharkar & Corman, 2023; BSD 2-Clause).
