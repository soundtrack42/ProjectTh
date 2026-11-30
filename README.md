# ELECT: Safe, Punctual, and Weather-Aware Learned Train Control

ELECT (**E**stimate, **L**earn, **E**conomize, **C**ertify, **T**rack) is an onboard, closed-loop pipeline for automatic train operation. A learned pilot drives the train, and a runtime shield enforces four properties together: speed limits, comfort acceleration and jerk (IEEE 1474.1 limits), and the arrival deadline. The guarantee is probabilistic (99% learned uncertainty band). At each departure the pipeline also identifies the total train mass (vehicle, passengers, luggage) from two low-cost platform anemometers, and an eco governor saves traction energy within the safety constraints.

The paper is `deadline_station_trackGen/docs/Report.tex`.

## How it works

The stages act in this order on every command:

1. **Estimate.** At each departure, a Kalman filter identifies the train mass, separating it from the wind with two wayside anemometers. Along the line, the wind is estimated online. The grip starts from the weather service's value and is corrected from wheel slip.
2. **Learn.** A PPO pilot observes 18 features every 4 s (one macro step of eight 0.5 s control steps). It chooses a target cruise speed, an acceleration rate and a braking firmness.
3. **Economize.** A physics-based eco governor limits the departure rate and the time spent in field weakening. It also stops the pilot from accelerating when the train is ahead of schedule.
4. **Certify.** An assume-guarantee contract shield predicts, with a learned heteroscedastic 99% speed band, whether the command keeps safe speed, acceleration, jerk and deadline margins. If a margin fails, a search tree selects a backup contract. Three shields are compared: Switch MPS, one-step DCBF and UCB-DMPS.
5. **Track.** The certified command shapes a C² speed reference (half-cosine or Hermite). A closed-form LTV-MPC, with its state augmented by the drivetrain lag, tracks that reference.

The plant is a longitudinal train model. Running resistance, adhesion and air density depend on the weather, and the wind is bounded at Beaufort 10.

## Benchmark

There are 18 methods:
- **1** is a greedy reference.
- **2–7** are ours. ELECT-Cos runs unshielded or with Switch MPS, DCBF or UCB-DMPS. ELECT-Herm runs unshielded or with UCB-DMPS.
- **8–18** are eleven literature methods re-implemented on the same plant, estimation and tracking layer, so that only the trajectory generation differs.

The methods run on eight suites, grouped into three benchmarks. In every suite, half of the journeys take place in extreme weather.

| Benchmark | Suites | Timetable | Weather | Track |
|---|---|---|---|---|
| Digitraffic | ordinary day, extreme days, Finland track | real (Finnish Digitraffic) | measured (Open-Meteo), ordinary day 16 Nov 2026 and historic extreme days | synthetic; real Finnish network for Finland track |
| TTOBench | Beijing Yizhuang, St. Gallen–Wil, Fribourg–Bern, Västerås–Kolbäck | synthetic | measured at the line | real lines from TTOBench |
| Synthetic | synthetic | synthetic | synthetic, 15 normal + 15 extreme | synthetic |

**LossScore** = |TimeErr| + 15·|StopErr| + 2·SmoothLoss + 0.025·SpecEnergy (lower is better). **Unsafe** counts the 0.5 s steps per journey on which the train's actual motion breaks a speed, acceleration or jerk limit. Each value is the mean over three runs, and learned methods are trained with three seeds.

| Method | Digitraffic | TTOBench | Synthetic | Mean LossScore | Mean Unsafe |
|---|---|---|---|---|---|
| 1. Greedy cosine + MPC | 3.281 | 1.939 | 5.626 | 3.615 | 7.11 |
| **2. ELECT-Cos, unshielded** | **1.182** | **1.009** | 1.420 | **1.204** | 2.60 |
| 3. ELECT-Cos + Switch MPS | 1.223 | 1.101 | 1.395 | 1.240 | 0.73 |
| **4. ELECT-Cos + DCBF** | 1.197 | 1.025 | 1.415 | 1.212 | 0.41 |
| 5. ELECT-Cos + UCB-DMPS | 1.212 | 1.092 | **1.381** | 1.228 | 0.59 |
| 6. ELECT-Herm, unshielded | 1.540 | 1.438 | 1.725 | 1.567 | 6.81 |
| 7. ELECT-Herm + UCB-DMPS | 1.852 | 2.443 | 1.768 | 2.021 | **0.37** |
| 8. Bilbao (2025), CBTC-ATO | 4.539 | 2.530 | 5.459 | 4.176 | 37.18 |
| 9. Xiao (2023), convex eco-driving | 4.264 | 9.799 | 2.186 | 5.416 | 4.79 |
| 10. Zhong (2022), pseudospectral MPC | 2.350 | 1.116 | 1.758 | 1.741 | 7.05 |
| 11. CDQ (2025) | 7.807 | 6.262 | 7.068 | 7.045 | 19.77 |
| 12. Shield SARSA (2023) | 13.520 | 12.349 | 12.130 | 12.666 | 13.05 |
| 13. EITOP (2025) | 1.429 | 1.219 | 1.575 | 1.408 | 19.29 |
| 14. SRL-IETTO (2023) | 1.600 | 1.120 | 1.791 | 1.504 | 3.31 |
| 15. SSA-DRL (2025) | 1.322 | 1.103 | 1.464 | 1.297 | 8.83 |
| 16. S-PPO (2024) | 1.507 | 1.103 | 1.672 | 1.428 | 11.98 |
| 17. ES-MEDRL (2024) | 14.694 | 10.104 | 14.839 | 13.213 | 4.55 |
| 18. GA-DDPG (2025) | 1.315 | 1.137 | 1.495 | 1.316 | 11.86 |

Main findings (details and per-suite tables in the paper):
- **Ours is best on every suite.** One of our methods has the best LossScore on each suite. The DCBF-shielded pilot (4) beats all eleven baselines on every suite, with fewer unsafe steps than any of them.
- **Shields cut unsafe steps on synthetic track.** They bring them from 3.7–5.2 down to 0.02–1.3 per journey. On the real tracks the unshielded pilot is already below 1.2 per journey, and the shields keep it there.
- **Shielding costs little.** The LossScore changes by at most 0.13, about the spread between training seeds. The cosine pilot's shield intervenes on at most 1.6% of checks.
- **Energy is close to the best.** Our traction energy is within 0.4 Wh/t·km of the most economical baselines that arrive within 1 s of the schedule.
- **Every proposed method fits the 500 µs step budget.** The worst case is 405 µs and the 99th percentile at most 229 µs, measured as CPU time of the controller thread.
- **Mass identification cuts the mass error.** On extreme-weather journeys it falls from about 1 t (ticket estimate) to about 190 kg.
- **No baseline has a runtime safety layer covering all four properties.**

## Repository structure

| Path | Contents |
|---|---|
| `core/` | Nonlinear train plant and neural emulator (`havaei_generalizing_rl.py`), closed-form LTV-MPC (`pure_mpc_controller.py`), fuzzy-PID baselines |
| `deadline_station_trackGen/dynamic_railroad_mpc.py` | **Main runner**: environment, mass and grip estimation, disturbance observer, PPO training, 18-method benchmark |
| `deadline_station_trackGen/railroad_corridor.py` | Multi-station journey generator, speed zones, passenger mass, wind and weather regimes |
| `deadline_station_trackGen/real_world_rail_weather.py` | Digitraffic timetables, Open-Meteo weather, extreme-weather stress |
| `deadline_station_trackGen/historic_suite_select.py`, `historic_extreme_suite.json` | Selection of the historic extreme-weather days |
| `deadline_station_trackGen/wheel_rail_grip.py` | Creep-force contact and grid Bayesian grip estimator |
| `deadline_station_trackGen/goodall_trajectory_shield.py` | Contract shield: 99% band, margins, contract searching tree, Switch / DCBF / UCB-DMPS |
| `deadline_station_trackGen/eco_governor.py` | Physics-based eco governor |
| `deadline_station_trackGen/cosine_trajectory_shaper.py`, `zone_mix.py` | C² half-cosine and Hermite reference shapers; speed-zone mix |
| `deadline_station_trackGen/literature_baselines.py`, `bilbao_cbtc_ato.py` | Literature baselines 9–18 and 8 |
| `deadline_station_trackGen/benchmark_mass_id.py` | Departure mass-identification benchmark |
| `deadline_station_trackGen/weather_update_study.py`, `latency_robustness_study.py`, `loss_weight_sensitivity.py` | Appendix studies: weather update along the route, machine independence, LossScore weights |
| `deadline_station_trackGen/real_lines/` | Finland track and TTOBench line suites, line weather (local only, see below) |
| `deadline_station_trackGen/vaquero_line.py`, `vaquero_track_benchmark.py` | Real-line plumbing shared by the line suites |
| `deadline_station_trackGen/generate_paper_figures.py` | Figure data and TikZ figures (`figures/tikz`, `figures/data`) |
| `deadline_station_trackGen/repro/` | Scripts that reproduce the paper's numbers (see its README) |
| `deadline_station_trackGen/masa_rail/` | MASA-Safe-RL pilot-learner study |
| `deadline_station_trackGen/eco_study/` | Eco governor study |
| `experiments/` | Early single-corridor and emulator ablation scripts |

Not tracked by git (see `.gitignore`):
- checkpoints (`*.pt`, `*.npz`), data (`*.csv`, `*.json`, `data*/`), figures (`*.png`);
- the paper sources (`docs/`, `*.tex`, `*.pdf`) and `external/`;
- `real_lines/`;
- `results/` (the full benchmark outputs);
- `archive/` (superseded files kept locally).

Without the checkpoints, the runner trains the emulator and the pilots from scratch.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy torch matplotlib
```

The real-data suites need network access the first time: Digitraffic and Open-Meteo, plus the TTOBench and Finnish infrastructure downloads. After that they run from local caches.

## Usage

Run from `deadline_station_trackGen/`.

```bash
cd deadline_station_trackGen
CK="--load-checkpoint best_ppo_cosine_pilot.pt --free-checkpoint best_ppo_free_pilot.pt"

# Synthetic suite (30 journeys, 1-5 stations, half in extreme weather)
python dynamic_railroad_mpc.py --harsh-weather mixed --eval-runs 30 --n-legs 0 --wind-mode mixed $CK

# Digitraffic suites: ordinary day + historic extreme days
python dynamic_railroad_mpc.py --real-data --train-date 2026-11-16 --historic-suite historic_extreme_suite.json \
    --eval-runs 30 --n-legs 0 --wind-mode mixed $CK

# Finland track, and one TTOBench line (install the line library once)
python real_lines/finland_benchmark.py $CK
python real_lines/real_lines.py --install
python real_lines/real_lines_benchmark.py --line CH_StGallen_Wil $CK

# Train the emulator and both pilots from scratch
python dynamic_railroad_mpc.py --epochs 220 --eval-runs 30 --n-legs 0 --wind-mode mixed
```

The whole paper benchmark (the 8 suites × 3 seeds, timing repeats and eco-off runs; it also runs the Vaquero line, which the paper does not report) and the report tables are produced by `repro/bench4.sh` and the scripts listed in `repro/README.md`. Run it on an otherwise idle machine, since the latency figures depend on it.

Main options of `dynamic_railroad_mpc.py`:

| Option | Meaning |
|---|---|
| `--eval-runs N`, `--n-legs K` | number of test journeys; stations per journey (`0` = random 1–5) |
| `--wind-mode` | `mixed`, `disjoint`, `continuous` or `none` |
| `--harsh-weather` | extreme-weather stress: `mixed` (half the journeys), `always`, `raw`/`none` |
| `--real-data`, `--train-date`, `--train-number`, `--historic-suite` | real Digitraffic journeys; ordinary day and historic extreme days |
| `--load-checkpoint`, `--free-checkpoint` | pre-trained cosine / Hermite pilots (looked up in `checkpoints/`) |
| `--no-literature` | skip the literature baselines |
| `--anemometer2-x-m X` | position of the second platform anemometer (default 10 m; `0` = station anemometer only) |
| `--grip-mode` | `slip` (default: grip from wheel slip) or `station` |
| `--weather-update` | slow-weather knowledge: `station`, `online` (default) or `oracle` |
| `--eco-config`, `--eco-mode` | eco governor configuration (`off` disables it); `physical` (default) or `rules` |
| `--train-cars N` | distributed-length train with N cars |
| `--pilot-npz`, `--free-pilot-npz` | use a pilot exported by the MASA study |
| `--pin-core C`, `--no-pin-cpu` | CPU core for latency measurements, or no pinning |
| `--plot`, `--dual-plot`, `--data-dir` | output figure and data paths |

### MASA-Safe-RL pilot study

This study needs a separate environment with [MASA-Safe-RL](https://github.com/sacktock/MASA-Safe-RL) (JAX/Flax) installed under `external/`. Run from `deadline_station_trackGen/masa_rail/`:

```bash
python pilot_masa.py --algo TRPO --seed 42 --out OUT_DIR
python eval_pilots.py OUT_DIR/TRPO_pilot.npz result.json
```

## Data sources

- Finnish timetables and infrastructure: [Digitraffic](https://www.digitraffic.fi/) (Fintraffic).
- Weather: [Open-Meteo](https://open-meteo.com/), forecast and ERA5 archive.
- Real lines: [TTOBench](https://github.com/dkouzoup/TTOBench) (Kouzoupis, Pendharkar & Corman, 2023; BSD 2-Clause).

The full reference list is in the paper.
