#!/bin/bash
# Full benchmark on every real line x the three seed pairs used for the other suites (as data_vaquero/run.sh).
# Usage (from anywhere):  bash real_lines/run_all.sh [line ...]     default: the four lines long enough for the journeys
# Outputs: data_real_lines/<line>/run{1,2,3}_syn/*.csv and run{1,2,3}.log; then real_lines/aggregate.py summarises.
set -u
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$PROJ/../.venv/bin/python}"
OUT="${OUT:-$PROJ/data_real_lines}"          # set OUT/PY to run from a code snapshot
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
LINES=("$@")
[ ${#LINES[@]} -eq 0 ] && LINES=(CN_Songjiazhuang_Yizhuang CH_StGallen_Wil CH_Fribourg_Bern SE_Vasteras_Kolback)
NCORE=$(nproc)
cd "$PROJ"
core=0
run() { # line run# suffix cos free
  local out="$OUT/$1"; mkdir -p "$out"
  LIT_CKPT_SUFFIX=$3 nice -n 5 "$PY" real_lines/real_lines_benchmark.py --line "$1" \
    --load-checkpoint "$4" --free-checkpoint "$5" --pin-core $((core % NCORE)) \
    --data-dir "$out/run$2" --plot "$out/p_$2.png" --dual-plot "$out/pd_$2.png" > "$out/run$2.log" 2>&1
  echo "[run_all] $1 run$2 exit $?"
}
for L in "${LINES[@]}"; do
  run "$L" 1 ""  best_ppo_cosine_pilot.pt best_ppo_free_pilot.pt & core=$((core + 1)); sleep 20
  run "$L" 2 _r2 best_base_cos_s7.pt      best_base_free_s107.pt & core=$((core + 1)); sleep 20
  run "$L" 3 _r3 best_base_cos_s77.pt     best_base_free_s142.pt & core=$((core + 1)); sleep 20
done
wait
for L in "${LINES[@]}"; do "$PY" real_lines/aggregate.py "$OUT/$L"; done
echo REAL_LINES_DONE
