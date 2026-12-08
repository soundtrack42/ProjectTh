#!/bin/bash
# Real-world suite on real Finnish track, three seed pairs (as the other suites).
# Usage: bash real_lines/run_finland.sh            (WAIT=1 waits until no other benchmark is running, so latencies are clean)
# Outputs: data_real_lines/FI_digitraffic/run{1,2,3}/real_world_api_*.csv, run{1,2,3}.log, agg.json
set -u
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$PROJ/../.venv/bin/python}"
OUT="${OUT:-$PROJ/data_real_lines}/FI_digitraffic"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "${WAIT:-0}" = 1 ]; then
  while pgrep -f "real_lines_benchmark.py|dynamic_railroad_mpc.py|vaquero_track_benchmark.py" >/dev/null; do sleep 60; done
fi
cd "$PROJ"; mkdir -p "$OUT"
run() { # run# suffix cos free core
  LIT_CKPT_SUFFIX=$2 nice -n 5 "$PY" real_lines/finland_benchmark.py --out "$OUT/run$1" \
    --load-checkpoint "$3" --free-checkpoint "$4" --pin-core "$5" \
    --plot "$OUT/p_$1.png" --dual-plot "$OUT/pd_$1.png" > "$OUT/run$1.log" 2>&1
  echo "[run_finland] run$1 exit $?"
}
run 1 ""  best_ppo_cosine_pilot.pt best_ppo_free_pilot.pt 11 & sleep 45
run 2 _r2 best_base_cos_s7.pt      best_base_free_s107.pt  9 & sleep 45
run 3 _r3 best_base_cos_s77.pt     best_base_free_s142.pt  7 & wait
"$PY" real_lines/aggregate.py "$OUT"
echo FINLAND_DONE
