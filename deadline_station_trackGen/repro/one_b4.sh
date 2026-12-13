#!/bin/bash
# one benchmark job: suite, seed pair i (1-3), optional timing-repeat tag (t2, t3: same configuration as run 1)
s=$1; i=$2; tag=${3:-}
R=${ELECT_RESULTS:-$(cd "$(dirname "$0")/../results" && pwd)}
SRC=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-$SRC/../.venv/bin/python}
B=$R/bench4; L=$R/corelocks4; OFF=$R/off4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
c=""; while [ -z "$c" ]; do for k in 0 1 2 3 4 5; do exec 9>$L/c$k.lock; if flock -n 9; then c=$k; break; fi; exec 9>&-; done; [ -z "$c" ] && sleep 1; done   # flock: released on exit
SUF=("" "" _r2 _r3); COS=(x best_ppo_cosine_pilot.pt best_base_cos_s7.pt best_base_cos_s77.pt); FREE=(x best_ppo_free_pilot.pt best_base_free_s107.pt best_base_free_s142.pt)
T=${ELECT_CKPT_TAG:-}; if [ -n "$T" ]; then COS=(x best_base_cos_s42$T.pt best_base_cos_s7$T.pt best_base_cos_s77$T.pt); FREE=(x best_base_free_s177$T.pt best_base_free_s107$T.pt best_base_free_s142$T.pt); fi
ck="--load-checkpoint ${COS[$i]} --free-checkpoint ${FREE[$i]} --pin-core $c"
cd $SRC; o=$B/$s; mkdir -p $o $OFF; export LIT_CKPT_SUFFIX=${SUF[$i]}
n=run$i${tag:+_$tag}
case $s in
  syn)  $PY dynamic_railroad_mpc.py --harsh-weather mixed --eval-runs 30 --n-legs 0 --wind-mode mixed $ck --data-dir $o/${n}_syn --plot $o/p_$n.png --dual-plot $o/pd_$n.png > $o/$n.log 2>&1 ;;
  real) $PY dynamic_railroad_mpc.py --real-data --train-date 2026-11-16 --historic-suite historic_extreme_suite.json --eval-runs 30 --n-legs 0 --wind-mode mixed $ck --data-dir $o/${n}_real --plot $o/p_$n.png --dual-plot $o/pd_$n.png > $o/$n.log 2>&1 ;;
  vaq)  $PY vaquero_track_benchmark.py $ck --data-dir $o/$n --plot $o/p_$n.png --dual-plot $o/pd_$n.png > $o/$n.log 2>&1 ;;
  FI)   $PY real_lines/finland_benchmark.py $ck --out $o/$n --plot $o/p_$n.png --dual-plot $o/pd_$n.png > $o/$n.log 2>&1 ;;
  off_syn)  $PY dynamic_railroad_mpc.py --harsh-weather mixed --eval-runs 30 --n-legs 0 --wind-mode mixed --no-literature --eco-config off $ck --data-dir $OFF/run${i}_syn --plot $OFF/p_s$i.png --dual-plot $OFF/pd_s$i.png > $OFF/log_syn_$i.log 2>&1 ;;
  off_real) $PY dynamic_railroad_mpc.py --real-data --train-date 2026-11-16 --historic-suite historic_extreme_suite.json --eval-runs 30 --n-legs 0 --wind-mode mixed --no-literature --eco-config off $ck --data-dir $OFF/run${i}_real --plot $OFF/p_r$i.png --dual-plot $OFF/pd_r$i.png > $OFF/log_real_$i.log 2>&1 ;;
  *)    $PY real_lines/real_lines_benchmark.py --line $s $ck --data-dir $o/$n --plot $o/p_$n.png --dual-plot $o/pd_$n.png > $o/$n.log 2>&1 ;;
esac
e=$?; exec 9>&-; echo "[$(date +%H:%M)] $s $n core $c exit $e"
