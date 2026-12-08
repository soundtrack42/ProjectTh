#!/bin/bash
# Full benchmark: 9 suites x 3 seed pairs (TTOBench lines with measured weather), 2 timing repeats of run 1 per suite
# (latency = minimum over the three identical runs), eco-off runs (methods 2-7); 6 jobs at a time, one per physical core.
R=${ELECT_RESULTS:-$(cd "$(dirname "$0")/../results" && pwd)}
B=$R/bench4; L=$R/corelocks4; mkdir -p $B $R/off4 $L; rm -rf $L/*
J=$R/jobs_b4; : > $J
S=${ELECT_SUITES:-"FI real vaq syn CN_Songjiazhuang_Yizhuang CH_StGallen_Wil CH_Fribourg_Bern SE_Vasteras_Kolback"}
for s in $S; do for i in 1 2 3; do echo "$s $i" >> $J; done; done
for s in $S; do for t in t2 t3; do echo "$s 1 $t" >> $J; done; done
for k in real syn; do for i in 1 2 3; do echo "off_$k $i" >> $J; done; done
echo "[$(date +%H:%M)] start $(wc -l < $J) jobs"
cat $J | xargs -P 6 -L 1 bash "$(dirname "$0")/one_b4.sh"
echo "[$(date +%H:%M)] BENCH4_DONE"
