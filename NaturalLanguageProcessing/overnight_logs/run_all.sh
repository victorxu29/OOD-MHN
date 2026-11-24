#!/bin/zsh
cd /Users/victor/Desktop/isef/NaturalLanguageProcessing
P=/opt/homebrew/Caskroom/miniforge/base/envs/isef/bin/python
L=overnight_logs/run.log
# every 5 min: battery, thermal limit, free memory and swap
( while true; do echo "[$(date '+%H:%M')] $(pmset -g batt | sed -n '1p;2p' | tr '\n' ' ' | cut -c1-110) | $(pmset -g therm | grep -i 'CPU_Speed_Limit\|warning level' | tr '\n' ' ') | $(memory_pressure | tail -1) | $(sysctl -n vm.swapusage | cut -c1-45)" >> overnight_logs/power.log; sleep 300; done ) &
WATCH=$!
# notebooks to run, in order; the chain stops at the first one that fails
for nb in notebooks/MHN-nllb.ipynb ../ImageDetection/MHN-Untied-large-ViT.ipynb; do
  echo "=== $(date) start $nb" >> $L
  $P overnight_logs/run_notebook.py $nb >> $L 2>&1
  code=$?
  echo "=== $(date) end $nb (exit $code)" >> $L
  if [ $code -ne 0 ]; then echo "=== chain stopped: $nb failed" >> $L; break; fi
done
kill $WATCH
echo "=== $(date) chain finished" >> $L
