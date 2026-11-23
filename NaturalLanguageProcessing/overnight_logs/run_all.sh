#!/bin/zsh
cd /Users/victor/Desktop/isef/NaturalLanguageProcessing
P=/opt/homebrew/Caskroom/miniforge/base/envs/isef/bin/python
L=overnight_logs/run.log
( while true; do echo "[$(date '+%H:%M')] $(pmset -g batt | sed -n '1p;2p' | tr '\n' ' ' | cut -c1-110) | $(pmset -g therm | grep -i 'CPU_Speed_Limit\|warning level' | tr '\n' ' ')" >> overnight_logs/power.log; sleep 600; done ) &
WATCH=$!
for nb in MHN-Tied-large-seq2seq.ipynb MHN-Untied-large-seq2seq.ipynb MHN-helsinki-large.ipynb; do
  echo "=== $(date) start $nb" >> $L
  $P overnight_logs/run_notebook.py $nb >> $L 2>&1
  echo "=== $(date) end $nb (exit $?)" >> $L
done
kill $WATCH
echo "=== $(date) chain finished" >> $L
