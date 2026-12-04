#!/bin/bash
# 5.z0h_training — run order (self-contained):
#   1) 5.OPT-c/run_opt_c.py   train OPT (c=0.13) + OPT-c (trained c)
#   2) 6.NN-c/run_nn_c.py     train NN-c (NN replaces zh)
#   3) 7_plot_model_output.py build Figure (a): model outputs (Obs/EST/OPT/OPT-c/NN-c)
#   4) 8_plot_summary.py      build Figures (b) zh-contour, (c) zh-ustar
#   5) 9_summary.py           write summary.log (params + Loss)
# Steps 3-4 are the plotting pipeline; step 5 is optional (produces summary.log).
set -e
set -e
cd /Users/hsc/Paper📑/Submission/paper-2026-lsm-diff-energy
VENV=.venv/bin/python
LOG=Experiments/2.parameter_optimization/5.z0h_training/train.log
echo "[$(date)] === start 5.OPT-c ===" >> "$LOG"
$VENV "Experiments/2.parameter_optimization/5.z0h_training/5.OPT-c/run_opt_c.py" >> "$LOG" 2>&1
echo "[$(date)] === done 5.OPT-c ===" >> "$LOG"
echo "[$(date)] === start 6.NN-c ===" >> "$LOG"
$VENV "Experiments/2.parameter_optimization/5.z0h_training/6.NN-c/run_nn_c.py" >> "$LOG" 2>&1
echo "[$(date)] === done 6.NN-c ===" >> "$LOG"
echo "[$(date)] === start plot_model_output (Figure a) ===" >> "$LOG"
$VENV "Experiments/2.parameter_optimization/5.z0h_training/7_plot_model_output.py" >> "$LOG" 2>&1
echo "[$(date)] === done plot_model_output ===" >> "$LOG"
echo "[$(date)] === start plot_summary (Figures b, c) ===" >> "$LOG"
$VENV "Experiments/2.parameter_optimization/5.z0h_training/8_plot_summary.py" --only "b c" >> "$LOG" 2>&1
echo "[$(date)] === OPT DONE ===" >> "$LOG"
