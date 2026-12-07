#!/usr/bin/env bash
# Runs everything that remains after the comparison of methods, without supervision:
#   1. waits until methods_scale has finished;
#   2. runs the experiments of Sections 6.1-7.4 in two rounds of four parallel
#      groups (each group uses about two cores and little memory);
#   3. runs PQC Planner and, with reproduce.sh without arguments, builds the
#      summaries and the figures (finished steps are skipped).
# Usage (from the repository root): under Linux or WSL,
#   bash experiments/after_scale.sh 2>&1 | tee results/after_scale.log
# and under Windows, with the venv activated, the same with Git Bash:
#   & "C:\Program Files\Git\bin\bash.exe" -c "bash experiments/after_scale.sh 2>&1 | tee results/after_scale.log"
cd "$(dirname "$0")/.." || exit 1
R="bash experiments/reproduce.sh"
echo "waiting for methods_scale $(date '+%d/%m %H:%M')"
while [ ! -f results/methods_scale.done ]; do sleep 300; done     # written when methods_scale ends
echo "== round 1 $(date '+%d/%m %H:%M')"
$R practice imopse_s0 imopse_s1 &
$R imopse_s2 quality error &
$R scenario deadline proxy sensitivity gitlab hospital &
$R ablation_a ablation_b &
wait
echo "== round 2 $(date '+%d/%m %H:%M')"
$R ablation_c training &
$R execution &
$R cold_generated cold_large &
$R cold_imopse &
wait
echo "== PQC Planner, summaries and figures $(date '+%d/%m %H:%M')"
$R pqc_planner pqc_planner_sensitivity
$R
echo "== all finished $(date '+%d/%m %H:%M')"
