#!/usr/bin/env bash
# Reproduce every experiment, table and figure of the paper from scratch.
#
# Usage (from the root of the package):
#     bash experiments/reproduce.sh            # every step, then summary and figures
#     bash experiments/reproduce.sh practice   # only the named steps
#
# Each step writes results/<step>.csv and, when it finishes, results/<step>.done;
# steps with a .done file are skipped, so the script can be stopped and resumed.
# imopse_s*, quality, error, proxy, training and cold_* also continue an interrupted run.
# Run sequentially with two cores, the whole set takes about 26 hours; README.md
# shows how to split it into parallel groups. When run with step names, the script
# stops after those steps; run it once more without arguments to finish the
# remaining steps (the comparison with PQC Planner needs practice, imopse_s* and
# hospital) and to build results/summary.md and results/figures/.
#
# Optional variables:
#     TH=2   CP-SAT search threads (the paper uses 2)
#     JOBS=4 parallel single-core runs in the steps of Section 6.5
#
# The time limits are those of the paper. Since the SA and CP-SAT stop on time,
# figures may differ slightly on another machine, more so on the instances where
# CP-SAT does not prove optimality; the conclusions do not change.
set -u
cd "$(dirname "$0")/.."
# Python: PY if given; otherwise "python" inside a virtual environment (Windows
# venvs have no python3) and "python3" elsewhere. Under Windows, run this script
# with Git Bash and the venv activated.
PY=${PY:-$([ -n "${VIRTUAL_ENV:-}" ] && echo python || echo python3)}
export PYTHONUTF8=1                 # same text encoding on Windows as on Linux
R="$PY -u experiments/run_experiments.py"
TH=${TH:-2}
JOBS=${JOBS:-4}     # parallel single-core runs of compare_methods.py
CM="$PY -u experiments/compare_methods.py"
M="--methods sa cpsat --threads $TH"
G="--n 40 --workers 5 --gamma 1.2 --p-proxy 0.3"
mkdir -p results
LOG=results/reproduce${1:+_$1}.log

ONLY=" $* "         # step names given on the command line (empty = all)

step() {            # step <name> <command...>
    local n=$1; shift
    [ "$ONLY" != "  " ] && [[ "$ONLY" != *" $n "* ]] && return
    local mark=results/$n.done
    [ -f "$mark" ] && { echo "-- $n already done"; return; }
    echo "== $n $(date '+%d/%m %H:%M')" | tee -a $LOG
    "$@" >> $LOG 2>&1 && touch "$mark" || echo "!! $n failed; see $LOG" | tee -a $LOG
}

# --- 6.5 Tuning of the SA and of the LNS (tuning instances, seeds 1000..) -----
# Run first: if a configuration is significantly better than the default one,
# set it as the default in pqcplan/sa.py or pqcplan/lns.py before the rest.
step tune_sa $CM --set tune --tune sa --n 40 200 --instances 5 --reps 2 --jobs $JOBS --resume --out tune_sa.csv
step tune_lns $CM --set tune --tune lns --n 40 200 --instances 5 --reps 2 --jobs $JOBS --resume --out tune_lns.csv
step tune_ga $CM --set tune --tune ga --n 40 200 --instances 5 --reps 2 --jobs $JOBS --resume --out tune_ga.csv
# The best GA configuration lay on the border of the grid: a second grid around it.
step tune_ga2 $CM --set tune --tune ga2 --n 40 200 --instances 5 --reps 2 --jobs $JOBS --resume --out tune_ga2.csv
# Selection rule: keep the default configuration unless it is significantly worse
# (Holm-adjusted one-sided Wilcoxon, 5%) than the configuration with the best mean
# rank. Result: SA and LNS keep their defaults; the GA uses a population of 20 and a
# mutation probability of 0.5 (Section 6.5, results/methods_summary.md).

# --- 6.5 Comparison of SA, GA, LNS, SA + LNS, SA + CP-SAT and CP-SAT ----------
# Same time budget B(n) = max(60, 1.5 n) s and one core per run.
step methods_quality $CM --set quality --reps 3 --jobs $JOBS --resume --out methods_quality.csv
step methods_imopse $CM --set imopse --reps 3 --jobs $JOBS --resume --out methods_imopse.csv
# Runs with CP-SAT on 500 or more assets use up to 1.5 GB each and run HEAVY_JOBS at a time.
step methods_scale $CM --set scale --n 100 200 500 1000 --instances 5 --reps 3 --jobs $JOBS --resume \
    --heavy-jobs ${HEAVY_JOBS:-2} --methods sa ga sa_lns sa_cpsat cpsat --out methods_scale.csv

# --- 6.1 Current practice: 25 generated instances and GitLab -------------------
step practice $R practice $G --seeds 25 --time-limit 60 $M --out practice.csv

# --- 6.1 iMOPSE d36 benchmark, three risk draws --------------------------------
for s in 0 1 2; do
    step imopse_s$s $R imopse data/imopse/d36/*.def --gamma 1.2 --time-limit 60 \
        --methods rules sa cpsat --threads $TH --seed $s --resume --out imopse_s$s.csv
done

# --- 6.2 and 6.3 Value of each element of the model (ablation), three groups ---
step ablation_a $R ablation $G --seeds 25 --time-limit 60 $M --variants full no_skills --out ablation_a.csv
step ablation_b $R ablation $G --seeds 25 --time-limit 60 $M --variants no_dependencies no_vendor_dates \
    --out ablation_b.csv
step ablation_c $R ablation $G --seeds 25 --time-limit 60 $M --variants linear_cost classical_cost \
    --out ablation_c.csv

# --- 6.4 Quality of the SA (36 instances of 20 to 40 assets) -------------------
step quality $R quality --resume --methods rules sa cpsat --n 20 30 40 --workers 3 5 \
    --gamma 1.0 1.3 --seeds 3 --time-limit 60 --threads $TH --out quality.csv

# --- 6.4 The model without starting from any rule (cold start) -----------------
step cold_generated $R cold --cold-set generated $G --seeds 25 --time-limit 60 --threads $TH \
    --out cold_generated.csv
step cold_imopse $R cold --cold-set imopse data/imopse/d36/*.def --gamma 1.2 --seed 0 --time-limit 60 \
    --threads $TH --resume --out cold_imopse.csv
step cold_large $R cold --cold-set large --n 500 --workers 20 --gamma 1.2 --seeds 3 --time-limit 750 \
    --resume --out cold_large.csv

# --- 6.2 Data (error, CRQC scenario) and 6.3 execution (deadline, disruptions) --
# All on the same 25 generated instances as the other experiments.
step error $R error $G --seeds 25 --levels 0.5 1 2 --draws 3 --time-limit 30 $M --resume --out error.csv
step execution $R execution $G --seeds 25 --levels 0.25 0.5 1 --draws 4 --replan-time 15 \
    --time-limit 60 $M --out execution.csv
step scenario $R scenario $G --seeds 25 --time-limit 60 $M --out scenario.csv
step deadline $R deadline $G --seeds 25 --time-limit 60 $M --out deadline.csv
# Large inventories (100 to 1,000 assets, with the deadline of the criticality
# plan) are now part of methods_scale above.

# --- 7.4 GitLab: proxies (also on 8 generated instances) and stability ---------
step proxy $R proxy $G --seeds 25 --time-limit 30 $M --resume --out proxy.csv
step sensitivity $R sensitivity --draws 30 --time-limit 15 $M --out sensitivity_gitlab.csv
step gitlab $R gitlab --time-limit 60 $M --out gitlab.csv

# --- 7.1-7.3 Hospital: team size, parameter error, vendor dates and training ---
step hospital $R hospital --teams 9 5 4 3 --ref-team 4 --levels 0.5 1 2 --draws 5 --advance 6 \
    --time-limit 60 $M --out hospital.csv
step training $R training --ref-team 4 --train-eta 0.6 --depth-gain 0.5 --time-limit 60 $M \
    --resume --out training.csv

# --- 6.1 PQC Planner (reimplementation) and its sensitivity --------------------
# Needs the results of practice, imopse_s0/1/2 and hospital.
step pqc_planner $PY -u experiments/compare_pqc_planner.py
step pqc_planner_sensitivity $PY -u experiments/compare_pqc_planner.py --sets practice hospital \
    --phases 4 8 12 0 --scores delay_cost criticality --capacity cumulative \
    --out pqc_planner_sensitivity.csv
step error_pqc_planner $PY -u experiments/error_pqc_planner.py   # needs error.csv
step scale_pqc_planner $PY -u experiments/scale_pqc_planner.py   # needs methods_scale.csv
# Longer time limit for both on the 1,000-asset inventories (T = 6,000 s, one core each, without the
# deadline) and combined use (the model starts from the plan of PQC Planner): exploratory, Section 6.4.
step scale_pqc_planner_t6000 $PY -u experiments/scale_pqc_planner.py --sizes 1000 --time-limit 6000
step scale_long $PY -u experiments/scale_long.py --no-deadline --sa-time 3000 --sa-stall --max-lns 3000
step scale_combined $PY -u experiments/scale_combined.py --jobs $JOBS   # needs scale_pqc_planner_t6000.csv

# --- Not reported in the paper (only when named) ---------------------------------
# methods_evals: SA and GA with the machine-independent budgets of Kolisch and
#   Hartmann (2006): 1,000, 5,000 and 50,000 decoded plans, on the quality and iMOPSE sets.
if [[ "$ONLY" == *" methods_evals "* ]]; then
    for E in 1000 5000 50000; do
        step methods_evals_q$E $CM --set quality --reps 3 --jobs $JOBS --resume --max-evals $E \
            --out methods_evals_quality_$E.csv
        step methods_evals_i$E $CM --set imopse --reps 3 --jobs $JOBS --resume --max-evals $E \
            --out methods_evals_imopse_$E.csv
    done
fi
# large_default: the 500-asset runs with the default calibration of the SA
#   temperature, which motivates calibrating only with feasible neighbours (Section 4.3).
# error25: superseded (error now runs on all 25 instances).
[[ "$ONLY" == *" large_default "* ]] && step large_default $R large --n 500 --workers 20 --gamma 1.2 \
    --seeds 3 --time-limit 1200 --out large_default.csv
[[ "$ONLY" == *" error25 "* ]] && step error25 $R error $G --seeds 25 --levels 0.5 1 2 --draws 3 \
    --time-limit 30 $M --out error_25.csv

# --- Summary and figures --------------------------------------------------------
[ "$ONLY" != "  " ] && { echo "Selected steps finished. Run without arguments to finish the rest and build the summary and figures."; exit 0; }
echo "== summary and figures $(date '+%d/%m %H:%M')" | tee -a $LOG
$PY experiments/analyze.py > /dev/null      # results/summary.md
$PY experiments/analyze_methods.py results/methods_quality.csv results/methods_imopse.csv \
    results/methods_scale.csv $(ls results/methods_evals_*.csv 2>/dev/null) \
    --tune results/tune_sa.csv results/tune_lns.csv results/tune_ga.csv results/tune_ga2.csv \
    > /dev/null   # results/methods_summary.md
$PY experiments/figures.py                  # results/figures/*.pdf, *.png
echo "FINISHED $(date '+%d/%m %H:%M')" | tee -a $LOG
