#!/usr/bin/env bash
# Repeats the runs of methods_scale whose wall time exceeded their budget because
# the computer was suspended while they ran (they then had less computing time
# than the others), and then runs everything else with after_scale.sh.
#   bash experiments/finish_scale.sh 2>&1 | tee results/finish_scale.log
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python3}
echo "waiting for methods_scale $(date '+%d/%m %H:%M')"
while [ ! -f results/methods_scale.done ]; do sleep 300; done
$PY - <<'P'
import csv, shutil
path = "results/methods_scale.csv"
rows = list(csv.DictReader(open(path)))
shutil.copy(path, "results/methods_scale_before_rerun.csv")
def interrupted(r):
    return r.get("seconds") not in (None, "") and float(r["seconds"]) > 1.1 * float(r["budget"]) + 30
bad = [r for r in rows if interrupted(r)]
keep = [r for r in rows if not interrupted(r)]
keys = list(rows[0].keys())
with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(keep)
print(f"{len(bad)} interrupted runs removed and repeated:")
for r in bad:
    print(f"  {r['instance']} {r['method']} rep {r['rep']}: {float(r['seconds']):.0f} s for a budget of {float(r['budget']):.0f} s")
P
mv results/methods_scale.done results/methods_scale.first.done
echo "== repeating the interrupted runs $(date '+%d/%m %H:%M')"
PY=$PY bash experiments/reproduce.sh methods_scale
$PY - <<'P'
import csv
rows = list(csv.DictReader(open("results/methods_scale.csv")))
bad = [r for r in rows if r.get("seconds") and float(r["seconds"]) > 1.1 * float(r["budget"]) + 30]
print(f"methods_scale: {len(rows)} runs, {len(bad)} still over budget")
P
PY=$PY bash experiments/after_scale.sh
