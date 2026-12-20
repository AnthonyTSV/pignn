#!/usr/bin/env bash
# Queue of revision runs for the 16 GB GPU. Resumable: finished jobs are skipped, so the
# same command can be started again after a crash or a reboot.
#
#   bash optimisation/revision_queue.sh 1        # night 1: scaling, gate + param_em, heldout, coarse2fine
#   bash optimisation/revision_queue.sh 2        # after reading the gate: ablation, thermal_team
#   WORKERS=4 LOSS=precond SCHED=cosine bash optimisation/revision_queue.sh 2
#
# Run it detached so it survives logging out, e.g.
#   nohup bash optimisation/revision_queue.sh 1 > results/revision/queue1.log 2>&1 &
#
# Environment: PY (python, default "python"), WORKERS (concurrent jobs, default 4),
# LOSS / SCHED (stage 2 and param_em: EM loss and schedule, default precond / cosine),
# EXTRA (extra arguments for every run, e.g. "--tf32").
set -u
cd "$(dirname "$0")/.."
mkdir -p results/revision
PY=${PY:-python}
W=${WORKERS:-4}
LOSS=${LOSS:-precond}
SCHED=${SCHED:-cosine}
EXTRA=${EXTRA:-}
R="$PY optimisation/run_revision.py"
stamp() { echo "=== $(date '+%F %T') $*"; }

case "${1:-}" in
1)
  # Timing first, while nothing else uses the GPU (one job at a time).
  stamp scaling;     $R run scaling $EXTRA
  # The gate grid and the parametric EM model share the GPU.
  stamp "gate + param_em"
  $R run gate --workers "$W" $EXTRA &
  $R run param_em --losses "$LOSS" --schedules "$SCHED" --workers 1 $EXTRA &
  wait
  # Needs param_em; falls back to thermal-only jobs if that checkpoint is missing.
  stamp heldout;     $R run heldout --workers 2 $EXTRA
  stamp coarse2fine; $R run coarse2fine --workers 2 $EXTRA
  $R summary all
  ;;
2)
  stamp "ablation ($LOSS, $SCHED)"
  $R run ablation --losses "$LOSS" --schedules "$SCHED" --workers "$W" $EXTRA &
  stamp thermal_team
  $R run thermal_team --workers 1 $EXTRA &
  wait
  $R summary all
  ;;
*)
  sed -n '2,16p' "$0"; exit 2 ;;
esac
stamp finished
