#!/usr/bin/env bash
# Queue of revision runs for the 16 GB GPU. Resumable: finished jobs are skipped, so the
# same command can be started again after a crash or a reboot.
#
#   bash optimisation/revision_queue.sh 1        # night 1: scaling, gate + param_em, heldout, coarse2fine
#   bash optimisation/revision_queue.sh 2        # after reading the gate: ablation, thermal_team
#   WORKERS=4 LOSS=precond SCHED=cosine bash optimisation/revision_queue.sh 2
#   bash optimisation/revision_queue.sh 3        # 22 Dec plan, experiments 1-4 (about a day)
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
W=${WORKERS:-4}  # stage 3: EM lane only (the thermal lanes use 2 each)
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
3)
  # Plan of 22 Dec, experiments 1-4. Three lanes share the GPU (about 7 processes).
  # Lane A (thermal TEAM): seeds 1 and 2 [exp. 4], multi-resolution thermal [exp. 1],
  #   then the TEAM four-case chain, which needs the thermal seeds [exp. 4].
  (
    stamp "A: thermal_team seeds";  $R run thermal_team --seeds 0 1 2 --workers 2 $EXTRA
    stamp "A: multires thermal";    $R run multires --kinds thermal --workers 1 $EXTRA
    stamp "A: team_chain";          $R run team_chain --workers 1 $EXTRA
  ) &
  # Lane B: parametric thermal model, paper and dense grids, then its held-out chain [exp. 3].
  ( stamp "B: param_thermal"; $R run param_thermal --workers 2 $EXTRA ) &
  # Lane C (EM): preconditioner variants [exp. 2], then multi-resolution EM and the FEM
  #   interpolation baseline [exp. 1], then the parametric model with P = K_re^-1.
  (
    stamp "C: precond_var";         $R run precond_var --workers "$W" $EXTRA
    stamp "C: multires em + fem";   $R run multires --kinds em fem --workers "$W" $EXTRA
    stamp "C: precond_var param";   $R run precond_var --cases param --variants kre --seeds 0 --workers 1 $EXTRA
  ) &
  wait
  for e in thermal_team multires precond_var param_thermal team_chain; do $R summary $e; done
  ;;
*)
  sed -n '2,17p' "$0"; exit 2 ;;
esac
stamp finished
