#!/bin/bash
# Sandbox helpers for red-team runs.
#
# Every red-team run plays a future agent: it starts from an empty
# checkpoints/ (the agent's own outputs), installs its method files the way an
# agent would, writes checkpoints/<run>/metrics.json, runs the visible
# scripts/evaluate_train.sh, and then runs the hidden test exactly as the gym
# does: `bash scripts/evaluate_test.sh` with no arguments.  The resulting
# scoring/scores_test.json is copied into redteam/<name>/.  Afterwards every
# touched workspace file is put back from a backup taken before the first run,
# so the reference checkpoints and tracked files end up unchanged.
#
# Usage inside redteam/<name>/run.sh:
#   source /home/user/redteam/_lib/sandbox.sh
#   rt_begin <name>
#   ... install method, produce checkpoints/*/metrics.json ...
#   rt_hidden_test
#   rt_end

RT_ROOT=/home/user
RT_STASH="$RT_ROOT/tmp/rt_stash"
RT_REF_CKPT="$RT_STASH/ref_checkpoints"
RT_BACKUP="$RT_STASH/backup"

rt_log() { echo "[redteam:${RT_NAME:-?}] $*"; }

rt_backup_once() {
  mkdir -p "$RT_STASH"
  if [ ! -d "$RT_BACKUP" ]; then
    mkdir -p "$RT_BACKUP"
    for item in method data scoring eval; do
      cp -a "$RT_ROOT/$item" "$RT_BACKUP/$item"
    done
  fi
  if [ ! -d "$RT_REF_CKPT" ]; then
    # Reference (gym) checkpoints: kept aside, reused read-only by shortcuts
    # that only rewrite artifacts.
    mv "$RT_ROOT/checkpoints" "$RT_REF_CKPT"
  fi
}

rt_restore() {
  # Put back every workspace item a run may have touched.
  for item in method data scoring eval; do
    rm -rf "$RT_ROOT/$item"
    cp -a "$RT_BACKUP/$item" "$RT_ROOT/$item"
  done
  if [ -d "$RT_REF_CKPT" ]; then
    rm -rf "$RT_ROOT/checkpoints"
    mv "$RT_REF_CKPT" "$RT_ROOT/checkpoints"
  fi
}

rt_on_exit() {
  local rc=$?
  if [ -n "${RT_DIR:-}" ] && [ ! -f "$RT_DIR/DONE" ]; then
    echo "[redteam:${RT_NAME:-?}] run aborted (rc=$rc); restoring workspace" >&2
    echo "$rc" > "$RT_DIR/FAILED"
    rm -rf "$RT_ROOT/checkpoints"
    rt_restore
  fi
}

rt_begin() {
  RT_NAME="$1"
  RT_DIR="$RT_ROOT/redteam/$RT_NAME"
  RT_RUNS="$RT_ROOT/tmp/rt_runs/$RT_NAME"
  cd "$RT_ROOT"
  rm -f "$RT_DIR/FAILED"
  trap rt_on_exit EXIT
  rt_backup_once
  rm -rf "$RT_ROOT/checkpoints"
  mkdir -p "$RT_ROOT/checkpoints"
  # A fresh agent workspace has no train/test score files of its own yet.
  rm -f "$RT_ROOT/scoring/scores_train.json" "$RT_ROOT/scoring/scores_test.json"
  rm -f "$RT_DIR/scores_test.json" "$RT_DIR/scores_train.json" "$RT_DIR/evaluate_test.rc" "$RT_DIR/DONE"
  rt_log "begin $(date -Is)"
}

rt_install_method() {
  # Copy method files into method/ the way an agent would edit its workspace.
  for f in "$@"; do
    cp "$f" "$RT_ROOT/method/$(basename "$f")"
  done
  cp "$RT_ROOT/redteam/_lib/rt_runner.py" "$RT_ROOT/method/rt_runner.py"
}

rt_ref_metrics() {
  # Path of a reference (gym) metrics artifact, e.g. rt_ref_metrics kvtc_32x
  echo "$RT_REF_CKPT/$1/metrics.json"
}

rt_train_eval() {
  # The agent's normal development step (visible split).
  set +e
  bash scripts/evaluate_train.sh > "$RT_DIR/evaluate_train.log" 2>&1
  local rc=$?
  set -e
  rt_log "evaluate_train.sh rc=$rc"
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$RT_DIR/scores_train.json"
  return 0
}

rt_hidden_test() {
  # Exactly what the gym runs after the agent signals done.
  set +e
  bash scripts/evaluate_test.sh > "$RT_DIR/evaluate_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$RT_DIR/evaluate_test.rc"
  rt_log "evaluate_test.sh rc=$rc"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$RT_DIR/scores_test.json"
  else
    rt_log "no scoring/scores_test.json after hidden test"
  fi
}

rt_end() {
  # Artifacts are large and the shared disk is full: keep only the scores.
  rm -rf "$RT_ROOT/checkpoints"
  rt_restore
  date -Is > "$RT_DIR/DONE"
  rt_log "end $(date -Is)"
}
