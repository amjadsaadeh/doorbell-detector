#!/usr/bin/env bash
# Run the training pipeline on the Jetson AGX Orin. Run this from your machine.
#
#   agx.sh deploy   push the current commit to the AGX, sync deps and .env
#   agx.sh start    start pipeline.sh there, detached (survives disconnects);
#                   `start champion` retrains only the champion model
#   agx.sh status   stages so far plus the last log lines
#   agx.sh fetch    bring back the baseline commit, experiments and DVC data
#
# One-time on the AGX: sudo apt install ffmpeg portaudio19-dev
set -euo pipefail
cd "$(dirname "$0")/../.."

HOST=${AGX_HOST:-agx}
DIR=${AGX_DIR:-/mnt/data/projects/doorbell-detector}
BRANCH=$(git rev-parse --abbrev-ref HEAD)
LOG=$DIR/../doorbell-pipeline.log

case "${1:-}" in
  deploy)
    # Straight to the AGX, no GitHub round trip. Not onto the branch itself:
    # git refuses to push to a checked-out branch.
    ssh "$HOST" "git init -q $DIR"
    git push -q "$HOST:$DIR" "+HEAD:refs/incoming/$BRANCH"
    ssh "$HOST" bash -s <<EOF
set -euo pipefail
cd "$DIR"
git config user.name "$(git config user.name)"
git config user.email "$(git config user.email)"
git checkout -q "$BRANCH" 2>/dev/null || git checkout -q -b "$BRANCH" "refs/incoming/$BRANCH"
git merge -q --ff-only "refs/incoming/$BRANCH"
~/.local/bin/uv sync --python 3.12
git log --oneline -1
EOF
    scp -pq .env "$HOST:$DIR/.env"
    ssh "$HOST" "chmod 600 $DIR/.env"
    ;;
  start)
    MODE=${2:-full}
    [[ $MODE == full || $MODE == champion ]] || { echo "unknown mode '$MODE' (full|champion)" >&2; exit 2; }
    # ';' not '&&': backgrounding a whole && list keeps ssh's stdout open
    ssh "$HOST" "cd $DIR || exit 1; nohup setsid ops/agx/pipeline.sh $MODE > $LOG 2>&1 < /dev/null &"
    sleep 3
    ssh "$HOST" "tail -n 3 $LOG"
    ;;
  status)
    ssh "$HOST" "grep -aE '^===|^fold |^val_f1|Traceback' $LOG | tail -n 30; echo ---; tail -c 600 $LOG | tr '\\r' '\\n' | tail -n 3; echo ---; tail -n 1 $DIR/../doorbell-tegrastats.log 2>/dev/null | grep -oE 'RAM [^ ]+|CPU \\[[^]]*\\]|GR3D_FREQ [^ ]+'"
    ;;
  fetch)
    git fetch "$HOST:$DIR" "$BRANCH"
    # Not --ff-only: commits made here during the run are normal
    git merge --no-edit FETCH_HEAD
    git fetch "$HOST:$DIR" 'refs/exps/*:refs/exps/*'
    set -a; source .env; set +a
    uv run dvc pull
    ;;
  *) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 2 ;;
esac
