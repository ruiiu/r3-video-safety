#!/usr/bin/env bash
# Copy run results from a remote GPU host to this machine. scripts/results_files.sh (run on the host) decides what may
# leave: text only, never a video, frame, latent or checkpoint.
#   bash scripts/pull_results.sh HOST [DEST]          # default DEST: outputs/pod_snapshot (git-ignored)
#   ROOTS="runs/wan13b_seed0/eval logs" bash scripts/pull_results.sh HOST
# A later pull overwrites files in place; files deleted on the volume stay here. Paths Windows cannot hold (SAFREE's
# per-video diagnostics, named by video id) stay packed in DEST/odd_names.tar.gz with their names intact.
set -euo pipefail
HOST=${1:?usage: pull_results.sh HOST [DEST]}; DEST=${2:-outputs/pod_snapshot}
REMOTE_REPO=${REMOTE_REPO:-/workspace/r3-video-safety}
cd "$(dirname "$0")/.."
mkdir -p "$DEST"
ssh "$HOST" "ROOTS='${ROOTS:-runs logs}' bash '$REMOTE_REPO/scripts/results_files.sh'"
ssh "$HOST" 'cd /workspace && tar --null -T /tmp/results_safe.lst -cf - | gzip -1' | tar -xzf - -C "$DEST"
ssh "$HOST" 'cd /workspace && tar --null -T /tmp/results_odd.lst -cf - | gzip -1' > "$DEST/odd_names.tar.gz"
date -u +"%F %T UTC from $HOST" > "$DEST/PULLED_AT.txt"
echo "[pull_results] $(find "$DEST" -type f | wc -l) files, $(du -sh "$DEST" | cut -f1) in $DEST"
