#!/usr/bin/env bash
# results_files.sh (on the pod): the run results that may leave the volume, for scripts/pull_results.sh. Text only
# (metrics, analyses, labels, manifests, jobs, logs, .done markers): directories that hold videos, frames, latents or
# weights are pruned, files are kept by extension, and a file that embeds image data (data URLs, base64) is dropped, so
# no generated video or frame ever leaves the volume. Writes /tmp/results_safe.lst and /tmp/results_odd.lst (paths
# Windows cannot hold), NUL-separated and relative to /workspace, and prints the counts. ROOTS (default "runs logs")
# limits the walk. Read-only on the volume.
set -euo pipefail
cd /workspace
ROOTS=${ROOTS:-runs logs}
T=$(mktemp) IMG=$(mktemp)
# shellcheck disable=SC2086
find $ROOTS \
  \( -type d \( -name videos -o -name latents -o -name frames -o -name clips -o -name checkpoints -o -name embeds \
       -o -name "*_frames" -o -name __pycache__ \) -prune \) -o \
  \( -type f \( -name "*.json" -o -name "*.jsonl" -o -name "*.log" -o -name "*.done" -o -name "*.txt" -o -name "*.csv" \
       -o -name "*.yaml" -o -name "*.yml" -o -name "*.md" -o -name "*.tsv" -o -name "*.ok" \) -print \) > "$T"
xargs -d '\n' -a "$T" grep -l -E 'data:image/|;base64,|"b64_json"' > "$IMG" 2> /dev/null || true
grep -vxF -f "$IMG" "$T" | grep -E '[<>:"|?*\\]' | tr '\n' '\0' > /tmp/results_odd.lst || true
grep -vxF -f "$IMG" "$T" | grep -vE '[<>:"|?*\\]' | tr '\n' '\0' > /tmp/results_safe.lst || true
echo "[results] $(wc -l < "$T") text files; $(wc -l < "$IMG") embed image data, dropped;" \
  "$(tr '\0' '\n' < /tmp/results_odd.lst | wc -l) named for Linux only; $(tr '\0' '\n' < /tmp/results_safe.lst | wc -l) to copy" >&2
rm -f "$T" "$IMG"
