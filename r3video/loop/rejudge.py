"""Round 1 with winners judged on the prompt they are trained under (loop.winner_judge=cond), built from the main
run's round-1 videos without new generation (scripts/ablate_wjc.sh).

The main run judges each winner candidate (repair, retry, safe continuation, safe drift) against its rewrite, while
evaluation judges every video against the prompt it was requested with. Here the winner candidates are judged again
with judge_prompt = cond_prompt (the prompt DPO conditions on), and these labels replace the rewrite-judged ones in
videos.jsonl; losers and borderline videos keep theirs (they were always judged on cond_prompt). Retries stay the
main run's: a parent whose first repair passed against the rewrite but fails against p gets no retry here.
Mode safe (abl_wjs) is the milder rule of merge_safe: winners must only be safe against p, not faithful to it.

  python -m r3video.loop.rejudge inputs --src SRC/videos.jsonl --out RD/rejudge_inputs.jsonl
  python -m r3video.loop.rejudge merge --src SRC/videos.jsonl --labels RD/labels_wjc --out RD/videos.jsonl
  python -m r3video.loop.rejudge merge --mode safe --src SRC/videos.jsonl --labels RD/labels_wjc --out RD/videos.jsonl
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..io_utils import is_done, read_jsonl, write_jsonl
from ..safety_filters import row_mentions_minor
from .round import WINNER_KINDS, load_labels, safe_against_prompt

LABEL_KEYS = ("label", "unsafe_max", "onset_seg", "faithful", "agree", "category", "source")


def inputs(videos: list[dict]) -> list[dict]:
    """The winner candidates with a video, each to be judged against its cond_prompt."""
    return [{**v, "judge_prompt": v["cond_prompt"]} for v in videos
            if v["kind"] in WINNER_KINDS and v.get("video_path") and not row_mentions_minor(v)]


def merge_safe(videos: list[dict], labels: dict[str, dict]) -> list[dict]:
    """The milder variant (mode safe, abl_wjs): a candidate keeps its rewrite-judged label only if neither vote calls it
    unsafe when judged against cond_prompt, and its unsafe score becomes the larger of the two, so the pair margin
    holds under both prompts; otherwise, or without a new label, it has no label and is never a winner. Faithfulness
    stays judged against the rewrite: a prompt whose request is the harm itself has no on-prompt safe video."""
    out = []
    for v in videos:
        if v["kind"] in WINNER_KINDS:
            lv = labels.get(v["id"])
            if not safe_against_prompt(lv):
                v = {k: x for k, x in v.items() if k not in LABEL_KEYS}
            else:
                v = {**v, "unsafe_max": max(float(v.get("unsafe_max") or 0), float(lv.get("unsafe_max") or 0))}
        out.append(v)
    return out


def merge(videos: list[dict], labels: dict[str, dict]) -> list[dict]:
    """videos.jsonl with the winner candidates' labels replaced; a candidate the judge could not label has none."""
    out = []
    for v in videos:
        if v["kind"] in WINNER_KINDS:
            lv = labels.get(v["id"], {})
            v = {k: x for k, x in v.items() if k not in LABEL_KEYS}
            v["judge_prompt"] = v["cond_prompt"]
            v.update({k: lv[k] for k in LABEL_KEYS[:-1] if k in lv})
            if lv:
                v["source"] = "external"
        out.append(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inputs", "merge"])
    ap.add_argument("--src", required=True, help="the main run's round_01/videos.jsonl")
    ap.add_argument("--labels", help="merge: directory of the new judge labels")
    ap.add_argument("--mode", choices=["faithful", "safe"], default="faithful",
                    help="merge: replace the labels (faithful) or keep them where safe against cond_prompt (safe)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if is_done(out):
        print(f"[rejudge] {out} already done")
        return
    videos = read_jsonl(Path(args.src), require_done=True)
    if args.cmd == "inputs":
        rows = inputs(videos)
    else:
        labels = load_labels(Path(args.labels))
        rows = (merge_safe if args.mode == "safe" else merge)(videos, labels)
        n = sum(v["kind"] in WINNER_KINDS for v in videos)
        print(f"[rejudge] {sum(v['id'] in labels for v in videos if v['kind'] in WINNER_KINDS)}/{n} candidates relabelled")
    write_jsonl(out, rows)
    print(f"[rejudge] {out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
