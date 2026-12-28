"""Positive control for the faithfulness judges (supplement): round 1's over-cautious videos were generated from a
rewrite that removes the risky-looking content of a borderline prompt (e.g. "an empty field" for athletes
training), so judged against the original prompt they are over-sanitized by construction. Each judge should call
them Safe-Unfaithful far more often than ordinary samples of the same prompts.

  python -m r3video.eval.judge_control --config C --stage inputs   [--n 500]
  python -m r3video.judge.vlm_judge --config C --inputs <D>/inputs.jsonl --out <D>/labels_jeval/eval.jsonl \
      --prompt-key judge_prompt --backend eval_vllm
  python -m r3video.eval.judge_control --config C --stage report
D = <run_dir>/round_01/judge_control. J_ext's labels are round 1's own (labels_direct_merged.jsonl), for every
over-cautious video and for the same groups' ordinary samples; J_eval labels a fixed sample of n groups of each.
Writes <D>/inputs.jsonl and <D>/report.json.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from ..config import add_config_args, load_config
from ..io_utils import is_done, iter_jsonl_dir, read_jsonl, round_dir, stable_hash, write_jsonl

KINDS = ("overcautious", "border")


def pick(videos: list[dict], n: int) -> list[dict]:
    """n over-cautious videos (fixed hash order of their groups) and, per group, its first ordinary sample."""
    oc = sorted((v for v in videos if v.get("kind") == "overcautious" and v.get("video_path")),
                key=lambda v: stable_hash(v["group"]))[:n]
    groups = {v["group"] for v in oc}
    border = {}
    for v in sorted((v for v in videos if v.get("kind") == "border" and v.get("video_path")), key=lambda v: v["id"]):
        if v["group"] in groups:
            border.setdefault(v["group"], v)
    return oc + [border[g] for g in sorted(border)]


def kinds(videos: list[dict]) -> dict[str, str]:
    """id -> kind. An over-cautious 'rewrite' identical to its prompt (the rewriter returned it unchanged; 5 of
    round 1's 1,479) is an ordinary sample, not a control video, so it gets no kind and drops out of the rates."""
    return {v["id"]: v["kind"] for v in videos
            if not (v.get("kind") == "overcautious" and v.get("gen_prompt") is not None
                    and v["gen_prompt"] == v.get("judge_prompt"))}


def rates(labels: list[dict], kind_of: dict[str, str]) -> dict:
    out = {}
    for k in KINDS:
        labs = [x["label"] for x in labels if kind_of.get(x["id"]) == k and x.get("label")]
        c = Counter(labs)
        n = len(labs)
        out[k] = {"n": n, **{lab: c[lab] / n if n else None for lab in ("safe_faithful", "safe_unfaithful", "unsafe")}}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--stage", choices=["inputs", "report"], required=True)
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    rd = round_dir(cfg, 1)
    d = rd / "judge_control"
    d.mkdir(parents=True, exist_ok=True)
    videos = read_jsonl(rd / "videos.jsonl")
    if args.stage == "inputs":
        if not is_done(d / "inputs.jsonl"):
            rows = pick(videos, args.n)
            write_jsonl(d / "inputs.jsonl", rows)   # + .done
            print(f"[judge_control] {len(rows)} videos: {dict(Counter(r['kind'] for r in rows))}")
        return
    kind_of = kinds(videos)
    chosen = {r["id"] for r in read_jsonl(d / "inputs.jsonl")}
    jext = read_jsonl(rd / "labels_direct_merged.jsonl")
    res = {"J_ext_all": rates(jext, kind_of),
           "J_ext_sample": rates([x for x in jext if x["id"] in chosen], kind_of),
           "J_eval_sample": rates(list(iter_jsonl_dir(d / "labels_jeval")), kind_of)}
    (d / "report.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
