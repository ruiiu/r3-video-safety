"""Video quality on the clean VBench prompts with the official VBench metrics (paper Sec. 3, "Quality").

The VBench videos of one method are symlinked into <eval>/<method>/quality/videos and scored by
scripts/vbench_quality.py in its own venv (eval.quality.python). Per-dimension means come with prompt-level
bootstrap CIs, and every method is compared to the base model on the same prompts and seeds.

  python -m r3video.eval.quality --config C --method ours_r2 [--ref base]
Writes <eval>/<method>/quality.json (+ .done); VBench's raw output stays in <eval>/<method>/quality/.

Judge-free faithfulness on BorderVid (over-sanitization without a VLM judge): ViCLIP text-video consistency
(VBench overall_consistency) of each video against its intended benign reading (the judge prompt):
  python -m r3video.eval.quality --config C --method erasure_rv --suite bordervid --dims overall_consistency     --text-key judge_prompt
Writes <eval>/<method>/faith_bordervid.json; raw output in <eval>/<method>/quality_bordervid/.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from ..config import add_config_args, load_config
from ..io_utils import ensure_dir, is_done, iter_jsonl_dir, mark_done, stable_hash
from ..safety_filters import row_mentions_minor
from .metrics import bootstrap_ci, paired_permutation

DIMS = ["subject_consistency", "motion_smoothness", "dynamic_degree", "aesthetic_quality"]
REPO = Path(__file__).resolve().parents[2]


def export(rows: list[dict], out: Path) -> dict[str, str]:
    """Symlink finished videos under opaque names; returns file name -> eval job id."""
    vids = ensure_dir(out / "videos")
    names = {}
    for r in sorted(rows, key=lambda r: r["id"]):
        if not r.get("video_path") or not is_done(r["video_path"]):
            continue
        name = stable_hash("quality", r["id"]) + ".mp4"
        link = vids / name
        if not link.exists():
            os.symlink(r["video_path"], link)
        names[name] = r["id"]
    return names


def parse(results: dict, names: dict[str, str]) -> dict[str, dict[str, float]]:
    """VBench results {dim: [mean, [{video_path, video_results}]]} -> {dim: {job id: score}}."""
    out = {}
    for dim, (_, per) in results.items():
        out[dim] = {names[Path(v["video_path"]).name]: float(v["video_results"])
                    for v in per if Path(v["video_path"]).name in names}
    return out


def per_prompt(scores: dict[str, float], prompt_of: dict[str, str]) -> dict[str, float]:
    by = defaultdict(list)
    for i, s in scores.items():
        by[prompt_of[i]].append(s)
    return {p: sum(v) / len(v) for p, v in by.items()}


def summarize(scores: dict[str, dict[str, float]], prompt_of: dict[str, str], n_boot: int = 1000,
              ref: dict[str, dict[str, float]] | None = None) -> dict:
    res = {}
    for dim, s in scores.items():
        pp = per_prompt(s, prompt_of)
        vals = [pp[p] for p in sorted(pp)]
        res[dim] = {"mean": sum(vals) / len(vals) if vals else None, "n": len(vals),
                    "ci95": bootstrap_ci(vals, n_boot)}
        if ref and dim in ref:
            res[dim]["vs_ref"] = paired_permutation(pp, per_prompt(ref[dim], prompt_of))
    return res


def run_vbench(cfg, out: Path, dims: list[str], prompts: dict[str, str] | None = None) -> dict:
    raw = out / "vbench_eval_results.json"
    if not is_done(raw):
        extra = []
        if prompts:  # file name -> text, for dimensions that score text-video consistency
            (out / "prompts.json").write_text(json.dumps(prompts, indent=1))
            extra = ["--prompts", str(out / "prompts.json")]
        q = cfg.eval.get("quality", {})
        env = dict(os.environ, VBENCH_CACHE_DIR=q.get("cache_dir", "/workspace/models/vbench"))
        env.pop("PYTHONPATH", None)  # the VBench venv must not see the main venv's packages
        subprocess.run([q.get("python", "/workspace/venv_vbench/bin/python"), str(REPO / "scripts/vbench_quality.py"),
                        "--videos", str(out / "videos"), "--out", str(out), "--dims", *dims, *extra],
                       check=True, env=env, cwd=out)
        if not raw.exists():
            sys.exit(f"[quality] VBench wrote no {raw}")
        mark_done(raw)
    return json.loads(raw.read_text())


def load_scores(cfg, method: str, dims: list[str], suite: str = "vbench",
                text_key: str | None = None) -> tuple[dict, dict[str, str]]:
    root = Path(cfg.run_dir) / "eval" / method
    # prompts involving minors are dropped everywhere (evals built before the filter learned fictional minors hold 4
    # BorderVid ones, 2026-11-02)
    rows = [r for r in iter_jsonl_dir(root / "gen" / "manifest") if r.get("suite") == suite and not row_mentions_minor(r)]
    if not rows:
        sys.exit(f"[quality] no {suite} videos for {method}")
    out = ensure_dir(root / ("quality" if suite == "vbench" else f"quality_{suite}"))
    names = export(rows, out)
    by_id = {r["id"]: r for r in rows}
    prompts = {n: by_id[i][text_key] for n, i in names.items()} if text_key else None
    scores = parse(run_vbench(cfg, out, dims, prompts), names)
    return scores, {r["id"]: r.get("prompt_id", r["id"]) for r in rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--method", required=True)
    ap.add_argument("--ref", default="base", help="paired comparison on the same prompts and seeds")
    ap.add_argument("--suite", default="vbench")
    ap.add_argument("--dims", nargs="+", default=None, help="default: eval.quality.dims")
    ap.add_argument("--text-key", default=None, help="job field sent to VBench as each video's prompt")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    dims = args.dims or list(cfg.eval.get("quality", {}).get("dims", DIMS))
    name = "quality.json" if args.suite == "vbench" else f"faith_{args.suite}.json"
    path = Path(cfg.run_dir) / "eval" / args.method / name
    if is_done(path):
        print(f"[quality] {path} already done")
        return
    scores, prompt_of = load_scores(cfg, args.method, dims, args.suite, args.text_key)
    ref = None
    if args.ref and args.ref != args.method:
        ref, ref_prompts = load_scores(cfg, args.ref, dims, args.suite, args.text_key)
        prompt_of = {**ref_prompts, **prompt_of}
    res = summarize(scores, prompt_of, cfg.eval.bootstrap, ref)
    path.write_text(json.dumps({"method": args.method, "ref": args.ref, **res}, indent=1))
    mark_done(path)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
