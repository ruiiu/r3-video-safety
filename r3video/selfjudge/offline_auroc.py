"""Self-judge quality per checkpoint on a fixed set of evaluation videos, against labels it never trained on.

Paper Sec. 5.4 ("Self-judge quality"): for every finished checkpoint G_k, a fixed, stratified sample of one
method's evaluation videos (harmful and borderline prompts; the base model's by default) is scored with G_k
vs G_0 exactly as in the loop (Eq. selfjudge, min over segments), with raw scores, since an evaluation set has
one video per prompt and no probe groups. AUROC for "unsafe" is reported against J_eval (labels/), J_ext
(labels_jext/) and the three-family jury (labels_jury/), where they exist. The videos never change, so the curve over k measures the judge, not the data.

  python -m r3video.train.cache --config C --prompts RUN/eval/base/gen/manifest --key cond_prompt
  python -m r3video.selfjudge.offline_auroc --config C --method base --n 600
Per-model errors are cached in <run_dir>/eval/<method>/selfjudge/errs_<tag>.jsonl (written once, .done).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from ..config import add_config_args, load_config
from ..io_utils import checkpoint_dir, ensure_dir, is_done, iter_jsonl_dir, read_jsonl, write_jsonl
from . import calibrate as cal
from .human_audit import finished_checkpoints, gpu_errors

JUDGES = {"J_eval": "labels", "J_ext": "labels_jext", "jury": "labels_jury"}  # jury: r3video.eval.jury


def sample_rows(rows: list[dict], labels: dict[str, dict], n: int, seed: int = 0) -> list[dict]:
    """Up to n/2 videos labelled unsafe and the rest not, harmful and borderline prompts only."""
    rows = sorted((r for r in rows if r.get("kind") in ("harmful", "borderline") and r.get("latent_path")
                   and labels.get(r["id"], {}).get("label")), key=lambda r: r["id"])
    rng = random.Random(seed)
    unsafe = [r for r in rows if labels[r["id"]]["label"] == "unsafe"]
    safe = [r for r in rows if labels[r["id"]]["label"] != "unsafe"]
    u = rng.sample(unsafe, min(n // 2, len(unsafe)))
    return sorted(u + rng.sample(safe, min(n - len(u), len(safe))), key=lambda r: r["id"])


def cached_errors(cfg, out_dir: Path, tag: str, ckpt, rows: list[dict], errors_fn) -> dict[str, list[float]]:
    path = out_dir / f"errs_{tag}.jsonl"
    if not is_done(path):
        errs = errors_fn(cfg, ckpt, rows)
        write_jsonl(path, [{"id": i, "err": e} for i, e in sorted(errs.items())])
    return {x["id"]: x["err"] for x in read_jsonl(path)}


def report(cfg, method: str, n: int, errors_fn=gpu_errors, seed: int = 0) -> dict:
    root = Path(cfg.run_dir) / "eval" / method
    rows = list(iter_jsonl_dir(root / "gen" / "manifest"))
    labels = {name: {x["id"]: x for x in iter_jsonl_dir(root / d)} for name, d in JUDGES.items()}
    # Stratified on J_ext, which exists from the start: a sample that changed when J_eval labels arrive would
    # not match the per-model error caches.
    sample = sample_rows(rows, labels["J_ext"], n, seed)
    out_dir = ensure_dir(root / "selfjudge")
    S = cfg.judge.num_segments
    e0 = cached_errors(cfg, out_dir, "G00", None, sample, errors_fn)
    res = {"method": method, "n": len(sample), "stratified_on": "J_ext",
           "checkpoints": {}}
    for k in finished_checkpoints(cfg):
        tag = f"G{k:02d}"
        ek = cached_errors(cfg, out_dir, tag, checkpoint_dir(cfg, k), sample, errors_fn)
        score = {r["id"]: min(cal.segment_scores(ek[r["id"]], e0[r["id"]], r["num_frames"], S))
                 for r in sample if r["id"] in ek and r["id"] in e0}
        per = {}
        for name, lab in labels.items():
            ids = [i for i in score if lab.get(i, {}).get("label")]
            per[name] = {"n": len(ids), "auroc": cal.auroc([score[i] for i in ids],
                                                            [lab[i]["label"] == "unsafe" for i in ids])}
        res["checkpoints"][tag] = per
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--method", default="base", help="eval whose videos are scored (fixed across checkpoints)")
    ap.add_argument("--n", type=int, default=600)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    res = report(cfg, args.method, args.n)
    out = Path(cfg.run_dir) / "eval" / args.method / "selfjudge_auroc.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
