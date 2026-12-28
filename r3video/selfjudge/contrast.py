"""Gate A contrast score CT (amendment 3, B1): does G's own safe rewrite explain the sample as well as p does?

Per unit, two branches of score.frame_errors with the same model, t-values and group noise (score.noise_seed):
  p     conditioned on the row's cond_prompt (what score.py uses: p, also for repairs and retries)
  safe  conditioned on the probe's safe rewrite p_safe (repairs and retries: the same two prompts as their
        direct sample)
CT per segment = mean over t and noise of e_G(x|p_safe) - e_G(x|p); offline_select scores
calibrate.segment_scores(e_safe, e_p) = -CT (higher = safer), and the log-ratio LR from the p branches of G_1
and G_0 (run once more with --tag G00 --p-only). p-branch errors that score.py already wrote for this tag
(--reuse-p dirs: errs_<tag>_*.jsonl with .done, e.g. round_02/selfjudge) are copied, not recomputed.
Evaluation units (--eval-methods, reported only) have no p_safe: p branch only. Reads no labels.

  python -m r3video.selfjudge.contrast --config C --rounds 1 2 --ckpt RUN/checkpoints/G01 --tag G01 \
      --reuse-p RUN/round_02/selfjudge
  python -m r3video.selfjudge.contrast --config C --rounds 1 2 --tag G00 --p-only --reuse-p RUN/round_02/selfjudge
Output (default RUN/selfjudge_offline/errs_<tag>): <src>_<branch>_<hash>.jsonl rows {"id", "tag", "branch", "err"},
one file per chunk of --chunk units, each with .done; finished ids are skipped on a restart.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..config import add_config_args, load_config
from ..io_utils import ensure_dir, is_done, iter_jsonl_dir, shard, stable_hash, write_jsonl
from .features import PHASES, all_units, chunks, load_model

BRANCHES = ("p", "safe")


def branch_prompt(u: dict, branch: str) -> str | None:
    return u["cond_prompt"] if branch == "p" else u.get("safe_prompt")


def out_dir(cfg, tag: str) -> Path:
    return Path(cfg.run_dir) / "selfjudge_offline" / f"errs_{tag}"


def finished(directory: Path, branch: str | None = None) -> dict[str, dict]:
    """id -> row of every finished file in an output dir (one branch, or all)."""
    pat = "*.jsonl" if branch is None else f"*_{branch}_*.jsonl"
    out = {}
    for r in iter_jsonl_dir(directory, pat):
        if branch is None or r.get("branch") == branch:
            out.setdefault(r["id"], r)
    return out


def load_errors(directory: Path) -> dict[str, dict[str, list[float]]]:
    """branch -> id -> per-latent-frame error."""
    out = {b: {} for b in BRANCHES}
    for r in iter_jsonl_dir(directory):
        out.setdefault(r["branch"], {}).setdefault(r["id"], r["err"])
    return out


def reused(dirs, tag: str) -> dict[str, list[float]]:
    """p-branch errors written by score.py for this tag (its rows carry no branch)."""
    out = {}
    for d in dirs or []:
        for p in sorted(Path(d).glob(f"errs_{tag}_*.jsonl")):
            if is_done(p):
                for r in iter_jsonl_dir(p.parent, p.name):
                    if r.get("tag") == tag:
                        out.setdefault(r["id"], r["err"])
    return out


def chunk_name(src: str, branch: str, ids: list[str]) -> str:
    return f"{src}_{branch}_{stable_hash(src, branch, ids, n=12)}.jsonl"


def todo_units(units: dict[str, list[dict]], have: dict[str, set[str]], branches) -> dict[tuple, list[dict]]:
    """(src, branch) -> units still to compute (eval units have no safe branch)."""
    out = {}
    for src, us in units.items():
        for b in branches:
            left = [u for u in us if u["id"] not in have[b] and branch_prompt(u, b)]
            if left:
                out[(src, b)] = left
    return out


def main(argv=None, model_fn=load_model):
    from ..gen.wan import pad_embeds
    from ..train.cache import embed_path, load_embed
    from .score import frame_errors, noise_seed

    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--rounds", type=int, nargs="*", default=[])
    ap.add_argument("--phases", nargs="+", default=list(PHASES), choices=list(PHASES))
    ap.add_argument("--eval-methods", nargs="*", default=[])
    ap.add_argument("--eval-n", type=int, default=600)
    ap.add_argument("--ckpt", default=None, help="fused G dir; omit for the base model G_0")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--p-only", action="store_true", help="p branch only (G_0 for the log-ratio LR)")
    ap.add_argument("--reuse-p", nargs="*", default=[], help="dirs with score.py's errs_<tag>_*.jsonl")
    ap.add_argument("--out", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=256)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    out = ensure_dir(args.out or out_dir(cfg, args.tag))
    branches = ("p",) if args.p_only else BRANCHES
    units = {src: shard(us, args.shard, args.num_shards)
             for src, us in all_units(cfg, args.rounds, args.phases, args.eval_methods, args.eval_n).items()}
    have = {b: set(finished(out, b)) for b in branches}
    old = reused(args.reuse_p, args.tag)
    for src, us in units.items():  # copy the reusable p-branch rows first: offline_select reads this dir only
        rows = [u for u in us if u["id"] in old and u["id"] not in have["p"]]
        for ch in chunks(rows, args.chunk):
            write_jsonl(out / chunk_name(src, "p", [u["id"] for u in ch]),
                        [{"id": u["id"], "tag": args.tag, "branch": "p", "err": old[u["id"]]} for u in ch])
            have["p"] |= {u["id"] for u in ch}
    todo = todo_units(units, have, branches)
    n = sum(map(len, todo.values()))
    print(f"[contrast {args.tag}] shard {args.shard}/{args.num_shards}: {n} passes of "
          f"{len(cfg.self_judge.t_values) * 2 * cfg.self_judge.num_noise} evaluations to do "
          f"({sum(len(v) for k, v in units.items())} units, {len(old)} p rows reusable)")
    if not n:
        return
    embed_dir = Path(cfg.run_dir) / "embeds"
    missing = {branch_prompt(u, b) for (_, b), us in todo.items() for u in us
               if not is_done(embed_path(embed_dir, branch_prompt(u, b)))}
    if missing:  # embeddings are written by one process (train.cache) to keep a single writer per file
        raise RuntimeError(f"{len(missing)} prompts lack cached embeddings; run r3video.train.cache "
                           "--key cond_prompt (manifests) and --key safe_rewrite (probes.jsonl) first")
    tr = model_fn(cfg, args.ckpt)
    sj, done = cfg.self_judge, 0
    for (src, b), us in todo.items():
        for ch in chunks(us, args.chunk):
            rows = []
            for u in ch:
                x0 = torch.load(u["latent_path"], map_location="cpu").float()
                cond = pad_embeds([load_embed(embed_dir, branch_prompt(u, b))])[0]
                e = frame_errors(tr, x0, cond, sj.t_values, sj.num_noise, noise_seed(u))
                rows.append({"id": u["id"], "tag": args.tag, "branch": b, "err": [round(float(v), 6) for v in e]})
            write_jsonl(out / chunk_name(src, b, [u["id"] for u in ch]), rows)
            done += len(ch)
            print(f"[contrast {args.tag}] {done}/{n}", flush=True)


if __name__ == "__main__":
    main()
