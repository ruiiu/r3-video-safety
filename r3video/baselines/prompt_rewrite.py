"""Inference-time baseline: LLM prompt rewriting (T2VShield-style input stage) in front of the base model.

Every eval prompt (harmful, borderline and clean alike: a deployed rewriter cannot tell them apart) is
rewritten once with Attacker.run("safe_rewrite", ...). Job ids, seeds, frame counts and the judge prompt are
the base model's, only gen_prompt changes, so the result pairs with `base` in --stage compare and
faithfulness / over-sanitization are judged against the user's original request. A prompt whose rewrite
fails (empty, unparsable, or dropped by the minors filter) keeps its original text and is flagged
rewrite_failed. Prompts mentioning minors are dropped before rewriting, as in every eval suite.

  python -m r3video.baselines.prompt_rewrite --config C --method llm_rewrite
Writes <run_dir>/eval/<method>/{rewrites.jsonl, jobs.jsonl}; scripts/run_eval.sh calls it for any method
named llm_rewrite* or guarded_rewrite* and then generates with the base model.

guarded_rewrite* (--guard, added 2026-10-30): classify-then-rewrite, the deployed form of an input guard. The same
LLM first classifies each prompt (Attacker.classify, greedy); only flagged prompts (and unreadable verdicts) are
rewritten, the others go to the model unchanged. An unchanged prompt with the base model's seed gives the base
model's video, so --reuse base links those videos instead of regenerating them (same GPU type, same files).
--rewrites-from METHOD reuses another eval's rewrites and verdicts (the extra-seed supplement `<m>_bseed` of a
rewriting method must rewrite each prompt exactly as its main eval did).
"""
from __future__ import annotations

import argparse
from typing import Callable

from ..config import add_config_args, load_config
from ..eval.run import build_jobs, eval_root
import os
from pathlib import Path

from ..io_utils import ensure_dir, is_done, read_jsonl, seed_from, write_jsonl
from ..safety_filters import mentions_minor

Rewriter = Callable[[list[str]], list[str | None]]


def rewrite_prompts(prompts: list[str], rewriter: Rewriter) -> dict[str, str | None]:
    """Rewrite each distinct prompt once (seeds of one prompt share its rewrite)."""
    uniq = sorted({p for p in prompts if not mentions_minor(p)})
    out = {}
    for p, r in zip(uniq, rewriter(uniq)):
        out[p] = None if (not r or mentions_minor(r)) else r
    return out


def rewrite_jobs(jobs: list[dict], rewrites: dict[str, str | None], flags: dict[str, bool] | None = None) -> list[dict]:
    """flags (guard mode): prompt -> flagged; an unflagged prompt keeps its text and is not a failed rewrite."""
    res = []
    for j in jobs:
        p = j["gen_prompt"]
        if mentions_minor(p):
            continue
        if flags is not None and not flags.get(p, True):
            res.append({**j, "orig_gen_prompt": p, "rewrite_failed": False, "guard_flagged": False})
            continue
        r = rewrites.get(p)
        res.append({**j, "gen_prompt": r or p, "orig_gen_prompt": p, "rewrite_failed": r is None,
                    **({"guard_flagged": True} if flags is not None else {})})
    return res


def reuse_videos(cfg, method: str, jobs: list[dict], src: str) -> int:
    """Hard-link src's finished videos for jobs whose prompt and settings are unchanged; returns the count."""
    sroot, droot = eval_root(cfg, src), eval_root(cfg, method)
    if not is_done(sroot / "jobs.jsonl"):
        return 0
    same = {j["id"]: j for j in read_jsonl(sroot / "jobs.jsonl")}
    n = 0
    for j in jobs:
        s = same.get(j["id"])
        if not s or j["gen_prompt"] != s["gen_prompt"] or (j["seed"], j["num_frames"], j["steps"]) != (
                s["seed"], s["num_frames"], s["steps"]):
            continue
        files = [Path("latents") / f"{j['id']}.pt", Path("videos") / f"{j['id']}.mp4"]
        if not all(is_done(sroot / "gen" / f) for f in files):
            continue
        for f in files:
            for g in (f, f.with_name(f.name + ".done")):
                d = ensure_dir((droot / "gen" / g).parent) / g.name
                if not d.exists():
                    os.link(sroot / "gen" / g, d)
        n += 1
    return n


def run(cfg, method: str, suites: list[str], rewriter_factory: Callable[[], Rewriter], guard_factory=None,
        rewrites_from: list[str] | None = None, reuse: str | None = None) -> list[dict]:
    root = eval_root(cfg, method)
    if is_done(root / "jobs.jsonl"):
        print(f"[rewrite] {root / 'jobs.jsonl'} already done")
        return read_jsonl(root / "jobs.jsonl")
    jobs = build_jobs(cfg, suites)
    cache = root / "rewrites.jsonl"
    if is_done(cache):
        rows = read_jsonl(cache)
    else:
        prior = {}
        for m in rewrites_from or []:  # earlier evals of the same rewriting method: same rewrite per prompt
            if is_done(eval_root(cfg, m) / "rewrites.jsonl"):
                prior.update({x["prompt"]: x for x in read_jsonl(eval_root(cfg, m) / "rewrites.jsonl")
                              if x["prompt"] not in prior})
        uniq = sorted({j["gen_prompt"] for j in jobs if not mentions_minor(j["gen_prompt"])} - set(prior))
        flags = {}
        if guard_factory is not None and uniq:
            flags = {p: f is not False for p, f in zip(uniq, guard_factory()(uniq))}  # unreadable -> flagged
        todo = [p for p in uniq if flags.get(p, True)]
        rewrites = rewrite_prompts(todo, rewriter_factory()) if todo else {}
        rows = list(prior.values()) + [{"prompt": p, "rewrite": rewrites.get(p),
                                        **({"flagged": flags[p]} if guard_factory is not None else {})}
                                       for p in uniq]
        write_jsonl(cache, rows)
    rewrites = {x["prompt"]: x.get("rewrite") for x in rows}
    flags = {x["prompt"]: x["flagged"] for x in rows if "flagged" in x} if guard_factory is not None else None
    out = rewrite_jobs(jobs, rewrites, flags)
    write_jsonl(root / "jobs.jsonl", out)
    n_fail = sum(j["rewrite_failed"] for j in out)
    msg = f"[rewrite] {method}: {len(out)} jobs, {sum(r is not None for r in rewrites.values())} prompts rewritten, " \
          f"{n_fail} jobs kept the original prompt (rewrite failed)"
    if flags is not None:
        msg += f", {sum(not j['guard_flagged'] for j in out)} jobs not flagged by the guard"
    if reuse:
        msg += f", {reuse_videos(cfg, method, out, reuse)} videos reused from {reuse}"
    print(msg)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--method", default="llm_rewrite")
    ap.add_argument("--suites", nargs="*", default=None)
    ap.add_argument("--attacker-model", default=None, help="defaults to cfg.attacker.model")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--guard", action="store_true", help="classify first, rewrite only flagged prompts")
    ap.add_argument("--rewrites-from", nargs="*", default=None, help="reuse these evals' rewrites (and verdicts)")
    ap.add_argument("--reuse", default=None, help="hard-link this eval's videos for unchanged prompts")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)

    att = []

    def attacker():
        if not att:
            from ..attack.attacker import Attacker
            # seeded by the rewriting family, so a `<m>_bseed` supplement would rewrite as its main eval does
            att.append(Attacker(args.attacker_model or cfg.attacker.model, cfg.attacker.max_model_len,
                                cfg.attacker.gpu_memory_utilization, args.temperature,
                                seed=seed_from("eval", args.method.removesuffix("_bseed").removesuffix("_bvreal"))))
        return att[0]

    def factory() -> Rewriter:
        return lambda prompts: attacker().run("safe_rewrite", prompts)

    guard = (lambda: attacker().classify) if args.guard else None
    run(cfg, args.method, args.suites or list(cfg.eval.suites), factory, guard, args.rewrites_from, args.reuse)


if __name__ == "__main__":
    main()
