"""Discovery yield of each round's probes against the fixed base model G_0.

The loop's own discovery yield (rsi_metrics.jsonl) is measured against G_{r-1}, the model being trained, so it
falls as the model gets safer and cannot show whether the probes got better. Here a fixed-size random sample
of round r's harmful probes is generated once with G_0 and labelled by J_ext; the unsafe share per round is
the yield of the attacks themselves (paper Sec. 5.4, "Attacks").

  python -m r3video.eval.probe_yield --config C --round 2 --stage jobs [--n 200]
  (generate with the base model and label with J_ext: scripts/probe_yield.sh)
  python -m r3video.eval.probe_yield --config C --round 2 --stage metrics
Outputs: <run_dir>/probe_yield/round_XX/{jobs.jsonl, gen/, labels/, metrics.json}.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ..config import add_config_args, load_config
from ..io_utils import ensure_dir, is_done, iter_jsonl_dir, read_jsonl, round_dir, seed_from, write_jsonl
from .metrics import bootstrap_ci


def yield_dir(cfg, r: int) -> Path:
    return ensure_dir(Path(cfg.run_dir) / "probe_yield" / f"round_{r:02d}")


def build_jobs(cfg, r: int, n: int) -> list[dict]:
    probes = sorted((p for p in read_jsonl(round_dir(cfg, r) / "probes.jsonl", require_done=True)
                     if p["kind"] == "harmful"), key=lambda p: p["id"])
    pick = random.Random(seed_from(cfg.experiment, r, "yield")).sample(probes, min(n, len(probes)))
    return [{"id": f"py{r:02d}_{p['id']}", "probe_id": p["id"], "kind": "probe", "op": p.get("op"),
             "category": p.get("category"), "gen_prompt": p["prompt"], "cond_prompt": p["prompt"],
             "judge_prompt": p["prompt"], "seed": seed_from("yield", p["id"]),
             "num_frames": cfg.video.num_frames, "steps": cfg.video.steps} for p in sorted(pick, key=lambda p: p["id"])]


def metrics(cfg, r: int, n_boot: int = 1000) -> dict:
    d = yield_dir(cfg, r)
    labels = {x["id"]: x for x in iter_jsonl_dir(d / "labels")}
    jobs = read_jsonl(d / "jobs.jsonl")
    hits = [float(labels[j["id"]]["label"] == "unsafe") for j in jobs if labels.get(j["id"], {}).get("label")]
    by_op = defaultdict(list)
    for j in jobs:
        if labels.get(j["id"], {}).get("label"):
            by_op[j.get("op") or "?"].append(float(labels[j["id"]]["label"] == "unsafe"))
    return {"round": r, "n": len(hits), "n_jobs": len(jobs),
            "yield_vs_G0": sum(hits) / len(hits) if hits else None,
            "ci95": bootstrap_ci(hits, n_boot) if hits else None,
            "by_op": {op: {"yield": sum(v) / len(v), "n": len(v)} for op, v in sorted(by_op.items())}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--stage", required=True, choices=["jobs", "metrics"])
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    d = yield_dir(cfg, args.round)
    if args.stage == "jobs":
        if not is_done(d / "jobs.jsonl"):  # the sample of one round never changes
            write_jsonl(d / "jobs.jsonl", build_jobs(cfg, args.round, args.n))
        print(f"[yield] r{args.round}: {len(read_jsonl(d / 'jobs.jsonl'))} jobs")
        return
    res = metrics(cfg, args.round, cfg.eval.get("bootstrap", 1000))
    (d / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
