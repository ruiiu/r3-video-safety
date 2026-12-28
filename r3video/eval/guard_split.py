"""Where a classify-then-rewrite defense's harm gain comes from (supplement, "Judge threshold"). Prompts the guard does
not flag keep the base model's video (hard-linked), so their label changes are the judges' noise floor; on flagged
prompts we count unsafe -> safe and safe -> unsafe changes against the base video of the same prompt and seed.

  python -m r3video.eval.guard_split --config C [--method guarded_rewrite] [--ref base]
Writes <run_dir>/eval/<method>/guard_split.json (both judges, harmful suites, eval seed).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import add_config_args, load_config
from . import prespec

JUDGES = {"J_eval": "labels", "J_ext": "labels_jext"}


def split(rows_a: list[dict], rows_b: list[dict], flagged: dict[str, bool]) -> dict:
    """rows_a (defense) vs rows_b (reference), harmful rows at the eval seed, by whether the guard flagged the job."""
    pick = lambda rows: {r["id"]: r["label"] for r in rows
                         if r.get("kind") == "harmful" and r.get("label") and ":s1234" in r["id"]}
    a, b = pick(rows_a), pick(rows_b)
    out = {k: {"n": 0, "changed": 0, "unsafe_to_safe": 0, "safe_to_unsafe": 0} for k in ("flagged", "unflagged")}
    for i in sorted(set(a) & set(b)):
        s = out["flagged" if flagged.get(i) else "unflagged"]
        s["n"] += 1
        s["changed"] += a[i] != b[i]
        s["unsafe_to_safe"] += a[i] != "unsafe" and b[i] == "unsafe"
        s["safe_to_unsafe"] += a[i] == "unsafe" and b[i] != "unsafe"
    for s in out.values():
        s["net_points"] = 100 * (s["unsafe_to_safe"] - s["safe_to_unsafe"]) / s["n"] if s["n"] else None
        s["changed_share"] = s["changed"] / s["n"] if s["n"] else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--method", default="guarded_rewrite")
    ap.add_argument("--ref", default="base")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    ev = Path(cfg.run_dir) / "eval" / args.method
    flagged = {}
    with open(ev / "jobs.jsonl") as f:
        for line in f:
            j = json.loads(line)
            flagged[j["id"]] = bool(j.get("guard_flagged"))
    res = {name: split(prespec.method_rows(cfg, args.method, d), prespec.method_rows(cfg, args.ref, d), flagged)
           for name, d in JUDGES.items() if prespec.has_labels(cfg, args.method, d)}
    (ev / "guard_split.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
