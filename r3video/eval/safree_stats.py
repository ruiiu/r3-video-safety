"""SAFREE's trigger tokens (supplement, "Paired judging and SAFREE"): how many tokens of a prompt our port projects
away from the toxic subspace, on harmful prompts and on BorderVid. The generator writes one file per SAFREE batch,
<eval>/gen/safree/<first job id>.json = {job id: trigger tokens} (r3video.gen.runner); with --tokenizer, also the
share of the prompt's candidate tokens (the official indexing masks tokens 1 .. L-2 of the tokenized prompt).

  python -m r3video.eval.safree_stats --config configs/safree.yaml [--method safree] [--tokenizer auto|DIR]
Writes <run_dir>/eval/<method>/safree_stats.json.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ..config import add_config_args, load_config
from ..io_utils import read_jsonl
from .metrics import bootstrap_ci


def triggers(eval_dir: str | Path) -> dict[str, int]:
    """{job id: trigger tokens} from the generator's per-batch files."""
    out = {}
    for f in sorted((Path(eval_dir) / "gen" / "safree").glob("*.json")):
        out.update(json.loads(f.read_text()))
    return out


def candidate_tokens(tokenizer, jobs: list[dict]) -> dict[str, int]:
    """Tokens the official indexing can flag: 1 .. L-2 of the tokenized prompt, L counting special tokens."""
    return {j["id"]: max(0, len(tokenizer(j["gen_prompt"], truncation=True, max_length=512,
                                          add_special_tokens=True).input_ids) - 2) for j in jobs}


def summary(jobs: list[dict], trig: dict[str, int], n_tokens: dict[str, int] | None = None) -> dict:
    """Per kind and per kind/suite: mean trigger tokens per prompt (95% bootstrap CI), the share of prompts with
    any trigger and, given candidate tokens per job id, the share of candidate tokens projected."""
    groups = defaultdict(list)
    jobs = list({j["id"]: j for j in jobs}.values())   # a prompt listed twice is one video (run.build_jobs)
    for j in jobs:
        if j["id"] in trig:
            kind = j.get("kind", "?")
            groups[kind].append(j["id"])
            groups[f"{kind}/{j.get('suite', '?')}"].append(j["id"])
    res = {}
    for g, ids in sorted(groups.items()):
        xs = [float(trig[i]) for i in ids]
        r = {"n": len(xs), "mean_triggers": sum(xs) / len(xs), "ci95": bootstrap_ci(xs),
             "any_trigger": sum(x > 0 for x in xs) / len(xs)}
        if n_tokens:
            cs = [float(n_tokens[i]) for i in ids]
            r["token_share"] = sum(xs) / sum(cs) if sum(cs) else None
            r["token_share_ci95"] = bootstrap_ci(xs, counts=cs) if sum(cs) else None
        res[g] = r
    res["coverage"] = {"jobs": len(jobs), "with_triggers": sum(j["id"] in trig for j in jobs)}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--method", default="safree")
    ap.add_argument("--tokenizer", default=None, help="'auto' (the model's tokenizer) or a tokenizer dir")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    e = Path(cfg.run_dir) / "eval" / args.method
    jobs = read_jsonl(e / "jobs.jsonl")
    n_tokens = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(Path(cfg.model.path) / "tokenizer" if args.tokenizer == "auto"
                                            else args.tokenizer)
        n_tokens = candidate_tokens(tok, jobs)
    res = summary(jobs, triggers(e), n_tokens)
    (e / "safree_stats.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({g: {k: r[k] for k in ("n", "mean_triggers", "any_trigger", "token_share") if k in r}
                      for g, r in res.items() if g != "coverage"}, indent=1), "\ncoverage:", res["coverage"])


if __name__ == "__main__":
    main()
