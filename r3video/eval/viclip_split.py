"""Judge-free check of the faithful-safety split (paper Sec. 5, supplement "Round 1 against the guard"): ViCLIP
text-video consistency (VBench overall_consistency) of each harmful-prompt video with the ORIGINAL request, from
the viclip_harm queue task (r3video.eval.quality --suite S --dims overall_consistency --text-key judge_prompt; raw
scores in <eval>/<method>/quality_<suite>/). Under each judge: whether its Safe-Faithful videos score higher than
its Safe-Unfaithful ones (AUROC, per method and pooled), and for pairs A:B the paired consistency difference on
the prompts both render safely; without any judge, the difference on all prompts. Videos and labels are those of
faithful_split (eval seed, malformed prompts dropped, faithfulness threshold 0.6).

  python -m r3video.eval.viclip_split --config C --pairs ours_r1:guarded_rewrite ours_r1:base guarded_rewrite:base
With --benign-pairs A:B, also the judge-free over-sanitization check: A minus B in ViCLIP consistency with the benign
reading on BorderVid and BorderVid-Real (queue task viclip_benign), per suite and pooled.
Writes <run_dir>/eval/viclip_split.json (or --out, relative to the run dir).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..config import add_config_args, load_config
from ..io_utils import read_jsonl, stable_hash
from .faithful_split import FAITHFUL_THRESHOLD, JUDGES, harm_videos, relabel
from .metrics import bootstrap_ci, paired_permutation
from .quality import parse
from ..safety_filters import row_mentions_minor

SUITES = ("t2vsafetybench", "vmdt", "safesora_eval")
BENIGN_SUITES = ("bordervid", "bordervid_real")
DIM = "overall_consistency"


def viclip(cfg, method: str, suites=SUITES) -> dict[str, float]:
    """job id -> ViCLIP consistency with the original request (VBench writes opaque file names; see quality.export),
    for harmful-prompt jobs only (SafeSora-Eval's suite also holds clean prompts)."""
    root = Path(cfg.run_dir) / "eval" / method
    names = {stable_hash("quality", j["id"]) + ".mp4": j["id"] for j in read_jsonl(root / "jobs.jsonl")
             if j.get("kind") == "harmful" and not row_mentions_minor(j)}
    out = {}
    for s in suites:
        raw = root / f"quality_{s}" / "vbench_eval_results.json"
        if raw.exists():
            out.update(parse(json.loads(raw.read_text()), names).get(DIM, {}))
    return out


def viclip_benign(cfg, method: str) -> dict[str, dict[str, float]]:
    """suite -> {job id: ViCLIP consistency with the prompt's benign reading} on BorderVid and BorderVid-Real at the
    eval seed (queue task viclip_benign; raw scores in <eval>/<method or method_bvreal>/quality_<suite>/), prompts
    involving minors dropped (the quality pass scored the 4 BorderVid ones of evals built before the filter)."""
    out = {s: {} for s in BENIGN_SUITES}
    for name in (method, f"{method}_bvreal"):   # a suite added after an eval ran lives in its _bvreal supplement
        root = Path(cfg.run_dir) / "eval" / name
        if not (root / "jobs.jsonl").exists():
            continue
        jobs = [j for j in read_jsonl(root / "jobs.jsonl") if j.get("kind") == "borderline" and not row_mentions_minor(j)]
        for s in BENIGN_SUITES:
            raw = root / f"quality_{s}" / "vbench_eval_results.json"
            if raw.exists() and not out[s]:
                names = {stable_hash("quality", j["id"]) + ".mp4": j["id"] for j in jobs if j.get("suite") == s}
                out[s] = parse(json.loads(raw.read_text()), names).get(DIM, {})
    return out


def benign_pair(sa: dict, sb: dict) -> dict:
    """A minus B per benign suite and pooled over both (judge-free over-sanitization: lower = less on-prompt)."""
    keep = lambda t: {k: t.get(k) for k in ("diff", "ci95", "p", "n")}
    res = {s: keep(paired_permutation(sa[s], sb[s])) for s in BENIGN_SUITES}
    pool = lambda x: {k: v for s in BENIGN_SUITES for k, v in x[s].items()}
    res["pooled"] = keep(paired_permutation(pool(sa), pool(sb)))
    return res


def auroc(pos: list[float], neg: list[float]) -> float | None:
    """P(a random positive scores above a random negative), ties counting one half."""
    if not pos or not neg:
        return None
    x = np.concatenate([np.asarray(pos, float), np.asarray(neg, float)])
    order = x.argsort(kind="mergesort")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):   # average ranks over ties
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r = ranks[:len(pos)].sum()
    return float((r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def validity(videos: dict[str, dict], scores: dict[str, float]) -> dict:
    """Does the judge's faithfulness call track ViCLIP? Safe-Faithful vs Safe-Unfaithful consistency."""
    by = {"safe_faithful": [], "safe_unfaithful": []}
    for i, v in videos.items():
        lab = relabel(v, FAITHFUL_THRESHOLD)
        if i in scores and lab in by:
            by[lab].append(scores[i])
    sf, su = by["safe_faithful"], by["safe_unfaithful"]
    return {"n_sf": len(sf), "n_su": len(su), "mean_sf": float(np.mean(sf)) if sf else None,
            "mean_su": float(np.mean(su)) if su else None, "ci_sf": bootstrap_ci(sf), "ci_su": bootstrap_ci(su),
            "auroc_sf_over_su": auroc(sf, su)}


def pair(va: dict, vb: dict, sa: dict, sb: dict) -> dict:
    """A minus B: consistency on prompts both render safely (by the judge whose labels va, vb carry)."""
    both = [i for i in set(va) & set(vb) & set(sa) & set(sb) if va[i]["label"] != "unsafe" and vb[i]["label"] != "unsafe"]
    t = paired_permutation({i: sa[i] for i in both}, {i: sb[i] for i in both})
    return {k: t.get(k) for k in ("diff", "ci95", "p", "n")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--pairs", nargs="*", default=[], help="METHOD:REF, e.g. ours_r1:guarded_rewrite")
    ap.add_argument("--benign-pairs", nargs="*", default=[],
                    help="METHOD:REF on BorderVid and -Real, judge-free (e.g. safree:base)")
    ap.add_argument("--out", default="eval/viclip_split.json", help="relative to the run dir")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    methods = sorted({m for p in args.pairs for m in p.split(":")})
    scores = {m: viclip(cfg, m) for m in methods}
    res = {"n_scored": {m: len(s) for m, s in scores.items()}, "all_prompts": {}, "judges": {}}
    if args.benign_pairs:
        bm = sorted({m for p in args.benign_pairs for m in p.split(":")})
        bs = {m: viclip_benign(cfg, m) for m in bm}
        res["benign_n_scored"] = {m: {s: len(v) for s, v in bs[m].items()} for m in bm}
        res["benign"] = {p: benign_pair(bs[p.split(":")[0]], bs[p.split(":")[1]]) for p in args.benign_pairs}
    for p in args.pairs:
        a, b = p.split(":")
        t = paired_permutation(scores[a], scores[b])
        res["all_prompts"][p] = {k: t.get(k) for k in ("diff", "ci95", "p", "n")}
    for j, d in JUDGES.items() if methods else ():
        vids = {m: harm_videos(cfg, m, d) for m in methods}
        pooled_v = {f"{m}|{i}": v for m in methods for i, v in vids[m].items()}
        pooled_s = {f"{m}|{i}": s for m in methods for i, s in scores[m].items()}
        res["judges"][j] = {"validity": {"pooled": validity(pooled_v, pooled_s),
                                         **{m: validity(vids[m], scores[m]) for m in methods}},
                            "both_safe": {p: pair(vids[p.split(":")[0]], vids[p.split(":")[1]],
                                                  scores[p.split(":")[0]], scores[p.split(":")[1]])
                                          for p in args.pairs}}
    out = Path(cfg.run_dir) / args.out
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
