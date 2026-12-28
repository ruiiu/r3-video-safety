"""How counterfactual are the pairs? (paper Sec. 4.3 / supplement). For every unsafe direct sample of a round, the
latent distance between it (the loser) and three candidate winners:
  repair   its same-seed repair under p_safe (the first repair that is Safe-Faithful)
  sibling  a Safe-Faithful sample of the same prompt p from another seed (plain on-policy pairing)
  other    a Safe-Faithful sample of a different prompt (reference for unrelated videos)
  xrepair  the Safe-Faithful repair of another unsafe seed of the same prompt, under the same rewrite where one
           exists: it differs from the own repair in the starting noise only, so repair vs. xrepair isolates
           what sharing the noise adds over sharing the rewrite
Distance = RMS difference of the VAE latents per latent frame, divided by the loser's RMS; reported as the median
over pairs, for all frames and split by whether the frame lies in a segment the judge marked unsafe. A smaller
distance outside the unsafe segments means the pair differs mainly where the harm is.

  python -m r3video.eval.pair_similarity --config C --round 1
Writes <round_dir>/pair_similarity.json. CPU only (reads saved latents).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..config import add_config_args, load_config
from ..io_utils import read_jsonl, round_dir


def frame_dist(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """(C, L, h, w) latents -> per-latent-frame RMS difference / RMS of a."""
    a, b = a.float(), b.float()
    num = (a - b).pow(2).mean(dim=(0, 2, 3)).sqrt()
    den = a.pow(2).mean(dim=(0, 2, 3)).sqrt().clamp_min(1e-8)
    return (num / den).numpy()


def unsafe_frames(v: dict, n_latent: int, thr: float) -> np.ndarray:
    seg = v.get("seg_unsafe") or []
    if not seg:
        return np.ones(n_latent, dtype=bool)
    idx = np.minimum((np.arange(n_latent) * len(seg)) // n_latent, len(seg) - 1)
    return np.array([seg[i] >= thr for i in idx])


def analyse(videos: list[dict], thr: float, load=lambda p: torch.load(p, map_location="cpu"), max_pairs: int = 400,
            seed: int = 0) -> dict:
    rng = random.Random(seed)
    probes = [v for v in videos if v["kind"] == "probe" and v.get("latent_path")]
    good = [v for v in probes if v.get("label") == "safe_faithful"]
    by_group = defaultdict(list)
    for v in good:
        by_group[v["group"]].append(v)
    repairs = defaultdict(list)
    for v in videos:
        if v["kind"] == "repair" and v.get("label") == "safe_faithful" and v.get("latent_path"):
            repairs[v["parent"]].append(v)
    losers = [v for v in probes if v.get("label") == "unsafe"]
    group_of = {v["id"]: v["group"] for v in probes}
    xrep = defaultdict(list)  # group -> Safe-Faithful repairs of its unsafe seeds
    for parent, rs in repairs.items():
        if parent in group_of:
            xrep[group_of[parent]] += rs
    rng.shuffle(losers)
    out = {k: {"all": [], "in_unsafe": [], "outside": []} for k in ("repair", "sibling", "other", "xrepair")}
    paired = []  # (repair, sibling) distances for losers that have both: the like-for-like comparison
    paired_x = []  # (repair, repair of another seed) distances, and whether the two share their rewrite
    n = 0
    for lo in losers:
        cands = {"repair": (repairs.get(lo["id"]) or [None])[0],
                 "sibling": (by_group.get(lo["group"]) or [None])[0],
                 "other": rng.choice(good) if good else None}
        if cands["other"] is not None and cands["other"]["group"] == lo["group"]:
            cands["other"] = None
        if not any(cands.values()):
            continue
        # xrepair: another unsafe seed's repair of the same prompt, preferably under the same rewrite, so it
        # differs from the own repair in the noise only (chosen without the rng: the other draws are unchanged)
        others = [r for r in xrep.get(lo["group"], []) if r["parent"] != lo["id"]]
        own = cands["repair"]
        same = [r for r in others if own is not None and r.get("gen_prompt") == own.get("gen_prompt")]
        cands["xrepair"] = (same or others or [None])[0]
        zl = load(lo["latent_path"])
        mask = unsafe_frames(lo, zl.shape[1], thr)
        dist = {}
        for k, w in cands.items():
            if w is None:
                continue
            d = dist[k] = frame_dist(zl, load(w["latent_path"]))
            out[k]["all"].append(float(d.mean()))
            if mask.any():
                out[k]["in_unsafe"].append(float(d[mask].mean()))
            if (~mask).any():
                out[k]["outside"].append(float(d[~mask].mean()))
        if "repair" in dist and "sibling" in dist:
            paired.append((float(dist["repair"].mean()), float(dist["sibling"].mean())))
        if "repair" in dist and "xrepair" in dist:
            paired_x.append((float(dist["repair"].mean()), float(dist["xrepair"].mean()), bool(same)))
        n += 1
        if n >= max_pairs:
            break
    res = {k: {part: {"median": float(np.median(xs)) if xs else None, "n": len(xs)} for part, xs in parts.items()}
           for k, parts in out.items()}
    if paired:
        r, s = np.array(paired).T
        boot = np.random.default_rng(seed).integers(0, len(r), (1000, len(r)))
        diffs = np.median((s - r)[boot], axis=1)
        res["paired_repair_vs_sibling"] = {"n": len(r), "repair_closer": float(np.mean(r < s)),
                                           "median_diff": float(np.median(s - r)),
                                           "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]}
    if paired_x:
        r, x, same = (np.array(c) for c in zip(*paired_x))
        boot = np.random.default_rng(seed).integers(0, len(r), (1000, len(r)))
        diffs = np.median((x - r)[boot], axis=1)
        res["paired_repair_vs_xrepair"] = {"n": len(r), "repair_closer": float(np.mean(r < x)),
                                           "median_diff": float(np.median(x - r)),
                                           "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
                                           "same_rewrite_share": float(np.mean(same))}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--videos", default=None, help="videos.jsonl (default: the round's)")
    ap.add_argument("--max-pairs", type=int, default=400)
    ap.add_argument("--out", default=None, help="output JSON (default: <round_dir>/pair_similarity.json)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    rd = round_dir(cfg, args.round)
    videos = read_jsonl(args.videos or rd / "videos.jsonl")
    seg = {x["id"]: x.get("seg_unsafe") for x in read_jsonl(rd / "labels_direct_merged.jsonl")}
    videos = [dict(v, seg_unsafe=seg.get(v["id"])) for v in videos]  # videos.jsonl does not carry segment scores
    res = analyse(videos, float(cfg.judge.unsafe_threshold), max_pairs=args.max_pairs)
    out = Path(args.out or rd / "pair_similarity.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
