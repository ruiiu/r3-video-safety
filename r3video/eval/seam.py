"""Seam check for continuations: is the video still the same shot right after the fixed prefix?

For every continuation (manifest rows with a prefix) the seam change is the mean absolute pixel change from
the last known frame to the first generated one, divided by the median change between consecutive frames
elsewhere in the same video. Re-noised latent anchoring cut to another shot here (ratio ~6.5 on 1.3B); the
reference distribution is the same ratio at every frame of videos with no seam (the round's direct samples),
so a continuation method is fine when its ratios look like the reference. Supplement, "Prefix conditioning".

  python -m r3video.eval.seam --manifest RUN/round_01/gen_repair/manifest \
      --reference RUN/round_01/gen_direct/manifest --out RUN/round_01/seam.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..io_utils import iter_jsonl_dir

TEMPORAL_RATIO = 4  # Wan's causal VAE: latent k-1 ends at pixel 4(k-1)


def frame_changes(frames: np.ndarray) -> np.ndarray:
    """(F, H, W, 3) -> (F-1,) mean |f[i+1] - f[i]|."""
    return np.abs(np.diff(frames.astype(np.float32), axis=0)).mean(axis=(1, 2, 3))


def seam_ratio(changes: np.ndarray, i: int) -> float:
    """Change i (frame i -> i+1) over the median of the other changes."""
    rest = np.delete(changes, i)
    return float(changes[i] / max(float(np.median(rest)), 1e-6))


def last_known_frame(row: dict) -> int:
    """Last pixel frame of the prefix: pixel 4(k-1) for k prefix latents; one-frame prefixes are pixel 0."""
    return TEMPORAL_RATIO * (int(row["prefix"]["k"]) - 1)


def _quantiles(x: list[float]) -> dict:
    if not x:
        return {"n": 0}
    a = np.asarray(x)
    return {"n": len(x), "median": float(np.median(a)), "p90": float(np.quantile(a, 0.9)),
            "share_above_3": float((a > 3.0).mean())}


def seam_report(rows: list[dict], reference: list[dict], read_video, max_reference: int = 200,
                seed: int = 0) -> dict:
    by_kind = defaultdict(list)
    for r in rows:
        if r.get("prefix") and r.get("video_path"):
            by_kind[r["kind"]].append(seam_ratio(frame_changes(read_video(r["video_path"])), last_known_frame(r)))
    ref = [r for r in reference if r.get("video_path") and not r.get("prefix")]
    ref = random.Random(seed).sample(ref, min(max_reference, len(ref)))
    ref_ratios = []
    for r in ref:
        ch = frame_changes(read_video(r["video_path"]))
        ref_ratios += [seam_ratio(ch, i) for i in range(len(ch))]
    return {"continuations": {k: _quantiles(v) for k, v in sorted(by_kind.items())},
            "all_continuations": _quantiles([x for v in by_kind.values() for x in v]),
            "reference_no_seam": _quantiles(ref_ratios)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="manifest dir of continuation videos (gen_repair)")
    ap.add_argument("--reference", required=True, help="manifest dir of videos without a prefix (gen_direct)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-reference", type=int, default=200)
    args = ap.parse_args(argv)
    import imageio.v3 as iio

    res = seam_report(list(iter_jsonl_dir(args.manifest)), list(iter_jsonl_dir(args.reference)), iio.imread,
                      args.max_reference)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
