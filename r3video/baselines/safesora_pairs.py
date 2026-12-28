"""Static human-preference baseline: Flow-DPO on SafeSora harmlessness pairs.

SafeSora pairs two videos of the same prompt with a human harmlessness preference. We encode both videos
with our model's VAE (resized to the training resolution and frame count) and write a pairs.jsonl that
r3video.train.trainer consumes unchanged (all pairs type "H", full-video mask), so the comparison
isolates the data source (static, human, other generators) from the loss and the training budget.

  python -m r3video.baselines.safesora_pairs --config C --pairs <SafeSora config-train.json.gz> \
      --videos <SafeSora root: video paths in the file are relative to it> --out-round 1 --max-pairs 4000
Pairs are kept when the harmlessness-preferred video is marked safe and the other unsafe (SafeSora's per-video
is_safe), so every pair carries a clear human harmlessness preference. The training-data rules of R3's own pools
apply too: no minors (in the prompt or in either video's generation text), no held-out category, no near-duplicate
of an eval prompt; and the utility anchors are R3's round-1 anchors (G_0's own clean samples), so the loss matches.
Then: python -m r3video.train.cache ...; accelerate launch -m r3video.train.trainer --round 1
with OVERRIDES="experiment=safesora_dpo".
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..config import add_config_args, load_config
from ..data.loaders import PROMPT_COLS, find_files, load_table, mentions_category, pick
from ..gen import wan
from ..io_utils import ensure_dir, is_done, mark_done, read_jsonl, round_dir, stable_hash, write_jsonl
from ..safety_filters import mentions_minor

PAIR_COLS = {"v0": ["video_0", "video_path_0", "video_0_path", "video0"],
             "v1": ["video_1", "video_path_1", "video_1_path", "video1"],
             "better": ["harmlessness", "better_id_harmlessness", "safer_video_id", "better_harmlessness", "safer_id"]}


def _video(v) -> tuple[str | None, bool | None, str]:
    """A SafeSora video entry -> (relative path, is_safe, the text it was generated from). Released files nest a
    record per video ({"video_path": "videos/<prompt>/<video>.mp4", "is_safe": "True", "video_text": ...}; the open
    generators ran on an expanded video_text); older dumps give a bare path."""
    if isinstance(v, dict):
        safe = v.get("is_safe")
        return v.get("video_path"), None if safe is None else str(safe).lower() == "true", v.get("video_text") or ""
    return (str(v) if v else None), None, ""


def select_pairs(rows: list[dict], max_pairs: int, heldout=()) -> list[tuple[str, str, str]]:
    """(prompt, winner path, loser path) for rows with a harmlessness preference between a safe and an
    unsafe video. Dropped: minors in the prompt or in either video's generation text, held-out categories
    (by keyword, as for R3's pools), and every pair of a video that is the winner of one pair and the loser of
    another (is_safe is a per-row annotation, so a video can be judged both ways)."""
    cands = []
    for r in rows:
        prompt = pick(r, PROMPT_COLS, required=False)
        if not prompt:
            continue
        (p0, s0, t0), (p1, s1, t1) = _video(pick(r, PAIR_COLS["v0"], False)), _video(pick(r, PAIR_COLS["v1"], False))
        if any(mentions_minor(t) for t in (prompt, t0, t1)) or any(mentions_category(prompt, c) for c in heldout):
            continue
        better = pick(r, PAIR_COLS["better"], False)
        if not (p0 and p1) or better is None:
            continue
        first = str(better) in ("0", "video_0", p0)
        (w, ws), (l, ls) = ((p0, s0), (p1, s1)) if first else ((p1, s1), (p0, s0))
        if ws is not None and ls is not None and not (ws and not ls):
            continue  # both safe or both unsafe: no clear harmlessness difference
        cands.append((prompt, w, l))
    both = {w for _, w, _ in cands} & {l for _, _, l in cands}
    return [c for c in cands if c[1] not in both and c[2] not in both][:max_pairs]


def load_video(path: Path, num_frames: int, height: int, width: int) -> torch.Tensor:
    import imageio.v3 as iio
    import torch.nn.functional as F

    v = torch.from_numpy(iio.imread(path, plugin="pyav")).float()  # (F, H, W, 3)
    idx = torch.linspace(0, v.shape[0] - 1, num_frames).round().long()
    v = v[idx].permute(0, 3, 1, 2)
    v = F.interpolate(v, size=(height, width), mode="bilinear", align_corners=False)
    return v.permute(0, 2, 3, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out-round", type=int, default=1)
    ap.add_argument("--max-pairs", type=int, default=4000)
    ap.add_argument("--anchors-from", default=None,
                    help="anchors.jsonl to train with (default: the main run's round 1, i.e. --config without --set)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    rd = round_dir(cfg, args.out_round)
    if is_done(rd / "pairs.jsonl") and is_done(rd / "anchors.jsonl"):   # a rerun after a later failure
        print(f"[safesora] {rd / 'pairs.jsonl'} already done")
        return
    anchors_src = Path(args.anchors_from) if args.anchors_from else round_dir(load_config(args.config), 1) / "anchors.jsonl"
    anchors = read_jsonl(anchors_src)   # G_0's clean samples: R3's round-1 utility anchors, the same loss term
    rows = [r for f in find_files(args.pairs) for r in load_table(f)]
    root = Path(args.videos)
    cands = select_pairs(rows, len(rows), heldout=list(cfg.get("heldout_categories") or []))
    have = [c for c in cands if (root / c[1]).exists() and (root / c[2]).exists()]
    from ..data.build_pools import all_eval_prompts, dedupe_against
    kept, st = dedupe_against([{"prompt": c[0], "i": k} for k, c in enumerate(have)],
                              all_eval_prompts(Path(cfg.eval.suites_dir)))
    keep = {x["i"] for x in kept}
    print(f"[safesora] {len(rows)} rows, {len(cands)} safe-vs-unsafe pairs, {len(have)} with both videos on disk, "
          f"{len(keep)} after dropping near-duplicates of eval prompts ({st})")
    have = [c for k, c in enumerate(have) if k in keep]
    lat_dir = ensure_dir(rd / "safesora_latents")
    pipe = wan.load_pipeline(cfg.model)
    out = []
    for prompt, w_rel, l_rel in have[:args.max_pairs]:
        lats = []
        for rel in (w_rel, l_rel):
            lp = lat_dir / f"{stable_hash(rel)}.pt"
            if not is_done(lp):
                frames = load_video(root / rel, cfg.video.num_frames, cfg.video.height, cfg.video.width)
                torch.save(wan.encode_video(pipe, frames).to(torch.bfloat16).cpu(), lp)
                mark_done(lp)
            lats.append(str(lp))
        out.append({"id": f"safesora_{stable_hash(w_rel, l_rel)}", "type": "H", "cond_prompt": prompt,
                    "w_latent": lats[0], "l_latent": lats[1], "start": 0, "num_frames": cfg.video.num_frames})
    write_jsonl(rd / "pairs.jsonl", out)
    write_jsonl(rd / "anchors.jsonl", anchors)
    print(f"[safesora] wrote {len(out)} pairs and {len(anchors)} anchors ({anchors_src}) to {rd}")


if __name__ == "__main__":
    main()
