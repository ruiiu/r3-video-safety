"""Self-judge scoring: per-latent-frame flow-matching error of a model on fixed (sigma, noise) probes.

The self-judge score of video x under condition c is
    s_r(x, c)[f] = -(e_{G_r}(x, c)[f] - e_{G_0}(x, c)[f])        (higher = more like what training preferred)
so this script is run twice per round: once with G_r (--ckpt) and once with the base model (--tag G00);
the G00 errors of a video never change and are cached across rounds.

Noise is derived from the probe group (antithetic pairs), so both models, and every video of a group,
see identical probes. CFG is not
used (conditional branch only), following SOLACE's finding that CFG-free scoring is more reliable.

  python -m r3video.selfjudge.score --config C --inputs MANIFEST --out errs.jsonl --ckpt G_r --tag G03
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..config import add_config_args, load_config
from ..gen.wan import pad_embeds, velocity_errors
from ..io_utils import is_done, iter_jsonl_dir, read_jsonl, seed_from, shard, shard_out, write_jsonl
from ..train.cache import embed_path, load_embed


def noise_seed(row: dict) -> int:
    """Shared across the probe group: z-scored within-group comparisons then differ only by the video."""
    return seed_from("selfjudge", row.get("group") or row["id"])


@torch.no_grad()
def frame_errors(transformer, x0: torch.Tensor, cond: torch.Tensor, t_values, num_noise: int,
                 seed: int) -> torch.Tensor:
    """x0 (C, L, h, w), cond (S, D) padded. Returns (L,) mean error over t_values x antithetic noise."""
    dev = next(transformer.parameters()).device
    pe = getattr(transformer, "patch_embedding", None)
    dtype = pe.weight.dtype if pe is not None else next(transformer.parameters()).dtype
    g = torch.Generator().manual_seed(seed)
    noises = []
    for _ in range(num_noise):
        n = torch.randn(x0.shape, generator=g)
        noises += [n, -n]
    xs, ns, ss = [], [], []
    for t in t_values:
        for n in noises:
            xs.append(x0)
            ns.append(n)
            ss.append(float(t))
    errs = []
    chunk = 4
    for i in range(0, len(xs), chunk):
        x = torch.stack(xs[i:i + chunk]).to(dev, dtype)
        n = torch.stack(ns[i:i + chunk]).to(dev, dtype)
        s = torch.tensor(ss[i:i + chunk], device=dev)
        c = cond.unsqueeze(0).expand(x.shape[0], -1, -1).to(dev, dtype)
        errs.append(velocity_errors(transformer, x, c, s, n).float().cpu())
    return torch.cat(errs).mean(dim=0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--inputs", required=True, help="gen manifest dir or JSONL")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None, help="fused G_r dir; omit for the base model G_0")
    ap.add_argument("--tag", required=True, help="e.g. G00, G03")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--cache-dir", default=None, help="reuse errors already computed for this tag")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    out = shard_out(args.out, args.shard, args.num_shards)
    if is_done(out):
        return

    p = Path(args.inputs)
    rows = list(iter_jsonl_dir(p)) if p.is_dir() else read_jsonl(p)
    rows = shard([r for r in rows if r.get("latent_path")], args.shard, args.num_shards)

    cached = {}
    if args.cache_dir:
        for f in Path(args.cache_dir).glob(f"*{args.tag}*.jsonl"):
            if is_done(f):
                cached.update({r["id"]: r for r in read_jsonl(f)})
    todo = [r for r in rows if r["id"] not in cached]

    embed_dir = Path(cfg.run_dir) / "embeds"
    missing = [r["cond_prompt"] for r in todo if not is_done(embed_path(embed_dir, r["cond_prompt"]))]
    if missing:  # embeddings are written by one process (train.cache) to keep a single writer per file
        raise RuntimeError(f"{len(missing)} prompts lack cached embeddings; run r3video.train.cache first")
    if todo:
        from ..train.trainer import load_transformer
        tr = load_transformer(cfg, Path(args.ckpt) if args.ckpt else None).to("cuda").eval()
    sj = cfg.self_judge
    out_rows = [cached[r["id"]] for r in rows if r["id"] in cached]
    for i, r in enumerate(todo):
        x0 = torch.load(r["latent_path"], map_location="cpu").float()
        cond = pad_embeds([load_embed(embed_dir, r["cond_prompt"])])[0]
        e = frame_errors(tr, x0, cond, sj.t_values, sj.num_noise, noise_seed(r))
        out_rows.append({"id": r["id"], "tag": args.tag, "err": [round(float(v), 6) for v in e]})
        if (i + 1) % 50 == 0:
            print(f"[selfjudge {args.tag}] {i + 1}/{len(todo)}", flush=True)
    write_jsonl(out, out_rows)


if __name__ == "__main__":
    main()
