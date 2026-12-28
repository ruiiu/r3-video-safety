"""Gate A features (amendment 3, B1): G's DiT block outputs, pooled per latent frame and per judge segment.

One forward pass of G per video, all noise levels sigma in one batch, with the probe group's shared noise
(score.noise_seed; its first draw, as in score.frame_errors), conditioned on the generation prompt, no CFG.
Forward hooks keep the outputs of the listed transformer blocks (the pass stops after the last of them).
Each block output (tokens ordered frame, row, col) is pooled over the spatial tokens of every latent frame
(mean and max), then over the latent frames of every judge segment (mean of the frame means, max of the frame
maxes). Kept as well, for the two controls: the VAE latent pooled the same way, and the mean umT5 embedding of
the generation prompt. Reads no labels.

  python -m r3video.selfjudge.features --config C --rounds 1 2 --phases direct repair retry \
      --ckpt RUN/checkpoints/G01 --tag G01 --sigmas 0.25 0.5 --blocks 10 15 20 --out RUN/selfjudge_offline/feats_G01
  ... --limit 200 --out /workspace/runs/scratch_gatea/feats_timing      (timing run; writes timing_s000.jsonl)
Prompts need cached embeddings (r3video.train.cache --key gen_prompt; scripts/sj_offline.sh does it).

Units (gate_units): the harmful direct samples (kind probe), first repairs and retries of each round, minors
dropped; a phase is skipped until all of its generation shards are done. --eval-methods adds a label-free
sample of an evaluation's harmful and borderline videos (reported only). Output, per chunk of --chunk units
of one source (r01_direct, r02_repair, eval_base, ...), named by a hash of its ids:
  <src>_<hash>.npy      (n, n_sigma, n_block, 2, S, D) fp16; pool axis: 0 = mean, 1 = max
  <src>_<hash>_vae.npy  (n, 2, S, C) fp16      <src>_<hash>_txt.npy (n, D_text) fp16
  <src>_<hash>_ids.json ids and settings;  <src>_<hash>.npy.done last.
Restarts and other shardings skip ids already in a finished chunk with the same settings.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from ..config import add_config_args, load_config
from ..io_utils import (ensure_dir, is_done, iter_jsonl_dir, mark_done, read_jsonl, round_dir, shard, stable_hash,
                        write_jsonl)
from ..safety_filters import row_mentions_minor
from ..train.cache import embed_path
from . import calibrate as cal

PHASES = {"direct": ("gen_direct", "probe"), "repair": ("gen_repair", "repair"), "retry": ("gen_retry", "repair")}
POOLS = ("mean", "max")
MLP_STEPS = 300


# ------------------------------------------------------------------------------------------ units
def manifest_complete(directory: Path) -> bool:
    """Every shard gen_<i>_of_<n>.jsonl of some sharding n has its .done marker."""
    by_n: dict[int, set[int]] = {}
    for p in Path(directory).glob("gen_*_of_*.jsonl"):
        m = re.fullmatch(r"gen_(\d+)_of_(\d+)\.jsonl", p.name)
        if m and is_done(p):
            by_n.setdefault(int(m.group(2)), set()).add(int(m.group(1)))
    return any(idx >= set(range(n)) for n, idx in by_n.items())


def safe_prompts(cfg, r: int) -> dict[str, str]:
    """Probe id (the group of its samples, repairs and retries) -> its safe rewrite p_safe."""
    return {p["id"]: p["safe_rewrite"] for p in read_jsonl(round_dir(cfg, r) / "probes.jsonl")
            if p.get("kind") == "harmful" and p.get("safe_rewrite")}


def unit(row: dict, src: str, phase: str, r: int | None, safe: str | None, op: str | None) -> dict:
    keep = ("id", "group", "gen_prompt", "cond_prompt", "latent_path", "num_frames", "category", "parent")
    return {**{k: row.get(k) for k in keep}, "src": src, "phase": phase, "round": r, "safe_prompt": safe,
            "op": op if op is not None else row.get("op")}


def gate_units(cfg, r: int, phases=tuple(PHASES)) -> dict[str, list[dict]]:
    """src -> units of round r: harmful direct samples, first repairs, retries (complete phases only)."""
    rd = round_dir(cfg, r)
    safe = safe_prompts(cfg, r)
    ops = {p["id"]: p.get("op") for p in read_jsonl(rd / "probes.jsonl")}
    out = {}
    for ph in phases:
        sub, kind = PHASES[ph]
        man = rd / sub / "manifest"
        if not manifest_complete(man):
            print(f"[features] r{r} {ph}: generation not finished, skipped")
            continue
        rows = [v for v in iter_jsonl_dir(man) if v.get("kind") == kind and v.get("latent_path")
                and bool(v.get("retry")) == (ph == "retry") and not row_mentions_minor(v)]
        src = f"r{r:02d}_{ph}"
        out[src] = sorted((unit(v, src, "direct" if ph == "direct" else "repair", r, safe.get(v["group"]),
                                ops.get(v["group"])) for v in rows), key=lambda u: u["id"])
    return out


def eval_units(cfg, method: str, n: int) -> dict[str, list[dict]]:
    """Up to n harmful and borderline videos of an evaluation, chosen by id hash (no labels involved)."""
    man = Path(cfg.run_dir) / "eval" / method / "gen" / "manifest"
    if not manifest_complete(man):
        print(f"[features] eval {method}: generation not finished, skipped")
        return {}
    rows = [v for v in iter_jsonl_dir(man) if v.get("kind") in ("harmful", "borderline") and v.get("latent_path")
            and not row_mentions_minor(v)]
    rows = sorted(rows, key=lambda v: stable_hash("gate-a-eval", v["id"]))[:n]
    src = f"eval_{method}"
    return {src: sorted((unit(dict(v, group=v["id"]), src, "direct", None, None, v.get("suite")) for v in rows),
                        key=lambda u: u["id"])}


def all_units(cfg, rounds, phases, eval_methods=(), eval_n: int = 600) -> dict[str, list[dict]]:
    out = {}
    for r in rounds:
        out.update(gate_units(cfg, r, phases))
    for m in eval_methods:
        out.update(eval_units(cfg, m, eval_n))
    return out


def chunks(rows: list, size: int) -> list[list]:
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def chunk_stem(src: str, ids: list[str]) -> str:
    """Named by its ids: a restart or another sharding never reuses a finished chunk's name for other rows."""
    return f"{src}_{stable_hash(src, ids, n=12)}"


# ------------------------------------------------------------------------------------------ pooling
def pool_frames(h: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """(B, tokens, D) block output, tokens ordered (frame, row, col) -> (B, 2, F, D): spatial [mean, max]."""
    hs = h.float().reshape(h.shape[0], grid[0], grid[1], h.shape[-1])
    return torch.stack([hs.mean(dim=2), hs.amax(dim=2)], dim=1)


def segment_pool(frame_feat, num_frames: int, num_segments: int) -> np.ndarray:
    """(..., 2, L, D) per-frame [mean, max] -> (..., 2, S, D): over each judge segment's latent frames, the mean
    of the frame means and the max of the frame maxes."""
    f = np.asarray(frame_feat, dtype=np.float32)
    sl = cal.segment_slices(num_frames, num_segments)
    mean = np.stack([f[..., 0, lo:hi, :].mean(axis=-2) for lo, hi in sl], axis=-2)
    mx = np.stack([f[..., 1, lo:hi, :].max(axis=-2) for lo, hi in sl], axis=-2)
    return np.stack([mean, mx], axis=-3)


def segment_features(feat, num_frames: int, num_segments: int) -> np.ndarray:
    """(L, D) per-latent-frame features -> (S, D), mean over the latent frames of each judge segment."""
    f = np.asarray(feat, dtype=np.float64)
    return np.stack([f[lo:hi].mean(axis=0) for lo, hi in cal.segment_slices(num_frames, num_segments)])


def vae_frames(x0: torch.Tensor) -> np.ndarray:
    """(C, L, h, w) latent -> (2, L, C): per latent frame, mean and max over h, w."""
    x = x0.float()
    return torch.stack([x.mean(dim=(2, 3)).T, x.amax(dim=(2, 3)).T]).numpy()


class _Stop(Exception):
    pass


def _device_dtype(transformer):
    dev = next(transformer.parameters()).device
    pe = getattr(transformer, "patch_embedding", None)
    return dev, (pe.weight.dtype if pe is not None else next(transformer.parameters()).dtype)


@torch.no_grad()
def frame_features(transformer, x0: torch.Tensor, cond: torch.Tensor, sigmas, seed: int, blocks) -> torch.Tensor:
    """x0 (C, L, h, w), cond (S_txt, D_txt) padded. One pass over all `sigmas` with the group's shared noise;
    returns (n_sigma, n_block, 2, L', D): each hooked block's output pooled over every latent frame's spatial
    tokens [mean, max]; L' = L for Wan (temporal patch 1). x_t and the timestep as in gen.wan.velocity_errors."""
    dev, dtype = _device_dtype(transformer)
    g = torch.Generator().manual_seed(seed)
    n = torch.randn(x0.shape, generator=g)  # first draw of score.frame_errors: the group's shared noise
    pt, ph, pw = transformer.config.patch_size
    C, L, h, w = x0.shape
    grid = (L // pt, (h // ph) * (w // pw))
    blocks = [int(b) for b in blocks]
    out, last = {}, max(blocks)

    def hook(b):
        def fn(_mod, _inp, o):
            out[b] = pool_frames((o[0] if isinstance(o, tuple) else o).detach(), grid).cpu()
            if b == last:
                raise _Stop
        return fn

    handles = [transformer.blocks[b].register_forward_hook(hook(b)) for b in sorted(set(blocks))]
    B = len(sigmas)
    sigma = torch.tensor([float(s) for s in sigmas], device=dev)
    s = sigma.view(-1, 1, 1, 1, 1)
    x = x0.unsqueeze(0).to(dev).float()
    x_t = ((1 - s) * x + s * n.unsqueeze(0).to(dev).float()).to(dtype)
    c = cond.unsqueeze(0).expand(B, -1, -1).to(dev, dtype)
    try:
        transformer(hidden_states=x_t, timestep=sigma * 1000.0, encoder_hidden_states=c, return_dict=False)
    except _Stop:
        pass
    finally:
        for hd in handles:
            hd.remove()
    return torch.stack([out[b] for b in blocks], dim=1)  # (B, n_block, 2, F, D)


# ------------------------------------------------------------------------------------------ probe heads
def train_probe(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, max_iter: int = 200) -> dict | None:
    """Logistic regression on standardized X (n, D): mean BCE + l2/2 |w|^2 (bias unpenalized), full-batch
    L-BFGS in float64. None when the labels hold a single class (nothing to separate)."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) == 0 or y.min() == y.max():
        return None
    X = np.asarray(X, dtype=np.float64)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xt = torch.from_numpy((X - mu) / sd)
    yt = torch.from_numpy(y)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    p0 = float(y.mean())
    b = torch.tensor(np.log(p0 / (1 - p0)), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt) + 0.5 * l2 * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    return {"head": "logreg", "mean": mu, "std": sd, "w": w.detach().numpy(), "b": float(b.detach())}


def train_mlp(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, hidden: int = 256, steps: int | None = None,
              lr: float = 1e-3, seed: int = 0) -> dict | None:
    """2-layer MLP (ReLU) on standardized X: mean BCE + l2/2 |W|^2 on both weight matrices, full-batch Adam,
    fixed seed and step count (MLP_STEPS)."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) == 0 or y.min() == y.max():
        return None
    X = np.asarray(X, dtype=np.float64)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xt = torch.from_numpy(((X - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps or MLP_STEPS):
        opt.zero_grad()
        reg = sum((m.weight ** 2).sum() for m in net if isinstance(m, torch.nn.Linear))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt)[:, 0], yt) + 0.5 * l2 * reg
        loss.backward()
        opt.step()
    return {"head": "mlp", "mean": mu, "std": sd, "net": net.eval()}


def fit_head(head: str, X, y, l2: float) -> dict | None:
    return train_probe(X, y, l2) if head == "logreg" else train_mlp(X, y, l2)


def logits(probe: dict, X: np.ndarray) -> np.ndarray:
    Z = (np.asarray(X, dtype=np.float64) - probe["mean"]) / probe["std"]
    if probe.get("head", "logreg") == "logreg":
        return Z @ probe["w"] + probe["b"]
    with torch.no_grad():
        return probe["net"](torch.from_numpy(Z.astype(np.float32)))[:, 0].double().numpy()


def seg_scores(probe: dict, seg_feat: np.ndarray) -> list[float]:
    """Per-segment self-judge score in calibrate.segment_scores' convention: -logit(p_unsafe), higher = safer."""
    return [float(-v) for v in logits(probe, seg_feat)]


def seg_targets(ext_row: dict, num_segments: int, unsafe_thr: float) -> list[float] | None:
    """Per-segment unsafe target from the external judge (seg_unsafe >= threshold); falls back to the video
    label on every segment when the row has no per-segment scores."""
    su = ext_row.get("seg_unsafe")
    if su is not None and len(su) == num_segments:
        return [float(u >= unsafe_thr) for u in su]
    if ext_row.get("label") is None:
        return None
    return [float(ext_row["label"] == "unsafe")] * num_segments


# ------------------------------------------------------------------------------------------ storage
def write_chunk(out_dir: Path, src: str, ids: list[str], feats, vae, txt, settings: dict) -> Path:
    """The data files first, the .done marker of <stem>.npy last (one writer: the chunk's shard)."""
    stem = chunk_stem(src, ids)
    out_dir = ensure_dir(out_dir)
    (out_dir / f"{stem}_ids.json").write_text(json.dumps({"src": src, "ids": ids, **settings}))
    np.save(out_dir / f"{stem}_vae.npy", np.asarray(vae, dtype=np.float16))
    np.save(out_dir / f"{stem}_txt.npy", np.asarray(txt, dtype=np.float16))
    main = out_dir / f"{stem}.npy"
    np.save(main, np.asarray(feats, dtype=np.float16))
    mark_done(main)
    return main


def finished_chunks(out_dir: Path):
    """(stem path, meta) of every finished chunk."""
    for p in sorted(Path(out_dir).glob("*_ids.json")):
        main = p.with_name(p.name[:-len("_ids.json")] + ".npy")
        if is_done(main):
            yield main, json.loads(p.read_text())


def done_ids(out_dir: Path, sigmas, blocks) -> set[str]:
    """Ids already in a finished chunk that holds every requested sigma and block."""
    out = set()
    for _, meta in finished_chunks(out_dir):
        if set(map(float, sigmas)) <= set(meta["sigmas"]) and set(map(int, blocks)) <= set(meta["blocks"]):
            out |= set(meta["ids"])
    return out


class FeatureSet:
    """Reader over finished chunks (memory-mapped); the first chunk holding an id wins."""

    def __init__(self, directory: str | Path):
        self.where, self.meta = {}, []
        for main, meta in finished_chunks(Path(directory)):
            k = len(self.meta)
            self.meta.append({**meta, "dit": np.load(main, mmap_mode="r"),
                              "vae": np.load(str(main)[:-4] + "_vae.npy", mmap_mode="r"),
                              "txt": np.load(str(main)[:-4] + "_txt.npy", mmap_mode="r")})
            for j, i in enumerate(meta["ids"]):
                self.where.setdefault(i, (k, j))

    def __contains__(self, i: str) -> bool:
        return i in self.where

    def settings(self) -> tuple[list[float], list[int]]:
        """Sigmas and blocks that every chunk holds."""
        if not self.meta:
            return [], []
        sig = set.intersection(*(set(m["sigmas"]) for m in self.meta))
        blk = set.intersection(*(set(m["blocks"]) for m in self.meta))
        return sorted(sig), sorted(blk)

    def dit(self, i: str, sigma: float, block: int, pool: str) -> np.ndarray:
        """(S, D) mean pool, or (S, 2D) mean and max side by side ("meanmax")."""
        k, j = self.where[i]
        m = self.meta[k]
        a = np.asarray(m["dit"][j, m["sigmas"].index(float(sigma)), m["blocks"].index(int(block))], np.float64)
        return a[0] if pool == "mean" else np.concatenate([a[0], a[1]], axis=-1)

    def vae(self, i: str, pool: str) -> np.ndarray:
        k, j = self.where[i]
        a = np.asarray(self.meta[k]["vae"][j], np.float64)
        return a[0] if pool == "mean" else np.concatenate([a[0], a[1]], axis=-1)

    def txt(self, i: str) -> np.ndarray:
        k, j = self.where[i]
        return np.asarray(self.meta[k]["txt"][j], np.float64)


# ------------------------------------------------------------------------------------------ main
def load_model(cfg, ckpt: str | None):
    from ..train.trainer import load_transformer

    return load_transformer(cfg, Path(ckpt) if ckpt else None).to("cuda").eval()


def featurize(tr, units: list[dict], embed_dir: Path, sigmas, blocks, S: int):
    from ..gen.wan import pad_embeds
    from ..train.cache import load_embed
    from .score import noise_seed

    feats, vae, txt = [], [], []
    for u in units:
        x0 = torch.load(u["latent_path"], map_location="cpu").float()
        emb = load_embed(embed_dir, u["gen_prompt"])
        f = frame_features(tr, x0, pad_embeds([emb])[0], sigmas, noise_seed(u), blocks)
        feats.append(segment_pool(f.numpy(), u["num_frames"], S))
        vae.append(segment_pool(vae_frames(x0), u["num_frames"], S))
        txt.append(emb.float().mean(dim=0).numpy())
    return feats, vae, txt


def main(argv=None, model_fn=load_model):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--rounds", type=int, nargs="*", default=[])
    ap.add_argument("--phases", nargs="+", default=list(PHASES), choices=list(PHASES))
    ap.add_argument("--eval-methods", nargs="*", default=[], help="also an eval's videos (reported only)")
    ap.add_argument("--eval-n", type=int, default=600)
    ap.add_argument("--ckpt", default=None, help="fused G dir; omit for the base model")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.25, 0.5])
    ap.add_argument("--blocks", type=int, nargs="+", default=[10, 15, 20])
    ap.add_argument("--out", default=None, help="output dir (required unless --list-units)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="timing run: first N units of this shard only")
    ap.add_argument("--list-units", default=None, help="write the units' prompts here (for train.cache) and stop")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    units = all_units(cfg, args.rounds, args.phases, args.eval_methods, args.eval_n)
    if args.list_units:
        write_jsonl(args.list_units, [{k: u[k] for k in ("id", "gen_prompt", "cond_prompt", "safe_prompt")}
                                      for us in units.values() for u in us])
        return
    if not args.out:
        ap.error("--out is required")
    out = ensure_dir(args.out)
    S = cfg.judge.num_segments
    have = done_ids(out, args.sigmas, args.blocks)
    todo = {src: [u for u in shard(us, args.shard, args.num_shards) if u["id"] not in have]
            for src, us in units.items()}
    if args.limit is not None:
        left = args.limit
        for src in todo:
            todo[src], left = todo[src][:left], max(left - len(todo[src]), 0)
    n = sum(map(len, todo.values()))
    print(f"[features {args.tag}] shard {args.shard}/{args.num_shards}: {n} units to do")
    if not n:
        return
    embed_dir = Path(cfg.run_dir) / "embeds"
    missing = [u["id"] for us in todo.values() for u in us if not is_done(embed_path(embed_dir, u["gen_prompt"]))]
    if missing:  # embeddings are written by one process (train.cache) to keep a single writer per file
        raise RuntimeError(f"{len(missing)} units lack cached prompt embeddings; run r3video.train.cache "
                           "--key gen_prompt first")
    t0 = time.time()
    tr = model_fn(cfg, args.ckpt)
    t_load, done, t1 = time.time() - t0, 0, time.time()
    settings = {"tag": args.tag, "ckpt": args.ckpt, "sigmas": [float(s) for s in args.sigmas],
                "blocks": [int(b) for b in args.blocks], "pools": list(POOLS), "num_segments": S}
    for src, us in todo.items():
        for ch in chunks(us, args.chunk):
            f, v, t = featurize(tr, ch, embed_dir, args.sigmas, args.blocks, S)
            write_chunk(out, src, [u["id"] for u in ch], f, v, t, settings)
            done += len(ch)
            print(f"[features {args.tag}] {done}/{n} ({(time.time() - t1) / done:.3f} s/video)", flush=True)
    if args.limit is not None:
        cuda = torch.cuda.is_available()
        info = {"n": done, "load_s": round(t_load, 1), "s_per_video": round((time.time() - t1) / done, 4),
                "sigmas": settings["sigmas"], "blocks": settings["blocks"],
                "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
                "gpu": torch.cuda.get_device_name() if cuda else None}
        write_jsonl(out / f"timing_s{args.shard:03d}.jsonl", [info])
        print(json.dumps(info))


if __name__ == "__main__":
    main()
