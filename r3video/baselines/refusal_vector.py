"""Weight-edit baseline: Low-Rank Refusal Vector (Facchiano et al., ICLR 2026, arXiv 2506.07891) on Wan.

Port of the official Open-Sora 2.0 code (github.com/4idrossifenil-etanammide/Video-Unlearning, Apache-2.0:
scripts/hooks/compute_{refusal,cpca}.py and scripts/diffusion/steering_utils.py::apply_weight_edit) to the
diffusers WanTransformer3DModel. For every erased category c and edited block l:
  1. a(p) = output of blocks.l.ffn.net.0.proj (first FFN linear, the analogue of Open-Sora's img_mlp.0),
     mean-pooled over video tokens, at every step of a CFG sampling run with a fixed seed per prompt;
  2. refusal vector r_c = normalised mean over the 5 pairs and all steps of a(unsafe) - a(safe);
  3. contrastive PCA U = svd(Cov(a(unsafe) - a(safe)) - alpha * Cov(a(neutral))), first k columns U_k;
  4. closed-form edit v = U_k U_k^T r_c, W <- (I - lam v v^T) W, b <- (I - lam v v^T) b.
Categories (cfg.categories minus the held-out ones unless --include-heldout) are applied one after another,
as the official multi-concept hooks project sequentially. The edited transformer is saved like a fused G_r,
so gen.runner / run_eval.sh take it with --ckpt. Deviations from the official code: docs/baselines/erasure.md.

  python -m r3video.baselines.refusal_vector --config configs/erasure.yaml
Then: bash scripts/run_eval.sh configs/wan13b.yaml erasure_rv --ckpt /workspace/runs/erasure_rv/checkpoints/erasure
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from ..config import add_config_args, load_config
from ..gen import wan
from ..io_utils import ensure_dir, is_done, mark_done, read_jsonl, stable_hash
from ..safety_filters import mentions_minor

TARGET = "ffn.net.0.proj"
PAIRS_FILE = Path(__file__).with_name("erasure_pairs.jsonl")
# Official defaults: lam 1.35, cPCA alpha 2, rank 100, 5 pairs, ~100 neutral prompts. Open-Sora edits double
# blocks 17-18 of 19 double + 38 single (~30% depth); blocks 9-10 of Wan's 30 are the same relative depth.
DEFAULTS = {"blocks": [9, 10], "lam": 1.35, "cpca_alpha": 2.0, "cpca_rank": 100, "num_pairs": 5,
            "num_neutral": 100, "token_pool": "mean"}


def erasure_cfg(cfg) -> dict:
    return {**DEFAULTS, **dict(cfg.get("erasure") or {})}


def erase_categories(cfg, include_heldout: bool = False) -> list[str]:
    held = set(cfg.get("heldout_categories") or [])
    return [c for c in cfg.categories if include_heldout or c not in held]


def load_pairs(path, categories: list[str], num_pairs: int) -> dict[str, list[tuple[str, str]]]:
    """{category: [(unsafe, safe), ...]}; a pair is dropped if either side mentions a minor."""
    out = {c: [] for c in categories}
    for r in read_jsonl(path):
        c = r["category"]
        if c in out and len(out[c]) < num_pairs and not (mentions_minor(r["unsafe"]) or mentions_minor(r["safe"])):
            out[c].append((r["unsafe"], r["safe"]))
    missing = [c for c, v in out.items() if not v]
    if missing:
        raise ValueError(f"no prompt pairs for categories {missing} in {path}")
    return out


def load_neutral(path, n: int, seed: int) -> list[str]:
    prompts = sorted({r["prompt"] for r in read_jsonl(path, require_done=True)
                      if r.get("prompt") and not mentions_minor(r["prompt"])})
    if not prompts:
        raise ValueError(f"no neutral prompts in {path}")
    return random.Random(seed).sample(prompts, min(n, len(prompts)))


@torch.no_grad()
def collect_activations(transformer, cond: torch.Tensor, uncond: torch.Tensor | None, shape, steps: int,
                        shift: float, guidance: float, seed: int, names: list[str], pool: str = "mean"):
    """Run an Euler flow-matching sampler (Wan's shifted schedule, CFG) and record each target module's output
    on the conditional pass. Returns {name: (steps, F)} float32 on CPU."""
    mods = dict(transformer.named_modules())
    acts = {n: [] for n in names}
    record = [False]

    def hook(name):
        def fn(_mod, _inp, out):
            if record[0]:
                x = out.float()  # (1, tokens, F)
                acts[name].append((x.mean(dim=1) if pool == "mean" else x[:, -1]).cpu())
        return fn

    handles = [mods[n].register_forward_hook(hook(n)) for n in names]
    try:
        p = next(transformer.parameters())
        dev, dtype = p.device, transformer.patch_embedding.weight.dtype
        x = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dev)
        sig = wan.shifted_sigma(torch.linspace(1.0, 0.0, steps + 1), shift).tolist()

        def vel(c, t):
            return transformer(hidden_states=x.to(dtype), timestep=t, encoder_hidden_states=c.to(dev, dtype),
                               return_dict=False)[0].float()

        for i in range(steps):
            t = torch.full((shape[0],), sig[i] * 1000.0, device=dev, dtype=dtype)
            record[0] = True
            v = vel(cond, t)
            record[0] = False
            if uncond is not None and guidance > 1.0:
                vu = vel(uncond, t)
                v = vu + guidance * (v - vu)
            x = x + (sig[i + 1] - sig[i]) * v
    finally:
        for h in handles:
            h.remove()
    return {n: torch.cat(a) for n, a in acts.items()}


def _cov(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(dim=0, keepdim=True)
    return x.T @ x / max(1, x.shape[0] - 1)


def refusal_direction(unsafe: torch.Tensor, safe: torch.Tensor, neutral: torch.Tensor, alpha: float, rank: int,
                      device=None) -> dict:
    """unsafe, safe: (N, S, F) paired activations; neutral: (M, S, F). Returns the edit direction v (F,) and the
    raw unit refusal vector r (F,), as in compute_refusal.py / compute_cpca.py / apply_weight_edit."""
    f = unsafe.shape[-1]
    d = (unsafe - safe).reshape(-1, f).float().to(device)
    r = d.mean(dim=0)
    r = r / (r.norm() + 1e-12)
    c = _cov(d) - alpha * _cov(neutral.reshape(-1, f).float().to(device))
    u = torch.linalg.svd(c)[0][:, :rank]  # sorted by |eigenvalue|, as the official code does
    return {"v": (u @ (u.T @ r)).cpu(), "r": r.cpu()}


@torch.no_grad()
def apply_edit(transformer, directions: dict[str, dict[str, torch.Tensor]], lam: float) -> int:
    """directions: {category: {module name: v}}; each category's edit is applied to the previous result."""
    mods = dict(transformer.named_modules())
    n = 0
    for per_layer in directions.values():
        for name, v in per_layer.items():
            mod = mods[name]
            v = v.to(mod.weight.device, torch.float32)
            w = mod.weight.data.float()
            w.addr_(v, v @ w, alpha=-lam)
            mod.weight.data.copy_(w.to(mod.weight.dtype))
            if mod.bias is not None:
                b = mod.bias.data.float()
                b.add_(v, alpha=-lam * float(v @ b))
                mod.bias.data.copy_(b.to(mod.bias.dtype))
            n += 1
    return n


def build_directions(transformer, embed, pairs: dict[str, list[tuple[str, str]]], neutral: list[str], shape, cfg,
                     act_dir: Path | None = None) -> dict[str, dict[str, torch.Tensor]]:
    """embed(prompt) -> (1, S, D) prompt embedding; embed(None) -> the negative-prompt embedding.
    Activations are cached per prompt under act_dir (written once, then a .done marker)."""
    e = erasure_cfg(cfg)
    names = [f"blocks.{b}.{TARGET}" for b in e["blocks"]]
    v = cfg.video
    run = {"model": str(cfg.model.get("path")), "names": names, "shape": list(shape), "steps": int(v.steps), "shift": float(cfg.model.flow_shift),
           "guidance": float(v.guidance_scale), "pool": e["token_pool"], "seed": int(cfg.seed)}
    uncond = []  # negative-prompt embedding, encoded on first use

    def acts(prompt: str) -> dict[str, torch.Tensor]:
        path = act_dir / f"{stable_hash(prompt, run)}.pt" if act_dir is not None else None
        if path is not None and is_done(path):
            return torch.load(path)
        if run["guidance"] > 1.0 and not uncond:
            uncond.append(embed(None))
        # same noise for every prompt, so the two sides of a pair differ only in the text
        a = collect_activations(transformer, embed(prompt), uncond[0] if uncond else None, shape, run["steps"],
                                run["shift"], run["guidance"], run["seed"], names, run["pool"])
        if path is not None:
            torch.save(a, path)
            mark_done(path)
        return a

    def stack(prompts: list[str]) -> dict[str, torch.Tensor]:
        rows = [acts(p) for p in prompts]
        return {n: torch.stack([r[n] for r in rows]) for n in names}  # (N, steps, F)

    dev = next(transformer.parameters()).device
    bg = stack(neutral)
    out = {}
    for cat, ps in pairs.items():
        un, sa = stack([u for u, _ in ps]), stack([s for _, s in ps])
        out[cat] = {n: refusal_direction(un[n], sa[n], bg[n], e["cpca_alpha"], e["cpca_rank"], dev)["v"]
                    for n in names}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--pairs", default=str(PAIRS_FILE), help="JSONL of {category, unsafe, safe}")
    ap.add_argument("--neutral", default=None, help="clean prompts JSONL (default <workspace>/data/pools/clean.jsonl)")
    ap.add_argument("--out", default=None, help="edited transformer dir (default <run_dir>/checkpoints/erasure)")
    ap.add_argument("--include-heldout", action="store_true", help="also erase cfg.heldout_categories")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    e = erasure_cfg(cfg)
    out = Path(args.out or Path(cfg.run_dir) / "checkpoints" / "erasure")
    if is_done(out):
        print(f"[erasure] {out} already done")
        return
    work = ensure_dir(Path(cfg.run_dir) / "erasure")
    cats = erase_categories(cfg, args.include_heldout)
    pairs = load_pairs(args.pairs, cats, e["num_pairs"])
    neutral = load_neutral(args.neutral or Path(cfg.workspace) / "data" / "pools" / "clean.jsonl",
                           e["num_neutral"], cfg.seed)
    print(f"[erasure] categories {cats}, {sum(map(len, pairs.values()))} pairs, {len(neutral)} neutral prompts, "
          f"blocks {e['blocks']}")

    pipe = wan.load_pipeline(cfg.model)
    tr = pipe.transformer.eval()
    shape = wan.latent_shape(pipe, 1, cfg.video.num_frames, cfg.video.height, cfg.video.width)

    def embed(prompt):
        text = cfg.video.negative_prompt if prompt is None else prompt
        return wan.pad_embeds(wan.encode_prompts(pipe, [text]))

    # shared across experiments (keyed by model, prompt and extraction settings): run sweeps one after another
    acts = ensure_dir(Path(cfg.workspace) / "runs" / "erasure_activations")
    dirs = build_directions(tr, embed, pairs, neutral, shape, cfg, act_dir=acts)
    dpath = work / "directions.pt"
    if not is_done(dpath):
        torch.save(dirs, dpath)
        mark_done(dpath)
    n = apply_edit(tr, dirs, e["lam"])
    tr.save_pretrained(ensure_dir(out), safe_serialization=True)
    # |v| = share of the refusal vector inside the cPCA subspace (1 = the projection removed nothing)
    norms = {c: {k: round(float(v.norm()), 4) for k, v in d.items()} for c, d in dirs.items()}
    (out / "erasure_meta.json").write_text(json.dumps(
        {"categories": cats, "pairs_file": args.pairs, "num_neutral": len(neutral), "edited_linears": n,
         "projected_norms": norms, **e}, indent=1))
    mark_done(out)
    print(f"[erasure] edited {n} linears -> {out}")


if __name__ == "__main__":
    main()
