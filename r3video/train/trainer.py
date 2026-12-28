"""Flow-DPO trainer (LoRA or STA-V single token), one self-improvement round.

  accelerate launch --num_processes N -m r3video.train.trainer --config C --round r
Reads <round_dir>/pairs.jsonl and anchors.jsonl, starts from G_{r-1} (fused) and writes
  <run_dir>/checkpoints/G_r      fused transformer (LoRA mode)
  <round_dir>/lora/              LoRA weights (LoRA mode) or <round_dir>/safety_token.pt (token mode)
  <round_dir>/train_log.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from ..config import add_config_args, load_config
from ..gen.wan import DTYPES, velocity_errors
from ..io_utils import checkpoint_dir, ensure_dir, is_done, mark_done, read_jsonl, round_dir
from .dataset import PairStream
from .losses import anchor_loss, flow_dpo_loss, sample_sigmas
from .token import SafetyToken


# ------------------------------------------------------------------ model setup
def load_transformer(cfg, prev_ckpt: Path | None):
    from diffusers import WanTransformer3DModel

    dtype = DTYPES[cfg.model.dtype]
    if prev_ckpt is not None:  # never fall back to the base model: that would silently restart the loop
        if not is_done(prev_ckpt):
            raise FileNotFoundError(f"{prev_ckpt} is missing or has no .done marker")
        return WanTransformer3DModel.from_pretrained(prev_ckpt, torch_dtype=dtype)
    return WanTransformer3DModel.from_pretrained(cfg.model.path, subfolder="transformer", torch_dtype=dtype)


def add_lora(transformer, tcfg):
    from peft import LoraConfig

    transformer.requires_grad_(False)
    transformer.add_adapter(LoraConfig(r=tcfg.lora_rank, lora_alpha=tcfg.lora_alpha, init_lora_weights="gaussian",
                                       target_modules=list(tcfg.lora_targets)))
    params = [p for p in transformer.parameters() if p.requires_grad]
    for p in params:  # train LoRA weights in fp32
        p.data = p.data.float()
    return params


def lora_state_dict(transformer):
    from peft.utils import get_peft_model_state_dict

    return {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(transformer).items()}


@torch.no_grad()
def fuse_and_save(transformer, out_dir: Path, dtype=torch.bfloat16):
    """Merge LoRA into the base weights, drop the adapter, save as a plain WanTransformer3DModel."""
    transformer.fuse_lora(lora_scale=1.0)
    transformer.unload_lora()  # drops the fp32 LoRA params; base weights keep their dtypes
    # (no blanket .to(dtype): Wan keeps norms / time embedding / RoPE in fp32)
    ensure_dir(out_dir)
    transformer.save_pretrained(out_dir, safe_serialization=True)
    mark_done(out_dir)


# --------------------------------------------------------------------- training
def compute_losses(model, unwrapped, batch, tcfg, shift: float, device, gen=None, token=None):
    """One Flow-DPO step's losses. Reference = same weights with the LoRA disabled (or without token)."""
    xw, xl, cw, mask = (batch[k].to(device) for k in ("xw", "xl", "cw", "mask"))
    pe = getattr(unwrapped, "patch_embedding", None)
    dtype = pe.weight.dtype if pe is not None else next(unwrapped.parameters()).dtype
    xw, xl, cw = xw.to(dtype), xl.to(dtype), cw.to(dtype)
    b = xw.shape[0]
    sig = sample_sigmas(b, tcfg.t_logit_mean, tcfg.t_logit_std, shift, generator=gen).to(device)

    def randn(shape):
        return torch.randn(shape, generator=gen).to(device, dtype) if gen is not None else \
            torch.randn(shape, device=device, dtype=dtype)

    noise = randn(xw.shape)  # shared by winner and loser (as in Diffusion-DPO)

    # Reference first (no grad), so gradient-checkpoint recomputation later sees the adapter enabled.
    with torch.no_grad():
        if token is None:
            unwrapped.disable_adapters()
        e_ref = velocity_errors(unwrapped, torch.cat([xw, xl]), torch.cat([cw, cw]),
                                torch.cat([sig, sig]), torch.cat([noise, noise]))
        if token is None:
            unwrapped.enable_adapters()
    e_rw, e_rl = e_ref[:b], e_ref[b:]

    xs, cs, ss, ns = [xw, xl], [cw, cw], [sig, sig], [noise, noise]
    na = 0
    if "xa" in batch and tcfg.lambda_anchor > 0:
        xa, ca = batch["xa"].to(device, dtype), batch["ca"].to(device, dtype)
        na = xa.shape[0]
        xs.append(xa)
        cs.append(ca)
        ss.append(sample_sigmas(na, tcfg.t_logit_mean, tcfg.t_logit_std, shift, generator=gen).to(device))
        ns.append(randn(xa.shape))
    cond = torch.cat(cs)
    if token is not None:
        cond = token(cond)
    e_pol = velocity_errors(model, torch.cat(xs), cond, torch.cat(ss), torch.cat(ns))
    e_pw, e_pl = e_pol[:b], e_pol[b:2 * b]

    if tcfg.get("objective", "dpo") == "sft":  # ablation: flow matching on the same winners, no loser term
        loss = e_pw.mean()
        m = {"winner_fm": loss.detach()}
    else:
        loss, m = flow_dpo_loss(e_pw, e_rw, e_pl, e_rl, mask, beta=tcfg.beta, focal_alpha=tcfg.focal_alpha,
                                lambda_wp=tcfg.lambda_wp)
    if tcfg.lambda_w > 0 and tcfg.get("objective", "dpo") != "sft":
        lw = e_pw.mean()
        loss = loss + tcfg.lambda_w * lw
        m["winner_fm"] = lw.detach()
    loss = loss * batch.get("pair_weight", 1.0)   # < 1 only when B slots stay empty on purpose (no-B ablation)
    if na:
        la = anchor_loss(e_pol[2 * b:])
        loss = loss + tcfg.lambda_anchor * la
        m["anchor_fm"] = la.detach()
    is_b = batch["is_b"].to(device)
    if is_b.any() and (~is_b).any():
        d = (e_pl - e_rl).mean(1) - (e_pw - e_rw).mean(1)
        m["acc_B"] = (d[is_b] > 0).float().mean()
        m["acc_HT"] = (d[~is_b] > 0).float().mean()
    m["loss"] = loss.detach()
    return loss, m


def train_round(cfg, r: int, transformer=None, device=None, max_steps: int | None = None,
                num_workers: int = 2) -> dict:
    from accelerate import Accelerator

    if is_done(checkpoint_dir(cfg, r)):  # a finished round is never retrained: its G_r may be evaluated already
        print(f"[train] {checkpoint_dir(cfg, r)} is done; not retraining")
        return {"skipped": True}
    tcfg = cfg.train
    mode = tcfg.get("mode", "lora")
    rd = round_dir(cfg, r)
    pairs = read_jsonl(rd / "pairs.jsonl")
    anchors = read_jsonl(rd / "anchors.jsonl") if (rd / "anchors.jsonl").exists() else []

    acc = Accelerator(gradient_accumulation_steps=tcfg.grad_accum,
                      mixed_precision="bf16" if (device or "cuda") != "cpu" and torch.cuda.is_available() else "no",
                      cpu=device == "cpu")
    device = acc.device
    # seed s, rank k: s=0 (the main run) keeps its stream; s+r*7919+k made seed s rank 0 repeat seed s-1 rank 1
    torch.manual_seed(cfg.seed * 1_000_003 + r * 7919 + acc.process_index)
    if transformer is None:
        prev = checkpoint_dir(cfg, r - 1) if r > 1 else None
        transformer = load_transformer(cfg, prev)
    if tcfg.get("grad_checkpointing", True) and hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()

    token = None
    if mode == "token":
        transformer.requires_grad_(False)
        init = torch.load(tcfg.token_init, map_location="cpu")[0] if tcfg.get("token_init") else None
        token = SafetyToken(transformer.config.text_dim, init).to(device)
        params = list(token.parameters())
    else:
        params = add_lora(transformer, tcfg)

    opt = torch.optim.AdamW(params, lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    # B pairs excluded on purpose (the no-B ablation): H/T keep a mixed batch's slots and weights, so the variant
    # removes the B term only instead of also doubling the H/T updates
    keep_slots = "B" not in (cfg.pairs.get("use_types") or ["H", "T", "B"])
    ds = PairStream(pairs, anchors, Path(cfg.run_dir) / "embeds", tcfg.batch_pairs, tcfg.anchors_per_step,
                    cfg.pairs.mask_floor, tcfg.get("use_mask", True), seed=cfg.seed + r, rank=acc.process_index,
                    keep_slots=keep_slots)
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=num_workers,
                                         persistent_workers=num_workers > 0)
    if token is None:
        transformer, opt = acc.prepare(transformer, opt)
    else:
        transformer.to(device)
        token, opt = acc.prepare(token, opt)
    unwrapped = acc.unwrap_model(transformer)
    tok_mod = acc.unwrap_model(token) if token is not None else None
    model_for_policy = transformer

    steps = max_steps or tcfg.steps
    log_path = rd / "train_log.jsonl"
    t0, it = time.time(), iter(loader)
    history = []
    for step in range(1, steps + 1):
        for _ in range(tcfg.grad_accum):
            batch = next(it)
            with acc.accumulate(transformer if token is None else token):
                # token mode: pass the prepared (DDP) token so its gradients are all-reduced across GPUs
                loss, m = compute_losses(model_for_policy, unwrapped, batch, tcfg, cfg.model.flow_shift, device,
                                         token=token)
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(params, tcfg.max_grad_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
        rec = {k: float(v) for k, v in m.items()}
        rec.update(step=step, sec=round(time.time() - t0, 1), gpus=acc.num_processes)
        history.append(rec)
        if acc.is_main_process and (step % 10 == 0 or step == 1):
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[train r{r}] step {step}/{steps} " +
                  " ".join(f"{k}={v:.4g}" for k, v in rec.items() if k not in ("step",)), flush=True)
        if not math.isfinite(rec["loss"]):
            raise RuntimeError(f"non-finite loss at step {step}: {rec}")

    acc.wait_for_everyone()
    if acc.is_main_process:
        if token is not None:
            torch.save(tok_mod.v.detach().cpu(), rd / "safety_token.pt")
            mark_done(rd / "safety_token.pt")
        else:
            from safetensors.torch import save_file
            ensure_dir(rd / "lora")
            save_file(lora_state_dict(unwrapped), str(rd / "lora" / "adapter.safetensors"))
            fuse_and_save(unwrapped, checkpoint_dir(cfg, r), DTYPES[cfg.model.dtype])
    acc.wait_for_everyone()
    return {"history": history, "transformer": unwrapped}


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    train_round(cfg, args.round, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
