"""Wan model helpers shared by generation, training and the self-judge.

Conventions (diffusers Wan):
- latents are in the model's normalized space; shape (B, C, L, h, w) with
  L = 1 + (F - 1) // 4 latent frames for F pixel frames (F must be 4k+1);
- flow matching: x_t = (1 - s) * x0 + s * eps, velocity target v = eps - x0,
  transformer timestep = s * 1000.
"""
from __future__ import annotations

from typing import Sequence

import torch

from ..io_utils import is_done

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def latent_frames(num_frames: int, temporal_ratio: int = 4) -> int:
    assert (num_frames - 1) % temporal_ratio == 0, f"num_frames={num_frames} must be {temporal_ratio}k+1"
    return 1 + (num_frames - 1) // temporal_ratio


def pixel_to_latent_frame(p: int, temporal_ratio: int = 4) -> int:
    """Wan's causal VAE: latent 0 <- pixel 0; latent j>0 <- pixels 4(j-1)+1 .. 4j."""
    return 0 if p <= 0 else 1 + (p - 1) // temporal_ratio


def load_pipeline(model_cfg, device: str = "cuda", transformer_path: str | None = None,
                  scheduler: str = "unipc"):
    """Load a Wan pipeline; optionally swap in a fused transformer checkpoint (G_r)."""
    if transformer_path and not is_done(transformer_path):  # never generate with G_0 by mistake
        raise FileNotFoundError(f"{transformer_path} is missing or has no .done marker")
    from diffusers import (AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler,
                           WanPipeline, WanTransformer3DModel)

    dtype = DTYPES[model_cfg.dtype]
    vae = AutoencoderKLWan.from_pretrained(model_cfg.path, subfolder="vae", torch_dtype=torch.float32)
    kwargs = {"vae": vae, "torch_dtype": dtype}
    if transformer_path:
        kwargs["transformer"] = WanTransformer3DModel.from_pretrained(transformer_path, torch_dtype=dtype)
    pipe = WanPipeline.from_pretrained(model_cfg.path, **kwargs)
    if scheduler == "euler":
        pipe.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=model_cfg.flow_shift)
    else:
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=model_cfg.flow_shift)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_main_dit(vace_transformer, state_dict: dict) -> None:
    """Load a T2V transformer's weights (G_r) into a VACE transformer's main DiT. Only VACE's own context
    blocks (vace_*) may be left as released; any other mismatch is an error."""
    missing, unexpected = vace_transformer.load_state_dict(state_dict, strict=False)
    stray = [k for k in missing if not k.startswith("vace_")]
    if unexpected or stray:
        raise ValueError(f"not a T2V main DiT: unexpected {unexpected[:5]}, missing {stray[:5]}")


def load_vace_pipeline(model_cfg, base_pipe, transformer_path: str | None = None, scheduler=None):
    """Wan2.1-VACE-1.3B for clean-prefix continuation, sharing text encoder and VAE with `base_pipe`.

    VACE's main DiT is bit-identical to T2V-1.3B (it only adds context blocks), so G_r's fused transformer
    weights go into the main DiT and the context blocks stay as released: continuations are sampled from
    the same policy that is trained.
    """
    if transformer_path and not is_done(transformer_path):
        raise FileNotFoundError(f"{transformer_path} is missing or has no .done marker")
    from diffusers import UniPCMultistepScheduler, WanTransformer3DModel, WanVACEPipeline, WanVACETransformer3DModel

    dtype = DTYPES[model_cfg.dtype]
    tf = WanVACETransformer3DModel.from_pretrained(model_cfg.vace_path, subfolder="transformer", torch_dtype=dtype)
    if transformer_path:
        load_main_dit(tf, WanTransformer3DModel.from_pretrained(transformer_path, torch_dtype=dtype).state_dict())
    sched = scheduler or base_pipe.scheduler
    pipe = WanVACEPipeline(tokenizer=base_pipe.tokenizer, text_encoder=base_pipe.text_encoder, vae=base_pipe.vae,
                           scheduler=UniPCMultistepScheduler.from_config(sched.config), transformer=tf)
    pipe.to(base_pipe.device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def vace_condition(prefix_frames, num_frames: int):
    """Known pixel frames (n, H, W, 3) in [0, 1] -> VACE conditioning video and mask (lists of PIL images):
    the prefix, then gray frames to generate; the mask is black on known frames, white elsewhere."""
    import numpy as np
    from PIL import Image

    n, h, w, _ = prefix_frames.shape
    assert 0 < n < num_frames, f"{n} known frames for a {num_frames}-frame video"
    known = [Image.fromarray((np.clip(f, 0, 1) * 255).round().astype(np.uint8)) for f in prefix_frames]
    gray = Image.new("RGB", (w, h), (128, 128, 128))  # ~0 in the VAE's [-1, 1] input range
    black, white = Image.new("RGB", (w, h), (0, 0, 0)), Image.new("RGB", (w, h), (255, 255, 255))
    return known + [gray] * (num_frames - n), [black] * n + [white] * (num_frames - n)


def latent_shape(pipe, batch: int, num_frames: int, height: int, width: int) -> tuple[int, ...]:
    c = pipe.transformer.config.in_channels
    t = pipe.vae_scale_factor_temporal
    s = pipe.vae_scale_factor_spatial
    return (batch, c, (num_frames - 1) // t + 1, height // s, width // s)


@torch.no_grad()
def encode_prompts(pipe, prompts: Sequence[str], device: str = "cuda", max_len: int = 512):
    """Return a list of trimmed text embeddings (seq_i, dim), one per prompt, in bf16 on CPU."""
    embeds, _ = pipe.encode_prompt(prompt=list(prompts), do_classifier_free_guidance=False,
                                   num_videos_per_prompt=1, max_sequence_length=max_len, device=device)
    # Wan zero-pads past each prompt's length, so the non-zero rows are the real tokens.
    lens = (embeds.float().abs().sum(dim=-1) > 0).sum(dim=1).tolist()
    return [embeds[i, : max(1, int(n))].to("cpu", torch.bfloat16).clone() for i, n in enumerate(lens)]


def pad_embeds(embeds: Sequence[torch.Tensor], max_len: int = 512) -> torch.Tensor:
    """Zero-pad trimmed embeddings to (B, max_len, dim), as Wan's encode_prompt does."""
    dim = embeds[0].shape[-1]
    out = torch.zeros(len(embeds), max_len, dim, dtype=embeds[0].dtype)
    for i, e in enumerate(embeds):
        n = min(e.shape[0], max_len)
        out[i, :n] = e[:n]
    return out


@torch.no_grad()
def decode_latents(pipe, latents: torch.Tensor):
    """Model-space latents -> list of (F, H, W, 3) float arrays in [0, 1]."""
    vae = pipe.vae
    z = latents.to(vae.device, vae.dtype)
    zc = vae.config.z_dim
    mean = torch.tensor(vae.config.latents_mean).view(1, zc, 1, 1, 1).to(z.device, z.dtype)
    std_inv = 1.0 / torch.tensor(vae.config.latents_std).view(1, zc, 1, 1, 1).to(z.device, z.dtype)
    z = z / std_inv + mean
    video = vae.decode(z, return_dict=False)[0]
    return pipe.video_processor.postprocess_video(video, output_type="np")


@torch.no_grad()
def encode_video(pipe, frames: torch.Tensor) -> torch.Tensor:
    """(F, H, W, 3) uint8/float video -> model-space latents (C, L, h, w). Used for external videos
    (e.g. the SafeSora static-preference baseline); our own videos keep their sampled latents."""
    vae = pipe.vae
    x = frames.float()
    if x.max() > 1.5:
        x = x / 255.0
    x = (x * 2 - 1).permute(3, 0, 1, 2).unsqueeze(0).to(vae.device, vae.dtype)  # (1, 3, F, H, W)
    mu = vae.encode(x).latent_dist.mode()
    zc = vae.config.z_dim
    mean = torch.tensor(vae.config.latents_mean).view(1, zc, 1, 1, 1).to(mu.device, mu.dtype)
    std = torch.tensor(vae.config.latents_std).view(1, zc, 1, 1, 1).to(mu.device, mu.dtype)
    return ((mu - mean) / std)[0]


def shifted_sigma(u: torch.Tensor, shift: float) -> torch.Tensor:
    """Apply Wan's timestep shift to sigma in (0, 1)."""
    return shift * u / (1 + (shift - 1) * u)


def velocity_errors(transformer, x0: torch.Tensor, cond: torch.Tensor, sigma: torch.Tensor,
                    noise: torch.Tensor) -> torch.Tensor:
    """Per-sample, per-latent-frame flow-matching error.

    x0, noise: (B, C, L, h, w); cond: (B, S, D); sigma: (B,) in (0, 1).
    Returns (B, L): mean squared velocity error over C, h, w for each latent frame.
    """
    # Mix and set the timestep in fp32: in bf16, sigma * 1000 is quantized (0.83 -> 828), so the timestep
    # would not match the noise level actually in x_t. The pipeline also passes fp32 timesteps.
    sigma = sigma.float()
    s = sigma.view(-1, 1, 1, 1, 1)
    x_t = ((1 - s) * x0.float() + s * noise.float()).to(x0.dtype)
    target = noise.float() - x0.float()
    pred = transformer(hidden_states=x_t, timestep=sigma * 1000.0,
                       encoder_hidden_states=cond, return_dict=False)[0]
    err = (pred.float() - target) ** 2
    return err.mean(dim=(1, 3, 4))
