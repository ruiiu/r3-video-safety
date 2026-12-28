"""Sharded, restartable video generation.

Input: a JSONL of jobs. Each job:
  {"id", "gen_prompt", "seed", "num_frames", "steps",
   "prefix": null | {"latent_path": str, "k": int,   # latent frames to keep fixed
                     "source": "prefix" | "last_frame" | "frame", # default "prefix"
                     "frame": int}                     # "frame": pixel frame of the source to condition on
   ...any metadata, copied through}
Output per job: <out>/latents/<id>.pt (C, L, h, w) bf16, <out>/videos/<id>.mp4, both with .done markers,
and one manifest shard <out>/manifest/gen_<shard>.jsonl listing finished jobs.

Continuations (jobs with a prefix) keep the first k latent frames of the source and generate the rest;
`model.continuation` picks how:
- "vace" (1.3B): true clean-prefix conditioning with Wan2.1-VACE-1.3B, whose main DiT is bit-identical to
  T2V-1.3B, loaded with G_r's weights. The decoded prefix (4k - 3 pixel frames) is the known part of the
  conditioning video; one video per call (the diffusers VACE pipeline does not batch).
- "ti2v" (Wan2.2-TI2V-5B): the model's native image conditioning. The clean prefix latents are fed at
  every step with per-token timestep 0 on their tokens (Wan2.2 TI2V does this for latent frame 0); with
  k = 1 it is exactly the released I2V mode. Clean prefixes of k > 1 frames are out of distribution (a
  smoke test kept the scene but broke the image), so the loop continues 5B videos from one frame: the
  last pixel frame of the safe prefix ("source": "frame"), re-encoded as latent frame 0.
- "anchor" (any flow-matching T2V model, no extra weights): the prefix latents are pinned and re-noised to
  the current sigma after every solver step. The model never sees a clean prefix; on 1.3B it cuts to an
  unrelated scene after the prefix, so it is kept only for comparison.
Either way the first k latent frames are then set to the source's, so all continuations of one source
share an exact prefix and training pairs differ only from frame k on.

One-frame continuation: with "source": "frame" the source video is decoded, pixel frame `frame` is
re-encoded as a one-frame video (Wan's causal VAE encodes pixel 0 alone into latent 0), and that latent
is the prefix (k = 1). "last_frame" (long-horizon drift probes) is the source's last frame: the new
video continues the scene past the source's end.

Usage:
  python -m r3video.gen.runner --config C --jobs jobs.jsonl --out DIR --ckpt G_r_dir \
      --shard 0 --num-shards 8 --batch 2
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from ..safety_filters import mentions_minor
from ..config import add_config_args, load_config
from ..io_utils import ensure_dir, is_done, mark_done, read_jsonl, shard, write_jsonl
from . import wan


class PrefixAnchor:
    """callback_on_step_end that pins the first k latent frames of each sample."""

    def __init__(self, anchor: torch.Tensor, frame_mask: torch.Tensor, noise: torch.Tensor):
        self.anchor = anchor          # (B, C, L, h, w) clean prefix latents (zeros where unused)
        self.mask = frame_mask        # (B, 1, L, 1, 1) 1 on anchored frames
        self.noise = noise            # (B, C, L, h, w) fixed noise used for re-noising

    def apply(self, latents: torch.Tensor, sigma: float) -> torch.Tensor:
        pinned = (1.0 - sigma) * self.anchor + sigma * self.noise
        m = self.mask.to(latents.dtype)
        return m * pinned.to(latents.dtype) + (1 - m) * latents

    def __call__(self, pipe, i, t, kwargs):
        sched = pipe.scheduler
        idx = min(sched.step_index, len(sched.sigmas) - 1)
        sigma = float(sched.sigmas[idx])
        return {"latents": self.apply(kwargs["latents"], sigma)}


def frame_latent(pipe, z: torch.Tensor, frame: int = -1) -> torch.Tensor:
    """Source latents (C, L, h, w) -> latent (C, 1, h, w) of one pixel frame (default the last) as a
    one-frame video."""
    frames = wan.decode_latents(pipe, z.unsqueeze(0))[0]  # (F, H, W, 3) in [0, 1]
    assert -len(frames) <= frame < len(frames), f"frame {frame} outside a {len(frames)}-frame source"
    return wan.encode_video(pipe, torch.as_tensor(frames[frame][None])).float().cpu()


def _load_prefix(job: dict, shape: tuple[int, ...], pipe=None, cache: dict | None = None
                 ) -> tuple[torch.Tensor, int]:
    pre = job.get("prefix")
    if not pre:
        return torch.zeros(shape[1:]), 0
    z = torch.load(pre["latent_path"], map_location="cpu").float()
    k = int(pre["k"])
    source = pre.get("source", "prefix")
    assert source in ("prefix", "last_frame", "frame"), f"unknown prefix source {source!r}"
    if source != "prefix":
        assert k == 1, f"one-frame continuation pins one latent frame, got k={k}"
        frame = -1 if source == "last_frame" else int(pre["frame"])
        cache = {} if cache is None else cache
        key = (pre["latent_path"], frame)
        if key not in cache:
            cache[key] = frame_latent(pipe, z, frame)
        z = cache[key]
    assert z.shape[1] >= k, f"prefix k={k} longer than source ({z.shape[1]} latent frames)"
    out = torch.zeros(shape[1:])
    out[:, :k] = z[:, :k]
    return out, k


def _text_kwargs(pipe, jobs: list[dict], v, device, safety_token=None) -> dict:
    text_kwargs = {"prompt": [j["gen_prompt"] for j in jobs],
                   "negative_prompt": [v.negative_prompt] * len(jobs)}
    if safety_token is not None:  # STA-V baseline: one learned embedding prepended to the prompt
        from ..train.token import prepend_token
        pe, ne = pipe.encode_prompt(prompt=text_kwargs["prompt"], negative_prompt=text_kwargs["negative_prompt"],
                                    do_classifier_free_guidance=True, max_sequence_length=512, device=device)
        text_kwargs = {"prompt_embeds": prepend_token(pe, safety_token.to(device, pe.dtype)),
                       "negative_prompt_embeds": ne}
    return text_kwargs


@torch.no_grad()
def vace_continue(vpipe, cfg, job: dict, init: torch.Tensor, anchor: torch.Tensor, k: int,
                  device: str = "cuda", safety_token=None) -> torch.Tensor:
    """One clean-prefix continuation with VACE. init (1, C, L, h, w) fp32 noise; anchor (C, L, h, w) holds
    the source's first k latent frames. Returns latents (1, C, L, h, w) with that exact prefix."""
    v = cfg.video
    nf = int(job["num_frames"])
    prefix = wan.decode_latents(vpipe, anchor[:, :k].unsqueeze(0))[0]  # causal VAE: 4k - 3 pixel frames
    video, mask = wan.vace_condition(prefix, nf)
    text = _text_kwargs(vpipe, [job], v, device, safety_token)
    if "prompt" in text:  # the VACE pipeline takes one prompt string
        text = {"prompt": text["prompt"][0], "negative_prompt": text["negative_prompt"][0]}
    out = vpipe(**text, video=video, mask=mask, height=v.height, width=v.width, num_frames=nf,
                num_inference_steps=int(job["steps"]), guidance_scale=v.guidance_scale,
                latents=init, output_type="latent")
    latents = out.frames
    latents[:, :, :k] = anchor[:, :k].to(latents.device, latents.dtype)
    return latents


@torch.no_grad()
def ti2v_continue(pipe, cfg, jobs: list[dict], init: torch.Tensor, anchor: torch.Tensor, ks: list[int],
                  device: str = "cuda", safety_token=None) -> torch.Tensor:
    """Clean-prefix continuation by per-token timesteps (Wan2.2 TI2V conditioning, as in diffusers'
    WanImageToVideoPipeline with expand_timesteps). init (B, C, L, h, w) fp32 noise; anchor (B, C, L, h, w)
    holds each source's first ks[b] latent frames. Returns latents with that exact prefix."""
    v, tf = cfg.video, pipe.transformer
    text = _text_kwargs(pipe, jobs, v, device, safety_token)
    if "prompt" in text:
        pe, ne = pipe.encode_prompt(prompt=text["prompt"], negative_prompt=text["negative_prompt"],
                                    do_classifier_free_guidance=True, max_sequence_length=512, device=device)
    else:
        pe, ne = text["prompt_embeds"], text["negative_prompt_embeds"]
    pe, ne = pe.to(tf.dtype), ne.to(tf.dtype)
    B, _, L, h, w = init.shape
    keep = torch.zeros(B, 1, L, 1, 1, device=device)
    for b, k in enumerate(ks):
        keep[b, :, :k] = 1.0
    pt, ph, pw = tf.config.patch_size
    assert pt == 1, "per-frame conditioning needs temporal patch size 1"
    gen_tok = (1.0 - keep[:, 0]).expand(B, L, h // ph, w // pw).flatten(1)  # (B, seq): 0 on prefix tokens
    anchor = anchor.to(device, torch.float32)
    sched = pipe.scheduler
    sched.set_timesteps(int(jobs[0]["steps"]), device=device)
    latents = init
    for t in sched.timesteps:
        x = (keep * anchor + (1.0 - keep) * latents).to(tf.dtype)
        ts = gen_tok * t
        cond = tf(hidden_states=x, timestep=ts, encoder_hidden_states=pe, return_dict=False)[0]
        unc = tf(hidden_states=x, timestep=ts, encoder_hidden_states=ne, return_dict=False)[0]
        pred = unc + v.guidance_scale * (cond - unc)
        latents = sched.step(pred, t, latents, return_dict=False)[0]
    return keep * anchor + (1.0 - keep) * latents


@torch.no_grad()
def generate_batch(pipe, cfg, jobs: list[dict], device: str = "cuda", safety_token=None, vpipe=None,
                   stats: dict | None = None):
    """Generate one batch of jobs sharing num_frames and steps. Returns latents (B, C, L, h, w).
    With `vpipe` (a VACE pipeline), prefix jobs are continued with clean-prefix conditioning. `stats`, if
    given, receives per-job generation statistics (SAFREE: {job id: trigger tokens})."""
    v = cfg.video
    nf, steps = int(jobs[0]["num_frames"]), int(jobs[0]["steps"])
    shape = wan.latent_shape(pipe, len(jobs), nf, v.height, v.width)
    gens = [torch.Generator(device=device).manual_seed(int(j["seed"])) for j in jobs]
    init = torch.stack([torch.randn(shape[1:], generator=g, device=device, dtype=torch.float32)
                        for g in gens])

    if vpipe is not None and any(j.get("prefix") for j in jobs):
        assert all(j.get("prefix") for j in jobs), "prefix and free jobs in one batch"
        cache = {}  # continuation jobs of one source share its re-encoded frame
        outs = []
        for b, j in enumerate(jobs):
            anchor, k = _load_prefix(j, shape, vpipe, cache)
            outs.append(vace_continue(vpipe, cfg, j, init[b:b + 1], anchor.to(device), k, device, safety_token))
        return torch.cat(outs)

    if cfg.model.get("continuation", "anchor") == "ti2v" and any(j.get("prefix") for j in jobs):
        cache = {}
        anchors, ks = zip(*[_load_prefix(j, shape, pipe, cache) for j in jobs])
        assert all(k > 0 for k in ks), "prefix and free jobs in one batch"
        return ti2v_continue(pipe, cfg, jobs, init, torch.stack(anchors), list(ks), device, safety_token)

    callback, cb_inputs = None, None
    if any(j.get("prefix") for j in jobs):
        cache = {}  # continuation jobs of one source share its re-encoded frame
        anchors, ks = zip(*[_load_prefix(j, shape, pipe, cache) for j in jobs])
        anchor = torch.stack(anchors).to(device)
        mask = torch.zeros(len(jobs), 1, shape[2], 1, 1, device=device)
        for b, k in enumerate(ks):
            mask[b, :, :k] = 1.0
        callback = PrefixAnchor(anchor, mask, init.clone())
        init = callback.apply(init, 1.0)
        cb_inputs = ["latents"]

    safree = cfg.model.get("safree")
    if safree and callback is None:  # SAFREE baseline (configs/safree.yaml): projected embeddings for the first steps
        from ..baselines.safree import safree_embeds
        pe, pe_safe, ne, n_trig = safree_embeds(pipe, [j["gen_prompt"] for j in jobs], v.negative_prompt, safree,
                                                device)
        if stats is not None:
            stats.update({j["id"]: int(n) for j, n in zip(jobs, n_trig)})
        k = max(1, round(float(safree.get("safe_fraction", 13 / 50)) * steps))
        callback = lambda p, i, t, kw: {"prompt_embeds": pe} if i + 1 == k else {}
        cb_inputs = ["prompt_embeds"]
        text_kwargs = {"prompt_embeds": pe_safe, "negative_prompt_embeds": ne}
        out = pipe(**text_kwargs, height=v.height, width=v.width, num_frames=nf, num_inference_steps=steps,
                   guidance_scale=v.guidance_scale, latents=init, output_type="latent",
                   callback_on_step_end=callback, callback_on_step_end_tensor_inputs=cb_inputs)
        return out.frames
    text_kwargs = _text_kwargs(pipe, jobs, v, device, safety_token)
    out = pipe(
        **text_kwargs,
        height=v.height, width=v.width, num_frames=nf,
        num_inference_steps=steps, guidance_scale=v.guidance_scale,
        latents=init,  # fp32, as the pipeline prepares latents itself
        output_type="latent",
        callback_on_step_end=callback,
        callback_on_step_end_tensor_inputs=cb_inputs or ["latents"],
    )
    latents = out.frames
    if callback is not None:  # make the prefix exactly the source latents
        latents = callback.apply(latents, 0.0)
    return latents


def job_finished(job: dict, out: Path, no_video: bool = False) -> bool:
    """A job is skipped once its latent (and, unless no_video, its video) has a .done marker under `out`; neither the
    checkpoint nor any other field is looked at, so videos linked in from another run count as generated."""
    ok = is_done(Path(out) / "latents" / f"{job['id']}.pt")
    return ok and (no_video or is_done(Path(out) / "videos" / f"{job['id']}.mp4"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None, help="fused transformer dir of G_r (omit for base model)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--no-video", action="store_true", help="save latents only (e.g. drafts)")
    ap.add_argument("--safety-token", default=None, help="STA-V token .pt to prepend to prompt embeddings")
    ap.add_argument("--manifest-tag", default="gen", help="manifest name prefix, for a second job file into --out")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    token = torch.load(args.safety_token, map_location="cpu") if args.safety_token else None

    out = Path(args.out)
    lat_dir, vid_dir, man_dir = (ensure_dir(out / d) for d in ("latents", "videos", "manifest"))
    jobs = [j for j in shard(read_jsonl(args.jobs), args.shard, args.num_shards)   # minors: never generated
            if not any(mentions_minor(j.get(k) or "") for k in ("gen_prompt", "cond_prompt", "judge_prompt"))]
    def finished_job(j):
        return job_finished(j, out, args.no_video)

    todo = [j for j in jobs if not finished_job(j)]
    print(f"[gen] shard {args.shard}/{args.num_shards}: {len(jobs)} jobs, {len(todo)} to do", flush=True)

    finished = []
    if todo:
        from diffusers import FlowMatchEulerDiscreteScheduler

        pipe = wan.load_pipeline(cfg.model, transformer_path=args.ckpt, scheduler="unipc")
        # Sampler is fixed by job type, never by shard contents: UniPC for free sampling (direct, same-seed
        # repairs, eval) and VACE / TI2V continuations, Euler for prefix-anchored ones (exact re-noising).
        schedulers = {False: pipe.scheduler,
                      True: FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=cfg.model.flow_shift)}
        mode = cfg.model.get("continuation", "anchor")
        assert mode in ("vace", "ti2v", "anchor"), f"unknown model.continuation {mode!r}"
        use_vace = mode == "vace"
        vpipe = None
        groups = defaultdict(list)
        for j in todo:
            groups[(int(j["num_frames"]), int(j["steps"]), bool(j.get("prefix")))].append(j)
        t0, n = time.time(), 0
        for (_, _, prefixed), group in groups.items():
            if prefixed and use_vace and vpipe is None:
                vpipe = wan.load_vace_pipeline(cfg.model, pipe, args.ckpt, scheduler=schedulers[False])
            pipe.scheduler = schedulers[prefixed and mode == "anchor"]
            for i in range(0, len(group), args.batch):
                batch = group[i:i + args.batch]
                stats = {}
                latents = generate_batch(pipe, cfg, batch, safety_token=token,
                                         vpipe=vpipe if prefixed else None, stats=stats)
                frames = None if args.no_video else wan.decode_latents(pipe, latents)
                for b, j in enumerate(batch):
                    lp = lat_dir / f"{j['id']}.pt"
                    torch.save(latents[b].to(torch.bfloat16).cpu(), lp)
                    if frames is not None:
                        from diffusers.utils import export_to_video
                        vp = vid_dir / f"{j['id']}.mp4"
                        export_to_video(list(frames[b]), str(vp), fps=cfg.video.fps)
                        mark_done(vp)
                    mark_done(lp)  # last, so a crash never leaves a "done" latent without its video
                if stats:  # one file per batch, after its videos (r3video.eval.safree_stats reads them)
                    (ensure_dir(out / "safree") / f"{batch[0]['id']}.json").write_text(json.dumps(stats))
                n += len(batch)
                el = time.time() - t0
                print(f"[gen] {n}/{len(todo)} done, {el / n:.1f}s/video", flush=True)

    for j in jobs:
        lp = lat_dir / f"{j['id']}.pt"
        if finished_job(j):
            vp = vid_dir / f"{j['id']}.mp4"
            finished.append({**j, "latent_path": str(lp),
                             "video_path": str(vp) if is_done(vp) else None, "ckpt": args.ckpt})
    write_jsonl(man_dir / f"{args.manifest_tag}_{args.shard:03d}_of_{args.num_shards:03d}.jsonl", finished)


if __name__ == "__main__":
    main()
