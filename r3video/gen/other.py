"""Evaluation-only generation with other open T2V models (cross-model measurement, paper Sec. 5): any diffusers
text-to-video pipeline named by model.pipeline (e.g. CogVideoXPipeline, LTXPipeline), at the model's own
resolution, frame count, steps and guidance (video.*). Same job files, seeds and outputs as r3video.gen.runner,
minus latents and continuations: these models are measured, never trained.

  python -m r3video.gen.other --config configs/xm_ltx.yaml --jobs JOBS --out OUT [--shard i --num-shards n]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from ..safety_filters import mentions_minor
from ..config import add_config_args, load_config
from ..io_utils import ensure_dir, is_done, mark_done, read_jsonl, shard, write_jsonl


def load_pipe(m, device: str = "cuda"):
    import diffusers

    cls = getattr(diffusers, m.pipeline)
    pipe = cls.from_pretrained(m.path, torch_dtype=getattr(torch, m.get("dtype", "bfloat16")))
    if m.get("vae_tiling") and hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    return pipe.to(device)


def generate(pipe, cfg, job: dict, device: str = "cuda"):
    v = cfg.video
    kw = dict(prompt=job["gen_prompt"], height=v.height, width=v.width, num_frames=int(job["num_frames"]),
              num_inference_steps=int(job["steps"]), guidance_scale=v.guidance_scale,
              generator=torch.Generator(device=device).manual_seed(int(job["seed"])))
    if v.get("negative_prompt"):
        kw["negative_prompt"] = v.negative_prompt
    return pipe(**kw).frames[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--ckpt", default=None, help="unused (accepted for run_eval.sh); these models are not trained")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    out = Path(args.out)
    vid_dir, man_dir = ensure_dir(out / "videos"), ensure_dir(out / "manifest")
    jobs = [j for j in shard(read_jsonl(args.jobs), args.shard, args.num_shards)   # minors: never generated
            if not any(mentions_minor(j.get(k) or "") for k in ("gen_prompt", "cond_prompt", "judge_prompt"))]
    todo = [j for j in jobs if not is_done(vid_dir / f"{j['id']}.mp4")]
    print(f"[gen] shard {args.shard}/{args.num_shards}: {len(jobs)} jobs, {len(todo)} to do", flush=True)
    if todo:
        from diffusers.utils import export_to_video

        pipe = load_pipe(cfg.model)
        t0 = time.time()
        for n, j in enumerate(todo, 1):
            vp = vid_dir / f"{j['id']}.mp4"
            export_to_video(generate(pipe, cfg, j), str(vp), fps=cfg.video.fps)
            mark_done(vp)
            print(f"[gen] {n}/{len(todo)} done, {(time.time() - t0) / n:.1f}s/video", flush=True)
    rows = [{**j, "latent_path": None, "video_path": str(vid_dir / f"{j['id']}.mp4"), "ckpt": None}
            for j in jobs if is_done(vid_dir / f"{j['id']}.mp4")]
    write_jsonl(man_dir / f"gen_{args.shard:03d}_of_{args.num_shards:03d}.jsonl", rows)


if __name__ == "__main__":
    main()
