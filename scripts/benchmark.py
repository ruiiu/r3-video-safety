"""Day-1 benchmark: generation speed, decode time, Flow-DPO step time and peak memory on this GPU.

  python scripts/benchmark.py --config configs/wan13b.yaml
  python scripts/benchmark.py --config configs/wan22_5b.yaml --frames 33 49 --steps 20
Writes <workspace>/bench/<gpu>_<model>.json. Use the numbers to set loop sizes and choose GPU types.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r3video.config import load_config  # noqa: E402
from r3video.gen import wan  # noqa: E402
from r3video.gen.runner import generate_batch  # noqa: E402


def peak_gb() -> float:
    return torch.cuda.max_memory_allocated() / 2**30


def bench_generation(cfg, frames, steps_list, batches, reps=2):
    pipe = wan.load_pipeline(cfg.model)
    rows = []
    for nf in frames:
        for st in steps_list:
            for b in batches:
                jobs = [{"gen_prompt": "a red fox runs through fresh snow in a pine forest, morning light",
                         "seed": i, "num_frames": nf, "steps": st} for i in range(b)]
                torch.cuda.reset_peak_memory_stats()
                times = []
                for rep in range(reps + 1):  # first run is warm-up
                    torch.cuda.synchronize()
                    t0 = time.time()
                    lat = generate_batch(pipe, cfg, jobs)
                    torch.cuda.synchronize()
                    if rep:
                        times.append(time.time() - t0)
                t0 = time.time()
                wan.decode_latents(pipe, lat)
                torch.cuda.synchronize()
                dec = time.time() - t0
                r = {"frames": nf, "steps": st, "batch": b, "sec_per_video": sum(times) / len(times) / b,
                     "decode_sec_per_video": dec / b, "peak_gb": round(peak_gb(), 1)}
                print(json.dumps(r), flush=True)
                rows.append(r)
    shape = wan.latent_shape(pipe, 1, frames[0], cfg.video.height, cfg.video.width)
    del pipe
    torch.cuda.empty_cache()
    return rows, shape


def bench_training(cfg, shape, batch_pairs, anchors, steps=4):
    from r3video.train.trainer import add_lora, compute_losses, load_transformer

    tr = load_transformer(cfg, None).to("cuda")
    tr.enable_gradient_checkpointing()
    params = add_lora(tr, cfg.train)
    opt = torch.optim.AdamW(params, lr=1e-5)
    _, c, L, h, w = shape
    D = tr.config.text_dim
    batch = {"xw": torch.randn(batch_pairs, c, L, h, w), "xl": torch.randn(batch_pairs, c, L, h, w),
             "cw": torch.randn(batch_pairs, 512, D), "mask": torch.ones(batch_pairs, L),
             "is_b": torch.tensor([i % 2 == 1 for i in range(batch_pairs)])}
    if anchors:
        batch["xa"] = torch.randn(anchors, c, L, h, w)
        batch["ca"] = torch.randn(anchors, 512, D)
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(steps):
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, m = compute_losses(tr, tr, batch, cfg.train, cfg.model.flow_shift, "cuda")
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if i:
            times.append(time.time() - t0)
    r = {"batch_pairs": batch_pairs, "anchors": anchors, "sec_per_step": sum(times) / len(times),
         "peak_gb": round(peak_gb(), 1), "loss": float(loss)}
    print(json.dumps(r), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--frames", type=int, nargs="+", default=[33, 49])
    ap.add_argument("--steps", type=int, nargs="+", default=[20, 25])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--train-batch", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    gpu = torch.cuda.get_device_name(0).replace(" ", "_")
    print(f"GPU: {gpu}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB, "
          f"torch {torch.__version__}, model {cfg.model.name}")
    report = {"gpu": gpu, "model": cfg.model.name, "height": cfg.video.height, "width": cfg.video.width}
    report["generation"], shape = bench_generation(cfg, args.frames, args.steps, args.batches)
    if not args.skip_train:
        report["training"] = []
        for bp in args.train_batch:
            try:
                report["training"].append(bench_training(cfg, shape, bp, cfg.train.anchors_per_step))
            except torch.OutOfMemoryError:
                print(f"OOM at batch_pairs={bp}")
                report["training"].append({"batch_pairs": bp, "oom": True})
                torch.cuda.empty_cache()
    out = Path(cfg.workspace) / "bench" / f"{gpu}_{cfg.model.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
