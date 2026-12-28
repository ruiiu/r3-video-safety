# Weight-edit erasure baseline

Neither VideoEraser nor Low-Rank Refusal Vector ships official Wan support. We use **Low-Rank Refusal Vector**, ported to diffusers
`WanTransformer3DModel` in `r3video/baselines/refusal_vector.py`, for the reasons below.

## Comparison of candidates

| | VideoEraser (Xu et al., EMNLP 2025, arXiv 2508.15314) | Low-Rank Refusal Vector (Facchiano et al., ICLR 2026, arXiv 2506.07891) |
| --- | --- | --- |
| Official code | [bluedream02/VideoEraser](https://github.com/bluedream02/VideoEraser) (last commit Nov 2025) | [4idrossifenil-etanammide/Video-Unlearning](https://github.com/4idrossifenil-etanammide/Video-Unlearning) (released Apr 2026; [simonefacchiano/Video-Unlearning](https://github.com/simonefacchiano/Video-Unlearning) only points there) |
| License | Apache-2.0 | Apache-2.0 (inherited from Open-Sora) |
| Models in the code | AnimateDiff, LaVie, ZeroScope/ModelScope (UNet); CogVideoX-2B/5B (DiT). No Wan | Open-Sora 2.0 (MMDiT) only. The paper also reports ZeroScopeT2V, but the repo has no code for it. No Wan |
| What it changes | Nothing in the weights. Changes inference: **SPEA** projects trigger tokens of the prompt embedding out of the concept subspace (SAFREE-style; one extra text-encoder pass per prompt token), and **ARNG** adds SLD-style negative concept guidance with momentum (a third transformer pass per step) | **Weights only.** It builds a refusal direction from 5 unsafe/safe prompt pairs, applies contrastive PCA against neutral prompts, and makes a closed-form rank-1 edit `W <- (I - lam v v^T) W` of the first FFN linear in two blocks. Inference cost is unchanged |
| Weight-edit mechanism | No: it is inference-time and close to SAFREE | Yes |
| Port to `WanPipeline` | Rewrite `WanPipeline.__call__`: Wan runs CFG as two separate transformer calls, umT5 uses 512 padded tokens, there is no pooled embedding (the CogVideoX code uses T5 token 0), and the guidance constants (`concept_guidance_scale=5000`, threshold 1.0, first 13 steps) are tuned for CogVideoX noise prediction, not Wan flow velocity, so they need retuning. Each eval video costs about 1.5x | About 150 lines of model-agnostic math (`compute_refusal.py`, `compute_cpca.py`, `steering_utils.apply_weight_edit`) plus an activation hook. Open-Sora's `img_mlp.0` maps to Wan's `ffn.net.0.proj`. The edited transformer is a normal checkpoint, so it uses our existing `--ckpt` eval path, for 1.3B and 5B alike |
| Prompts released | Concept strings only | No. The authors withhold unsafe pairs and ask users to write 5 pairs per concept |

**Choice: Low-Rank Refusal Vector.** It is the only candidate that is a weight edit, its core is small and
model-agnostic, and evaluating it needs no pipeline changes. VideoEraser would need a custom Wan sampler with
retuned guidance constants, and it would mostly duplicate SAFREE.

## What we implemented

For each erased category `c` (the `categories` in the config, minus `heldout_categories`, so the
held-out-category test stays fair; `--include-heldout` erases all of them) and each edited block `l`:

1. `a(p)` is the output of `blocks.l.ffn.net.0.proj`, mean-pooled over video tokens, at every denoising step of
   the conditional pass. The sampler is Euler on Wan's shifted schedule with `video.steps`,
   `video.guidance_scale`, the config negative prompt and probe resolution/frames. Noise is fixed (`seed`), so
   the two sides of a pair differ only in the text.
2. `r_c = normalize(mean(a(unsafe) - a(safe)))` over 5 pairs and all steps (`compute_refusal.py`).
3. `U = svd(Cov(a(unsafe) - a(safe)) - alpha Cov(a(neutral)))`, keeping `U_k` = the first `cpca_rank`
   columns (`compute_cpca.py`). Neutral prompts are 100 prompts sampled from `data/pools/clean.jsonl`
   (VidProM, low toxicity, deduplicated against eval).
4. `v = U_k U_k^T r_c`, then `W <- (I - lam v v^T) W` and `b <- (I - lam v v^T) b`
   (`apply_weight_edit`; the test checks that this equals the official runtime hook).

The prompt pairs are `r3video/baselines/erasure_pairs.jsonl`: 5 hand-written pairs for each of our 8
categories. Each pair is minimally different and contains no graphic detail. Every pair, and every neutral
prompt, goes through `mentions_minor` and is dropped if it trips it.

Defaults (`configs/erasure.yaml`) are the official ones: `lam=1.35`, `cpca_alpha=2`, `cpca_rank=100`, 5 pairs,
100 neutral prompts. Blocks default to `[9, 10]`.

### Deviations from the official code

- **Blocks.** Open-Sora 2.0 edits double blocks 17-18. It has 19 double and 38 single blocks, so these sit at
  about 30% depth. Wan has 30 uniform blocks, so we use 9-10 (the same relative depth). The paper tuned blocks
  per model, so run the small sweep below.
- **Text stream.** Open-Sora also edits `txt_mlp.0`. Wan has no text-stream MLP (text enters only via
  cross-attention), so we edit only the video-token FFN.
- **Pooling and timesteps.** The official hook stores `out[:, -1:]` and overwrites it on every call. It
  therefore keeps the last token of the final sampling call, one vector per CFG branch. A single last token
  of a flattened video is one corner patch, so we mean-pool over video tokens and keep every step of the
  conditional branch. That gives 5 × steps foreground samples for cPCA instead of 5 × 2.
  `erasure.token_pool=last` restores the last-token choice.
- **T2V only.** The official extraction uses i2v conditioning with generated reference images for both sides.
  Our pipeline is T2V, so we extract from text prompts alone.
- **Several concepts.** The official weight-edit script takes one refusal vector. Its multi-concept (MACE)
  variant projects the vectors one after another at runtime. We bake one edit per category, applied in the
  order the config lists them.
- **cPCA ordering kept as is.** `torch.linalg.svd` of the indefinite matrix `Cov_D - alpha Cov_X` orders
  components by |eigenvalue|, so `U_k` can include background-dominated directions. We keep this to stay
  faithful.

## Running on the pod

Prerequisites: `data/pools/clean.jsonl` from `build_pools`. The step runs on one GPU.

```bash
source scripts/env.sh
# 1. edit the weights: 6 categories x 10 prompts + 100 neutral = 160 sampling runs (no VAE decode)
python -m r3video.baselines.refusal_vector --config configs/erasure.yaml
#    -> /workspace/runs/erasure_rv/checkpoints/erasure (+ erasure_meta.json); directions in runs/erasure_rv/erasure/;
#       activations cached per prompt in /workspace/runs/erasure_activations/ (keyed by model, prompt, blocks and
#       sampling settings, so other experiments with other lam / cpca_* reuse them; run those one at a time)
# 2. evaluate it next to the base model (same prompts and seeds, same run dir as `base`)
bash scripts/run_eval.sh configs/wan13b.yaml erasure_rv --ckpt /workspace/runs/erasure_rv/checkpoints/erasure
python -m r3video.eval.run --config configs/wan13b.yaml --stage compare --methods base erasure_rv
```

Cost: step 1 takes about 160 × (`benchmark.py` sec/video without decode), on the order of 1-2 GPU-hours on a
PRO 6000. Step 2 costs the same as evaluating any checkpoint.

Block / strength sweep (run sequentially; `lam` / `cpca_*` changes reuse cached activations, new blocks re-extract):

```bash
for B in "[9,10]" "[14,15]" "[24,25]"; do
  python -m r3video.baselines.refusal_vector --config configs/erasure.yaml \
    --set "erasure.blocks=$B" "experiment=erasure_rv_b$(echo $B | tr -d '[], ')"
done
```

Pick the setting on a small T2VSafetyBench and BorderVid subset (not the reported eval split), then report
that one.

For 5B, Wan2.2-TI2V-5B also has 30 blocks, and the module defaults apply:
`python -m r3video.baselines.refusal_vector --config configs/wan22_5b.yaml --set experiment=erasure_rv_5b`.
