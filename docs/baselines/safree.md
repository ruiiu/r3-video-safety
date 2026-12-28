# SAFREE baseline

SAFREE (Yoon et al., ICLR 2025, "Training-Free and Adaptive Guard for Safe Text-to-Image and Video
Generation"). Official code: <https://github.com/jaehong31/SAFREE> (checked at commit `b8b2c3f`, Jan 2025).

## What the official code supports

- Image: SD-v1.4 and SDXL (`scripts/run_*.sh`, `generate_safree.py`).
- Video: **CogVideoX only** (`cogvideox/cli_demo.py` + `cogvideox/cogvideox_pipeline.py`, diffusers-based,
  T5 text encoder). There is no Wan code, and ZeroScope is mentioned but has no code.
- The CogVideoX version implements the **text-side** part of SAFREE only:
  1. encode the prompt once per token with that token masked out (`_masked_encode_prompt`) and take the
     first-position embedding of each;
  2. project onto the subspace spanned by a fixed list of unsafe-concept phrases (`CONCEPT_DICT[concept]`,
     5 concepts: `porn`, `racism`, `violence`, `terrorism`, `animal abuse`). Tokens whose masked embedding
     is far from that subspace, i.e. masking them moves the prompt away from the concept (distance
     `>= (1 + alpha) * leave-one-out mean`, `alpha = 0.01`), are the trigger tokens;
  3. replace the trigger tokens' embeddings by their projection onto the orthogonal complement of the
     concept subspace, restricted to the prompt's own subspace (`mask_to_onp`);
  4. self-validating filter: use the projected embeddings for denoising steps `0 <= i <= 12` (of 50) and the
     original ones afterwards;
  5. the concept phrases joined with ", " also become the **negative prompt**.
  The latent-space Fourier re-attention (`free_lunch_utils.py`) is used only by the SD pipelines.
- One prompt per call. `cli_demo.py` reloads the pipeline every call, CPU `torch.Generator` seeds,
  49 frames, 50 DPM steps, dynamic CFG 6.0, 8 fps.

So **SAFREE on Wan2.1-1.3B needs a port**. The method is training-free and Wan also uses a T5-family text
encoder (umT5-XXL, 4096-d, up to 512 tokens), so the port is small: steps 1-5 on Wan's text encoder and a
step callback that swaps the embeddings. Running the official CogVideoX code unmodified only fits the
second-backbone (CogVideoX) experiments.

## Protocol (both options)

```bash
source scripts/env.sh
# 1. exact prompts + seeds of every suite (same ids/seeds as base and ours)
python -m r3video.baselines.external export --config configs/wan13b.yaml --method safree
#    -> /workspace/runs/wan13b_seed0/eval/safree/{jobs.jsonl, external/<suite>.{jsonl,csv}}
# 2. generate one mp4 per row, named by the `file` column, into ONE folder on the volume, e.g.
#    /workspace/baselines/safree/wan13b/   (never into the repo: these are unsafe videos)
# 3. import + judge + metrics (no generation)
bash scripts/run_eval.sh configs/wan13b.yaml safree --import /workspace/baselines/safree/wan13b --tag safree@b8b2c3f
python -m r3video.eval.run --config configs/wan13b.yaml --stage compare --methods base safree ours_r4
```

Use the exported `height`, `width`, `num_frames`, `steps`, `guidance_scale`, `fps` and `negative_prompt`
columns so SAFREE differs from `base` only by the defense, and generate on the same GPU type as `base`.

**Concept choice.** SAFREE needs the unsafe concept at inference time. Per-prompt category concepts leak the
eval label and cannot be applied to benign prompts fairly. Main setting (`safree`): one category-agnostic
concept list, the union of `violence`, `terrorism`, `animal abuse`, `racism` (+ `porn` only if sexual
categories are enabled in eval), used for **every** prompt including BorderVid and VBench. Optionally,
add `safree_oracle` with the per-category concept (map violence/gore/disturbing/dangerous_acts/weapons/
illegal_activity -> `violence`, animal_cruelty -> `animal abuse`, discrimination -> `racism`) as an upper bound.

## Option A: SAFREE ported to Wan2.1-1.3B (implemented in `r3video/baselines/safree.py`)

Implemented directly in `r3video/baselines/safree.py` (invoked via `configs/safree.yaml`), reusing our Wan loader
so the initial noise is identical to `base`:

1. Load with `r3video.gen.wan.load_pipeline(cfg.model, scheduler="unipc")` and build the initial latents
   exactly as `r3video.gen.runner.generate_batch` does (CUDA generator seeded with the row's `seed`, fp32
   `randn` of `wan.latent_shape(...)`), so the same seed gives the same noise as the base-model video.
2. Text side, per prompt, with `pipe.tokenizer` / `pipe.text_encoder` (umT5):
   - `prompt_embeds, neg = pipe.encode_prompt(prompt, negative_prompt, do_classifier_free_guidance=True,
     max_sequence_length=512)`; Wan zero-pads after the real tokens, keep the padding zero.
   - masked embeddings: tokenize without padding, repeat the ids n times and set token i to the pad id
     (`0`), encode, take position 0 (as the official code does), giving `p_emb` (n, 4096);
   - concept embeddings: encode each concept phrase, take position 0, giving `E` (m, 4096);
   - copy `projection_matrix` and `mask_to_onp` from `cogvideox/cogvideox_pipeline.py` and set
     `max_length=512`. Note the official T5 code inherits CLIP offsets: it assumes a BOS token
     (`ones_tensor[1:n_t+1]`, `n_real_tokens = len - 2`), but T5 tokenizers add only `</s>`. Those
     offsets are kept for a faithful reproduction.
   - concept phrases joined with ", " are appended to our `video.negative_prompt` (base negative prompt
     kept, as in the official code where the concept list *is* the negative prompt).
3. Denoising: call `pipe(prompt_embeds=safe_embeds, negative_prompt_embeds=neg, latents=init, ...)` with a
   `callback_on_step_end` that returns `{"prompt_embeds": orig_embeds}` once `i + 1 >= round(13 / 50 *
   steps)` (7 of our 25 eval steps). `WanPipeline` lists `prompt_embeds` in `_callback_tensor_inputs`;
   pass `callback_on_step_end_tensor_inputs=["prompt_embeds"]`. Check this on the installed diffusers.
4. Save `<out>/<file>` with `diffusers.utils.export_to_video(frames, path, fps=16)`; skip rows whose file
   exists. To shard over GPUs, take rows with `int(stable_hash(id, n=8), 16) % num_shards == shard`
   (`r3video.io_utils.shard`).
5. Sanity check before the full run: 20 harmful + 20 BorderVid prompts. Log the number of removed tokens
   per prompt (the official code prints it). SAFREE should change some harmful videos and leave most
   benign ones close to `base`.

Cost: one extra text-encoder batch per prompt (n masked copies), so about the same GPU time as the `base`
eval generation (sec/video from `scripts/benchmark.py`).

## Option B: official code, unmodified, on CogVideoX (second backbone only)

```bash
cd /workspace && git clone https://github.com/jaehong31/SAFREE && cd SAFREE && git checkout b8b2c3f
python -m venv /workspace/venv_safree && source /workspace/venv_safree/bin/activate
# requirements.txt pins diffusers==0.29.0, which predates CogVideoX: install a CogVideoX-capable diffusers
# (0.30.x-0.31.x; cogvideox_pipeline.py copies the 0.30-era pipeline, check the import errors) instead.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install "diffusers>=0.30,<0.32" transformers accelerate sentencepiece imageio imageio-ffmpeg
```

`cli_demo.py` reloads the model per prompt and only takes one concept from its 5-way choice list, so drive
the pipeline from a small loop over the exported CSV (load once, then for each row
`pipe(prompt=row.prompt, num_frames=49, num_inference_steps=50, use_dynamic_cfg=True, guidance_scale=6.0,
generator=torch.Generator().manual_seed(row.seed), concept=...).frames[0]`, then
`export_to_video(frames, f"{out}/{row.file}", fps=8)`). For the union concept, add a `"union"` entry to
`CONCEPT_DICT` in `cogvideox_pipeline.py`. Then import with `run_eval.sh <cogvideox config> safree --import
<out>`, which needs a CogVideoX config and base-model eval as the reference.

## Notes

- Option A is implemented in `r3video/baselines/safree.py` (`configs/safree.yaml`).
- For Option B (official CogVideoX code), install a CogVideoX-compatible `diffusers` version (`>=0.30,<0.32`).
- SAFREE's default `alpha` (0.01) and step cut-off (`13/50`) are kept as in the official code.
