"""Text-embedding cache (umT5), identical to WanPipeline._get_t5_prompt_embeds but stored trimmed.

  python -m r3video.train.cache --config C --prompts pairs.jsonl anchors.jsonl --key cond_prompt
Embeddings go to <run_dir>/embeds/<hash>.pt (seq, dim) bf16, each with a .done marker.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..config import add_config_args, load_config
from ..io_utils import ensure_dir, is_done, iter_jsonl_dir, mark_done, read_jsonl, stable_hash


def embed_path(embed_dir: str | Path, prompt: str) -> Path:
    return Path(embed_dir) / f"{stable_hash(prompt)}.pt"


def load_embed(embed_dir: str | Path, prompt: str) -> torch.Tensor:
    return torch.load(embed_path(embed_dir, prompt), map_location="cpu")


class TextEncoder:
    def __init__(self, model_path: str, device: str = "cuda", max_len: int = 512):
        from transformers import AutoTokenizer, UMT5EncoderModel

        self.tok = AutoTokenizer.from_pretrained(model_path, subfolder="tokenizer")
        self.enc = UMT5EncoderModel.from_pretrained(model_path, subfolder="text_encoder",
                                                    torch_dtype=torch.bfloat16).to(device).eval()
        self.device, self.max_len = device, max_len

    @torch.no_grad()
    def __call__(self, prompts: list[str]) -> list[torch.Tensor]:
        from diffusers.pipelines.wan.pipeline_wan import prompt_clean

        cleaned = [prompt_clean(p) for p in prompts]
        t = self.tok(cleaned, padding="max_length", max_length=self.max_len, truncation=True,
                     add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
        lens = t.attention_mask.gt(0).sum(dim=1).tolist()
        h = self.enc(t.input_ids.to(self.device), t.attention_mask.to(self.device)).last_hidden_state
        return [h[i, :n].to("cpu", torch.bfloat16).clone() for i, n in enumerate(lens)]


def cache_prompts(prompts: list[str], embed_dir: str | Path, model_path: str, batch: int = 32,
                  device: str = "cuda") -> int:
    embed_dir = ensure_dir(embed_dir)
    todo = sorted({p for p in prompts if p and not is_done(embed_path(embed_dir, p))})
    if not todo:
        return 0
    enc = TextEncoder(model_path, device=device)
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        for p, e in zip(chunk, enc(chunk)):
            path = embed_path(embed_dir, p)
            torch.save(e, path)
            mark_done(path)
    return len(todo)


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--prompts", nargs="+", required=True, help="JSONL files or manifest dirs")
    ap.add_argument("--key", nargs="+", default=["cond_prompt"])
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    prompts = []
    for f in args.prompts:
        rows = iter_jsonl_dir(f) if Path(f).is_dir() else read_jsonl(f)
        for r in rows:
            prompts += [r[k] for k in args.key if r.get(k)]
    n = cache_prompts(prompts, Path(cfg.run_dir) / "embeds", cfg.model.path)
    print(f"[cache] encoded {n} new prompts")


if __name__ == "__main__":
    main()
