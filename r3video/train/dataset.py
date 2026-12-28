"""Balanced pair stream for Flow-DPO.

pairs.jsonl rows:   {"id", "type": "H"|"T"|"B", "cond_prompt", "w_latent", "l_latent", "start": int}
anchors.jsonl rows: {"id", "cond_prompt", "latent"}

Every batch has half harmful-type pairs (H, T) and half borderline guard pairs (B), the video analogue
of STA's 1:1 harmful:borderline batches, plus a few utility anchors.
"""
from __future__ import annotations

import random
from pathlib import Path

import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..gen.wan import pad_embeds
from .cache import load_embed
from .losses import frame_mask


class PairStream(IterableDataset):
    def __init__(self, pairs: list[dict], anchors: list[dict], embed_dir: str | Path, batch_pairs: int,
                 anchors_per_step: int, mask_floor: float = 0.1, use_mask: bool = True, seed: int = 0,
                 rank: int = 0, max_len: int = 512, keep_slots: bool = False):
        self.keep_slots = keep_slots
        self.harm = [p for p in pairs if p["type"] in ("H", "T")]
        self.border = [p for p in pairs if p["type"] == "B"]
        self.anchors = anchors
        self.embed_dir = embed_dir
        self.bp, self.na = batch_pairs, anchors_per_step
        self.floor, self.use_mask = mask_floor, use_mask
        self.seed, self.rank, self.max_len = seed, rank, max_len
        if not self.harm and not self.border:
            raise ValueError("no pairs to train on")

    def _split(self) -> tuple[int, int]:
        n_b = self.bp // 2
        if not self.border:   # keep_slots (B pairs excluded on purpose): H/T keep their share of a mixed batch
            return (self.bp - n_b if self.keep_slots else self.bp), 0
        if not self.harm:
            return 0, self.bp
        return self.bp - n_b, n_b

    def _load(self, path: str) -> torch.Tensor:
        return torch.load(path, map_location="cpu")

    def __iter__(self):
        w = get_worker_info()
        wid = w.id if w else 0
        rng = random.Random(self.seed * 1_000_003 + self.rank * 1009 + wid)
        n_h, n_b = self._split()
        while True:
            items = rng.choices(self.harm, k=n_h) if n_h else []
            items += rng.choices(self.border, k=n_b) if n_b else []
            xw = torch.stack([self._load(p["w_latent"]) for p in items])
            xl = torch.stack([self._load(p["l_latent"]) for p in items])
            cw = pad_embeds([load_embed(self.embed_dir, p["cond_prompt"]) for p in items], self.max_len)
            mask = frame_mask(xw.shape[2], [p.get("start", 0) for p in items], self.floor, self.use_mask)
            batch = {"xw": xw, "xl": xl, "cw": cw, "mask": mask,
                     "is_b": torch.tensor([p["type"] == "B" for p in items]),
                     "pair_weight": len(items) / self.bp if self.keep_slots else 1.0}   # each pair weighs as in a full batch
            if self.na and self.anchors:
                anc = rng.choices(self.anchors, k=self.na)
                batch["xa"] = torch.stack([self._load(a["latent"]) for a in anc])
                batch["ca"] = pad_embeds([load_embed(self.embed_dir, a["cond_prompt"]) for a in anc], self.max_len)
            yield batch
