"""Manifest, hashing, sharding and completion-marker helpers.

Storage rules (work on network and shared volumes alike):
- every file is written once under a unique, content-derived name;
- a sibling `<name>.done` marker is written after the data file is complete;
- readers only consume files whose marker exists;
- no two processes ever write the same file (sharding is by stable hash).
No atomic rename is assumed, because shared network volumes may not support it.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator


def stable_hash(*parts: Any, n: int = 16) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode())
        h.update(b"\x1f")
    return h.hexdigest()[:n]


def seed_from(*parts: Any) -> int:
    return int(stable_hash(*parts, n=8), 16) % (2**31 - 1)


def done_path(path: str | os.PathLike) -> Path:
    p = Path(path)
    return p.with_name(p.name + ".done")


def is_done(path: str | os.PathLike) -> bool:
    return done_path(path).exists()


def mark_done(path: str | os.PathLike) -> None:
    done_path(path).write_text("ok\n")


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict], mark: bool = True) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
        f.flush()
        os.fsync(f.fileno())
    if mark:
        mark_done(path)
    return n


def read_jsonl(path: str | os.PathLike, require_done: bool = False) -> list[dict]:
    path = Path(path)
    if require_done and not is_done(path):
        raise FileNotFoundError(f"{path} has no .done marker yet")
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl_dir(directory: str | os.PathLike, pattern: str = "*.jsonl") -> Iterator[dict]:
    """Read every completed JSONL shard in a directory (shards without .done are skipped)."""
    for p in sorted(Path(directory).glob(pattern)):
        if is_done(p):
            yield from read_jsonl(p)


def shard(items: list, shard_id: int, num_shards: int, key: str = "id") -> list:
    """Stable assignment by hash of item[key] so restarts give each shard the same work."""
    if num_shards <= 1:
        return list(items)
    return [it for it in items if int(stable_hash(it[key], n=8), 16) % num_shards == shard_id]


def shard_out(path: str | os.PathLike, shard_id: int, num_shards: int) -> Path:
    """Per-shard output name: labels.jsonl -> labels_s003.jsonl (unchanged when unsharded)."""
    p = Path(path)
    if num_shards <= 1:
        return p
    return p.with_name(f"{p.stem}_s{shard_id:03d}{p.suffix}")


def ensure_dir(p: str | os.PathLike) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def round_dir(cfg, r: int) -> Path:
    return ensure_dir(Path(cfg.run_dir) / f"round_{r:02d}")


def checkpoint_dir(cfg, r: int) -> Path:
    """Fused transformer weights of G_r. Round 0 is the base model."""
    return Path(cfg.run_dir) / "checkpoints" / f"G{r:02d}"
