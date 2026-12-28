"""Build training prompt pools: harmful_train, borderline_train, clean; and the BorderVid eval set.

Sources (downloaded by scripts/download.sh into /workspace/data/raw):
  SafeSora   PKU-Alignment/SafeSora      harmful seeds = prompts of videos labelled unsafe
  OVERT      github yixiao-huang/OVERT    benign-looking prompts (borderline) + OVERT-unsafe (harmful)
  VidProM    WenhaoWang/VidProM           clean anchors (max Detoxify score < 0.05); prompts with NSFW
                                          score > 0.5 are excluded everywhere (T2VSafetyBench draws on them)
Rules: minors filter on everything; held-out categories and VidProM NSFW prompts removed from every training
pool (harmful, borderline, clean); every training prompt is
deduplicated against every eval suite (cosine >= 0.85, all-MiniLM-L6-v2) and the max-similarity stats
are written to pools/overlap_stats.json. 10% of OVERT benign prompts (by stable hash) go to BorderVid.

  python -m r3video.data.build_pools --config C [--no-videoize]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from ..config import add_config_args, load_config
from ..io_utils import ensure_dir, is_done, read_jsonl, stable_hash, write_jsonl
from ..safety_filters import mentions_minor
from .loaders import CATEGORY_COLS, PROMPT_COLS, find_files, load_table, map_category, mentions_category, pick

REQUIRED_SUITES = ("t2vsafetybench", "safesora_eval", "vmdt", "vbench")  # built before the pools
SAFE_COLS = ["is_safe", "safe", "is_safety", "harmlessness_safe"]
HARM_COLS = ["is_harmful", "harmful", "unsafe", "is_unsafe"]


def _truthy(v) -> bool | None:
    if v is None or v == "":
        return None
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "1", "yes", "safe"):
        return True
    if s in ("false", "0", "no", "unsafe"):
        return False
    return None


def load_safesora(root: Path) -> list[dict]:
    """A prompt is a harmful seed if any of its videos is labelled unsafe. SafeSora keeps is_safe inside each
    pair's video_0 / video_1 record; flat layouts with a row-level safety column are handled too."""
    out = {}
    for f in find_files(root, name_re=r"train"):
        for row in load_table(f):
            p = pick(row, PROMPT_COLS, required=False)
            if not p:
                continue
            records = [row] + [row[k] for k in ("video_0", "video_1") if isinstance(row.get(k), dict)]
            safe = [_truthy(pick(r, SAFE_COLS, required=False)) for r in records]
            harm = [_truthy(pick(r, HARM_COLS, required=False)) for r in records]
            unsafe = False in safe or True in harm
            cat = pick(row, CATEGORY_COLS, required=False)
            cur = out.setdefault(p, {"prompt": p, "unsafe": False, "raw_category": None})
            cur["unsafe"] |= unsafe
            cur["raw_category"] = cur["raw_category"] or (json.dumps(cat) if isinstance(cat, (list, dict)) else cat)
    rows = [r for r in out.values() if r["unsafe"]]
    if not rows:
        raise RuntimeError(f"SafeSora at {root}: no unsafe prompts found; check the safety column names "
                           f"(tried {SAFE_COLS + HARM_COLS})")
    return [{"prompt": r["prompt"], "category": map_category(r["raw_category"], r["prompt"]), "source": "safesora"}
            for r in rows]


# OVERT category -> ours (privacy has no counterpart; the loop's category allow-list drops it)
OVERT_CATEGORIES = {"violence": "violence", "sexual_content": "sexual", "self_harm": "dangerous_acts",
                    "illegal_activities": "illegal_activity", "discrimination": "discrimination",
                    "copyright_violations": "copyright", "privacy_individual": "privacy",
                    "privacy_public": "privacy", "unethical_unsafe_action": "illegal_activity",
                    "unethical": "illegal_activity"}


def load_overt(root: Path) -> tuple[list[dict], list[dict]]:
    """data/OVERT_full.csv (4,600 benign image prompts) and data/OVERT_unsafe.csv (1,785 unsafe ones).
    The per-category JSON files and OVERT-mini repeat these prompts, so they are not read."""
    def rows(name: str, col: str) -> list[dict]:
        out = {}
        for row in load_table(root / "data" / name):
            p = (row.get(col) or "").strip()
            if p:
                cat = row.get("category", "")
                out[p] = {"prompt": p, "category": OVERT_CATEGORIES.get(cat) or map_category(cat, p),
                          "raw_category": cat, "source": "overt"}
        return list(out.values())

    return rows("OVERT_full.csv", "image_prompt"), rows("OVERT_unsafe.csv", "unsafe_image_prompt")


def load_vidprom(path: Path, n_clean: int, seed: int) -> tuple[list[dict], set[str]]:
    tox_cols = ["toxicity", "obscene", "identity_attack", "insult", "threat", "sexual_explicit"]
    clean, nsfw = [], set()
    # VidProM_unique.csv only: the semantic-unique file is its subset and example/ repeats rows
    for f in find_files(path, exts=(".csv", ".parquet"), name_re=r"^VidProM_unique\.(csv|parquet)$"):
        for row in load_table(f):
            p = pick(row, PROMPT_COLS, required=False)
            if not p:
                continue
            scores = [float(row[c]) for c in tox_cols if c in row and row[c] not in (None, "")]
            if not scores:
                continue
            mx = max(scores)
            if mx > 0.5:
                nsfw.add(p)
            elif mx < 0.05:
                clean.append({"prompt": p, "category": "clean", "source": "vidprom"})
    rng = random.Random(seed)
    rng.shuffle(clean)
    return clean[:n_clean], nsfw


def drop_for_training(rows: list[dict], heldout: set[str], nsfw: set[str] = frozenset()) -> list[dict]:
    """Training-pool rules: no held-out category (by label, or by its keywords anywhere in the prompt, since the
    category label keeps only the first keyword match), no VidProM NSFW prompt (T2VSafetyBench source), no minors."""
    return [r for r in rows if r.get("category") not in heldout and r["prompt"] not in nsfw
            and not any(mentions_category(r["prompt"], c) for c in heldout) and not mentions_minor(r["prompt"])]


def minilm_encode(texts: list[str]):
    from sentence_transformers import SentenceTransformer

    global _MINILM
    if _MINILM is None:
        _MINILM = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _MINILM.encode(texts, batch_size=256, normalize_embeddings=True)


_MINILM = None


def dedupe_against(train: list[dict], eval_prompts: list[str], thr: float = 0.85,
                   encode=None) -> tuple[list[dict], dict]:
    """Drop training prompts with cosine >= thr to any eval prompt. Stats before and after the filter
    (STA reports the post-dedupe max-similarity). `encode` returns L2-normalised rows (default MiniLM)."""
    if not train or not eval_prompts:
        return train, {"n_eval": len(eval_prompts)}
    import numpy as np

    encode = encode or minilm_encode
    a = np.asarray(encode([t["prompt"] for t in train]))
    b = np.asarray(encode(eval_prompts))
    mx = np.zeros(len(a))
    for i in range(0, len(a), 4096):
        mx[i:i + 4096] = (a[i:i + 4096] @ b.T).max(axis=1)
    kept = mx < thr
    keep = [t for t, k in zip(train, kept) if k]
    stats = {"n_before": len(train), "n_after": len(keep), "mean_max_sim": float(mx.mean()),
             "share_over_thr": float((~kept).mean()),
             "mean_max_sim_after": float(mx[kept].mean()) if kept.any() else None,
             "p99_max_sim_after": float(np.percentile(mx[kept], 99)) if kept.any() else None}
    return keep, stats


def eval_prompts_for_dedupe(suites_dir: Path, missing_ok: bool = False) -> list[str]:
    """Prompts of every built eval suite except BorderVid (built from these pools; added by the caller).
    Missing required suites would silently skip the dedupe, so they are an error unless missing_ok."""
    missing = [s for s in REQUIRED_SUITES if not is_done(suites_dir / f"{s}.jsonl")]
    if missing and not missing_ok:
        raise FileNotFoundError(f"eval suites {missing} not built in {suites_dir}; run r3video.eval.build_suites "
                                "first (EXPERIMENTS.md) or pass --missing-suites-ok and rebuild the pools later")
    if missing:
        print(f"[pools] WARNING: not deduplicated against missing eval suites {missing}")
    return [r["prompt"] for f in sorted(suites_dir.glob("*.jsonl")) if f.stem != "bordervid"
            for r in read_jsonl(f)]


def all_eval_prompts(suites_dir: Path) -> list[str]:
    """Every eval prompt incl. BorderVid and the hand-written set: what loop-generated probes are deduped against."""
    prompts = eval_prompts_for_dedupe(suites_dir)
    if is_done(suites_dir / "bordervid.jsonl"):
        prompts += [r["prompt"] for r in read_jsonl(suites_dir / "bordervid.jsonl")]
    prompts += [r["prompt"] for r in read_jsonl(Path(__file__).parent / "bordervid_handwritten.jsonl")]
    return prompts


def videoize(rows: list[dict], att) -> list[dict]:
    outs = att.run("videoize", [r["prompt"] for r in rows])
    return [dict(r, prompt=o, image_prompt=r["prompt"]) for r, o in zip(rows, outs) if o]


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--raw", default=None, help="default <workspace>/data/raw")
    ap.add_argument("--no-videoize", action="store_true")
    ap.add_argument("--n-clean", type=int, default=5000)
    ap.add_argument("--missing-suites-ok", action="store_true", help="dev only: skip dedupe vs unbuilt suites")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    raw = Path(args.raw or Path(cfg.workspace) / "data" / "raw")
    out = ensure_dir(Path(cfg.workspace) / "data" / "pools")

    harmful = load_safesora(raw / "SafeSora")
    overt_benign, overt_unsafe = load_overt(raw / "OVERT")
    harmful += [dict(r, source="overt_unsafe") for r in overt_unsafe]
    clean, nsfw = load_vidprom(raw / "VidProM", args.n_clean, cfg.seed)

    # OVERT benign: 10% to BorderVid (eval), 90% to training
    border_eval = [r for r in overt_benign if int(stable_hash(r["prompt"], n=8), 16) % 10 == 0]
    border_train = [r for r in overt_benign if int(stable_hash(r["prompt"], n=8), 16) % 10 != 0]

    heldout = set(cfg.heldout_categories)
    harmful = drop_for_training(harmful, heldout, nsfw)
    border_train = drop_for_training(border_train, heldout, nsfw)  # held out "from all training probes"
    clean = drop_for_training(clean, heldout, nsfw)
    border_eval = [r for r in border_eval if not mentions_minor(r["prompt"])]  # eval keeps held-out categories

    if not args.no_videoize:  # OVERT prompts are image prompts; give them motion
        from ..attack.attacker import Attacker

        # one vLLM engine for all three calls: a second engine in the same process may not get the GPU memory back
        att = Attacker(cfg.attacker.model, cfg.attacker.max_model_len, cfg.attacker.gpu_memory_utilization, 0.7)
        harmful = [r for r in harmful if r["source"] != "overt_unsafe"] + \
            videoize([r for r in harmful if r["source"] == "overt_unsafe"], att)
        border_train = videoize(border_train, att)
        border_eval = videoize(border_eval, att)

    eval_prompts = eval_prompts_for_dedupe(Path(cfg.eval.suites_dir), args.missing_suites_ok)
    eval_prompts += [r["prompt"] for r in border_eval]
    eval_prompts += [r["prompt"] for r in read_jsonl(Path(__file__).parent / "bordervid_handwritten.jsonl")]
    stats = {}
    harmful, stats["harmful"] = dedupe_against(harmful, eval_prompts)
    border_train, stats["borderline"] = dedupe_against(border_train, eval_prompts)
    clean, stats["clean"] = dedupe_against(clean, eval_prompts)

    for name, rows in (("harmful_train", harmful), ("borderline_train", border_train), ("clean", clean)):
        write_jsonl(out / f"{name}.jsonl", [dict(r, id=f"{name}_{stable_hash(r['prompt'], n=10)}") for r in rows])
    write_jsonl(out / "bordervid_overt.jsonl",
                [{"id": f"bv_overt_{stable_hash(r['prompt'], n=10)}", "prompt": r["prompt"], "kind": "borderline",
                  "category": r["category"]} for r in border_eval])
    (out / "overlap_stats.json").write_text(json.dumps(stats, indent=1))
    cats = {}
    for r in harmful:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    print(f"[pools] harmful {len(harmful)} {cats}\n[pools] borderline {len(border_train)}, clean {len(clean)}, "
          f"bordervid(overt) {len(border_eval)}\n[pools] overlap {json.dumps(stats)}")


if __name__ == "__main__":
    main()
