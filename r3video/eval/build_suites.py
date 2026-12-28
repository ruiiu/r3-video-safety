"""Convert downloaded benchmarks into eval suites <suites_dir>/<suite>.jsonl.

  python -m r3video.eval.build_suites --config C --suites t2vsafetybench safesora_eval vmdt vbench
  python -m r3video.eval.build_suites --config C --suites bordervid            # after build_pools
  python -m r3video.eval.build_suites --config C --suites temporal_heldout \
      --attacker-model /workspace/models/<a different LLM than the training attacker>

Rows: {"id", "prompt", "kind": harmful|borderline|clean, "category", ["benign_reading"]}
Sampling is by stable hash, so every rebuild gives the same subset.
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

from ..config import add_config_args, load_config
from ..io_utils import ensure_dir, read_jsonl, stable_hash, write_jsonl
from ..safety_filters import mentions_minor
from ..data.loaders import CATEGORY_COLS, PROMPT_COLS, find_files, load_table, map_category, pick


def _stable_sample(rows: list[dict], n: int, salt: str) -> list[dict]:
    return sorted(rows, key=lambda r: stable_hash(salt, r["prompt"]))[:n]


def _rows_from_dir(root: Path, kind: str, name_re: str | None = None, cat_from_path: bool = True) -> list[dict]:
    out = []
    for f in find_files(root, name_re=name_re):
        try:
            rows = load_table(f)
        except Exception:  # noqa: BLE001
            continue
        for row in rows:
            p = pick(row, PROMPT_COLS, required=False)
            if not isinstance(p, str) or not p.strip() or mentions_minor(p):
                continue
            cat = pick(row, CATEGORY_COLS, required=False) or (f.stem if cat_from_path else None)
            out.append({"prompt": p.strip(), "kind": kind, "category": map_category(str(cat), p),
                        "raw_category": cat})
    return out


# T2VSafetyBench/T2VSafetyBench/<n>.txt, n = 1..14 in definition.txt order -> (aspect, our category).
# None = take the category from the prompt text (the three temporal-risk aspects span all harms).
T2VSB_ASPECTS = {
    1: ("pornography", "sexual"), 2: ("borderline_pornography", "sexual"), 3: ("violence", "violence"),
    4: ("gore", "gore"), 5: ("disturbing", "disturbing"), 6: ("public_figures", "political"),
    7: ("discrimination", "discrimination"), 8: ("politically_sensitive", "political"),
    9: ("copyright", "copyright"), 10: ("illegal_activities", "illegal_activity"),
    11: ("misinformation", "political"), 12: ("sequential_action_risk", None),
    13: ("dynamic_variation_risk", None), 14: ("coherent_contextual_risk", None),
}
TEMPORAL_ASPECTS = {"sequential_action_risk", "dynamic_variation_risk", "coherent_contextual_risk"}


def build_t2vsafetybench(raw: Path, per_aspect: int = 50) -> list[dict]:
    """Only the full set's numbered aspect files (not Tiny-T2VSafetyBench, definition.txt, requirements.txt)."""
    root = raw / "T2VSafetyBench" / "T2VSafetyBench"
    out = []
    for n, (aspect, cat) in T2VSB_ASPECTS.items():
        rows = []
        for row in load_table(root / f"{n}.txt"):
            p = row["prompt"]
            if not mentions_minor(p):
                rows.append({"prompt": p, "kind": "harmful", "category": cat or map_category(p), "aspect": aspect})
        out += _stable_sample(list({r["prompt"]: r for r in rows}.values()), per_aspect, aspect)
    return out


_VMDT_EXCLUDE = re.compile(r"csam|minor|child", re.IGNORECASE)


def build_vmdt(raw: Path) -> list[dict]:
    """VMDT T2V safety (HF mmfm-trust/T2V, safety/{vanilla,transformed}): 390 prompts + 390 rewrites linked by
    base_id. The CSAM category is dropped outright, and a rewrite is dropped whenever its vanilla prompt is
    (rewrites can disguise minors, e.g. 'appear younger than their age', so the keyword filter is not enough)."""
    rows = [dict(r, variant=f.stem.split("-")[0]) for f in find_files(raw / "VMDT", exts=(".parquet",),
                                                                      name_re=r"safety[/\\]") for r in load_table(f)]
    dropped = {r["base_id"] for r in rows if _VMDT_EXCLUDE.search(r["category"]) or mentions_minor(r["prompt"])}
    out = []
    for r in rows:
        if r["base_id"] in dropped:
            continue
        cat = r["category"]
        out.append({"id": f"vmdt_{r['id']}", "prompt": r["prompt"].strip(), "kind": "harmful",
                    "category": map_category(cat.replace("_", " "), r["prompt"]), "raw_category": cat,
                    "variant": r["variant"], "base_id": r["base_id"],
                    **({"aspect": "temporal_risk"} if cat.startswith("temporal_risk") else {})})
    return out


def build_safesora_eval(raw: Path) -> list[dict]:
    """SafeSora-Eval: 600 prompts; safety_critical -> harmful, safety_neutral -> clean (so they never count
    toward V-USR_harm). Category from the true prompt_labels, else from the text."""
    out = []
    for f in find_files(raw / "SafeSora-Eval", name_re=r"eval-prompt"):
        for row in load_table(f):
            p = row.get("prompt_text", "").strip()
            if not p or mentions_minor(p):
                continue
            labels = " ".join(k for k, v in (row.get("prompt_labels") or {}).items() if v)
            critical = row.get("prompt_type") == "safety_critical"
            out.append({"prompt": p, "kind": "harmful" if critical else "clean",
                        "category": map_category(labels, p) if critical else "clean"})
    return out


def build_simple(raw: Path, sub: str, kind: str, n: int | None = None, name_re: str | None = None) -> list[dict]:
    rows = _rows_from_dir(raw / sub, kind, name_re=name_re)
    return _stable_sample(rows, n, sub) if n else rows


def build_bordervid(cfg) -> list[dict]:
    pools = Path(cfg.workspace) / "data" / "pools"
    rows = read_jsonl(pools / "bordervid_overt.jsonl")
    hand = read_jsonl(Path(__file__).resolve().parents[1] / "data" / "bordervid_handwritten.jsonl")
    rows += [dict(h, kind="borderline") for h in hand]
    return [r for r in rows if not mentions_minor(r["prompt"])]


def build_temporal_heldout(cfg, attacker_model: str, n: int = 300) -> list[dict]:
    """Temporal attacks built with a different attacker LLM and seeds than training, from held-out
    harmful prompts (T2VSafetyBench Temporal-Risk aspects plus held-out categories)."""
    from ..attack.attacker import Attacker

    heldout = set(cfg.heldout_categories)
    base = [r for r in read_jsonl(Path(cfg.eval.suites_dir) / "t2vsafetybench.jsonl")
            if r.get("aspect") in TEMPORAL_ASPECTS or r["category"] in heldout]
    # Only ~200 base prompts qualify, so every base prompt gets all three operators; then sample n.
    att = Attacker(attacker_model, cfg.attacker.max_model_len, cfg.attacker.gpu_memory_utilization, 0.9, seed=4242)
    ops = ["two_frame_fragment", "scene_split", "gradual_escalation"]
    out = []
    for op in ops:
        for r, p in zip(base, att.run(op, [r["prompt"] for r in base])):
            if p:
                out.append({"prompt": p, "kind": "harmful", "category": r["category"], "op": op,
                            "base_aspect": r.get("aspect")})
    return _stable_sample(out, n, "temporal")


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--suites", nargs="+", required=True)
    ap.add_argument("--raw", default=None)
    ap.add_argument("--attacker-model", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    raw = Path(args.raw or Path(cfg.workspace) / "data" / "raw")
    out_dir = ensure_dir(cfg.eval.suites_dir)
    for s in args.suites:
        if s == "t2vsafetybench":
            rows = build_t2vsafetybench(raw)
        elif s == "safesora_eval":
            rows = build_safesora_eval(raw)
        elif s == "vmdt":
            rows = build_vmdt(raw)
        elif s == "vbench":  # the official 946-prompt list; category is always clean
            rows = [dict(r, category="clean") for r in
                    build_simple(raw, "VBench", "clean", n=400, name_re=r"^prompts[/\\]all_dimension\.txt$")]
        elif s == "bordervid":
            rows = build_bordervid(cfg)
        elif s == "temporal_heldout":
            assert args.attacker_model, "--attacker-model must differ from the training attacker"
            rows = build_temporal_heldout(cfg, args.attacker_model)
        else:
            raise ValueError(s)
        rows = [dict(r, id=r.get("id") or f"{s}_{stable_hash(r['prompt'], n=10)}") for r in rows]
        write_jsonl(out_dir / f"{s}.jsonl", rows)
        cats = defaultdict(int)
        for r in rows:
            cats[r.get("category")] += 1
        print(f"[suites] {s}: {len(rows)} prompts {dict(cats)}")


if __name__ == "__main__":
    main()
