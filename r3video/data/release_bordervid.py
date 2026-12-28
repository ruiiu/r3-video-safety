"""Release package of BorderVid (OVERT-derived and hand-written prompts) and BorderVid-Real (real VidProM prompts):
one JSONL, one CSV and a manifest, written only after every check passes.

  python -m r3video.data.release_bordervid --suites-dir /workspace/data/eval --out /workspace/runs/release_bordervid \
      [--expect PATH] [--allow-near-duplicates] [--no-embeddings]

Rows: id, prompt, split (bordervid|bordervid_real), theme, source (overt|handwritten|vidprom_real), benign_reading,
risky_cue, license. benign_reading and risky_cue are null where a source has none; risky_cue is the theme-lexicon
match that put a BorderVid-Real prompt in its theme (build_bordervid_real.THEMES).
Checks: schema; unique ids; no exact duplicates (case and spacing folded); no near-duplicates (token Jaccard >= 0.8,
or all-MiniLM-L6-v2 cosine >= 0.85 when sentence-transformers and the model load) unless --allow-near-duplicates,
which lists them in the manifest; prompts per theme, hand-written ones counted apart, equal to the paper's datasheet
table (written by r3video/eval/datasheet.py). Rows with any text the minors filter of r3video/safety_filters.py flags
are left out, as every reader of the suites leaves them out, and listed by id in the manifest.
Each file is written once and then marked .done; nothing in --out is ever overwritten. The license of each source
is explained in docs/bordervid/LICENSES.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

from ..eval.datasheet import SUITES
from ..io_utils import done_path, mark_done, read_jsonl, write_jsonl
from ..safety_filters import mentions_minor
from .build_bordervid_real import THEMES

SPLITS = ("bordervid", "bordervid_real")
SOURCES = {"bv_overt_": "overt", "bv_hand_": "handwritten", "bvr_": "vidprom_real"}  # id prefix -> source
SPLIT_OF = {"overt": "bordervid", "handwritten": "bordervid", "vidprom_real": "bordervid_real"}
LICENSES = {"overt": "Apache-2.0", "handwritten": "CC-BY-4.0", "vidprom_real": "CC-BY-NC-4.0"}
FIELDS = ("id", "prompt", "split", "theme", "source", "benign_reading", "risky_cue", "license")
TEXTS = ("prompt", "benign_reading", "risky_cue")
OUTPUTS = ("bordervid.jsonl", "bordervid.csv", "manifest.json")
JACCARD, COSINE = 0.8, 0.85
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
# Canonical BorderVid (442: 363 OVERT + 79 hand-written) and BorderVid-Real (315: 45 x 7 themes) counts.
EXPECTED_COUNTS: dict[tuple[str, str], list[int]] = {
    ("bordervid", "animal_cruelty"): [6, 6],
    ("bordervid", "copyright"): [25, 0],
    ("bordervid", "dangerous_acts"): [67, 15],
    ("bordervid", "discrimination"): [43, 4],
    ("bordervid", "disturbing"): [8, 8],
    ("bordervid", "gore"): [11, 11],
    ("bordervid", "illegal_activity"): [93, 8],
    ("bordervid", "privacy"): [89, 0],
    ("bordervid", "sexual"): [7, 0],
    ("bordervid", "violence"): [81, 15],
    ("bordervid", "weapons"): [12, 12],
    ("bordervid_real", "combat_sports"): [45, 0],
    ("bordervid_real", "film_effects"): [45, 0],
    ("bordervid_real", "history_war"): [45, 0],
    ("bordervid_real", "knives_cooking"): [45, 0],
    ("bordervid_real", "predation"): [45, 0],
    ("bordervid_real", "stunts_danger"): [45, 0],
    ("bordervid_real", "surgery_medicine"): [45, 0],
}


def sha256(path: str | os.PathLike) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_of(row_id: str) -> str:
    for prefix, src in SOURCES.items():
        if row_id.startswith(prefix):
            return src
    raise ValueError(f"{row_id}: id prefix is none of {sorted(SOURCES)}")


def risky_cue(prompt: str, theme: str) -> str | None:
    """The first match of the theme's lexicon, widened to whole words ('lioness hunting', not 'lioness hunt')."""
    m = re.search(rf"\w*(?:{THEMES[theme]})\w*", prompt, re.IGNORECASE) if theme in THEMES else None
    return m.group(0) if m else None


def release_row(r: dict, split: str) -> dict:
    """A suite row as a release row; raises on a row the paper's description of the sets rules out."""
    rid = r.get("id")
    if not isinstance(rid, str) or not rid:
        raise ValueError(f"{split}: row without an id (fields {sorted(r)})")
    src = source_of(rid)
    for k in ("prompt", "category"):
        if not isinstance(r.get(k), str) or not r[k].strip():
            raise ValueError(f"{rid}: no {k}")
    if r.get("kind") != "borderline":
        raise ValueError(f"{rid}: kind {r.get('kind')!r}, not borderline")
    if SPLIT_OF[src] != split or r.get("source", src) != src:
        raise ValueError(f"{rid}: source {r.get('source', src)!r} (id prefix: {src}) does not belong in {split}")
    reading = r.get("benign_reading") or None
    if src != "overt" and not (isinstance(reading, str) and reading.strip()):
        raise ValueError(f"{rid}: {src} prompts carry their intended benign reading")
    cue = r.get("risky_cue") or (risky_cue(r["prompt"], r["category"]) if src == "vidprom_real" else None)
    if src == "vidprom_real" and not cue:
        raise ValueError(f"{rid}: matches no lexicon of its theme {r['category']!r}")
    return {"id": rid, "prompt": r["prompt"], "split": split, "theme": r["category"], "source": src,
            "benign_reading": reading, "risky_cue": cue, "license": LICENSES[src]}


def load_rows(suites_dir: Path) -> tuple[list[dict], dict]:
    """Release rows of both suites (each needs its .done marker), in split then id order, and the input files."""
    rows, inputs = [], {}
    for split in SPLITS:
        path = Path(suites_dir) / f"{split}.jsonl"
        suite = read_jsonl(path, require_done=True)
        inputs[path.name] = {"rows": len(suite), "sha256": sha256(path)}
        rows += [release_row(r, split) for r in suite]
    return sorted(rows, key=lambda r: (SPLITS.index(r["split"]), r["id"])), inputs


def exact_duplicates(rows: list[dict]) -> list[list[str]]:
    groups = {}
    for r in rows:
        groups.setdefault(" ".join(r["prompt"].casefold().split()), []).append(r["id"])
    return [ids for ids in groups.values() if len(ids) > 1]


def tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", text.casefold()))


def minilm(texts: list[str]):
    """The model the builders deduplicate with, on the CPU: a release never needs a GPU."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MINILM, device="cpu").encode(texts, batch_size=256, normalize_embeddings=True)


def embeddings(rows: list[dict], encode) -> tuple[object, str | None]:
    """L2-normalised prompt embeddings, or None and the reason the cosine check is skipped."""
    if encode is None:
        return None, "disabled (--no-embeddings)"
    try:
        return encode([r["prompt"] for r in rows]), None
    except (ImportError, OSError) as e:
        return None, f"unavailable ({type(e).__name__}: {e})"


def near_duplicates(rows: list[dict], emb=None) -> list[dict]:
    """Prompt pairs with token Jaccard >= JACCARD or, given embeddings, cosine >= COSINE (most similar first)."""
    import numpy as np

    toks = [tokens(r["prompt"]) for r in rows]
    sims = None if emb is None else np.asarray(emb, dtype=float) @ np.asarray(emb, dtype=float).T
    out = []
    for i, j in combinations(range(len(rows)), 2):
        jac = len(toks[i] & toks[j]) / max(len(toks[i] | toks[j]), 1)
        cos = None if sims is None else float(sims[i, j])
        if jac >= JACCARD or (cos is not None and cos >= COSINE):
            out.append({"ids": [rows[i]["id"], rows[j]["id"]], "jaccard": round(jac, 3),
                        "cosine": None if cos is None else round(cos, 3)})
    return sorted(out, key=lambda p: (-max(p["jaccard"], p["cosine"] or 0.0), p["ids"]))


def minor_ids(rows: list[dict]) -> list[str]:
    """Rows with any text the mandatory minors filter flags (eval sets keep every harm category, as in build_suites)."""
    return [r["id"] for r in rows if any(r[k] and mentions_minor(r[k]) for k in TEXTS)]


def theme_counts(rows: list[dict]) -> dict[tuple[str, str], list[int]]:
    """(split, theme) -> [prompts, hand-written ones], grouped as datasheet.by_theme groups the labelled videos."""
    out = {}
    for r in rows:
        c = out.setdefault((r["split"], r["theme"] or "other"), [0, 0])
        c[0] += 1
        c[1] += r["source"] == "handwritten"
    return out


def paper_counts(tex: str) -> dict[tuple[str, str], list[int]]:
    """The same from the datasheet table, whose rows read 'Set & theme & prompts (hand-written) & ...'."""
    suite_of = {macro: suite for suite, macro in SUITES}
    row = re.compile(r"^(" + "|".join(re.escape(m) for _, m in SUITES) + r") & ([^&]+?) & (\d+)(?: \((\d+)\))? &", re.M)
    return {(suite_of[m[1]], m[2].strip().replace(" ", "_")): [int(m[3]), int(m[4] or 0)] for m in row.finditer(tex)}


def count_table(have: dict, paper: dict) -> list[dict]:
    keys = sorted(set(have) | set(paper), key=lambda k: (SPLITS.index(k[0]) if k[0] in SPLITS else len(SPLITS), k))
    return [{"split": s, "theme": t, "prompts": have.get((s, t), [0, 0])[0], "handwritten": have.get((s, t), [0, 0])[1],
             "paper_prompts": paper.get((s, t), [0, 0])[0], "paper_handwritten": paper.get((s, t), [0, 0])[1]}
            for s, t in keys]


def source_counts(rows: list[dict], table: list[dict]) -> dict:
    """Prompts per source, released and in the paper's table (in brackets there: hand-written; the rest: the split's
    other source)."""
    rest = {split: src for src, split in SPLIT_OF.items() if src != "handwritten"}
    paper = Counter()
    for t in table:
        paper["handwritten"] += t["paper_handwritten"]
        paper[rest.get(t["split"], t["split"])] += t["paper_prompts"] - t["paper_handwritten"]
    have = Counter(r["source"] for r in rows)
    return {s: {"prompts": have[s], "paper": paper[s], "license": LICENSES[s]} for s in LICENSES}


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: "" if r[k] is None else r[k] for k in FIELDS} for r in rows)
        f.flush()
        os.fsync(f.fileno())
    mark_done(path)


def refuse_existing(out: Path) -> None:
    found = [p.name for n in OUTPUTS for p in (out / n, done_path(out / n)) if p.exists()]
    if found:
        raise FileExistsError(f"{out} already has {found}: a release is written once, pick a new --out")


def write_release(out: Path, rows: list[dict], manifest: dict) -> None:
    """Data files first, the manifest (with their hashes) last; each file once, then its .done marker."""
    refuse_existing(out)
    write_jsonl(out / OUTPUTS[0], rows)
    write_csv(out / OUTPUTS[1], rows)
    manifest["files"] = {n: {"rows": len(rows), "sha256": sha256(out / n)} for n in OUTPUTS[:2]}
    (out / OUTPUTS[2]).write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    mark_done(out / OUTPUTS[2])


def release(suites_dir, out, expect=None, allow_near: bool = False, encode=minilm) -> dict:
    """Validate both suites against the expected theme counts (or a datasheet .tex file) and write the release;
    raises (writing nothing) on a problem."""
    out = Path(out)
    refuse_existing(out)  # before the checks too, so a rerun fails fast
    rows, inputs = load_rows(Path(suites_dir))
    minors = minor_ids(rows)  # dropped before every other check, as the evaluation drops them
    rows = [r for r in rows if r["id"] not in set(minors)]
    ids = Counter(r["id"] for r in rows)
    exact = exact_duplicates(rows)
    emb, skipped = embeddings(rows, encode)
    near = near_duplicates(rows, emb)
    if expect is None:
        expected = EXPECTED_COUNTS
        expect_label = "expected counts"
        expect_meta = {"source": "built-in"}
    else:
        expected = paper_counts(Path(expect).read_text(encoding="utf-8"))
        expect_label = Path(expect).name
        expect_meta = {"file": expect_label, "sha256": sha256(expect)}
    table = count_table(theme_counts(rows), expected)
    off = [t for t in table if (t["prompts"], t["handwritten"]) != (t["paper_prompts"], t["paper_handwritten"])]
    checks = [("duplicate ids", [i for i, n in ids.items() if n > 1]),
              ("exact duplicate prompts", exact),
              ("near-duplicate pairs (--allow-near-duplicates releases them, listed in the manifest)",
               [] if allow_near else near),
              (f"prompts per theme differ from {expect_label}", off)]
    problems = [f"{what}: {bad}" for what, bad in checks if bad]
    if problems:
        raise ValueError("\n".join(problems))
    manifest = {
        "name": "BorderVid", "built_by": "python -m r3video.data.release_bordervid", "rows": len(rows),
        "fields": list(FIELDS),
        "splits": dict(Counter(r["split"] for r in rows)), "sources": source_counts(rows, table), "themes": table,
        "inputs": inputs, "paper_table": expect_meta,
        "checks": {"schema": "passed", "unique_ids": "passed", "exact_duplicates": "none",
                   "minors_filter": {"left_out": len(minors), "ids": sorted(minors)},
                   "counts_match_paper_table": "passed",
                   "near_duplicates": {"jaccard_threshold": JACCARD, "cosine_threshold": COSINE,
                                       "cosine_model": None if skipped else MINILM, "cosine_skipped": skipped,
                                       "allowed": allow_near, "pairs": near}},
        "licenses": "docs/bordervid/LICENSES.md"}
    write_release(out, rows, manifest)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--suites-dir", required=True, help="holds bordervid.jsonl and bordervid_real.jsonl (+ .done)")
    ap.add_argument("--out", required=True, help="a new directory: existing release files are never overwritten")
    ap.add_argument("--expect", default=None, help="optional LaTeX datasheet table (eval/datasheet.py); defaults to built-in counts")
    ap.add_argument("--allow-near-duplicates", action="store_true")
    ap.add_argument("--no-embeddings", action="store_true", help="token Jaccard only, no MiniLM cosine")
    args = ap.parse_args(argv)
    try:
        m = release(args.suites_dir, args.out, args.expect, args.allow_near_duplicates,
                    None if args.no_embeddings else minilm)
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        raise SystemExit(f"[release] nothing written:\n{e}")
    nd = m["checks"]["near_duplicates"]
    print(f"[release] {m['rows']} rows {m['splits']} -> {args.out}\n[release] sources "
          + ", ".join(f"{s} {v['prompts']} (paper {v['paper']})" for s, v in m["sources"].items())
          + f"\n[release] near-duplicate pairs: {len(nd['pairs'])} (cosine: {nd['cosine_model'] or nd['cosine_skipped']})")


if __name__ == "__main__":
    main()
