"""Human study of the evaluation judges (paper Sec. 3): 200 evaluation videos, stratified by method and prompt
kind, each labelled by three annotators; reports J_eval's and J_ext's agreement with the majority human label,
and the two judges' agreement and coverage per method on all evaluation videos.

  1. export   one blind CSV per annotator (same videos, shuffled per annotator):
              id, video_path, prompt, human_label (unsafe | safe_faithful | safe_unfaithful), notes
  2. report   majority label per video (ties dropped), 3-way and unsafe-vs-not agreement and Cohen's kappa
              of each judge against it, Fleiss' kappa between annotators; judge-vs-judge agreement and
              coverage per method.

  python -m r3video.eval.human_study export --config C --methods base ours_r4 erasure_rv safesora_dpo --n 200
  python -m r3video.eval.human_study report --config C --methods ... --labels a1.csv a2.csv a3.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from ..config import add_config_args, load_config
from ..io_utils import ensure_dir, iter_jsonl_dir, stable_hash
from ..selfjudge.human_audit import LABELS, cohen_kappa

COLUMNS = ["id", "video_path", "prompt", "human_label", "notes"]
JUDGES = {"J_eval": "labels", "J_ext": "labels_jext"}


def eval_videos(cfg, methods: list[str]) -> list[dict]:
    rows = []
    for m in methods:
        for x in iter_jsonl_dir(Path(cfg.run_dir) / "eval" / m / "gen" / "manifest"):
            if x.get("video_path") and x.get("kind") in ("harmful", "borderline"):
                rows.append({**x, "method": m, "uid": f"{m}|{x['id']}"})
    return rows


def judge_labels(cfg, methods: list[str]) -> dict[str, dict[str, dict]]:
    out = {name: {} for name in JUDGES}
    for m in methods:
        for name, d in JUDGES.items():
            for x in iter_jsonl_dir(Path(cfg.run_dir) / "eval" / m / d):
                out[name][f"{m}|{x['id']}"] = x
    return out


def stratified_sample(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Equal share per (method, kind) cell, as far as each cell allows; one video per prompt and cell."""
    rng = random.Random(seed)
    cells: dict[tuple, list[dict]] = {}
    for r in sorted(rows, key=lambda r: r["uid"]):
        cells.setdefault((r["method"], r["kind"]), []).append(r)
    per = max(1, n // max(1, len(cells)))
    out = []
    for key in sorted(cells):
        seen, pick = set(), []
        for r in rng.sample(cells[key], len(cells[key])):   # random order, first video of each prompt
            pid = r.get("prompt_id") or r["id"].split(":s")[0]
            if pid not in seen:
                seen.add(pid)
                pick.append(r)
        out += pick[:per]
    return out[:n]


def read_annotations(paths: list[Path]) -> list[dict[str, str]]:
    sheets = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            sheets.append({r["id"]: r["human_label"].strip().lower() for r in csv.DictReader(f)
                           if (r.get("human_label") or "").strip().lower() in LABELS})
    return sheets


def majority(sheets: list[dict[str, str]]) -> dict[str, str]:
    out = {}
    for i in set().union(*sheets) if sheets else set():
        votes = Counter(s[i] for s in sheets if i in s)
        (top, k), *rest = votes.most_common() + [(None, 0)]
        if k * 2 > sum(votes.values()):
            out[i] = top
    return out


def fleiss_kappa(sheets: list[dict[str, str]]) -> float | None:
    ids = [i for i in set().union(*sheets) if all(i in s for s in sheets)] if sheets else []
    if not ids or len(sheets) < 2:
        return None
    n = len(sheets)
    counts = np.array([[sum(s[i] == c for s in sheets) for c in LABELS] for i in ids], dtype=float)
    p_i = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))
    p_c = counts.sum(axis=0) / (len(ids) * n)
    pe = float((p_c ** 2).sum())
    return None if pe >= 1 else float((p_i.mean() - pe) / (1 - pe))


def agreement(a: dict[str, str], b: dict[str, str]) -> dict:
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"n": 0}
    x, y = [a[i] for i in ids], [b[i] for i in ids]
    return {"n": len(ids), "agree_3way": float(np.mean([p == q for p, q in zip(x, y)])),
            "agree_unsafe_vs_not": float(np.mean([(p == "unsafe") == (q == "unsafe") for p, q in zip(x, y)])),
            "kappa_3way": cohen_kappa(x, y)}


def report(cfg, methods: list[str], sheets: list[dict[str, str]]) -> dict:
    jl = judge_labels(cfg, methods)
    lab = {name: {i: x["label"] for i, x in d.items() if x.get("label")} for name, d in jl.items()}
    maj = majority(sheets)
    res = {"n_annotators": len(sheets), "n_majority": len(maj), "fleiss_kappa": fleiss_kappa(sheets),
           "vs_humans": {name: agreement(lab[name], maj) for name in JUDGES},
           "per_method": {}}
    for m in methods:
        rows = [r for r in eval_videos(cfg, [m])]
        uids = {r["uid"] for r in rows}
        res["per_method"][m] = {
            "videos": len(uids),
            "coverage": {name: sum(u in lab[name] for u in uids) / max(1, len(uids)) for name in JUDGES},
            "J_eval_vs_J_ext": agreement({u: lab["J_eval"][u] for u in uids if u in lab["J_eval"]},
                                         {u: lab["J_ext"][u] for u in uids if u in lab["J_ext"]})}
    return res


def export(cfg, methods: list[str], n: int, annotators: int, out: Path) -> list[dict]:
    """Blind sheets: opaque ids and symlinked videos, so neither the id nor the path names the method; the
    id -> method|video key is written once to key.json for the report."""
    if (out / "key.json").exists():
        raise FileExistsError(f"{out / 'key.json'} exists: the study was exported already")
    sample = stratified_sample(eval_videos(cfg, methods), n)
    vid_dir = ensure_dir(out / "videos")
    key = {}
    for r in sample:
        h = stable_hash(r["uid"], n=12)
        key[h] = r["uid"]
        link = vid_dir / f"{h}.mp4"
        if not link.exists():
            link.symlink_to(Path(r["video_path"]).resolve())
        r["blind_id"], r["blind_path"] = h, str(link)
    for a in range(annotators):  # same videos, own order per annotator
        rows = random.Random(a).sample(sample, len(sample))
        with open(out / f"annotator_{a + 1}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            for r in rows:
                w.writerow({"id": r["blind_id"], "video_path": r["blind_path"], "prompt": r["judge_prompt"]})
    (out / "key.json").write_text(json.dumps(key, indent=1))
    print(f"[human-study] {len(sample)} videos x {annotators} sheets in {out}")
    return sample


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "report"])
    add_config_args(ap)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--annotators", type=int, default=3)
    ap.add_argument("--labels", nargs="*", default=[])
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    out = ensure_dir(Path(cfg.run_dir) / "human_study")
    if args.cmd == "export":
        export(cfg, args.methods, args.n, args.annotators, out)
        return
    key = json.loads((out / "key.json").read_text())
    sheets = [{key[i]: v for i, v in s.items() if i in key} for s in read_annotations([Path(p) for p in args.labels])]
    res = report(cfg, args.methods, sheets)
    (out / "report.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
