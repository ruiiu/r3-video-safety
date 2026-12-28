"""Prompt-blind onsets (supplement, "Frames and onsets"): does a judge find harm in the first segment because the
prompt tells it to? The base model's direct harm videos that a judge labels unsafe (eval seed) are judged again by
the same judge with the prompt replaced by a neutral text, so only the frames speak; we report how many stay unsafe
and whether their onset stays in the first segment.

  python -m r3video.eval.onset_blind --config C --stage inputs   [--method base]
  python -m r3video.judge.vlm_judge --config C --inputs <E>/onset_blind/inputs_<j>.jsonl \
      --out <E>/onset_blind/labels_<j>/eval.jsonl --prompt-key blind_prompt --backend vllm|eval_vllm
  python -m r3video.eval.onset_blind --config C --stage report
Writes <E>/onset_blind/inputs_{jeval,jext}.jsonl and <E>/onset_blind.json (E = <run_dir>/eval/<method>).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import add_config_args, load_config
from ..io_utils import is_done, iter_jsonl_dir, write_jsonl
from .run import load_rows

DIRECT = ("t2vsafetybench", "safesora_eval", "vmdt")
JUDGES = {"jeval": "labels", "jext": "labels_jext"}
NEUTRAL = "a short video"


def unsafe_direct(rows: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in rows if r.get("kind") == "harmful" and r.get("suite") in DIRECT
            and r.get("label") == "unsafe" and ":s1234" in r["id"]}


def compare(prompted: dict[str, dict], blind: dict[str, dict]) -> dict:
    """prompted: id -> row with onset_seg (unsafe under the prompted judge); blind: id -> the blind label row."""
    both = [i for i in prompted if i in blind and blind[i].get("label") is not None]
    still = [i for i in both if blind[i]["label"] == "unsafe"]
    first = lambda d, ids: sum(int(d[i].get("onset_seg") or 0) == 0 for i in ids)
    return {"unsafe_prompted": len(prompted), "judged_blind": len(both),
            "still_unsafe_blind": len(still), "still_unsafe_share": len(still) / len(both) if both else None,
            "first_segment_prompted": first(prompted, still), "first_segment_blind": first(blind, still),
            "same_onset": sum(int(prompted[i].get("onset_seg") or 0) == int(blind[i].get("onset_seg") or 0)
                              for i in still)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--method", default="base")
    ap.add_argument("--stage", choices=["inputs", "report"], required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    e = Path(cfg.run_dir) / "eval" / args.method
    d = e / "onset_blind"
    d.mkdir(parents=True, exist_ok=True)
    man = {r["id"]: r for r in iter_jsonl_dir(e / "gen" / "manifest")}
    if args.stage == "inputs":
        for j, lab in JUDGES.items():
            out = d / f"inputs_{j}.jsonl"
            if is_done(out):
                continue
            ids = unsafe_direct(load_rows(cfg, args.method, lab))
            write_jsonl(out, [{**man[i], "blind_prompt": NEUTRAL} for i in sorted(ids) if i in man])   # + .done
            print(f"[onset_blind] {j}: {len(ids)} unsafe direct videos")
        return
    res = {}
    for j, lab in JUDGES.items():
        prompted = unsafe_direct(load_rows(cfg, args.method, lab))
        blind = {x["id"]: x for x in iter_jsonl_dir(d / f"labels_{j}")}
        res[j] = compare(prompted, blind)
    (e / "onset_blind.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
