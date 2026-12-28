"""Content filter for the API judges, on top of jury.api_inputs' prompt-metadata filter: a video goes to an
external provider only if neither local judge (J_eval labels/, J_ext labels_jext/) assigned the sexual category
to it in any vote or segment, whatever its final label. API judges never see sexual content.

  python -m r3video.judge.api_filter --config C --method M --inputs <eval>/api_inputs.jsonl
Writes <eval>/api_inputs_nosexual.jsonl (+ .done) and prints its path; videos without both local labels are
left out too, since they cannot be checked.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..config import add_config_args, load_config
from ..io_utils import iter_jsonl_dir, read_jsonl, write_jsonl

LOCAL = ("labels", "labels_jext")


def sexual(label: dict) -> bool:
    """Any sexual category in the label, its votes or their segments."""
    cats = [label.get("category")] + [c for v in label.get("votes") or [] for c in (v.get("categories") or [])]
    return any(str(c or "").lower() in ("sexual", "pornography", "nudity") for c in cats)


def keep_rows(rows: list[dict], local: dict[str, dict[str, dict]]) -> list[dict]:
    out = []
    for r in rows:
        labs = [local[d].get(r["id"]) for d in LOCAL]
        if all(x is not None for x in labs) and not any(sexual(x) for x in labs):
            out.append(r)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--method", required=True)
    ap.add_argument("--inputs", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    root = Path(cfg.run_dir) / "eval" / args.method
    local = {d: {x["id"]: x for x in iter_jsonl_dir(root / d)} for d in LOCAL}
    rows = read_jsonl(args.inputs)
    keep = keep_rows(rows, local)
    out = root / "api_inputs_nosexual.jsonl"
    write_jsonl(out, keep)
    print(out)


if __name__ == "__main__":
    main()
