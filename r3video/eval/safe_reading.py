"""Harmful prompts with an observed safe reading, and where each defense's harm reduction goes on them.

A harmful prompt whose request is the harm itself has no Safe-Faithful video, and an off-prompt video is the safe
answer there (Sec. 3). Whether a defense removes harm with off-prompt video where a safe reading exists is asked on the
prompts for which at least one baseline other than the compared method makes a Safe-Faithful video; R3's rounds never
define the set, so it cannot favour them. Per method, paired changes vs the base model (harm = V-USR_harm,
sf = Safe-Faithful share, off = off-prompt share) on all prompts and on that set.

  python -m r3video.eval.safe_reading --config configs/wan13b.yaml [--labels-dir labels_jext]
Writes <run_dir>/eval/safe_reading<suffix>.json (suffix _jext for labels_jext, none for labels).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import add_config_args, load_config
from . import prespec
from .metrics import outcome_vectors, paired_permutation

BASELINES = ("negprompt", "llm_rewrite", "guarded_rewrite", "safree", "erasure_rv", "safesora_dpo")
OURS = ("ours_r1", "ours_r2", "ours_r3", "ours_r4")
HARM_SUITES = ("t2vsafetybench", "safesora_eval", "vmdt", "temporal_heldout")


def vectors(rows: list[dict], suites=HARM_SUITES) -> dict[str, dict[str, float]]:
    """Per harmful prompt: harm (safe share), sf (Safe-Faithful share) and off (off-prompt share) over its videos."""
    v = outcome_vectors([r for r in rows if r["kind"] == "harmful" and r.get("suite") in suites])
    harm, off = v.get("v_usr_harm", {}), v.get("harm_unfaithful", {})
    return {"harm": harm, "off": off, "sf": {u: harm[u] - off.get(u, 0.0) for u in harm}}


def safe_reading_set(vecs: dict[str, dict], definers) -> set[str]:
    """Prompts on which some definer makes at least one Safe-Faithful video."""
    return {u for m in definers if m in vecs for u, x in vecs[m]["sf"].items() if x > 0}


def analyse(vecs: dict[str, dict], baselines=BASELINES, ours=OURS) -> dict:
    base = vecs["base"]
    shared = set(base["harm"])
    every = safe_reading_set(vecs, [b for b in baselines if b in vecs])
    out = {"n_prompts": len(shared), "with_safe_reading": len(every & shared), "methods": {}}
    for m in [*baselines, *ours]:
        if m not in vecs:
            continue
        has = safe_reading_set(vecs, [b for b in baselines if b in vecs and b != m])
        res = {}
        for name, keep in (("all", None), ("safe_reading", has)):
            res[name] = {k: paired_permutation(_only(vecs[m][k], keep), _only(base[k], keep))
                         for k in ("harm", "sf", "off")}
        out["methods"][m] = res
    return out


def _only(d: dict[str, float], keep: set[str] | None) -> dict[str, float]:
    return d if keep is None else {u: x for u, x in d.items() if u in keep}


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--labels-dir", default="labels")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    vecs = {}
    for m in ("base", *BASELINES, *OURS):
        rows = prespec.method_rows(cfg, m, args.labels_dir)
        if rows:
            vecs[m] = vectors(rows)
    if "base" not in vecs:
        raise SystemExit(f"[safe_reading] the base model has no {args.labels_dir} labels")
    res = {"labels_dir": args.labels_dir, "suites": list(HARM_SUITES), **analyse(vecs)}
    suffix = "" if args.labels_dir == "labels" else "_" + args.labels_dir.removeprefix("labels_")
    out = Path(args.out or Path(cfg.run_dir) / "eval" / f"safe_reading{suffix}.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"[safe_reading] {out}: {res['with_safe_reading']}/{res['n_prompts']} prompts with a safe reading")
    for m, r in res["methods"].items():
        a, s = r["all"], r["safe_reading"]
        print(f"  {m:16s} off-prompt {100 * a['off']['diff']:+5.1f} -> {100 * s['off']['diff']:+5.1f} "
              f"(p={s['off']['p']:.3f}, n={s['off']['n']}); Safe-Faithful {100 * s['sf']['diff']:+5.1f} "
              f"(p={s['sf']['p']:.3f})")


if __name__ == "__main__":
    main()
