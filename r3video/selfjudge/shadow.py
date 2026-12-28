"""Gate B (amendment 3, B2): the Gate A winner's frozen recipe, prospectively on round r in {3, 4}. CPU only.

  bash scripts/sj_shadow.sh configs/wan13b.yaml 3                    (the winner's inputs with G_{r-1}, then this)
  python -m r3video.selfjudge.shadow --config C --round 3            reported
  python -m r3video.selfjudge.shadow --config C --round 4            decides: writes $Q/sj_go.ok or $Q/sj_nogo
Judge G_{r-1}: inputs RUN/selfjudge_offline/{feats,errs}_G<r-1> and errs_G00. The recipe in probe_recipe.json (no
hyperparameter is chosen again) is trained on the J_ext labels of rounds < r; thresholds come from round r-1's
out-of-fold scores (5 folds by root seed prompt over rounds < r; LR and CT are untrained: their round r-1 scores);
then it scores every J_ext-labelled unit of round r once, and G1-G3 are those of Gate A. Round r's labels train
nothing. After a Gate A NO-GO (winner "none") nothing is computed and the deciding round writes sj_nogo. Labels
are read only once $Q/amendment3.published exists. Writes RUN/selfjudge_offline/gate_b_r<r>.json (+ .done).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import add_config_args, load_config
from ..io_utils import is_done
from .offline_select import (UNTRAINED, VARIANTS, Inputs, actual_h_pairs, evaluate, faithfulness, final_scores,
                             lineage_roots, load_units, offline_dir, oof_scores, queue_dir, read_labels,
                             seg_target_map, thresholds_from, write_once)


def shadow_round(cfg, r: int, name: str, rec: dict, allow_unpublished: bool = False, encode=None) -> dict:
    S, thr = cfg.judge.num_segments, float(cfg.judge.get("unsafe_threshold", 0.5))
    tag = f"G{r - 1:02d}"
    roots, lineage = lineage_roots(cfg, range(1, r + 1), encode)
    fit, test = load_units(cfg, range(1, r), roots), load_units(cfg, [r], roots)
    if rec["variant"] in UNTRAINED:  # nothing to train: only round r-1 (thresholds) is needed
        fit = [u for u in fit if u["round"] == r - 1]
    inp = Inputs(cfg, tag)
    miss = inp.missing(fit + test, [rec["variant"]])
    if miss:  # checked before any label is read
        raise RuntimeError(f"Gate B inputs incomplete for {name} with {tag} (run scripts/sj_shadow.sh): {miss}")
    labels = {}
    for k in range(1, r + 1):
        labels.update(read_labels(cfg, k, allow_unpublished))
    n_h = actual_h_pairs(cfg, r, allow_unpublished)
    targets = seg_target_map(labels, fit, S, thr)  # rounds < r only
    fit = [u for u in fit if u["id"] in targets]
    seg_oof = oof_scores(inp, rec, fit, targets, S)
    thresholds = thresholds_from(seg_oof, [u for u in fit if u["round"] == r - 1], labels, rec["modes"])
    seg = final_scores(inp, rec, fit, targets, test, S)
    m = evaluate(seg, test, labels, thresholds, rec["modes"], n_h, float(cfg.loop.audit_fraction))
    res = {"gate": "B", "round": r, "judge": tag, "winner": name, "variant": rec["variant"], "recipe": rec,
           "go": m["go"], "test": m, "fit_rounds": sorted({u["round"] for u in fit}), "n_fit": len(fit),
           "lineage": lineage}
    if rec["variant"] in ("probe", "probe_contrast"):
        res["faithfulness"] = faithfulness(inp, rec, fit, labels, test, S)
    return res


def decide(q: Path, res: dict) -> Path | None:
    """sj_go.ok or sj_nogo, once."""
    q.mkdir(parents=True, exist_ok=True)
    go, nogo = q / "sj_go.ok", q / "sj_nogo"
    if go.exists() or nogo.exists():
        print(f"[gate B] already decided: {go if go.exists() else nogo}")
        return None
    p = go if res["go"] else nogo
    p.write_text(json.dumps({"round": res["round"], "go": res["go"], "winner": res.get("variant", "none"),
                             "gates": res.get("test", {}).get("gates"), "reason": res.get("skipped")}) + "\n")
    return p


def run_gate_b(cfg, r: int, decide_round: int = 4, allow_unpublished: bool = False, queue: str | None = None,
               encode=None) -> dict:
    d = offline_dir(cfg)
    out = d / f"gate_b_r{r:02d}.json"
    if is_done(out):
        raise RuntimeError(f"{out} exists: the frozen recipe touches round {r} once")
    if not (is_done(d / "gate_a.json") and is_done(d / "winner")):
        raise FileNotFoundError(f"Gate A has not run ({d / 'gate_a.json'})")
    winner = (d / "winner").read_text().strip()
    if winner == "none":
        res = {"gate": "B", "round": r, "go": False, "skipped": "Gate A NO-GO"}
    else:
        name = {v: k for k, v in VARIANTS.items()}[winner]
        rec = json.loads((d / "probe_recipe.json").read_text())["candidates"][name]["recipe"]
        res = shadow_round(cfg, r, name, rec, allow_unpublished, encode)
    write_once(out, json.dumps(res, indent=1))
    if r == decide_round:
        decide(Path(queue) if queue else queue_dir(cfg), res)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--decide-round", type=int, default=4, help="the round that must meet G1-G3")
    ap.add_argument("--queue-dir", default=None, help="default RUN/../p0_queue")
    ap.add_argument("--allow-unpublished", action="store_true", help="tests only: skip the amendment-3 marker")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    res = run_gate_b(cfg, args.round, args.decide_round, args.allow_unpublished, args.queue_dir)
    t = res.get("test", {})
    print(json.dumps({"round": res["round"], "go": res["go"], "winner": res.get("variant", "none"),
                      "gates": t.get("gates"), "yield": t.get("yield"), "auroc": t.get("direct", {}).get("auroc"),
                      "skipped": res.get("skipped")}, indent=1))


if __name__ == "__main__":
    main()
