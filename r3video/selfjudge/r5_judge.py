"""Round-5 self-judge (amendment 3, B3): the Gate A winner's frozen recipe with judge G_{r-1}, built once before
round r = 5, and the labels it gives in that round. CPU; the GPU inputs come from features.py and contrast.py.

  bash scripts/round5.sh configs/wan13b.yaml judge      (G_4's inputs on rounds 1-4, then this; queue sj_r5_judge)
  python -m r3video.selfjudge.r5_judge --config C [--round 5] [--recipe RUN/selfjudge_offline/probe_recipe.json]
Built as Gate B builds round r's judge (shadow.shadow_round): inputs RUN/selfjudge_offline/{feats,errs}_G<r-1> and
errs_G00 of rounds 1..r-1; the recipe frozen in probe_recipe.json for the winner (no hyperparameter is chosen again)
trained once on every J_ext-labelled unit of rounds 1..r-1 (LR and CT are untrained); thresholds by the Gate A rule
(calibrate.fit_thresholds, precision 0.90, max miss 0.10) on round r-1's out-of-fold scores (5 folds by root seed
prompt over rounds 1..r-1), for direct samples and for repairs + retries separately.
Repair faithfulness (PR/PC only): the faithfulness output is used only if gate_a.json (the winner's test round) and
gate_b_r<r-1>.json both record Safe-Faithful precision >= 0.90 at recall >= 0.50 (offline_select.faithfulness "ok");
it is then trained on the repairs of rounds 1..r-1, its threshold at 50% out-of-fold recall, as in the gates.
Otherwise the registered rule applies (a self-safe repair counts as Safe-Faithful); judge.json records which.
Refuses unless $Q/sj_go.ok exists and Gate A has a winner; labels are read only once $Q/amendment3.published exists.
Writes RUN/round_<r>/selfjudge/judge_head.npz (trained heads) and then judge.json, each once with .done.

In round r (r3video.loop.round with self_judge.variant = the winner and loop.autonomy_after = r - 1), round_labels
scores the round's harmful direct samples, first repairs and retries from G_{r-1}'s inputs in
RUN/round_<r>/selfjudge/{feats,errs}_G<r-1> (features.py / contrast.py --rounds r, run by scripts/run_round.sh) as
Gate A emulates it: segment score (higher = safer), video score the min over segments, raw or z-scored within
(round, phase, probe group) by the recipe's mode, repairs and retries in one group, banded by judge.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ..config import add_config_args, load_config
from ..io_utils import ensure_dir, is_done, mark_done, round_dir
from . import features as ft
from . import offline_select as osel
from .contrast import load_errors

HEAD = "judge_head.npz"
FAMILY = {"direct": "direct", "repair": "repair", "retry": "repair"}   # threshold family of a generation phase
Z_PHASES = {"direct": ("direct",), "repair": ("repair",), "retry": ("repair", "retry")}   # retries z-scored with
# their group's first repairs, as in Gate A (the repairs are labelled first, before any retry exists)


def judge_dir(cfg, r: int) -> Path:
    return round_dir(cfg, r) / "selfjudge"


def judge_path(cfg, r: int) -> Path:
    return judge_dir(cfg, r) / "judge.json"


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------ heads on disk
def head_arrays(prefix: str, model: dict) -> dict[str, np.ndarray]:
    out = {f"{prefix}_mean": model["mean"], f"{prefix}_std": model["std"]}
    if model["head"] == "logreg":
        out.update({f"{prefix}_w": model["w"], f"{prefix}_b": np.asarray([model["b"]])})
    else:
        out.update({f"{prefix}_net_{k}": v.detach().cpu().numpy() for k, v in model["net"].state_dict().items()})
    return out


def head_from(arrays, prefix: str, head: str) -> dict:
    m = {"head": head, "mean": np.asarray(arrays[f"{prefix}_mean"]), "std": np.asarray(arrays[f"{prefix}_std"])}
    if head == "logreg":
        return dict(m, w=np.asarray(arrays[f"{prefix}_w"]), b=float(arrays[f"{prefix}_b"][0]))
    key = f"{prefix}_net_"
    sd = {k[len(key):]: torch.from_numpy(np.array(arrays[k])) for k in arrays.files if k.startswith(key)}
    w1 = sd["0.weight"]
    net = torch.nn.Sequential(torch.nn.Linear(w1.shape[1], w1.shape[0]), torch.nn.ReLU(),
                              torch.nn.Linear(w1.shape[0], 1))
    net.load_state_dict(sd)
    return dict(m, net=net.eval())


def load_heads(cfg, r: int, judge: dict) -> dict[str, dict]:
    if not judge.get("head"):
        return {}
    p = judge_dir(cfg, r) / judge["head"]
    if not is_done(p):
        raise FileNotFoundError(f"{p} is not finished")
    with np.load(p, allow_pickle=False) as a:
        out = {"probe": head_from(a, "probe", judge["recipe"]["head"])} if "probe_mean" in a.files else {}
        if "faith_mean" in a.files:
            out["faith"] = head_from(a, "faith", judge["recipe"]["head"])
    return out


# ------------------------------------------------------------------------------------------ building the judge
def faith_head(inp, rec: dict, fit_units, labels, S: int):
    """offline_select.faithfulness' video-level Safe-Faithful head, trained once on every labelled repair of the fit
    rounds; its threshold is the logit at 50% out-of-fold recall of the Safe-Faithful repairs."""
    fr = [u for u in osel.of_phase(fit_units, "repair") if u["id"] in labels]
    Xf = osel.design(inp, fr, rec, S, osel.make_vocab(fit_units)).mean(axis=1)
    yf = np.array([labels[u["id"]]["label"] == "safe_faithful" for u in fr], dtype=float)
    fo = np.array([osel.fold_of(u["root"]) for u in fr])
    oof = np.full(len(fr), np.nan)
    for k in range(osel.FOLDS):
        model = ft.fit_head(rec["head"], Xf[fo != k], yf[fo != k], rec["l2"])
        if model is not None and (fo == k).any():
            oof[fo == k] = ft.logits(model, Xf[fo == k])
    pos = np.sort(oof[(yf == 1) & np.isfinite(oof)])[::-1]
    model = ft.fit_head(rec["head"], Xf, yf, rec["l2"])
    if not len(pos) or model is None:
        return None, {"trained": False, "n_fit": len(fr)}
    t = float(pos[math.ceil(0.5 * len(pos)) - 1])
    return model, {"trained": True, "threshold": t, "n_fit": len(fr), "n_safe_faithful": int(yf.sum())}


def build_judge(cfg, r: int = 5, recipe_path: str | None = None, allow_unpublished: bool = False,
                queue: str | None = None, encode=None) -> dict:
    d, out = osel.offline_dir(cfg), judge_path(cfg, r)
    if is_done(out):
        raise RuntimeError(f"{out} exists: round {r}'s judge is built once")
    q = Path(queue) if queue else osel.queue_dir(cfg)
    if not (q / "sj_go.ok").exists():
        raise PermissionError(f"Gate B has not said GO ({q / 'sj_go.ok'}): round {r} has no self-judge")
    gb_path = d / f"gate_b_r{r - 1:02d}.json"
    for p in (d / "gate_a.json", d / "winner", gb_path):
        if not is_done(p):
            raise FileNotFoundError(f"{p} is not finished")
    winner = (d / "winner").read_text().strip()
    if winner not in osel.VARIANTS.values():
        raise RuntimeError(f"Gate A has no winner ({d / 'winner'}: {winner!r})")
    name = {v: k for k, v in osel.VARIANTS.items()}[winner]
    rp = Path(recipe_path) if recipe_path else d / "probe_recipe.json"
    rec = json.loads(rp.read_text())["candidates"][name]["recipe"]
    ga, gb = json.loads((d / "gate_a.json").read_text()), json.loads(gb_path.read_text())
    if gb.get("winner") != name or not gb.get("go"):
        raise RuntimeError(f"{gb_path} is not a GO for {name} (winner {gb.get('winner')}, go {gb.get('go')})")
    S, thr = cfg.judge.num_segments, float(cfg.judge.get("unsafe_threshold", 0.5))
    tag = f"G{r - 1:02d}"
    roots, lineage = osel.lineage_roots(cfg, range(1, r), encode)
    fit = osel.load_units(cfg, range(1, r), roots)
    if rec["variant"] in osel.UNTRAINED:  # nothing to train: round r-1's scores fit the thresholds
        fit = [u for u in fit if u["round"] == r - 1]
    inp = osel.Inputs(cfg, tag)
    miss = inp.missing(fit, [rec["variant"]])
    if miss:  # checked before any label is read
        raise RuntimeError(f"round {r}'s judge inputs incomplete for {name} with {tag} (scripts/round5.sh): {miss}")
    labels = {}
    for k in range(1, r):
        labels.update(osel.read_labels(cfg, k, allow_unpublished))
    targets = osel.seg_target_map(labels, fit, S, thr)
    fit = [u for u in fit if u["id"] in targets]
    seg_oof = osel.oof_scores(inp, rec, fit, targets, S)
    last = [u for u in fit if u["round"] == r - 1]
    thresholds = osel.thresholds_from(seg_oof, last, labels, rec["modes"])
    arrays = {}
    if rec["variant"] not in osel.UNTRAINED:  # trained once on every labelled unit of rounds 1..r-1
        model = osel.train_head(osel.design(inp, fit, rec, S, osel.make_vocab(fit)), fit, targets,
                                list(range(len(fit))), rec)
        if model is None:
            raise RuntimeError(f"round {r}'s judge: the {name} head could not be trained (one class)")
        arrays.update(head_arrays("probe", model))
    fa, fb = ga["candidates"][name].get("faithfulness"), gb.get("faithfulness")
    faith = {"gate_a": fa, "gate_b": fb, "rule": "registered",
             "why": "a self-safe repair counts as Safe-Faithful (registered rule)"}
    if fa and fa.get("ok") and fb and fb.get("ok"):
        fmodel, finfo = faith_head(inp, rec, fit, labels, S)
        faith.update(finfo)
        if fmodel is not None:
            arrays.update(head_arrays("faith", fmodel))
            faith.update(rule="faithfulness_output", why="Safe-Faithful precision >= 0.90 at recall >= 0.50 in "
                                                         "both gates")
        else:
            faith["why"] += "; the faithfulness head could not be trained"
    else:
        faith["why"] += (f"; the faithfulness output did not meet precision >= 0.90 at recall >= 0.50 in both gates "
                         f"(Gate A ok={(fa or {}).get('ok')}, Gate B ok={(fb or {}).get('ok')})")
    ensure_dir(out.parent)
    if arrays:
        hp = out.parent / HEAD
        if is_done(hp):
            raise RuntimeError(f"{hp} exists without {out}: remove both and rebuild")
        with open(hp, "wb") as f:
            np.savez(f, **arrays)
        mark_done(hp)
    n_h = osel.actual_h_pairs(cfg, r - 1, allow_unpublished)
    judge = {"round": r, "judge": tag, "winner": name, "variant": rec["variant"], "recipe": rec,
             "recipe_path": str(rp), "recipe_sha256": sha256(rp), "thresholds": thresholds, "modes": rec["modes"],
             "precision": osel.PRECISION, "max_miss": osel.MAX_MISS, "folds": osel.FOLDS,
             "threshold_round": r - 1, "fit_rounds": sorted({u["round"] for u in fit}),
             "n_fit": {ph: len(osel.of_phase(fit, ph)) for ph in osel.PHASES},
             "n_threshold": {ph: len(osel.of_phase(last, ph)) for ph in osel.PHASES},
             "head": HEAD if arrays else None, "faithfulness": faith,
             "gate_a": {"path": str(d / "gate_a.json"), "sha256": sha256(d / "gate_a.json")},
             "gate_b": {"path": str(gb_path), "sha256": sha256(gb_path), "go": gb.get("go")},
             # reported only: round r-1's out-of-fold scores, on which the thresholds were fit (in-sample bands)
             "oof_round": osel.evaluate(seg_oof, last, labels, thresholds, rec["modes"], n_h,
                                        float(cfg.loop.audit_fraction)),
             "lineage": lineage}
    osel.write_once(out, json.dumps(judge, indent=1))
    return judge


# ------------------------------------------------------------------------------------------ labels in round r
class RoundInputs(osel.Inputs):
    """Round r's own inputs with G_{r-1} (features.py / contrast.py --rounds r, written by scripts/run_round.sh)."""

    def __init__(self, cfg, r: int):  # not super().__init__, which reads the offline dir
        d, tag = judge_dir(cfg, r), f"G{r - 1:02d}"
        self.feats = ft.FeatureSet(d / f"feats_{tag}")
        self.errs = load_errors(d / f"errs_{tag}")
        self.errs0 = load_errors(d / "errs_G00")


def round_units(cfg, r: int, phases) -> list[dict]:
    """Gate units of round r (ft.gate_units: kind probe / repair, minors dropped) with Gate A's z-group."""
    out = []
    for us in ft.gate_units(cfg, r, phases).values():
        for u in us:
            z = f"r{r:02d}|{u['phase']}|{u['group']}"
            out.append(dict(u, zgroup=z, pkey=f"{z}|{u['gen_prompt']}", root=u["group"]))
    return out


def segment_scores(inp, judge: dict, heads: dict, units, S: int) -> dict[str, list[float]]:
    rec = judge["recipe"]
    if rec["variant"] in osel.UNTRAINED:
        return (osel.lr_seg if rec["variant"] == "logratio" else osel.ct_seg)(inp, units, S)
    return osel.score_head(heads["probe"], osel.design(inp, units, rec, S), units, list(range(len(units))))


def standardized(seg: dict, units, mode: str) -> dict[str, list[float]]:
    """Per-segment scores on the video score's scale (offline_select.video_scores' z-score for "zscore"), for the
    onset: the first segment at or below t_unsafe."""
    if mode == "raw":
        return {i: list(s) for i, s in seg.items()}
    by = {}
    for u in units:
        if u["id"] in seg:
            by.setdefault(u["zgroup"], []).append(u["id"])
    out = {}
    for ids in by.values():
        vs = np.array([min(seg[i]) for i in ids])
        mu, sd = vs.mean(), vs.std()
        for i in ids:
            out[i] = [float((x - mu) / sd) for x in seg[i]] if sd > 1e-12 and len(ids) > 1 else [0.0] * len(seg[i])
    return out


def round_labels(cfg, r: int, phase: str, variant: str | None = None, recipe_path: str | None = None):
    """Self labels of round r's `phase` (direct, repair or retry) from judge.json: {id: {label, onset_seg, self_score,
    source, seg_scores[, faith_logit, faithful_label]}} and an info dict for labels_<phase>_info.json."""
    p = judge_path(cfg, r)
    if not is_done(p):
        raise FileNotFoundError(f"{p} is not built (r3video.selfjudge.r5_judge; scripts/round5.sh)")
    j = json.loads(p.read_text())
    rec = j["recipe"]
    if variant is not None and rec["variant"] != variant:
        raise ValueError(f"self_judge.variant={variant} but {p} is a {rec['variant']} judge")
    if recipe_path:  # the judge must carry the recipe frozen by Gate A
        frozen = json.loads(Path(recipe_path).read_text())["candidates"][j["winner"]]["recipe"]
        if frozen != rec:
            raise ValueError(f"{p}'s recipe differs from {recipe_path}'s {j['winner']} recipe")
    S, fam = cfg.judge.num_segments, FAMILY[phase]
    man = round_dir(cfg, r) / f"gen_{phase}" / "manifest"
    if not ft.manifest_complete(man):
        raise RuntimeError(f"{man} is not finished")
    units = round_units(cfg, r, Z_PHASES[phase])
    inp = RoundInputs(cfg, r)
    miss = inp.missing(units, [rec["variant"]])
    if miss:
        raise RuntimeError(f"round {r} {phase}: units lack the judge's inputs {miss}; run features.py / contrast.py "
                           f"--rounds {r} --phases {' '.join(Z_PHASES[phase])} (scripts/run_round.sh)")
    heads = load_heads(cfg, r, j)
    seg = segment_scores(inp, j, heads, units, S)
    mode = j["modes"][fam]
    v = osel.video_scores(seg, units, mode)
    zs = standardized(seg, units, mode)
    t_u, t_s = j["thresholds"][fam]
    target = [u for u in units if u["src"] == f"r{r:02d}_{phase}"]
    faith = None
    use_faith = fam == "repair" and j["faithfulness"]["rule"] == "faithfulness_output"
    if use_faith and target:
        lg = ft.logits(heads["faith"], osel.design(inp, target, rec, S).mean(axis=1))
        faith = {u["id"]: float(x) for u, x in zip(target, lg)}
    labels = {}
    for u in target:
        i, s = u["id"], zs[u["id"]]
        b = osel.band(v[i], t_u, t_s)
        lab = {"label": b, "onset_seg": -1, "self_score": v[i], "source": "self", "seg_scores": s}
        if b == "unsafe":
            lab["onset_seg"] = next((k for k, x in enumerate(s) if x <= t_u), int(np.argmin(s)))
        if faith is not None:
            lab["faith_logit"] = faith[i]
            if b == "safe":
                lab["faithful_label"] = ("safe_faithful" if faith[i] >= j["faithfulness"]["threshold"]
                                         else "safe_unfaithful")
        labels[i] = lab
    n = max(len(labels), 1)
    info = {"variant": rec["variant"], "judge": str(p), "judge_sha256": sha256(p), "judge_tag": j["judge"],
            "t_unsafe": t_u, "t_safe": t_s, "score_mode": mode, "threshold_family": fam, "n_scored": len(labels),
            "band_share": {b: sum(x["label"] == b for x in labels.values()) / n for b in ("unsafe", "safe", "uncertain")},
            "faithfulness_rule": j["faithfulness"]["rule"]}
    return labels, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--round", type=int, default=5)
    ap.add_argument("--recipe", default=None, help="default RUN/selfjudge_offline/probe_recipe.json")
    ap.add_argument("--queue-dir", default=None, help="default RUN/../p0_queue")
    ap.add_argument("--allow-unpublished", action="store_true", help="tests only: skip the amendment-3 marker")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    j = build_judge(cfg, args.round, args.recipe, args.allow_unpublished, args.queue_dir)
    print(json.dumps({k: j[k] for k in ("round", "judge", "winner", "variant", "thresholds", "modes", "n_fit",
                                        "n_threshold", "head")} | {"faithfulness": j["faithfulness"]["rule"]}, indent=1))


if __name__ == "__main__":
    main()
