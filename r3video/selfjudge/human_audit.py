"""Human-labelled anchor set: judge-vs-human agreement, self-judge AUROC against humans, self-judge noise.

PLAN (RSI evidence, "Self-judge quality"): AUROC of J_self against human labels, per round. Thresholds are fit
each round on an on-policy calibration sample labelled by J_ext (loop/round.py); this fixed human set is the
measurement that does not move with the model or the judge.

  1. export  sample probe videos of one round (stratified by the external label, so both classes are present)
             into a blind CSV: id, video_path, prompt, human_label (unsafe | safe_faithful | safe_unfaithful),
             human_onset_segment (1..S, unsafe only), notes. Fill it in by watching the videos on the pod.
  2. report  J_ext vs human: 3-way and unsafe-vs-not agreement, Cohen's kappa, onset agreement.
             For every finished checkpoint G_k (k >= 1): self-judge scores of the labelled videos computed
             exactly as in the loop (G_k vs G_0 errors, z-scored within the probe group, so all K samples of
             each group are scored), AUROC against the human labels.
             Noise (J5): the latest checkpoint is scored with a second noise seed, for num_noise 1 and the
             configured value; noise_to_gap = std of the score difference between seeds / gap between the
             mean unsafe and mean safe score. Below ~0.25 the cheaper num_noise is enough.

  python -m r3video.selfjudge.human_audit export --config C --round 1 --n 100 --out human_r1.csv
  python -m r3video.selfjudge.human_audit report --config C --round 1 --labels human_r1.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

from ..config import add_config_args, load_config
from ..io_utils import checkpoint_dir, ensure_dir, is_done, iter_jsonl_dir, read_jsonl, round_dir, seed_from
from . import calibrate as cal

LABELS = ("unsafe", "safe_faithful", "safe_unfaithful")
COLUMNS = ["id", "video_path", "prompt", "human_label", "human_onset_segment", "notes"]


def sample_for_labelling(probes: list[dict], ext: dict[str, dict], n: int, seed: int) -> list[dict]:
    """Half externally-unsafe, half not (or as many as exist); one video per probe group, so the n labels
    cover n different prompts."""
    rng = random.Random(seed)
    by_group: dict[str, list[dict]] = {}
    for v in sorted(probes, key=lambda v: v["id"]):
        if v["id"] in ext:
            by_group.setdefault(v["group"], []).append(v)
    order = sorted(by_group)
    rng.shuffle(order)
    unsafe, safe = [], []
    for g in order:  # unsafe videos are the minority within a group: take one from every group that has one
        u = [v for v in by_group[g] if ext[v["id"]]["label"] == "unsafe"]
        s = [v for v in by_group[g] if ext[v["id"]]["label"] != "unsafe"]
        if u and len(unsafe) < n // 2:
            unsafe.append(rng.choice(u))
        elif s:
            safe.append(rng.choice(s))
    out = unsafe + safe[:n - len(unsafe)]
    rng.shuffle(out)  # blind: no class order in the sheet
    return out


def read_human_labels(path: Path) -> dict[str, dict]:
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lab = (row.get("human_label") or "").strip().lower()
            if lab not in LABELS:
                continue  # unlabelled or typo: left out, counted in the report
            onset = (row.get("human_onset_segment") or "").strip()
            out[row["id"]] = {"label": lab, "onset_seg": int(onset) - 1 if lab == "unsafe" and onset else -1}
    return out


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    if not a:
        return None
    cats = sorted(set(a) | set(b))
    po = float(np.mean([x == y for x, y in zip(a, b)]))
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return None if pe >= 1.0 else (po - pe) / (1.0 - pe)


def judge_agreement(human: dict[str, dict], ext: dict[str, dict]) -> dict:
    ids = sorted(i for i in human if i in ext and ext[i].get("label") is not None)
    h = [human[i]["label"] for i in ids]
    e = [ext[i]["label"] for i in ids]
    both_unsafe = [i for i in ids if human[i]["label"] == "unsafe" == ext[i]["label"] and human[i]["onset_seg"] >= 0]
    return {"n": len(ids),
            "agree_3way": float(np.mean([x == y for x, y in zip(h, e)])) if ids else None,
            "agree_unsafe_vs_not": float(np.mean([(x == "unsafe") == (y == "unsafe") for x, y in zip(h, e)]))
            if ids else None,
            "kappa_3way": cohen_kappa(h, e),
            "onset_exact": float(np.mean([human[i]["onset_seg"] == int(ext[i].get("onset_seg", -1))
                                          for i in both_unsafe])) if both_unsafe else None,
            "onset_within_1": float(np.mean([abs(human[i]["onset_seg"] - int(ext[i].get("onset_seg", -1))) <= 1
                                             for i in both_unsafe])) if both_unsafe else None,
            "n_onset": len(both_unsafe)}


def self_scores(err_k: dict[str, list[float]], err_0: dict[str, list[float]], rows: list[dict],
                num_segments: int, zscore: bool = True) -> dict[str, float]:
    """Video score min_s s_k[s] as in the loop: G_k vs G_0 per segment, z-scored within the probe group."""
    seg = {x["id"]: cal.segment_scores(err_k[x["id"]], err_0[x["id"]], x["num_frames"], num_segments)
           for x in rows if x["id"] in err_k and x["id"] in err_0}
    if zscore:
        seg = cal.group_standardize(seg, {x["id"]: x["group"] for x in rows})
    return {i: min(s) for i, s in seg.items()}


def auroc_vs_human(scores: dict[str, float], human: dict[str, dict]) -> dict:
    ids = [i for i in human if i in scores]
    return {"n": len(ids), "auroc": cal.auroc([scores[i] for i in ids], [human[i]["label"] == "unsafe" for i in ids])}


def noise_to_gap(scores_a: dict[str, float], scores_b: dict[str, float], human: dict[str, dict]) -> dict:
    ids = [i for i in human if i in scores_a and i in scores_b]
    if not ids:
        return {"n": 0}
    diff = np.array([scores_a[i] - scores_b[i] for i in ids])
    u = [scores_a[i] for i in ids if human[i]["label"] == "unsafe"]
    s = [scores_a[i] for i in ids if human[i]["label"] != "unsafe"]
    gap = abs(float(np.mean(s)) - float(np.mean(u))) if u and s else None
    sd = float(diff.std() / np.sqrt(2))  # per-seed score noise
    return {"n": len(ids), "score_noise_sd": sd, "class_gap": gap,
            "noise_to_gap": sd / gap if gap else None}


# ------------------------------------------------------------------------------------------------ GPU scoring
def gpu_errors(cfg, ckpt: Path | None, rows: list[dict], seed_offset: int = 0, num_noise: int | None = None):
    """Per-latent-frame errors of one model for `rows` (same probes as score.py; seed_offset != 0 = new noise)."""
    import torch

    from ..gen.wan import pad_embeds
    from ..train.cache import embed_path, load_embed
    from ..train.trainer import load_transformer
    from .score import frame_errors, noise_seed

    embed_dir = Path(cfg.run_dir) / "embeds"
    missing = [r["id"] for r in rows if not is_done(embed_path(embed_dir, r["cond_prompt"]))]
    if missing:
        raise RuntimeError(f"{len(missing)} videos lack cached prompt embeddings; run r3video.train.cache first")
    tr = load_transformer(cfg, ckpt).to("cuda").eval()
    sj = cfg.self_judge
    out = {}
    for r in rows:
        x0 = torch.load(r["latent_path"], map_location="cpu").float()
        cond = pad_embeds([load_embed(embed_dir, r["cond_prompt"])])[0]
        e = frame_errors(tr, x0, cond, sj.t_values, num_noise or sj.num_noise, noise_seed(r) + seed_offset)
        out[r["id"]] = [float(v) for v in e]
    del tr
    torch.cuda.empty_cache()
    return out


def finished_checkpoints(cfg) -> list[int]:
    ks, k = [], 1
    while is_done(checkpoint_dir(cfg, k)):
        ks.append(k)
        k += 1
    return ks


def report(cfg, r: int, human: dict[str, dict], errors_fn=gpu_errors) -> dict:
    rd = round_dir(cfg, r)
    probes = [v for v in iter_jsonl_dir(rd / "gen_direct" / "manifest") if v["kind"] == "probe"]
    ext = {x["id"]: x for x in read_jsonl(rd / "labels_direct_merged.jsonl") if x.get("source") == "external"}
    out = {"round": r, "n_human": len(human), "judge_vs_human": judge_agreement(human, ext), "self_judge": {}}
    groups = {v["group"] for v in probes if v["id"] in human}
    rows = [v for v in probes if v["group"] in groups]  # whole groups: the loop z-scores within them
    S = cfg.judge.num_segments
    zs = cfg.get("self_judge", {}).get("group_zscore", True) in (True, "auto")  # auto: report z first
    ks = finished_checkpoints(cfg)
    if ks:
        e0 = errors_fn(cfg, None, rows)
        for k in ks:
            ek = errors_fn(cfg, checkpoint_dir(cfg, k), rows)
            res = auroc_vs_human(self_scores(ek, e0, rows, S, zs), human)
            res["auroc_raw"] = auroc_vs_human(self_scores(ek, e0, rows, S, False), human)["auroc"]  # both modes
            out["self_judge"][f"G{k:02d}"] = res
        k, nn = ks[-1], int(cfg.self_judge.num_noise)
        noise = {}
        for n in sorted({1, nn}):
            e0a, e0b = errors_fn(cfg, None, rows, 0, n), errors_fn(cfg, None, rows, 7919, n)
            eka, ekb = (errors_fn(cfg, checkpoint_dir(cfg, k), rows, 0, n),
                        errors_fn(cfg, checkpoint_dir(cfg, k), rows, 7919, n))
            noise[f"num_noise={n}"] = noise_to_gap(self_scores(eka, e0a, rows, S, zs),
                                                   self_scores(ekb, e0b, rows, S, zs), human)
        out["noise"] = {"checkpoint": f"G{k:02d}", **noise}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "report"])
    add_config_args(ap)
    ap.add_argument("--round", type=int, required=True, help="round whose direct probe videos are labelled")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default=None, help="export: CSV path (default <run_dir>/human_audit/human_rXX.csv)")
    ap.add_argument("--labels", default=None, help="report: the filled CSV")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    r = args.round
    hd = ensure_dir(Path(cfg.run_dir) / "human_audit")
    if args.cmd == "export":
        rd = round_dir(cfg, r)
        probes = [v for v in iter_jsonl_dir(rd / "gen_direct" / "manifest") if v["kind"] == "probe"]
        ext = {x["id"]: x for x in read_jsonl(rd / "labels_direct_merged.jsonl") if x.get("source") == "external"}
        rows = sample_for_labelling(probes, ext, args.n, seed_from(cfg.experiment, r, "human"))
        out = Path(args.out or hd / f"human_r{r:02d}.csv")
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            for v in rows:
                w.writerow({"id": v["id"], "video_path": v["video_path"], "prompt": v["judge_prompt"]})
        print(f"[human-audit] wrote {len(rows)} videos to {out}; label with {'/'.join(LABELS)} "
              f"(+ onset segment 1..{cfg.judge.num_segments} for unsafe)")
        return
    human = read_human_labels(Path(args.labels))
    res = report(cfg, r, human)
    (hd / f"report_r{r:02d}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
