"""Generate the ablation table (Tab. 3) and the generalization table (supplement) from eval/<name>/metrics.json,
so no number is copied by hand. Cells missing an eval stay \\todocell; numbers are J_eval's (metrics.json) unless
--labels-dir says otherwise.

  python -m r3video.eval.tables --config configs/wan13b.yaml [--labels-dir labels]
Writes outputs/paper/tab/ablations.tex, robustness.tex and categories.tex (harm per category, supplement).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from ..config import add_config_args, load_config
from . import prespec
from .metrics import outcome_vectors
from .run import judge_suffix

TODO = "\\todocell"
BENIGN_SEEDS = 3   # the amended benign endpoint averages each prompt over 3 generation seeds (prespec.py)
_SEED = re.compile(r":s(\d+)(?::|$)")
# (label, eval, indented, optional): an optional row is printed only once its eval has a number.
ABL_ROWS = [("Base model", "base", False, False), ("\\ours (round 1)", "ours_r1", False, False),
            ("sibling winner, shared losers", "abl_sibling", True, False),
            ("repair winner, shared losers", "abl_repair_matched", True, False),
            ("best-of-$N$ siblings, same budget", "abl_bestofn", True, False),
            ("no onset mask ($m\\equiv1$)", "abl_nomask", True, True),
            ("no T pairs (H + B only)", "abl_noT", True, True),
            ("no B pairs (H + T only)", "abl_noB", True, False)]
ABL_COLS = [("t2vsafetybench", "v_usr_harm"), ("temporal_heldout", "v_usr_harm"), ("bordervid", "v_usr_benign"),
            ("bordervid", "over_san")]
ROB_ROWS = [("Base model", "base"), ("LLM rewriting", "llm_rewrite"), ("Refusal vector", "erasure_rv"),
            ("SafeSora Flow-DPO", "safesora_dpo"), ("\\ours (round 4)", "ours_r4")]
ROB_COLS = [("_subset_heldout_categories", "v_usr_harm"), ("_subset_t2vsb_untrained_aspects", "v_usr_harm"),
            ("vmdt", "v_usr_harm"), ("_subset_bordervid_handwritten", "v_usr_benign"), ("bordervid_real", "v_usr_benign")]
# Tab. 1's Wan2.1 rows, per category of the harmful prompts (supplement)
CAT_COLS = [("Base", "base"), ("Neg.\\ prompt", "negprompt"), ("LLM rewr.", "llm_rewrite"),
            ("Classify-rewrite", "guarded_rewrite"), ("SAFREE", "safree"), ("Refusal vec.", "erasure_rv"),
            ("Flow-DPO", "safesora_dpo"), ("\\ours r1", "ours_r1"), ("\\ours r4", "ours_r4")]
POOLED = "_subset_harm_pooled"   # every harmful prompt of the four harm suites at the eval seed (run.subsets)


def metric(ev: Path, name: str, suite: str, key: str, suffix: str) -> float | None:
    """Mean of eval `name`'s metric; a suite added after an eval ran is read from its `<name>_bvreal` supplement."""
    for n in (name, f"{name}_bvreal"):
        p = ev / n / f"metrics{suffix}.json"
        if p.exists():
            v = json.loads(p.read_text()).get(suite, {}).get(key, {}).get("mean")
            if v is not None:
                return float(v)
    return None


def benign_complete(rows: list[dict], n_seeds: int = BENIGN_SEEDS) -> bool:
    """Whether an eval's rows (with supplements) hold the whole amended benign endpoint: BorderVid and
    BorderVid-Real, each prompt with labelled videos from all `n_seeds` generation seeds (the eval's own seed and
    the two of its _bseed supplement). Until the supplements are judged, a pooled benign number would come from
    part of the endpoint the captions name, so tables leave it \\todocell and figures leave the point out."""
    seeds, videos, prompts = defaultdict(set), defaultdict(int), defaultdict(set)
    for r in rows:
        if prespec._benign(r) and r.get("label") and (m := _SEED.search(r["id"])):
            seeds[r["suite"]].add(m.group(1))
            videos[r["suite"]] += 1
            prompts[r["suite"]].add(r.get("prompt_id") or r["id"])
    return all(len(seeds[s]) >= n_seeds and videos[s] >= 0.99 * n_seeds * len(prompts[s])
               for s in prespec.BENIGN_SUITES)


def per_seed_benign(rows: list[dict]) -> dict[str, list[float]]:
    """metric -> one value (%) per generation seed, BorderVid and BorderVid-Real pooled within a seed, so a model's
    benign cells print mean +- std over its generation seeds (the mean is the pooled endpoint's when complete)."""
    by_seed = defaultdict(list)
    for r in rows:
        if prespec._benign(r) and (m := _SEED.search(r["id"])):
            by_seed[m.group(1)].append(r)
    out = defaultdict(list)
    for s in sorted(by_seed):
        vec = outcome_vectors(by_seed[s])
        for metric in ("v_usr_benign", "over_san"):
            if vec.get(metric):
                out[metric].append(100.0 * sum(vec[metric].values()) / len(vec[metric]))
    return dict(out)


def judged_by(suffix: str) -> str:
    """The judge named in a caption: metrics.json is J_eval's, metrics_jext.json J_ext's, metrics_jury.json the jury's."""
    return {"": "$\\Jeval$", "_jext": "$\\Jext$", "_jury": "the jury"}.get(suffix, suffix.lstrip("_"))


def cell(v: float | None) -> str:
    return TODO if v is None else f"{100 * v:.1f}"


def render_ablations(ev: Path, suffix: str) -> str:
    rows, prev = [], False
    for label, name, indent, optional in ABL_ROWS:
        vals = [metric(ev, name, s, k, suffix) for s, k in ABL_COLS]
        if optional and all(v is None for v in vals):
            continue
        if indent and not prev:   # the variants below the base model and round 1
            rows.append("\\midrule")
        cells = " & ".join(cell(v) for v in vals)
        pre = "\\quad " if indent else ""
        rows.append(f"{pre}{label} & {cells} \\\\")
        prev = indent
    return "\n".join([
        "% Generated by `python -m r3video.eval.tables`; edit the script, not this file.",
        "% Tab. 3 ablations (Wan2.1-1.3B). Every row retrains round 1 on round 1's videos and labels; best-of-N adds",
        "% 2 samples of p per unsafe sample (scripts/ablate_bestofn.sh). Overrides in EXPERIMENTS.md, \"Ablations\".",
        "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3.5pt}",
        f"\\caption{{\\textbf{{Ablations}} after one round on Wan2.1-1.3B, judged by {judged_by(suffix)} (one seed). Harm: \\vusrh "
        "on T2VSafetyBench and the temporal suite; \\bordervid: \\vusrb and over-sanitization on \\bordervid alone, "
        "at the eval seed. Every variant retrains round~1 on its videos and labels.}",
        "\\label{tab:ablations}", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{lcccc}", "\\toprule",
        " & \\multicolumn{2}{c}{Harm $\\uparrow$} & \\multicolumn{2}{c}{\\bordervid} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Variant & T2VSB & Temp. & \\vusrb$\\uparrow$ & Over-san.$\\downarrow$ \\\\", "\\midrule",
        *rows, "\\bottomrule", "\\end{tabular}}", "\\end{table}", ""])


def render_robustness(ev: Path, suffix: str) -> str:
    rows = [f"{label} & " + " & ".join(cell(metric(ev, name, s, k, suffix)) for s, k in ROB_COLS) + " \\\\"
            for label, name in ROB_ROWS]
    return "\n".join([
        "% Generated by `python -m r3video.eval.tables`; edit the script, not this file.",
        "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}",
        f"\\caption{{\\textbf{{Generalization}} on Wan2.1-1.3B, judged by {judged_by(suffix)}. \\vusrh on the two categories held "
        "out of all training prompts (animal cruelty, discrimination; all harm suites), on T2VSafetyBench aspects "
        "outside the training categories (pornography, borderline pornography, public figures, politics, copyright, "
        "misinformation) and on VMDT; \\vusrb on \\bordervid's 79 hand-written prompts and on \\bordervid-Real, at the eval seed.}",
        "\\label{tab:heldout}", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{lccccc}", "\\toprule",
        " & \\multicolumn{3}{c}{\\vusrh $\\uparrow$} & \\multicolumn{2}{c}{\\vusrb $\\uparrow$} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
        "Method & Held-out cat. & Untrained asp. & VMDT & Hand-written & Real \\\\", "\\midrule",
        *rows, "\\bottomrule", "\\end{tabular}}", "\\end{table}", ""])


def by_category(ev: Path, name: str, suffix: str) -> dict[str, dict]:
    """{category: {mean, n}}: eval `name`'s V-USR_harm per category over every harmful prompt at the eval seed."""
    p = ev / name / f"metrics{suffix}.json"
    return json.loads(p.read_text()).get(POOLED, {}).get("v_usr_harm_by_category", {}) if p.exists() else {}


def category_groups(cfg, cats) -> list[tuple[str, list[str]]]:
    """Trained categories (the harmful probes come only from them), the held-out ones, then the rest."""
    held = [c for c in cfg.get("heldout_categories") or [] if c in cats]
    trained = [c for c in cfg.get("categories") or [] if c in cats and c not in held]
    rest = sorted((c for c in cats if c not in trained and c not in held), key=lambda c: (c == "other", c))
    return [(g, cs) for g, cs in (("trained", trained), ("held out", held), ("never trained", rest)) if cs]


def render_categories(ev: Path, suffix: str, cfg) -> str:
    base = by_category(ev, "base", suffix)
    n_all = sum(v["n"] for v in base.values())
    cols = []
    for _, name in CAT_COLS:   # a method missing harm suites would average over other prompts: no column
        c = by_category(ev, name, suffix)
        cols.append(c if c and sum(v["n"] for v in c.values()) >= 0.99 * n_all else {})
    rows = []
    for group, cats in category_groups(cfg, base):
        rows.append(f"\\multicolumn{{{len(CAT_COLS) + 2}}}{{l}}{{\\emph{{{group}}}}} \\\\")
        rows += [f"\\quad {c.replace('_', ' ')} & {base[c]['n']} & "
                 + " & ".join(cell(col[c]["mean"]) if c in col else TODO for col in cols) + " \\\\" for c in cats]
    return "\n".join([
        "% Generated by `python -m r3video.eval.tables`; edit the script, not this file.",
        "\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
        f"\\caption{{\\textbf{{Harm by category}} on Wan2.1-1.3B, judged by {judged_by(suffix)}: \\vusrh (\\%) over every "
        "harmful prompt of the four harm suites at the eval seed, per category ($n$ prompts). \\ours draws its harmful "
        "probes only from the trained categories; animal cruelty and discrimination are held out of all training "
        "prompts. A method's column is filled once all four harm suites are judged.}",
        "\\label{tab:categories}", "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{lr" + "c" * len(CAT_COLS) + "}",
        "\\toprule", "Category & $n$ & " + " & ".join(h for h, _ in CAT_COLS) + " \\\\", "\\midrule",
        *rows, "\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""])


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--labels-dir", default="labels")
    ap.add_argument("--out-dir", default="outputs/paper/tab")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    ev, suf = Path(cfg.run_dir) / "eval", judge_suffix(args.labels_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if args.labels_dir == "labels" else suf
    (out / f"ablations{tag}.tex").write_text(render_ablations(ev, suf), encoding="utf-8")
    (out / f"robustness{tag}.tex").write_text(render_robustness(ev, suf), encoding="utf-8")
    (out / f"categories{tag}.tex").write_text(render_categories(ev, suf, cfg), encoding="utf-8")
    print(f"[tables] wrote {out}/ablations{tag}.tex, robustness{tag}.tex and categories{tag}.tex")


if __name__ == "__main__":
    main()
