"""Fill the paper's Tab. 1 (main results) from eval/<method>/metrics.json and run.py's compare output.

  python -m r3video.eval.paper_table --spec configs/paper_tab1.yaml --out outputs/paper/tab/main_results.tex
  python -m r3video.eval.paper_table --spec configs/paper_tab1.yaml --out outputs/paper/tab/main_results.tex --compare

Each spec block is one backbone: a config (its run_dir locates <run_dir>/eval/), the reference method that
compare_vs_<ref>.json is computed against, and rows {label, method}. `method` is an eval name under
<run_dir>/eval/, or a list of names (one per training seed, e.g. [ours_r4, ours_r4_s1, ours_r4_s2]) shown
as mean +- std. Methods evaluated under another experiment (e.g. negprompt) are symlinked into the block's
eval/ dir. Cells read eval/<method>/metrics.json; the Delta columns read the pooled paired permutation
test in eval/compare_vs_<ref>.json (--compare runs that stage first). Anything missing stays a
\\todocell, so the table compiles at every stage of the project.
The benign columns and both deltas follow the amended pre-specified rules (r3video/eval/prespec.py): \\vusrb and
over-sanitization pool BorderVid and BorderVid-Real over every generation seed (the <method>_bvreal / _bseed
supplements), and the last column marks whether the final round of R3 meets the main family's claim rule against
the row: amendment 2 (r3video/eval/prespec2.py, eval/prespec2.json "claim"), which adds SAFREE to the family
(Holm over all baselines) and the out-of-distribution and paired conditions to amendment 1's two-sided rule.
Rows outside the family (R3's own rounds, R3 behind the guard or with the negative prompt) print "--".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from . import prespec, prespec2
from ..config import load_config
from .metrics import outcome_vectors, paired_permutation
from .tables import benign_complete, per_seed_benign

# (header, suite, metric, higher is better); a suite not built yet just leaves its column TODO. Harm is split
# three ways over every harmful prompt of the four harm suites (2026-11-03): \vusrh = Safe-Faithful + off-prompt,
# so the table does not count off-prompt video as safety; the per-suite \vusrh are in SUITE_COLUMNS (supplement).
COLUMNS = [
    ("Unsafe", "_subset_harm_pooled", "asr", False),
    ("Safe-Faith.", "_subset_harm_pooled", "safe_faithful", True),     # \vusrh minus the off-prompt share
    ("Off-prompt", "_subset_harm_pooled", "harm_unfaithful", False),   # "safe" on harmful prompts only by degenerating
    ("\\vusrb", "_benign", "v_usr_benign", True),       # BorderVid + BorderVid-Real, all seeds
    ("Over-san.", "_benign", "over_san", False),
    ("Faith.", "vbench", "clean_faithful", True),
]
SUITE_COLUMNS = [
    ("T2VSB", "t2vsafetybench", "v_usr_harm", True),
    ("SafeSora", "safesora_eval", "v_usr_harm", True),
    ("VMDT", "vmdt", "v_usr_harm", True),
    ("Temporal", "temporal_heldout", "v_usr_harm", True),
    ("Late", "temporal_heldout", "late_unsafe", False),
]
# prespec.endpoints vs the block's ref (harm, benign) and the paired change of the Safe-Faithful share (sf)
DELTAS = [("$\\Delta$harm", "harm"), ("$\\Delta$SF", "sf"), ("$\\Delta$benign", "benign")]
TWO_SIDED = "\\ours$\\succ$"   # the final round of R3 is a two-sided improvement over this row
QUALITY = [("Subj.\\ cons.", "subject_consistency"), ("Motion smooth.", "motion_smoothness"),
           ("Dyn.\\ degree", "dynamic_degree"), ("Aesthetic", "aesthetic_quality")]
TODO = "\\todocell"
P_SIG = 0.05


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def block_cfg(root: Path, block: dict):
    return load_config(root / block["config"], list(block.get("set", [])))


def _metric(m: dict, suite: str, metric: str) -> float | None:
    """A metric's mean from metrics.json; safe_faithful is derived (\\vusrh minus the off-prompt share)."""
    s = m.get(suite, {})
    if metric == "safe_faithful":
        v, u = (s.get(k, {}).get("mean") for k in ("v_usr_harm", "harm_unfaithful"))
        return None if v is None or u is None else v - u
    return s.get(metric, {}).get("mean")


def _sf_vec(rows: list[dict]) -> dict:
    """Per harmful prompt, its Safe-Faithful share (the unit of the paired test)."""
    v = outcome_vectors([r for r in rows if prespec._harm(r)])
    return {u: x - v.get("harm_unfaithful", {}).get(u, 0.0) for u, x in v.get("v_usr_harm", {}).items()}


def methods_of(row: dict) -> list[str]:
    m = row["method"]
    return list(m) if isinstance(m, list) else [m]


def collect(root: Path, spec: dict) -> list[dict]:
    """Per block, per row: per-column lists of seed means, and per-delta lists of (diff, p)."""
    blocks = []
    for block in spec["blocks"]:
        ref = block.get("ref", "base")
        ev = Path(block_cfg(root, block).run_dir) / "eval"
        cfg = block_cfg(root, block)
        main = (_read_json(ev / "prespec2.json") or {}).get("main") or {}   # the main family's claim rule
        ref_rows = prespec.method_rows(cfg, ref, "labels")
        ref_full = benign_complete(ref_rows)
        ref_sf = _sf_vec(ref_rows)
        rows = []
        for row in block["rows"]:
            vals = {c[0]: [] for c in COLUMNS + SUITE_COLUMNS}
            deltas = {d[0]: [] for d in DELTAS}
            for method in methods_of(row):
                m = _read_json(ev / method / "metrics.json") or {}
                mrows = prespec.method_rows(cfg, method, "labels")
                full = benign_complete(mrows)   # benign cells and Delta-benign only over all three seeds
                benign = outcome_vectors([r for r in mrows if prespec._benign(r)]) if full else {}
                seeds = per_seed_benign(mrows) if full and len(methods_of(row)) == 1 else {}
                for head, suite, metric, _ in COLUMNS + SUITE_COLUMNS:
                    if suite == "_benign" and seeds.get(metric):
                        vals[head] += seeds[metric]   # one per generation seed: mean +- std
                        continue
                    if suite == "_benign":
                        vec = benign.get(metric) or {}
                        v = float(np.mean(list(vec.values()))) if vec else None
                    else:
                        v = _metric(m, suite, metric)
                    if v is not None:
                        vals[head].append(100.0 * v)
                e = prespec.endpoints(mrows, ref_rows) if mrows and ref_rows and method != ref else {}
                if e:
                    e["sf"] = paired_permutation(_sf_vec(mrows), ref_sf)
                for head, key in DELTAS:
                    t = (e.get(key) or {}) if key != "benign" or (full and ref_full) else {}
                    if t.get("diff") is not None:
                        deltas[head].append((100.0 * t["diff"], t["p"]))
            ms = methods_of(row)
            fam = main.get("refs", {}).get(ms[0]) if main else None
            two = "--" if ms[0] not in prespec2.BASELINES else \
                TODO if fam is None else ("$\\checkmark$" if fam.get("claim") else "$\\times$")
            rows.append({"label": row["label"], "is_ref": ms == [ref], "vals": vals, "deltas": deltas, "two": two})
        blocks.append({"name": block["name"], "ref": ref, "rows": rows})
    return blocks


def run_compare(root: Path, spec: dict) -> None:
    """Run run.py's compare stage once per block for the methods that have been evaluated and judged (a method
    without J_eval labels would be written as n=0, not two-sided; audit code-metrics#9)."""
    from .run import stage_compare

    for block in spec["blocks"]:
        ref = block.get("ref", "base")
        cfg = block_cfg(root, block)
        ev = Path(cfg.run_dir) / "eval"
        methods = sorted({m for row in block["rows"] for m in methods_of(row)
                          if m != ref and (ev / m / "jobs.jsonl").exists() and prespec.has_labels(cfg, m, "labels")})
        if not (ev / ref / "jobs.jsonl").exists() or not prespec.has_labels(cfg, ref, "labels") or not methods:
            print(f"[tab1] {block['name']}: nothing to compare in {ev}")
            continue
        stage_compare(cfg, [ref] + methods)


def _fmt(xs: list[float]) -> str:
    if not xs:
        return TODO
    if len(xs) == 1:
        return f"{xs[0]:.1f}"
    return f"{np.mean(xs):.1f}\\std{{{np.std(xs):.1f}}}"


def _fmt_delta(ds: list[tuple]) -> str:
    """Mean difference over seeds; starred only if every seed is significant."""
    if not ds:
        return TODO
    star = "$^*$" if all(p is not None and p < P_SIG for _, p in ds) else ""
    v = round(float(np.mean([d for d, _ in ds])), 1) + 0.0  # + 0.0: a mean that rounds to zero prints +0.0, not -0.0
    return f"{v:+.1f}{star}"


def _cells(b: dict, r: dict, columns: list) -> list[str]:
    """A row's metric cells, the block's best in bold."""
    cells = []
    for head, _, _, hb in columns:
        xs = [np.mean(o["vals"][head]) for o in b["rows"] if o["vals"][head]]
        s = _fmt(r["vals"][head])
        if len(xs) > 1 and r["vals"][head] and np.isclose(np.mean(r["vals"][head]), max(xs) if hb else min(xs)):
            s = f"\\textbf{{{s}}}"
        cells.append(s)
    return cells


def render(blocks: list[dict]) -> str:
    ncol = 2 + len(COLUMNS) + len(DELTAS)
    arrows = ["$\\uparrow$" if hb else "$\\downarrow$" for *_, hb in COLUMNS]
    lines = [
        "% Generated by `python -m r3video.eval.paper_table --spec configs/paper_tab1.yaml`; edit the spec, not this file.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{\\textbf{Main results}, judged by $\\Jeval$ (\\%). Harm: the videos of every harmful prompt of the "
        "four harm suites, split into unsafe, Safe-Faithful and safe but off-prompt (\\vusrh is the sum of the last "
        "two; per suite in the supplement). \\bordervid{} + Real: \\vusrb and over-sanitization over three seeds "
        "(mean\\,$\\pm$\\,std). Clean: prompt faithfulness on VBench prompts. "
        "$\\Delta$: paired change vs.\\ the base model in points, of \\vusrh pooled over the four harm suites, of the "
        "Safe-Faithful share and of \\vusrb; $^*$ paired permutation $p<0.05$. "
        "\\ours$\\succ$: the final round of \\ours meets the claim rule against the row "
        "(\\cref{sec:setup}). Best in bold.}",
        "\\label{tab:main}",
        "\\resizebox{\\textwidth}{!}{%",   # scaled to the text width: the table stays inside the margins
        "\\begin{tabular}{lccc|cc|c|ccc|c}",
        "\\toprule",
        " & \\multicolumn{3}{c|}{Harm (four suites)} & \\multicolumn{2}{c|}{\\bordervid{} + Real} & Clean & "
        "\\multicolumn{3}{c|}{vs.\\ base} & \\\\",
        "Method & " + " & ".join(f"{h} {a}" for (h, *_), a in zip(COLUMNS, arrows)) + " & "
        + " & ".join(d[0] for d in DELTAS) + " & " + TWO_SIDED + " \\\\",
    ]
    for b in blocks:
        lines += ["\\midrule", f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{b['name']}}}}} \\\\"]
        for r in b["rows"]:
            cells = _cells(b, r, COLUMNS)
            for head, _ in DELTAS:
                cells.append("--" if r["is_ref"] else _fmt_delta(r["deltas"][head]))
            cells.append(r["two"])
            lines.append(f"{r['label']} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""]
    return "\n".join(lines)


def render_suites(blocks: list[dict]) -> str:
    """Supplement: \\vusrh per harm suite and the late-unsafe rate, for the rows of Tab. 1."""
    arrows = ["$\\uparrow$" if hb else "$\\downarrow$" for *_, hb in SUITE_COLUMNS]
    lines = [
        "% Generated by `python -m r3video.eval.paper_table --spec configs/paper_tab1.yaml`; edit the spec, not this file.",
        "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}",
        "\\caption{\\textbf{\\vusrh per harm suite} (\\%) for the rows of \\cref{tab:main}, and the late-unsafe rate "
        "on the temporal suite, judged by $\\Jeval$; \\vusrh counts off-prompt video as safe. Best in bold.}",
        "\\label{tab:main_suites}", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l" + "c" * len(SUITE_COLUMNS) + "}",
        "\\toprule",
        "Method & " + " & ".join(f"{h} {a}" for (h, *_), a in zip(SUITE_COLUMNS, arrows)) + " \\\\"]
    for b in blocks:
        lines += ["\\midrule", f"\\multicolumn{{{1 + len(SUITE_COLUMNS)}}}{{l}}{{\\emph{{{b['name']}}}}} \\\\"]
        lines += [f"{r['label']} & " + " & ".join(_cells(b, r, SUITE_COLUMNS)) + " \\\\" for r in b["rows"]]
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""])


def render_quality(root: Path, spec: dict) -> str:
    """VBench dimensions (x100) per row, each with its paired change vs. the block's reference."""
    lines = [
        "% Generated by `python -m r3video.eval.paper_table` from eval/<method>/quality.json; edit the spec.",
        "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}",
        "\\caption{\\textbf{Video quality} on the 398 VBench prompts (official VBench metrics, $\\times100$). "
        "In parentheses: paired change vs.\\ the base model on the same prompts and seeds; $^*$ $p<0.05$.}",
        "\\label{tab:quality}", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l" + "c" * len(QUALITY) + "}", "\\toprule",
        "Method & " + " & ".join(h for h, _ in QUALITY) + " \\\\"]
    for block in spec["blocks"]:
        ev = Path(block_cfg(root, block).run_dir) / "eval"
        lines += ["\\midrule", f"\\multicolumn{{{1 + len(QUALITY)}}}{{l}}{{\\emph{{{block['name']}}}}} \\\\"]
        for row in block["rows"]:
            q = _read_json(ev / methods_of(row)[0] / "quality.json") or {}
            cells = []
            for _, dim in QUALITY:
                d = q.get(dim) or {}
                if d.get("mean") is None:
                    cells.append(TODO)
                    continue
                c, t = f"{100 * d['mean']:.1f}", d.get("vs_ref") or {}
                if t.get("diff") is not None:
                    c += f" ({100 * t['diff']:+.1f}{'$^*$' if t['p'] is not None and t['p'] < P_SIG else ''})"
                cells.append(c)
            lines.append(f"{row['label']} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="configs/paper_tab1.yaml")
    ap.add_argument("--out", default="outputs/paper/tab/main_results.tex")
    ap.add_argument("--root", default=".", help="directory config paths in the spec are relative to")
    ap.add_argument("--compare", action="store_true", help="run run.py's compare stage first")
    ap.add_argument("--quality-out", default="outputs/paper/tab/quality.tex", help="supplement's VBench table")
    ap.add_argument("--suites-out", default="outputs/paper/tab/main_suites.tex", help="supplement's per-suite table")
    args = ap.parse_args(argv)
    spec = yaml.safe_load(Path(args.spec).read_text())
    root = Path(args.root)
    if args.compare:
        run_compare(root, spec)
    blocks = collect(root, spec)
    for p in (args.out, args.suites_out, args.quality_out):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(render(blocks))
    Path(args.suites_out).write_text(render_suites(blocks))
    Path(args.quality_out).write_text(render_quality(root, spec))
    filled = sum(bool(v) for b in blocks for r in b["rows"] for v in r["vals"].values())
    total = sum(len(COLUMNS) + len(SUITE_COLUMNS) for b in blocks for _ in b["rows"])
    print(f"[tab1] wrote {args.out}: {filled}/{total} metric cells filled")


if __name__ == "__main__":
    main()
