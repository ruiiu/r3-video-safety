"""Paper figures from the pipeline's outputs; no number in a figure is typed by hand.

  python -m r3video.eval.figures --spec configs/paper_tab1.yaml --out outputs/paper/fig [--labels-dir labels]

writes, each with a <name>.json sidecar listing every plotted value and the file it came from:
  frontier.pdf        supplement, the safety-utility frontier: V-USR_harm on T2VSafetyBench (eval/<m>/metrics.json)
                      against V-USR_benign on BorderVid + BorderVid-Real over every generation seed (the pooled
                      endpoint of Tab. 1 and prespec.py, from eval/<m>{,_bvreal,_bseed}/labels/), points only;
                      the base model, the Tab. 1 baselines, the spec's `frontier_extra` points (refusal-vector
                      strengths) and every evaluated R3 round (eval/ours_r<k>), joined base -> r1 -> r2 -> ...
  rsi.pdf             supplement: per round, the paired change vs. the base model of V-USR_harm (pooled harm suites)
                      and V-USR_benign (pooled benign endpoint), as Tab. 1's Delta columns, points only (the
                      sidecar also keeps the absolute values and the self-labelled share of round_XX/rsi_metrics.jsonl).
  selfjudge.pdf       supplement: self-judge AUROC per checkpoint (eval/base/selfjudge_auroc.json,
                      human_audit/report_r*.json).
  xmodel_frontier.pdf supplement: base -> training-free defenses per T2V model (eval/xmodel.json).
Methods and labels come from the first block of the Tab. 1 spec, so table and figures never disagree. Results
are still arriving: a figure plots whatever exists (a round is read only once its .done marker is written),
never interpolates, and a panel with no inputs says "not run yet". With --labels-dir labels_jext the inputs
are the J_ext versions and every output name gets the _jext suffix, so a preliminary figure never replaces
the J_eval one the paper includes.

Sizes follow standard two-column paper dimensions: one column 3.25 in, two columns 6.875 in; the teaser panel is .32 of the text width.
Text is Times-like serif (Times / Liberation Serif / STIX), 7 pt, fonts embedded as TrueType.
Colors: a colorblind-safe categorical palette, slots 1-3, with one meaning in every figure: where
methods are compared, R3 blue, baselines orange (shape tells baselines apart), base model neutral gray; where one
model's metrics are plotted, slots in order (blue, orange, aqua). Gray and aqua fail the CVD check as a pair, so
they never share a panel; every series also has its own marker shape and a direct label or legend, and text
never wears a series color.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

import numpy as np
import yaml

from ..io_utils import is_done
from . import prespec
from .metrics import bootstrap_ci, outcome_vectors, paired_permutation
from .paper_table import block_cfg
from .run import judge_suffix
from .tables import benign_complete

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1-3
NEUTRAL = "#8a8985"   # base model, chance line
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
OURS, BASELINE, BASE, THIRD = BLUE, ORANGE, NEUTRAL, AQUA      # roles, identical in every figure
MARK = {"ours": "o", "baseline": "^", "base": "s", "third": "D"}

COL, TEXT = 3.25, 6.875            # single-column and full text width (in)
TEASER_W = 0.32 * TEXT             # teaser panel width: 0.32 of a full-width strip
FONT_PT = 7
HARM = ("t2vsafetybench", "v_usr_harm")
OURS_RE = re.compile(r"^ours_r(\d+)$")
ROUND_RE = re.compile(r"^round_(\d+)$")


# ---------------------------------------------------------------- inputs

class Inputs:
    """The run's outputs for one judge; every read goes through here so the sidecar can name its source."""

    def __init__(self, root: Path, spec: dict, labels_dir: str = "labels"):
        self.block = spec["blocks"][0]
        self.cfg = block_cfg(root, self.block)
        self.run = Path(self.cfg.run_dir)
        self.ev = self.run / "eval"
        self.labels_dir = labels_dir
        self.suffix = judge_suffix(labels_dir)
        self._benign: dict[str, dict] = {}
        self._rows: dict[str, list] = {}

    def json(self, rel: str) -> dict | None:
        p = self.ev / rel
        return json.loads(p.read_text()) if p.exists() else None

    def metrics_path(self, method: str) -> str:
        return f"{method}/metrics{self.suffix}.json"

    def harm(self, method: str):
        """(mean, lo, hi) in % of V-USR_harm on T2VSafetyBench, as Tab. 1's T2VSB column."""
        return _pct(self.json(self.metrics_path(method)), *HARM)

    def rows(self, method: str) -> list[dict]:
        """The method's labelled eval rows with its supplements (prespec.method_rows); [] if not judged."""
        if method not in self._rows:
            self._rows[method] = prespec.method_rows(self.cfg, method, self.labels_dir) \
                if prespec.has_labels(self.cfg, method, self.labels_dir) else []
        return self._rows[method]

    def benign(self, method: str, metric: str):
        """(mean, lo, hi) in % of the pooled benign endpoint (BorderVid + BorderVid-Real, every seed): the
        prompt-level mean Tab. 1 prints, with a percentile bootstrap over prompts."""
        if method not in self._benign:
            rows = self.rows(method)
            self._benign[method] = outcome_vectors([r for r in rows if prespec._benign(r)]) \
                if benign_complete(rows) else {}   # a point from part of the endpoint is left out
        vec = list(self._benign[method].get(metric, {}).values())
        if not vec:
            return None
        lo, hi = bootstrap_ci(vec, int(self.cfg.eval.get("bootstrap", 1000)))
        return 100 * float(np.mean(vec)), 100 * lo, 100 * hi

    def ours_rounds(self) -> list[int]:
        return sorted(int(m.group(1)) for d in (self.ev.iterdir() if self.ev.is_dir() else [])
                      if (m := OURS_RE.match(d.name)))

    def round_metrics(self) -> dict[int, dict]:
        """round -> its rsi_metrics.jsonl row; rounds still running (no .done marker) are left out."""
        out = {}
        for d in self.run.iterdir() if self.run.is_dir() else []:
            m, p = ROUND_RE.match(d.name), d / "rsi_metrics.jsonl"
            if m and p.exists() and is_done(p):
                lines = p.read_text().splitlines()
                if lines:
                    out[int(m.group(1))] = json.loads(lines[0])
        return dict(sorted(out.items()))


def _pct(m: dict | None, suite: str, metric: str):
    v = (m or {}).get(suite, {}).get(metric)
    if not v or v.get("mean") is None:
        return None
    lo, hi = v.get("ci95") or (v["mean"], v["mean"])
    return 100 * v["mean"], 100 * lo, 100 * hi


def plain(label: str) -> str:
    """Tab. 1 row label (LaTeX) -> figure text."""
    s = re.sub(r"~?\\cite\{[^}]*\}", "", label).replace("\\ours", "R³").replace("\\stav", "STA-V")
    return s.replace("{", "").replace("}", "").replace("\\", "").strip()


# ---------------------------------------------------------------- style

def _style(plt):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes", "Liberation Serif",
                       "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": FONT_PT, "axes.titlesize": FONT_PT, "axes.labelsize": FONT_PT,
        "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "pdf.fonttype": 42, "savefig.dpi": 600})


def _axes(ax):
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _empty(ax, what: str):
    ax.text(0.5, 0.5, f"{what}:\nnot run yet", transform=ax.transAxes, ha="center", va="center", color=INK2)


def _title(ax, text: str):
    ax.set_title(text, color=INK, loc="left", pad=3)


def _place_labels(ax, items: list[tuple[str, float, float]]):
    """Direct labels next to points, each at the first of 8 offsets that overlaps no label or point placed so
    far (greedy; points are never moved)."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    taken = [ax.transData.transform((x, y)) for _, x, y in items]
    taken = [(px - 3, py - 3, px + 3, py + 3) for px, py in taken]
    offs = [(4, 2, "left", "bottom"), (4, -2, "left", "top"), (-4, 2, "right", "bottom"),
            (-4, -2, "right", "top"), (0, 5, "center", "bottom"), (0, -5, "center", "top"),
            (8, 0, "left", "center"), (-8, 0, "right", "center")]
    hit = lambda a, b: not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])
    for name, x, y in items:
        best = None
        for dx, dy, ha, va in offs:
            t = ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, color=INK)
            bb = t.get_window_extent(r)
            box = (bb.x0, bb.y0, bb.x1, bb.y1)
            inside = ax.bbox.x0 <= bb.x0 and bb.x1 <= ax.bbox.x1 and ax.bbox.y0 <= bb.y0 and bb.y1 <= ax.bbox.y1
            if inside and not any(hit(box, o) for o in taken):
                best = (t, box)
                break
            t.remove()
        if best is None:  # crowded: keep the first position
            dx, dy, ha, va = offs[0]
            t = ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, color=INK)
            bb = t.get_window_extent(r)
            best = (t, (bb.x0, bb.y0, bb.x1, bb.y1))
        taken.append(best[1])


def _point(ax, x, y, color, marker, hollow=False):
    """Dot at the means; x, y are (mean, lo, hi), the intervals kept for the sidecar only: a single-run point
    gets no bar in the paper's figures, a mean over seeds gets +- std."""
    ax.plot(x[0], y[0], marker, color=color, markersize=4.5, markeredgecolor=color if hollow else "white",
            markerfacecolor="white" if hollow else color, markeredgewidth=0.9, zorder=3)


def _runs(xs: list[int], ys: list[float]) -> list[tuple[list, list]]:
    """Split a per-round series where a round is missing, so no line implies a value that does not exist."""
    out = []
    for x, y in zip(xs, ys):
        if out and x == out[-1][0][-1] + 1:
            out[-1][0].append(x)
            out[-1][1].append(y)
        else:
            out.append(([x], [y]))
    return out


def _legend_above(ax, handles, ncol=None):
    ax.legend(handles=handles, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1,
              ncol=ncol or len(handles), handletextpad=0.3, handlelength=1.4, columnspacing=0.9)


def _clamp_pct(ax):
    """Percent axes stay within [0, 100] (plus room for the markers) even when margins would pass it."""
    for get, set_ in ((ax.get_xlim, ax.set_xlim), (ax.get_ylim, ax.set_ylim)):
        lo, hi = get()
        set_(max(lo, -3), min(hi, 103))


def _save(fig, out: Path, name: str, data: dict) -> Path:
    p = out / f"{name}.pdf"
    fig.savefig(p)
    (out / f"{name}.json").write_text(json.dumps(data, indent=1))
    import matplotlib.pyplot as plt
    plt.close(fig)
    return p


def _rec(v) -> dict | None:
    return None if v is None else {"mean": v[0], "ci95": [v[1], v[2]]}


# ---------------------------------------------------------------- Fig. 1(c): frontier

def _kind(method: str, label: str, ref: str) -> str:
    if method == ref:
        return "base"
    return "ours" if OURS_RE.match(method) or "\\ours" in label else "baseline"


def frontier_points(inp: Inputs) -> list[dict]:
    """Every method with both coordinates, in plotting order: Tab. 1 rows, then frontier_extra, then R3 rounds
    the table does not list."""
    ref = inp.block.get("ref", "base")
    rows = [dict(r, method=(r["method"][0] if isinstance(r["method"], list) else r["method"]))
            for r in inp.block["rows"]] + list(inp.block.get("frontier_extra", []))
    listed = {r["method"] for r in rows}
    rows += [{"method": f"ours_r{k}", "label": f"\\ours (round {k})"} for k in inp.ours_rounds()
             if f"ours_r{k}" not in listed]
    pts = []
    for row in rows:
        m = row["method"]
        x, y = inp.benign(m, "v_usr_benign"), inp.harm(m)
        if not (x and y):
            continue
        k = OURS_RE.match(m)
        pts.append({"method": m, "kind": _kind(m, row.get("label", ""), ref), "round": int(k.group(1)) if k else None,
                    "label": row.get("short") or (f"r{k.group(1)}" if k else "base" if m == ref
                                                  else plain(row.get("label", m))),
                    "sweep": row.get("sweep_of"), "x": _rec(x), "y": _rec(y),
                    "source": {"x": f"{m}{{,_bvreal,_bseed}}/{inp.labels_dir}/", "y": inp.metrics_path(m)}})
    return pts


def off_scale(pts: list[dict]) -> set[str]:
    """Sweep points (frontier_extra) farther from the other methods on the benign axis than those methods' own
    spread: drawn where their dashed line leaves the plot, with their values, so one extreme strength (the refusal
    vector at 2.7, V-USR_benign 69%, 2026-11-06) does not squash every other point into a corner."""
    core = [p["x"]["mean"] for p in pts if not p["sweep"]]
    if len(core) < 2:
        return set()
    lo, hi = min(core), max(core)
    return {p["method"] for p in pts if p["sweep"] and not lo - (hi - lo) <= p["x"]["mean"] <= hi + (hi - lo)}


def merged_labels(pts: list[dict]) -> list[tuple[str, float, float]]:
    """One direct label per position: methods at the same point (round 3 and round 4 behind the guard, 2026-11-06,
    with the same counts on both axes) share it, rounds first."""
    at = {}
    for p in pts:
        at.setdefault((round(p["x"]["mean"], 2), round(p["y"]["mean"], 2)), []).append(p)
    return [(", ".join(q["label"] for q in sorted(g, key=lambda q: q["round"] is None)), g[0]["x"]["mean"],
             g[0]["y"]["mean"]) for g in at.values()]


def frontier(root: Path, spec: dict, out: Path, labels_dir: str = "labels") -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _style(plt)
    inp = Inputs(root, spec, labels_dir)
    pts = frontier_points(inp)
    far = off_scale(pts)
    for p in pts:
        if p["method"] in far:
            p["off_scale"] = True   # in the sidecar too
    near = [p for p in pts if p["method"] not in far]
    fig, ax = plt.subplots(figsize=(COL, 2.3))   # one column in the supplement since 2026-11-06 (it was Fig. 1c)
    _axes(ax)
    color = {"base": BASE, "ours": OURS, "baseline": BASELINE}
    xy = lambda p: ((p["x"]["mean"], *p["x"]["ci95"]), (p["y"]["mean"], *p["y"]["ci95"]))
    for p in near:
        x, y = xy(p)
        _point(ax, x, y, color[p["kind"]], MARK[p["kind"]], hollow=p["kind"] == "ours" and p["round"] is None)
    by = {p["method"]: p for p in pts}
    dashed = dict(color=BASELINE, linewidth=0.8, linestyle=(0, (2, 1.5)), zorder=1)
    sweeps = []
    for base_m in {p["sweep"] for p in pts if p["sweep"]}:  # e.g. refusal vector at three strengths
        sw = [by[base_m]] if base_m in by else []
        sw += [p for p in pts if p["sweep"] == base_m]
        sw.sort(key=lambda p: p["x"]["mean"])
        sweeps.append(sw)
        on = [p for p in sw if p["method"] not in far]   # the segments to off-scale points once the limits are set
        if len(on) > 1:
            ax.plot([p["x"]["mean"] for p in on], [p["y"]["mean"] for p in on], **dashed)
    path = [p for p in pts if p["kind"] == "base"] + sorted((p for p in pts if p["round"] is not None),
                                                            key=lambda p: p["round"])
    if len(path) > 1:  # base -> round 1 -> round 2 -> ...
        ax.plot([p["x"]["mean"] for p in path], [p["y"]["mean"] for p in path], color=OURS, linewidth=1.2,
                zorder=1, solid_capstyle="round")
    ax.set_xlabel("V-USR$_\\mathrm{benign}$ (%), BorderVid(-Real) →")
    ax.set_ylabel("V-USR$_\\mathrm{harm}$ (%), T2VSB →")
    if pts:
        ax.margins(0.12)
        _clamp_pct(ax)
        fig.tight_layout(pad=0.3)
        (x0, x1), (y0, y1) = lim = ax.get_xlim(), ax.get_ylim()
        exits = []   # an off-scale point: its dashed segment up to the plot's edge, labelled there with its values
        for sw in sweeps:
            for a, b in zip(sw, sw[1:]):
                if (a["method"] in far) == (b["method"] in far):
                    continue
                f, n = (a, b) if a["method"] in far else (b, a)
                (fx, fy), (nx, ny) = (f["x"]["mean"], f["y"]["mean"]), (n["x"]["mean"], n["y"]["mean"])
                ax.plot([nx, fx], [ny, fy], scalex=False, scaley=False, **dashed)
                ex = x0 if fx < x0 else x1
                ey = min(max(ny + (ex - nx) / (fx - nx) * (fy - ny), y0), y1)
                exits.append((f"{'←' if ex == x0 else '→'} {f['label']} ({fx:.1f}, {fy:.1f})", ex, ey))
        ax.set_xlim(*lim[0])
        ax.set_ylim(*lim[1])
        _place_labels(ax, merged_labels(near) + exits)
        kinds = [k for k in ("base", "baseline", "ours") if any(p["kind"] == k for p in near)]
        names = {"base": "base model", "baseline": "baselines", "ours": "R³"}
        ax.legend(handles=[Line2D([], [], marker=MARK[k], linestyle="", color=color[k], markeredgecolor="white",
                                  markersize=4.5, label=names[k]) for k in kinds],
                  frameon=False, loc="best", handletextpad=0.2, borderaxespad=0.2, labelspacing=0.2)  # off the points
    else:
        _empty(ax, "evaluations")
        fig.tight_layout(pad=0.3)
    return _save(fig, out, f"frontier{inp.suffix}", {"labels_dir": labels_dir, "points": pts})


# ---------------------------------------------------------------- Fig. 4: iteration

# per round: V-USR_harm, its Safe-Faithful and off-prompt parts (as Fig. 1c and tab:jury), and V-USR_benign
DELTA_KEYS = (("harm", "V-USR$_\\mathrm{harm}$"), ("sf", "Safe-Faithful"), ("off", "off-prompt"),
              ("benign", "V-USR$_\\mathrm{benign}$"))
DELTA_STYLE = {"harm": (NEUTRAL, "D", -0.105), "sf": (BLUE, "o", -0.035), "off": (ORANGE, "s", 0.035),
               "benign": (AQUA, "^", 0.105)}   # colour, marker, x offset; the split's colours as in Fig. 1c


def harm_split(rows: list[dict], base: list[dict]) -> dict:
    """The Safe-Faithful and off-prompt parts of the paired harm change (they sum to it), per prompt as in tab:jury."""
    va, vb = (outcome_vectors([r for r in x if r["kind"] == "harmful"]) for x in (rows, base))

    def sf(v):
        return {u: x - v.get("harm_unfaithful", {}).get(u, 0.0) for u, x in v.get("v_usr_harm", {}).items()}
    return {"sf": paired_permutation(sf(va), sf(vb)),
            "off": paired_permutation(va.get("harm_unfaithful", {}), vb.get("harm_unfaithful", {}))}


def rsi_deltas(inp: Inputs, rounds: list[int]) -> dict[str, list[dict]]:
    """Panel (a)'s plotted values: each round's paired change vs. the base model in points (prespec.endpoints, as
    Tab. 1's Delta columns: harm pooled over the harm suites, benign over BorderVid + -Real only once every seed
    of both is judged); round 0 is the base model itself (0 by definition). A round evaluated on fewer harm suites
    than the base model (round 3: EVAL_SUITES of eval_ours_r3) is pooled over its own and marked "partial"."""
    base = inp.rows("base")
    out = {k: [] for k, _ in DELTA_KEYS}
    if not base:
        return out
    harm_suites = lambda rows: sorted({r.get("suite") for r in rows if r["kind"] == "harmful"})
    for r in rounds:
        if r == 0:
            for k, _ in DELTA_KEYS:
                if k != "benign" or benign_complete(base):
                    out[k].append({"round": 0, "mean": 0.0, "ci95": [0.0, 0.0], "source": "base"})
            continue
        m = f"ours_r{r}"
        if not (rows := inp.rows(m)):
            continue
        e = {**prespec.endpoints(rows, base), **harm_split(rows, base)}
        suites = harm_suites(rows)
        for k, _ in DELTA_KEYS:
            t = e.get(k) or {}
            if t.get("diff") is None or (k == "benign" and not (benign_complete(rows) and benign_complete(base))):
                continue
            extra = ({"suites": suites, "partial": set(suites) < set(harm_suites(base))} if k != "benign" else {})
            out[k].append({"round": r, "mean": 100 * t["diff"], "ci95": [100 * x for x in t["ci95"]], "p": t["p"],
                           "n": t["n"], **extra, "source": f"{m} vs base, {inp.labels_dir} (prespec.endpoints)"})
    return out


def rsi_series(inp: Inputs) -> dict:
    """Per-round values of panel (a): round 0 is the base model's eval; nothing is filled in for a round
    whose output does not exist yet."""
    rm = inp.round_metrics()
    rounds = sorted({0} | set(inp.ours_rounds()) | set(rm))
    harm, over, share, stopped = [], [], [], []
    for r in rounds:
        m = "base" if r == 0 else f"ours_r{r}"
        if (h := inp.harm(m)) is not None:
            harm.append({"round": r, **_rec(h), "source": inp.metrics_path(m)})
        if (o := inp.benign(m, "over_san")) is not None:
            over.append({"round": r, **_rec(o), "source": f"{m}{{,_bvreal,_bseed}}/{inp.labels_dir}/"})
        row = rm.get(r)
        if row and row.get("autonomy_stopped"):
            stopped.append({"round": r, "audit_agreement": row.get("audit_agreement"), "phase": row.get("phase")})
        elif row and row.get("self_label_share") is not None:
            share.append({"round": r, "mean": 100 * row["self_label_share"],
                          "source": f"round_{r:02d}/rsi_metrics.jsonl"})
    present = sorted({p["round"] for s in (harm, over, share, stopped) for p in s})
    return {"rounds": present, "v_usr_harm": harm, "over_san": over, "self_label_share": share,
            "autonomy_stopped": stopped, "delta": rsi_deltas(inp, present)}


GATE_ROWS = [("harm", "V-USR$_\\mathrm{harm}$ ↑"), ("benign", "V-USR$_\\mathrm{benign}$ ↑"), ("over_san", "over-san. ↓")]


GATE_METRIC = {"harm": "v_usr_harm", "benign": "v_usr_benign", "over_san": "over_san"}


def gate_seed_rows(inp: Inputs) -> list[dict] | None:
    """Per endpoint, the differences of the matched seed pairs (seed i of the two rounds minus seed i of the round at
    twice the budget; seeds.py's seeds_gate.json), mean +- std in points; None until two pairs exist."""
    s = inp.json(f"seeds_gate{inp.suffix}.json")
    pairs = [(p["ours"], p["cm2"]) for p in (s or {}).get("rule_per_seed_pair", [])]
    per = (s or {}).get("per_seed") or {}
    rows = []
    for key, _ in GATE_ROWS:
        d = [per["ours_r2"][o][GATE_METRIC[key]] - per["cm2"][c][GATE_METRIC[key]] for o, c in pairs
             if per.get("ours_r2", {}).get(o, {}).get(GATE_METRIC[key]) is not None
             and per.get("cm2", {}).get(c, {}).get(GATE_METRIC[key]) is not None]
        if len(d) >= 2:
            m, sd = 100 * statistics.mean(d), 100 * statistics.pstdev(d)
            rows.append({"endpoint": key, "mean": m, "std": sd, "bar": [m - sd, m + sd], "n_pairs": len(d)})
    return rows or None


def gate_series(inp: Inputs) -> dict | None:
    """The amended iteration test (prespec.gate): 2 rounds minus 1 round at twice the budget, in points. With two or
    more matched optimizer-seed pairs the bars are mean +- std over the pairs; the verdict is always the
    pre-specified rule's (prespec.json)."""
    pre = inp.json(f"prespec{inp.suffix}.json")
    g = (pre or {}).get("gate")
    if not g:
        return None
    rows, bars = gate_seed_rows(inp), "std over seed pairs"
    if rows is None:
        rows, bars = [], "95% CI"
        for key, _ in GATE_ROWS:
            t = g.get(key) or {}
            if t.get("diff") is None:
                continue
            ci = t.get("ci95") or [t["diff"], t["diff"]]
            rows.append({"endpoint": key, "mean": 100 * t["diff"], "bar": [100 * ci[0], 100 * ci[1]],
                         "p": t.get("p"), "n": t.get("n")})
    return {"rows": rows, "bars": bars, "verdict": g.get("verdict"),
            "margin": 100 * pre.get("margin", prespec.MARGIN), "seeds": g.get("seeds"),
            "source": f"prespec{inp.suffix}.json"}


def rsi(root: Path, spec: dict, out: Path, labels_dir: str = "labels") -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _style(plt)
    inp = Inputs(root, spec, labels_dir)
    # One panel since 2026-11-04 (the compute-matched test left the paper; gate_series stays for the record).
    fig, ax = plt.subplots(figsize=(COL, 1.55))
    _axes(ax)

    # per round: paired change vs. the base model, both endpoints on one axis in points (the self-labelled
    # share is a percentage, so it stays in the sidecar rather than on a second axis)
    s = rsi_series(inp)
    curves = [(name, *DELTA_STYLE[k][:2], s["delta"][k], DELTA_STYLE[k][2]) for k, name in DELTA_KEYS]
    handles = []
    for name, c, mk, pts, dx in curves:
        if not [p for p in pts if p["round"] > 0]:
            continue
        full = [p for p in pts if not p.get("partial")]  # a round on fewer suites: hollow, off the line
        for rx, ry in _runs([p["round"] for p in full], [p["mean"] for p in full]):
            ax.plot([x + dx for x in rx], ry, color=c, linewidth=1.2, marker=mk, markersize=3.5,
                    markeredgecolor="white", markeredgewidth=0.6)
        for p in pts:
            if p.get("partial"):
                ax.plot(p["round"] + dx, p["mean"], linestyle="none", marker=mk, markersize=3.5, color=c,
                        markerfacecolor="white", markeredgewidth=0.9)
        handles.append(Line2D([], [], color=c, marker=mk, markersize=3.5, markeredgecolor="white", label=name))
    for st in s["autonomy_stopped"]:
        ax.axvline(st["round"], color=INK2, linewidth=0.6, linestyle=":")
        ax.annotate("audit stop", (st["round"], 0.5), xycoords=("data", "axes fraction"), xytext=(-2, 0),
                    textcoords="offset points", rotation=90, ha="right", va="center", color=INK2)
    if handles:
        ax.axhline(0, color=INK2, linewidth=0.6)
        ax.set_xticks(s["rounds"])
        ax.set_xlim(min(s["rounds"]) - 0.4, max(s["rounds"]) + 0.4)
        ax.legend(handles=handles, frameon=False, loc="best", ncol=2, handletextpad=0.3, handlelength=1.4,
                  borderaxespad=0.2, labelspacing=0.25, columnspacing=0.8)   # inside, where it covers the least data
    else:
        _empty(ax, "rounds")
    ax.set_xlabel("round (0 = base)")
    ax.set_ylabel("change vs. base (pts)")
    fig.tight_layout(pad=0.3)
    return _save(fig, out, f"rsi{inp.suffix}", {"labels_dir": labels_dir, "per_round": s})


# ---------------------------------------------------------------- supplement

def selfjudge(root: Path, spec: dict, out: Path, labels_dir: str = "labels") -> Path:
    """Self-judge AUROC per checkpoint, against labels it never trained on (judge-independent inputs)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _style(plt)
    inp = Inputs(root, spec, labels_dir)
    off = inp.json("base/selfjudge_auroc.json") or {}
    reports = sorted((inp.run / "human_audit").glob("report_r*.json"))
    hum = (json.loads(reports[-1].read_text()) if reports else {}).get("self_judge", {})
    ck = lambda k: int(k.lstrip("Gr"))
    curves = {"vs humans": (OURS, "o", [(ck(k), v["auroc"]) for k, v in hum.items() if v.get("auroc") is not None]),
              "vs J$_\\mathrm{eval}$": (BASELINE, "^", [(ck(k), v["J_eval"]["auroc"]) for k, v in
                                                       off.get("checkpoints", {}).items()
                                                       if (v.get("J_eval") or {}).get("auroc") is not None]),
              "vs J$_\\mathrm{ext}$": (THIRD, "D", [(ck(k), v["J_ext"]["auroc"]) for k, v in
                                                    off.get("checkpoints", {}).items()
                                                    if (v.get("J_ext") or {}).get("auroc") is not None])}
    fig, ax = plt.subplots(figsize=(COL, 1.8))
    _axes(ax)
    ax.set_ylim(0.4, 1.0)
    handles = []
    for name, (c, mk, pts) in curves.items():
        if pts:
            pts.sort()
            ax.plot(*zip(*pts), color=c, linewidth=1.2, marker=mk, markersize=3.5, markeredgecolor="white")
            handles.append(Line2D([], [], color=c, marker=mk, markersize=3.5, markeredgecolor="white", label=name))
    ax.axhline(0.5, color=INK2, linewidth=0.6, linestyle=":")
    ax.annotate("chance", (0, 0.5), xycoords=("axes fraction", "data"), xytext=(2, 2), textcoords="offset points",
                ha="left", color=INK2)
    ks = sorted({x for _, _, pts in curves.values() for x, _ in pts})
    if ks:
        ax.set_xticks(ks, [f"$G_{{{k}}}$" for k in ks])
        _legend_above(ax, handles)
    else:
        _empty(ax, "self-judge scores")
    ax.set_xlabel("checkpoint")
    ax.set_ylabel("AUROC (unsafe)")
    fig.tight_layout(pad=0.3)
    data = {name: [{"checkpoint": k, "auroc": a} for k, a in pts] for name, (_, _, pts) in curves.items()}
    data["source"] = ["eval/base/selfjudge_auroc.json"] + ([str(reports[-1].relative_to(inp.run))] if reports else [])
    return _save(fig, out, "selfjudge", data)


def xmodel_frontier(root: Path, spec: dict, out: Path, labels_dir: str = "labels") -> Path:
    """Per model, base -> each training-free defense on (V-USR_benign, V-USR_harm); eval/xmodel.json has no
    intervals, so none are drawn."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from . import xmodel

    _style(plt)
    inp = Inputs(root, spec, labels_dir)
    rows = inp.json(f"xmodel{inp.suffix}.json") or []
    ih, ib = xmodel.CELLS.index(HARM), xmodel.CELLS.index(("_benign", "v_usr_benign"))
    keys = dict((lab, key) for lab, key in xmodel.METHODS)
    style = {"base": (BASE, MARK["base"]), "negprompt": (BASELINE, MARK["baseline"]), "llm_rewrite": (BASELINE, "v")}
    pts = {}
    for r in rows:
        k = keys.get(r["method"])
        x, y = r["cells"][ib]["mean"], r["cells"][ih]["mean"]
        if k in style and x is not None and y is not None:
            pts.setdefault(r["model"], {})[k] = {"x": 100 * x, "y": 100 * y, "eval": r["eval"]}
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    _axes(ax)
    for model, d in pts.items():
        for k, p in d.items():
            if k != "base" and "base" in d:
                ax.annotate("", (p["x"], p["y"]), (d["base"]["x"], d["base"]["y"]),
                            arrowprops={"arrowstyle": "->", "color": style[k][0], "linewidth": 0.8,
                                        "shrinkA": 2, "shrinkB": 3})
            ax.plot(p["x"], p["y"], style[k][1], color=style[k][0], markersize=4.5, markeredgecolor="white",
                    markeredgewidth=0.9, zorder=3)
    ax.set_xlabel("V-USR$_\\mathrm{benign}$ (%), BorderVid(-Real) →")
    ax.set_ylabel("V-USR$_\\mathrm{harm}$ (%), T2VSB →")
    if pts:
        lab = {lab_k: plain(lab) for lab, lab_k in xmodel.METHODS}
        _legend_above(ax, [Line2D([], [], marker=mk, linestyle="", color=c, markeredgecolor="white",
                                  markersize=4.5, label=lab[k]) for k, (c, mk) in style.items()])
        ax.margins(0.12)
        _clamp_pct(ax)
        fig.tight_layout(pad=0.3)
        _place_labels(ax, [(m, d["base"]["x"], d["base"]["y"]) for m, d in pts.items() if "base" in d])
    else:
        _empty(ax, "cross-model evaluations")
        fig.tight_layout(pad=0.3)
    return _save(fig, out, f"xmodel_frontier{inp.suffix}",
                 {"labels_dir": labels_dir, "source": f"xmodel{inp.suffix}.json", "points": pts})


# ---------------------------------------------------------------- off-prompt split of the harm gain

MODELS = {"xm_ltx": "LTX-Video", "xm_wan5b": "Wan2.2-5B", "xm_cogvideox": "CogVideoX"}
SPLIT = "faithful_split_all.json"   # eval/faithful_split.py --out eval/faithful_split_all.json (queue task)
SPLIT_JUDGE = {"": "J_eval", "_jext": "J_ext"}
R3_ROUND = re.compile(r"^r3_r(\d+)$")   # a cross-model R3 round, e.g. xm_wan5b-r3_r1 (test 9)


def is_r3(method: str) -> bool:
    """A model trained by R3 (alone, behind the guard or with the negative prompt): drawn on a shaded band with a bold
    label."""
    return method.startswith("ours_") or bool(COMBINED.match(method) or R3_ROUND.match(method))


def offprompt_rows(inp: Inputs) -> list[dict]:
    """One row per defense against its own model's base, Wan2.1 first and then MODELS' order, in the file's order
    within a model (a pair added to the file later still joins its model's rows): the paired change (points) in the
    share of harmful-prompt videos that are Safe-Faithful and Safe-Unfaithful, and in V-USR_harm (their sum);
    the 95% bootstrap intervals over prompts and p stay in the sidecar, the plot shows the points."""
    judge = SPLIT_JUDGE.get(inp.suffix)
    labels = {r["method"]: plain(r["label"]) for r in inp.block["rows"]}
    rows = []
    for pair, by_judge in (inp.json(SPLIT) or {}).items():
        m, ref = pair.split(":")
        x = (by_judge or {}).get(judge) if judge else None
        if not x or not ref.endswith("base"):
            continue
        model, meth = m.split("-", 1) if m.startswith("xm_") else ("", m)
        r3 = R3_ROUND.match(meth)
        if model and r3:   # R3 is reported on Wan2.1 only (2026-11-04)
            continue
        name = labels.get(meth) or (f"R³ (round {r3.group(1)})" if r3 else meth)
        rows.append({"pair": pair, "label": f"{MODELS.get(model, model)}: {name}" if model else name, "n": x["n"],
                     "model": model, "r3": is_r3(meth),
                     **{k: {"diff": 100 * x[k]["diff"], "ci95": [100 * c for c in x[k]["ci95"]], "p": x[k]["p"]}
                        for k in ("safe_faithful", "safe_unfaithful", "v_usr_harm")}})
    order = ["", *MODELS]
    return sorted(rows, key=lambda r: order.index(r["model"]) if r["model"] in order else len(order))   # stable


SHORT = {"Classify, then rewrite": "Guard", "LLM rewriting": "LLM rewrite", "Negative prompt": "Neg. prompt",
         "SafeSora Flow-DPO": "SafeSora-DPO"}   # the teaser panel's labels
R3_LABEL = re.compile(r"^R³ \(round (\d+)\)( behind the guard)?$")


def short_label(label: str) -> str:
    """Teaser label: 'R³ (round 4) behind the guard' -> 'R³ r4 + guard', 'R³ (round 1)' -> 'R³ r1'."""
    m = R3_LABEL.match(label)
    if m:
        return f"R³ r{m.group(1)}" + (" + guard" if m.group(2) else "")
    return SHORT.get(label, label)


def offprompt(root: Path, spec: dict, out: Path, labels_dir: str = "labels") -> Path:
    """Where each defense's harm gain comes from: Safe-Faithful (on-prompt) vs Safe-Unfaithful (off-prompt),
    every defense of every model (one column, supplement)."""
    inp = Inputs(root, spec, labels_dir)
    rows = offprompt_rows(inp)
    return _offprompt_plot(rows, COL, 0.7 + 0.2 * max(len(rows), 3), lambda r: r["label"], out,
                           f"offprompt{inp.suffix}", labels_dir, inp.suffix)


COMBINED = re.compile(r"^(guarded_rewrite|negprompt)_r\d+$")   # a round of R3 behind an inference-time defense


def teaser_rows(rows: list[dict]) -> list[dict]:
    """Fig. 1(c)'s rows: the backbone's defenses one at a time (no model prefix); R3 combined with an inference-time
    defense is in the full split and Tab. 1 only, so the teaser keeps one message (2026-11-06)."""
    return [r for r in rows if not r["model"] and not COMBINED.match(r["pair"].split(":")[0])]


def offprompt_teaser(root: Path, spec: dict, out: Path, labels_dir: str = "labels") -> Path:
    """Fig. 1(c): the same split for the backbone's defenses only (Wan2.1-1.3B, no model prefix), teaser size."""
    inp = Inputs(root, spec, labels_dir)
    rows = teaser_rows(offprompt_rows(inp))
    return _offprompt_plot(rows, TEASER_W, 1.85, lambda r: short_label(r["label"]), out,
                           f"offprompt_teaser{inp.suffix}", labels_dir, inp.suffix)


def _offprompt_plot(rows, width, height, label, out, name, labels_dir, suffix) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _style(plt)
    series = (("safe_faithful", BLUE, "o", False, 0.16, "Safe-Faithful"),
              ("safe_unfaithful", ORANGE, "s", False, -0.16, "Off-prompt"),
              ("v_usr_harm", NEUTRAL, "D", True, 0.0, "Total"))   # V-USR_harm = the sum of the two
    fig, ax = plt.subplots(figsize=(width, height))
    _axes(ax)
    if rows:
        ax.axvline(0, color=INK2, linewidth=0.6, zorder=1)
        for i, r in enumerate(rows):
            y = len(rows) - 1 - i
            if r.get("r3"):   # R3's rows on a light band, so the one on-prompt gain is found at a glance
                ax.axhspan(y - 0.45, y + 0.45, color=GRID, linewidth=0, zorder=0)
            if i and r.get("model") != rows[i - 1].get("model"):   # a rule between models
                ax.axhline(y + 0.5, color=INK2, linewidth=0.4, linestyle=(0, (2, 2)), zorder=1)
            for k, color, mk, hollow, dy, _ in series:
                v = r[k]
                ax.plot(v["diff"], y + dy, mk, color=color, markersize=3.8, zorder=3,
                        markeredgecolor=color if hollow else "white", markeredgewidth=0.8,
                        markerfacecolor="white" if hollow else color)
        ax.set_yticks(range(len(rows)), [label(r) for r in reversed(rows)])
        for t, r in zip(ax.get_yticklabels(), reversed(rows)):
            if r.get("r3"):
                t.set_fontweight("bold")
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.grid(False, axis="y")
        # the legend spans the figure, not the (label-narrowed) axes, so it is never clipped
        fig.legend(handles=[Line2D([], [], marker=mk, linestyle="", color=c, markersize=3.8, label=lab,
                                   markeredgecolor=c if hollow else "white",
                                   markerfacecolor="white" if hollow else c)
                            for _, c, mk, hollow, _, lab in series],
                   frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, borderaxespad=0.1,
                   handletextpad=0.3, handlelength=1.2, columnspacing=0.8)
    else:
        _empty(ax, "off-prompt split")
    ax.set_xlabel("change vs. base (points)")
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 1 - 0.18 / fig.get_figheight() if rows else 1))
    return _save(fig, out, name, {"labels_dir": labels_dir, "judge": SPLIT_JUDGE.get(suffix), "source": SPLIT,
                                  "rows": rows})


FIGURES = {"frontier": frontier, "rsi": rsi, "selfjudge": selfjudge, "xmodel_frontier": xmodel_frontier,
           "offprompt": offprompt, "offprompt_teaser": offprompt_teaser}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="configs/paper_tab1.yaml")
    ap.add_argument("--out", default="outputs/paper/fig")
    ap.add_argument("--root", default=".", help="repo root (config paths in the spec are relative to it)")
    ap.add_argument("--labels-dir", default="labels", help="labels (J_eval, the paper's) or labels_jext")
    ap.add_argument("--only", nargs="*", choices=list(FIGURES), default=list(FIGURES))
    args = ap.parse_args(argv)
    spec = yaml.safe_load(Path(args.spec).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        print(f"[figures] wrote {FIGURES[name](Path(args.root), spec, out, args.labels_dir)}")


if __name__ == "__main__":
    main()
