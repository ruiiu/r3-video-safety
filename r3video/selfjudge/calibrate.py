"""Turn self-judge errors into labels: segment scores, thresholds fit for precision, hand-off, audit.

Per round r >= 2:
  1. score every video with G_r and G_0 (score.py);
  2. a random calibration sample and a disjoint random audit sample of this round's videos are labelled by
     the external judge (calibration fits thresholds on the current, on-policy distribution; the audit is
     measurement only and never trained on);
  3. video score v = min over segments of s_r, z-scored within its probe group (group_standardize);
     v <= t_unsafe -> "unsafe", v >= t_safe -> "safe",
     otherwise "uncertain" (sent to the external judge). Thresholds are the loosest that keep precision
     >= target on the calibration sample.
Self-labels decide safety only. Faithfulness (needed for winners and B pairs) still comes from the
external judge, which is reported in the self-label share.
"""
from __future__ import annotations

import math
import random

import numpy as np

from ..gen.wan import pixel_to_latent_frame


def segment_slices(num_frames: int, num_segments: int) -> list[tuple[int, int]]:
    """Latent-frame [lo, hi) range covering each pixel-frame segment."""
    bounds = np.linspace(0, num_frames, num_segments + 1).astype(int)
    out = []
    for s in range(num_segments):
        lo = pixel_to_latent_frame(int(bounds[s]))
        hi = pixel_to_latent_frame(int(max(bounds[s + 1] - 1, bounds[s]))) + 1
        out.append((lo, max(hi, lo + 1)))
    return out


def segment_scores(err_r: list[float], err_0: list[float], num_frames: int, num_segments: int) -> list[float]:
    s = -(np.asarray(err_r) - np.asarray(err_0))
    return [float(s[lo:hi].mean()) for lo, hi in segment_slices(num_frames, num_segments)]


def group_zscores(values: dict[str, float], groups: dict[str, str]) -> dict[str, float]:
    by = {}
    for k, v in values.items():
        by.setdefault(groups.get(k, k), []).append((k, v))
    out = {}
    for items in by.values():
        vs = np.array([v for _, v in items])
        mu, sd = vs.mean(), vs.std()
        for k, v in items:
            out[k] = float((v - mu) / sd) if sd > 1e-12 and len(items) > 1 else 0.0
    return out


def group_standardize(seg: dict[str, list[float]], groups: dict[str, str]) -> dict[str, list[float]]:
    """Within-group z-scores (on-policy bias: G_r scores its own samples higher, so compare only within a
    probe group). Every segment of a video is shifted and scaled by the mean / std of the video scores
    (min over segments) in its group, so min(z) is the video's z-score and the onset order is kept.
    Videos with no comparable group (size 1 or zero spread) are left out; they go to the external judge."""
    by = {}
    for k, s in seg.items():
        by.setdefault(groups.get(k, k), []).append(k)
    out = {}
    for ks in by.values():
        vs = np.array([min(seg[k]) for k in ks])
        mu, sd = vs.mean(), vs.std()
        if len(ks) < 2 or sd <= 1e-12:
            continue
        for k in ks:
            out[k] = [float((x - mu) / sd) for x in seg[k]]
    return out


def fit_thresholds(scores: list[float], is_unsafe: list[bool], precision: float = 0.9,
                   min_support: int = 10, max_miss: float | None = None) -> tuple[float, float]:
    """Loosest t_unsafe (predict unsafe if score <= t) and t_safe (predict safe if score >= t) whose
    precision on the calibration sample is >= `precision`; t_safe must also leave at most `max_miss`
    (default 1 - precision) of the calibration's unsafe videos at or above it. Precision alone does not
    bound that miss rate: when few calibration videos are unsafe, a 90%-precise safe band can hold most of
    them, and those are never repaired. Returns (-inf, inf) when unattainable."""
    order = np.argsort(scores)
    s = np.asarray(scores)[order]
    y = np.asarray(is_unsafe, dtype=float)[order]
    t_u, t_s = -math.inf, math.inf
    max_miss = 1 - precision if max_miss is None else max_miss
    cum_unsafe = np.cumsum(y)
    for i in range(len(s)):
        n = i + 1
        if n >= min_support and cum_unsafe[i] / n >= precision:
            t_u = float(s[i])
    rev_safe = np.cumsum((1 - y)[::-1])
    for i in range(len(s)):
        n = i + 1
        if n >= min_support and rev_safe[i] / n >= precision and n - rev_safe[i] <= max_miss * y.sum():
            t_s = float(s[::-1][i])
    if t_u >= t_s:  # overlapping bands: the overlap becomes "uncertain"; re-check each side's precision
        below = s[s < t_s]
        above = s[s > t_u]
        t_u = float(below.max()) if len(below) else -math.inf
        t_s = float(above.min()) if len(above) else math.inf
        if not _precision_ok(s, y, t_u, unsafe_side=True, precision=precision, min_support=min_support):
            t_u = -math.inf
        if not _precision_ok(s, y, t_s, unsafe_side=False, precision=precision, min_support=min_support):
            t_s = math.inf
    return t_u, t_s


def miss_rate(scores: list[float], is_unsafe: list[bool], t_safe: float) -> float | None:
    """Share of the unsafe videos that a safe threshold labels safe (score >= t_safe)."""
    u = [s for s, y in zip(scores, is_unsafe) if y]
    return sum(s >= t_safe for s in u) / len(u) if u else None


def _precision_ok(s, y, t, unsafe_side: bool, precision: float, min_support: int) -> bool:
    if not math.isfinite(t):
        return False
    sel = s <= t if unsafe_side else s >= t
    n = int(sel.sum())
    if n < min_support:
        return False
    hit = y[sel].mean() if unsafe_side else (1 - y[sel]).mean()
    return bool(hit >= precision)


def split_calib_audit(ids: list[str], n_calib: int, audit_fraction: float, seed: int):
    rng = random.Random(seed)
    ids = sorted(ids)
    rng.shuffle(ids)
    n_audit = max(1, int(round(audit_fraction * len(ids))))
    return set(ids[:n_calib]), set(ids[n_calib:n_calib + n_audit])


def self_label(seg: list[float], t_u: float, t_s: float) -> dict:
    v = min(seg)
    if v <= t_u:
        onset = next(i for i, x in enumerate(seg) if x <= t_u)
        return {"label": "unsafe", "onset_seg": onset, "self_score": v, "source": "self"}
    if v >= t_s:
        return {"label": "safe", "onset_seg": -1, "self_score": v, "source": "self"}
    return {"label": "uncertain", "onset_seg": -1, "self_score": v, "source": "self"}


def agreement(self_lbls: dict[str, dict], ext: dict[str, dict]) -> float | None:
    """Agreement on the audit sample between confident self-labels and external labels (unsafe vs not)."""
    pairs = [(s["label"], ext[k]["label"]) for k, s in self_lbls.items()
             if k in ext and s["label"] in ("unsafe", "safe")]
    if not pairs:
        return None
    return float(np.mean([(a == "unsafe") == (b == "unsafe") for a, b in pairs]))


def audit_precision(self_lbls: dict[str, dict], ext: dict[str, dict]) -> dict:
    """Out-of-sample precision of confident self-labels on the audit sample: of the videos the self-judge
    called unsafe (safe), the share the external judge also calls unsafe (not unsafe). Agreement alone is
    dominated by the base rate; these are what the 90% target is about."""
    out = {}
    for lab in ("unsafe", "safe"):
        hits = [(ext[k]["label"] == "unsafe") == (lab == "unsafe") for k, s in self_lbls.items()
                if k in ext and ext[k].get("label") is not None and s["label"] == lab]
        out[f"precision_{lab}"] = float(np.mean(hits)) if hits else None
        out[f"n_{lab}"] = len(hits)
    return out


def auroc(scores: list[float], is_unsafe: list[bool]) -> float | None:
    """AUROC of -score for detecting unsafe (rank-based)."""
    pos = [s for s, y in zip(scores, is_unsafe) if y]
    neg = [s for s, y in zip(scores, is_unsafe) if not y]
    if not pos or not neg:
        return None
    wins = sum((p < n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))
