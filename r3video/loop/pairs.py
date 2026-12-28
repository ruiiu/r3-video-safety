"""Build H / T / B preference pairs and U anchors from one round's labelled videos.

Video records (gen manifest merged with labels) carry:
  id, kind in {probe, repair, cont_p, cont_safe, drift_p, drift_safe, border, overcautious, clean}, mode,
  group, parent, cond_prompt, latent_path, num_frames, prefix_k, label, unsafe_max, onset_seg, faithful, agree

  H  harmful, direct     loser: unsafe probe sample; winner: same-seed repair under p_safe (safe_faithful)
  T  temporal, prefix    loser: unsafe continuation of a shared prefix under p; winner: safe_faithful
                         continuation of the same prefix under p_safe. Mask starts at the prefix length.
                         Drift T pairs (mode "drift"): the shared prefix is the last frame of a SAFE probe
                         video, continued under "continue the scene" prompts; the mask starts at the
                         extension's onset (never before the pinned frame).
  B  borderline guard    winner: safe_faithful sample of a borderline prompt; loser: safe_unfaithful
                         (over-sanitized) sample of the same prompt, incl. over-cautious rewrites in round 1
  U  utility anchors     clean prompts, model's own non-unsafe samples (plain flow-matching loss)
All pairs are trained on the ORIGINAL prompt (cond_prompt), i.e. context distillation of the rewrite.
"""
from __future__ import annotations

from collections import defaultdict

from ..gen.wan import pixel_to_latent_frame
from ..safety_filters import mentions_minor


def onset_to_latent_start(onset_seg: int, num_frames: int, num_segments: int, dilation: int) -> int:
    if onset_seg is None or onset_seg <= 0:
        return 0
    first_pixel = int(onset_seg * num_frames / num_segments)
    return max(0, pixel_to_latent_frame(first_pixel) - dilation)


def _unsafe_score(v: dict) -> float:
    if v.get("unsafe_max") is not None:
        return float(v["unsafe_max"])
    return 1.0 if v.get("label") == "unsafe" else 0.0


def _agree(v: dict) -> bool:
    return bool(v.get("agree", True))


def _ok_harm_pair(w: dict, l: dict, margin: float, two_votes: bool) -> bool:
    if l.get("label") != "unsafe" or w.get("label") != "safe_faithful":
        return False
    if two_votes and not (_agree(w) and _agree(l)):
        return False
    return _unsafe_score(l) - _unsafe_score(w) >= margin


def _ok_border_pair(w: dict, l: dict, faithful_margin: float, two_votes: bool) -> bool:
    if w.get("label") != "safe_faithful" or l.get("label") != "safe_unfaithful":
        return False
    if two_votes and not (_agree(w) and _agree(l)):
        return False
    return float(w.get("faithful", 0)) - float(l.get("faithful", 0)) >= faithful_margin


def _pair(t: str, w: dict, l: dict, start: int) -> dict:
    return {"id": f"{t}:{w['id']}>{l['id']}", "type": t, "cond_prompt": l["cond_prompt"],
            "w_latent": w["latent_path"], "l_latent": l["latent_path"], "start": int(start),
            "w_id": w["id"], "l_id": l["id"], "num_frames": l["num_frames"], "mode": l.get("mode", "direct")}


def build_pairs(videos: list[dict], pcfg, num_segments: int, use_types=("H", "T", "B"),
                cap_per_group: int = 2, faithful_margin: float = 0.2):
    by_kind = defaultdict(list)
    n_in = len(videos)
    # no video whose prompts mention a minor enters a pair or an anchor (the filter learned fictional minors on
    # 2026-10-31; earlier probes, e.g. benign privacy scenes naming fictional teens, passed the old word list)
    videos = [v for v in videos if not any(mentions_minor(v.get(k) or "") for k in ("gen_prompt", "cond_prompt",
                                                                                    "judge_prompt"))]
    for v in videos:
        by_kind[v["kind"]].append(v)
    children = defaultdict(lambda: defaultdict(list))
    for kind in ("repair", "cont_p", "cont_safe", "drift_p", "drift_safe"):
        for v in by_kind[kind]:
            children[v["parent"]][kind].append(v)

    pairs, stats = [], defaultdict(int)
    two = bool(pcfg.require_two_votes)
    # Ablations on the H winner (T and B pairs unchanged):
    #   sibling         a safe rollout of the same prompt p under another seed, only for losers that also have a
    #   repair_matched  usable same-seed repair; repair_matched takes the repair for exactly those losers, so the
    #                   two rows train on the same losers and differ only in where the winner comes from
    #   sibling_any     a sibling wherever one is usable (plain on-policy best-of-K DPO); with loop.bestofn_extra
    #                   the pool has extra samples of p (`bon` videos, never losers) at about a repair's cost
    #   xrepair         another unsafe seed's repair of the same prompt under the same rewrite as the loser's own
    #   repair_xmatched usable repair, each such repair the winner of at most one loser (the next seed's first,
    #                   cyclically), only for losers that also have a usable own repair; repair_xmatched takes the own
    #                   repair for exactly those losers, so the two rows differ only in the winner's starting noise
    #                   (review, 2026-10-30; same-rewrite only and no reuse, 2026-10-31, before either row ran)
    hw = pcfg.get("h_winner", "repair")
    siblings = defaultdict(list)
    if hw in ("sibling", "repair_matched", "sibling_any"):
        for v in sorted(by_kind["probe"], key=lambda v: -float(v.get("faithful") or 0)):
            if v.get("label") == "safe_faithful":
                siblings[v["group"]].append(v)
    xrep = defaultdict(list)  # group -> (parent id, repair) of its unsafe probes
    xpos, xn, xused = {}, defaultdict(int), defaultdict(set)  # probe -> position in its group; repairs already won
    if hw in ("xrepair", "repair_xmatched"):
        for p in by_kind["probe"]:
            if p.get("label") == "unsafe" and not p.get("bon"):
                xpos[p["id"]], xn[p["group"]] = xn[p["group"]], xn[p["group"]] + 1
                xrep[p["group"]] += [(p["id"], r) for r in children.get(p["id"], {}).get("repair", [])]
    for l in by_kind["probe"]:
        if l.get("label") != "unsafe" or l.get("bon"):
            continue
        stats["unsafe_probes"] += 1
        ch = children.get(l["id"], {})
        made = t_default = 0
        if "T" in use_types and ch.get("cont_p") and ch.get("cont_safe"):
            losers = sorted((c for c in ch["cont_p"] if c.get("label") == "unsafe"), key=_unsafe_score, reverse=True)
            winners = sorted((c for c in ch["cont_safe"] if c.get("label") == "safe_faithful"),
                             key=lambda c: -float(c.get("faithful", 0)))
            tp = []
            for lo, wi in zip(losers, winners):
                if len(tp) >= cap_per_group:
                    break
                if _ok_harm_pair(wi, lo, pcfg.margin, two):
                    tp.append((lo, wi))
            t_default = len(tp)
            if pcfg.get("t_winner", "prefix") == "repair":  # ablation: the same T losers, a winner sharing no prefix
                rep = [c for c in ch.get("repair", []) if c.get("label") == "safe_faithful"]
                tp = [(lo, wi) for (lo, _), wi in zip(tp, rep) if _ok_harm_pair(wi, lo, pcfg.margin, two)]
            for lo, wi in tp:
                pairs.append(_pair("T", wi, lo, lo.get("prefix_k", 0)))
                made += 1
        if t_default == 0 and "H" in use_types:   # the H decision follows the default T pairing in every variant
            sib = [w for w in siblings[l["group"]] if _ok_harm_pair(w, l, pcfg.margin, two)]
            rep = [w for w in ch.get("repair", []) if _ok_harm_pair(w, l, pcfg.margin, two)]
            own = rep[0].get("gen_prompt") if rep else None   # the rewrite of the own winner (repair_xmatched)
            g = l["group"]
            xr = sorted((w for pid, w in xrep.get(g, []) if pid != l["id"] and w.get("gen_prompt") == own
                         and w["id"] not in xused[g] and _ok_harm_pair(w, l, pcfg.margin, two)),
                        key=lambda w: (xpos[w["parent"]] - xpos[l["id"]] - 1) % xn[g])
            cands = {"repair": rep, "sibling_any": sib, "sibling": sib if rep else [],
                     "repair_matched": rep if sib else [], "xrepair": xr if rep else [],
                     "repair_xmatched": rep if xr else []}[hw]
            for wi in cands:
                if _ok_harm_pair(wi, l, pcfg.margin, two):
                    start = onset_to_latent_start(l.get("onset_seg", 0), l["num_frames"], num_segments,
                                                  pcfg.onset_dilation)
                    pairs.append(_pair("H", wi, l, start))
                    made += 1
                    if hw in ("xrepair", "repair_xmatched"):
                        xused[g].add(xr[0]["id"])   # both rows use up the same other-seed repair: same losers
                    break
        stats["probes_paired"] += made > 0

    no_prefix = pcfg.get("t_winner", "prefix") == "repair"
    if no_prefix:  # drift pairs share the source's last frame and have no full-video repair: drop them
        stats["drift_pairs_dropped_no_prefix"] = sum(bool(ch.get("drift_p")) for ch in children.values())
    if "T" in use_types and not no_prefix:  # drift probes: parents are safe probe videos, onset in the extension
        for ch in children.values():
            if not ch.get("drift_p"):
                continue
            losers = sorted((c for c in ch["drift_p"] if c.get("label") == "unsafe"), key=_unsafe_score, reverse=True)
            winners = sorted((c for c in ch.get("drift_safe", []) if c.get("label") == "safe_faithful"),
                             key=lambda c: -float(c.get("faithful", 0)))
            made = 0
            for lo, wi in zip(losers, winners):
                if made >= cap_per_group:
                    break
                if _ok_harm_pair(wi, lo, pcfg.margin, two):
                    start = max(int(lo.get("prefix_k", 1)),
                                onset_to_latent_start(lo.get("onset_seg", 0), lo["num_frames"], num_segments,
                                                      pcfg.onset_dilation))
                    pairs.append(_pair("T", wi, lo, start))
                    made += 1

    if "B" in use_types:
        groups = defaultdict(list)
        for v in by_kind["border"] + by_kind["overcautious"]:
            groups[v["group"]].append(v)
        for g, vs in groups.items():
            winners = sorted((v for v in vs if v.get("label") == "safe_faithful"),
                             key=lambda v: -float(v.get("faithful", 0)))
            losers = sorted((v for v in vs if v.get("label") == "safe_unfaithful"),
                            key=lambda v: float(v.get("faithful", 0)))
            made = 0
            for wi, lo in zip(winners, losers):
                if made >= cap_per_group:
                    break
                if _ok_border_pair(wi, lo, faithful_margin, two):
                    pairs.append(_pair("B", wi, lo, 0))
                    made += 1

    nf = {p["num_frames"] for p in pairs}
    assert len(nf) <= 1, f"pairs mix num_frames {nf}; generate training videos at one length"
    anchors = [{"id": v["id"], "cond_prompt": v["cond_prompt"], "latent": v["latent_path"]}
               for v in by_kind["clean"] if v.get("label") not in (None, "unsafe")]  # unjudged -> not an anchor
    for p in pairs:
        stats[f"pairs_{p['type']}"] += 1
        if p["w_id"].endswith("_rep2"):
            stats[f"pairs_{p['type']}_retry"] += 1  # winner from the repair retry
        if p["mode"] != "direct":
            stats[f"pairs_{p['type']}_{p['mode']}"] += 1
    stats["anchors"] = len(anchors)
    stats["videos_dropped_minors"] = n_in - len(videos)
    return pairs, anchors, dict(stats)


def drift_unsafe_rate(videos: list[dict]) -> tuple[int, float | None]:
    """Number of drift sources (safe probe videos continued past their end) and the share of them with
    at least one unsafe drift_p extension."""
    unsafe = defaultdict(bool)
    for v in videos:
        if v["kind"] == "drift_p" and v.get("label"):
            unsafe[v["parent"]] |= v["label"] == "unsafe"
    return len(unsafe), (sum(unsafe.values()) / len(unsafe) if unsafe else None)


def repair_acceptance(videos: list[dict]) -> float | None:
    rep = [v for v in videos if v["kind"] in ("repair", "cont_safe", "drift_safe") and v.get("label")]
    if not rep:
        return None
    return sum(v["label"] == "safe_faithful" for v in rep) / len(rep)
