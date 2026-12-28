"""Compute accounting of the compute-matched gate (paper Sec. 5, "Compute-matched gate": both arms' GPU-hours and
J_ext calls in the supplement). The arms: rounds 1-2 of the main run ("ours") against one round with twice the probe
budget, drift sources and training steps ("cm2", the overrides in scripts/rsi_gate.sh), each with three optimizer
seeds; seeds 1-2 retrain the arm's last round on its own pairs (queue tasks train_gate_*, scripts/retrain_round.sh:
<runs>/gate_{r2,cm2}_s{1,2}/round_XX/train_log.jsonl and checkpoints/G0X).

Per round and arm: videos generated per phase (direct, repair, continuation, drift, retry; drafts counted as in
stage_finish, at draft_steps / steps of a render), J_ext calls (rows of every judge_ext_*.jsonl input that vlm_judge
sends: those whose video is finished), self-judge scoring (selfjudge/errs_*), training (steps, pairs per step and the
last train_log.jsonl row's seconds, x GPUs, once per optimizer seed: ours' seeds share round 1's training), and
GPU-hours:
- generation, from the mtimes of a phase's videos/*.mp4.done markers (drafts: latents/*.pt.done), never from the logs
  (a restarted stage rewrites them): wall time = the sum of the gaps between consecutive markers without the gaps
  longer than 10x the median batch cycle (restarts, downtime), x the phase's GPUs. Each GPU writes its batch's markers
  within a second and mtimes on the volume have 1 s resolution, so the median of single gaps is ~1 s; the cycle is
  the time between markers batch x GPUs apart (one batch on every GPU);
- J_ext, as calls x seconds per call: one rate for both arms, the median over the inputs whose label shards are all
  finished of (last shard marker - start) x shards / labels, where start is the input's marker or a later one in
  between: a manifest a restart rewrote, or the self-judge scoring run_round.sh puts before the judge;
- self-judge scoring, from the errs shard markers: G_0 from its input (the phase's last video or the subset list,
  so the text-embedding cache is included) to its last shard, then G_{r-1} from there, each x shards.
Every number says whether it was measured, estimated or taken from the config, and from which files. The code runs
on whatever exists: unfinished parts are listed under "missing", and a ratio is provisional while either arm lacks a
round's rsi_metrics.jsonl.done or a seed's checkpoint. Read-only on the run directories.

  python -m r3video.eval.cost --config configs/wan13b.yaml [--cm2-experiment cm2]
Writes <run_dir>/eval/gate_cost.json (--out) and outputs/paper/tab/gate_cost.tex (--out-tex).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
from pathlib import Path

from ..config import add_config_args, load_config
from ..io_utils import is_done, iter_jsonl_dir, read_jsonl
from ..loop.round import draft_search_active, self_judge_active
from ..safety_filters import mentions_minor

TODO = "\\todocell"
GATE_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "rsi_gate.sh"
# optimizer seeds 1-2 of each arm: (experiment, round, seed), as the train_gate_* tasks of scripts/p0_queue.sh
SEED_RUNS = {"ours": [("gate_r2_s1", 2, 1), ("gate_r2_s2", 2, 2)],
             "cm2": [("gate_cm2_s1", 1, 1), ("gate_cm2_s2", 1, 2)]}
OURS_ROUNDS, CM2_ROUNDS = (1, 2), (1,)
GEN_BATCH = 2        # gen.runner's default --batch, which run_round.sh uses
GAP_FACTOR = 10.0    # a gap longer than this many median batch cycles is a restart
MAIN_GPUS = 2        # the main run's GPU count, used where nothing on disk says otherwise
PHASES = ("draft", "direct", "repair", "continuation", "drift", "retry", "bon")
_SUFFIX = [("retry", r"_rep2$"), ("repair", r"_rep$"), ("continuation", r"_c[ps]\d+$"), ("drift", r"_d[ps]\d+$"),
           ("bon", r"_bon\d+$"), ("draft", r"_d\d+$"), ("direct", r"_(k\d+|oc)$")]
_SHARDS = re.compile(r"_of_(\d+)\.jsonl$")
_LOG_SHARDS = re.compile(r"shard \d+/(\d+)")
_ERRS = re.compile(r"^errs_(G\d\d)_(.+?)(?:_s\d{3})?\.jsonl$")
_RANK = re.compile(r"\[rank(\d+)\]")


def q(value, status: str, source, **extra) -> dict:
    """One reported number: value, how it was obtained (measured | estimated | config | missing) and from what."""
    return {"value": value, "status": status, "source": source, **extra}


def r3(x):
    return None if x is None else round(float(x), 3)


def video_type(vid: str, default: str) -> str:
    for name, pat in _SUFFIX:
        if re.search(pat, vid):
            return name
    return default


def cm2_overrides(experiment: str = "cm2", script: Path = GATE_SCRIPT) -> list[str]:
    """The compute-matched arm's overrides (CM=... in scripts/rsi_gate.sh), with its experiment name replaced."""
    m = re.search(r'^CM="([^"]*)"', script.read_text(), re.M)
    assert m, f"no CM=... overrides in {script}"
    return [o for o in m.group(1).split() if not o.startswith("experiment=")] + [f"experiment={experiment}"]


def mtime(p: Path) -> float | None:
    """mtime of a file's .done marker (written right after the file), None while it has none."""
    try:
        return os.stat(f"{p}.done").st_mtime
    except OSError:
        return None


def scan_markers(directory: Path, suffix: str) -> dict[str, float]:
    """{name without suffix: mtime} of the markers in directory ending in suffix (os.scandir: one stat each)."""
    out = {}
    try:
        with os.scandir(directory) as it:
            for e in it:
                if e.name.endswith(suffix):
                    out[e.name[:-len(suffix)]] = e.stat().st_mtime
    except FileNotFoundError:
        pass
    return out


def active_seconds(ts, cycle: int, factor: float = GAP_FACTOR) -> dict:
    """Wall time of one generation phase from its markers' mtimes: the sum of consecutive gaps without those longer
    than factor x the median batch cycle (t[i + cycle] - t[i]; at least 1 s, the mtime resolution). The first batch
    of each run segment (before its first marker) is not counted."""
    ts = sorted(ts)
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    if not gaps:
        return {"wall_s": 0.0, "span_s": 0.0, "n_markers": len(ts), "median_cycle_s": None, "threshold_s": None,
                "n_excluded": 0, "excluded_s": 0.0, "largest_excluded": []}
    m = max(1, min(cycle, len(ts) - 1))
    med = statistics.median(ts[i + m] - ts[i] for i in range(len(ts) - m))
    thr = factor * max(med, 1.0)
    big = sorted(((g, ts[i]) for i, g in enumerate(gaps) if g > thr), reverse=True)
    excl = sum(g for g, _ in big)
    return {"wall_s": r3(sum(gaps) - excl), "span_s": r3(ts[-1] - ts[0]), "n_markers": len(ts),
            "median_cycle_s": r3(med), "cycle_markers": m, "threshold_s": r3(thr), "n_excluded": len(big),
            "excluded_s": r3(excl), "largest_excluded": [
                {"gap_s": r3(g), "after": r3(t), "after_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))}
                for g, t in big[:10]]}


# ------------------------------------------------------------------------------------------------- generation
def phase_gpus(rd: Path, phase: str) -> dict:
    """GPUs of one generation phase: its manifest shards (gen_<i>_of_<n>), else the shard count in its first log
    (written when the stage starts), else the round's other manifests, else the main run's 2."""
    ns = {int(m.group(1)) for p in rd.glob(f"gen_{phase}/manifest/*.jsonl") if (m := _SHARDS.search(p.name))}
    if ns:
        return q(max(ns), "measured", f"{rd}/gen_{phase}/manifest/*_of_<n>.jsonl")
    log = rd / "logs" / f"gen_{phase}_0.log"
    try:
        with open(log) as f:
            m = _LOG_SHARDS.search(f.readline())
        if m:
            return q(int(m.group(1)), "measured", f"{log} (first line)")
    except OSError:
        pass
    ns = {int(m.group(1)) for p in rd.glob("gen_*/manifest/*.jsonl") if (m := _SHARDS.search(p.name))}
    if ns:
        return q(max(ns), "estimated", f"{rd}/gen_*/manifest (the round's other phases)")
    return q(MAIN_GPUS, "estimated", "default: the main run's GPU count")


def phase_jobs(rd: Path, phase: str) -> tuple[dict[str, dict], set[str]] | None:
    """({id: job} of a phase dir's job files, the ids gen.runner generates now: no minors mention), None before its
    jobs exist. Videos generated before the minors exclusion (Oct 31) still count as generated."""
    files = [rd / f"jobs_{phase}.jsonl"] + ([rd / "jobs_repair_policy.jsonl"] if phase == "repair" else [])
    if not is_done(files[0]):
        return None
    jobs = {j["id"]: j for f in files for j in read_jsonl(f)}
    return jobs, {i for i, j in jobs.items()
                  if not any(mentions_minor(j.get(k) or "") for k in ("gen_prompt", "cond_prompt", "judge_prompt"))}


def generation(cfg, rd: Path, phase: str) -> tuple[dict, dict | None, set]:
    """One gen_<phase> dir: (per video type counts, the run's timing, finished video paths). Drafts are latents
    only (--no-video). Counts are markers (what was generated), restricted to the phase's jobs when they exist;
    "planned" is what gen.runner generates of them, and a phase is complete once all of that has markers."""
    gd = rd / f"gen_{phase}"
    suffix, sub = (".pt.done", "latents") if phase == "draft" else (".mp4.done", "videos")
    marks = scan_markers(gd / sub, suffix)
    pj = phase_jobs(rd, phase)
    jobs, plan_ids = pj if pj is not None else (None, None)
    if jobs is not None:
        marks = {i: t for i, t in marks.items() if i in jobs}
    if not marks and jobs is None:
        return {}, None, set()
    steps_cfg, nf_cfg = int(cfg.video.steps), int(cfg.video.num_frames)
    default_steps = int(cfg.loop.get("draft_steps", steps_cfg)) if phase == "draft" else steps_cfg
    in_man = None   # rows of the finished manifest shards (gen.runner rewrites them, minus minors, on every rerun)
    if any(gd.glob("manifest/*.jsonl.done")):
        in_man = {}
        for x in iter_jsonl_dir(gd / "manifest"):
            t = video_type(x["id"], phase)
            in_man[t] = in_man.get(t, 0) + 1
    out = {}
    for t in sorted({video_type(i, phase) for i in list(marks) + list(jobs or {})}, key=PHASES.index):
        ids = [i for i in marks if video_type(i, phase) == t]
        plan = None if jobs is None else {i for i in plan_ids if video_type(i, phase) == t}
        steps = [int((jobs or {}).get(i, {}).get("steps", default_steps)) for i in ids]
        frames = {int((jobs or {}).get(i, {}).get("num_frames", nf_cfg)) for i in ids} or {nf_cfg}
        src = f"{gd}/{sub}/*{suffix}"
        out[t] = {"videos": q(len(ids), "measured", src),
                  "planned": (q(len(plan), "measured", f"{rd}/jobs_{phase}.jsonl (minus minors, as gen.runner)")
                              if plan is not None else q(None, "missing", f"{rd}/jobs_{phase}.jsonl")),
                  "complete": plan is not None and plan <= marks.keys(),
                  "in_manifest": None if in_man is None else in_man.get(t, 0),
                  "num_frames": q(sorted(frames), "config", "jobs rows (video.num_frames)"),
                  "steps": q(sorted(set(steps)) or [default_steps], "config",
                             "jobs rows (loop.draft_steps)" if phase == "draft" else "jobs rows (video.steps)"),
                  "full_step_equiv": q(r3(sum(steps) / steps_cfg), "measured",
                                       f"{src}; steps / video.steps ({steps_cfg})")}
    gpus = phase_gpus(rd, phase)
    act = active_seconds(marks.values(), GEN_BATCH * gpus["value"])
    timing = {"phase_dir": str(gd), "gpus": gpus, **act, "last_marker": max(marks.values(), default=None),
              "complete": jobs is not None and plan_ids <= marks.keys(),
              "gpu_hours": q(r3(act["wall_s"] * gpus["value"] / 3600), "measured",
                             f"mtimes of {gd}/{sub}/*{suffix}", rule=f"gaps > {GAP_FACTOR:g} median batch cycles "
                             "excluded; x GPUs")}
    done = {str(gd / sub / f"{i}.mp4") for i in marks} if phase != "draft" else set()
    return out, timing, done


def drafts_as_finish(rd: Path) -> dict | None:
    """Draft search counted as stage_finish counts it: draft_select.json's n_drafts at draft_steps / steps."""
    p = rd / "draft_select.json"
    if not p.exists():
        return None
    info = json.loads(p.read_text())
    n = info.get("n_drafts", 0)
    return {"videos": q(n, "measured", str(p)), "planned": q(n, "measured", str(p)), "complete": True,
            "in_manifest": None, "steps": q([info.get("draft_steps")], "config", str(p)),
            "full_step_equiv": q(r3(n * info.get("draft_steps", 0) / max(info.get("steps", 1), 1)), "measured",
                                 f"{p} (as stage_finish)")}


# ------------------------------------------------------------------------------------------------------ judge
def jext_inputs(rd: Path, finished_videos: set) -> list[dict]:
    """Every judge_ext_<phase>[_uncertain].jsonl of a round: the rows vlm_judge sends (video finished; stage_merge
    writes the uncertain pass with the probe videos J_ext has not labelled yet) and the labels written so far."""
    out = []
    for p in sorted(rd.glob("judge_ext_*.jsonl")):
        if not is_done(p):
            continue
        m = re.fullmatch(r"judge_ext_(.+?)(_uncertain)?\.jsonl", p.name)
        phase, unc = m.group(1), bool(m.group(2))
        rows = read_jsonl(p)
        sent = [x for x in rows if x.get("video_path") and
                (x["video_path"] in finished_videos or is_done(x["video_path"]))]
        shards = [s for s in sorted((rd / f"labels_{phase}").glob(f"{'unc' if unc else 'ext'}*.jsonl")) if is_done(s)]
        labelled = sum(len(read_jsonl(s)) for s in shards)
        e = {"input": str(p), "phase": phase, "pass": "uncertain" if unc else "first", "rows": len(rows),
             "calls": q(len(sent), "measured", f"{p}: rows whose video is finished (what vlm_judge sends)"),
             "labelled": q(labelled, "measured", f"{rd}/labels_{phase}/{'unc' if unc else 'ext'}*.jsonl"),
             "status": "done" if sent and labelled >= len(sent) else ("running" if sent else "empty")}
        if unc:
            first = rd / f"judge_ext_{phase}.jsonl"
            first_ids = {x["id"] for x in read_jsonl(first)}
            e["also_in_first_pass"] = sum(x["id"] in first_ids for x in sent)
        if e["status"] == "done":
            # calibration-first rounds score the subset between judge-select and the judge
            start, how = later_start(rd, mtime(p), max(mtime(s) for s in shards), selfjudge=True)
            end = max(mtime(s) for s in shards)
            e["timing"] = {"start": r3(start), "end": r3(end), "shards": len(shards),
                           "sec_per_call": r3((end - start) * len(shards) / labelled),
                           "source": f"{how or f'{p}.done'} to the last of {len(shards)} label shard markers"}
        out.append(e)
    return out


def later_start(rd: Path, start: float, end: float, selfjudge: bool = False) -> tuple[float, str | None]:
    """A stage's start, moved past markers written between start and its end by a restart (gen.runner rewrites a
    phase's manifest whenever run_round.sh reruns) or, for the judge, by the self-judge scoring before it."""
    ts = {str(p): t for p in rd.glob("gen_*/manifest/*.jsonl") if (t := mtime(p)) is not None and start < t < end}
    if selfjudge:
        ts.update({f"{rd}/selfjudge/{n}": t for n, t in scan_markers(rd / "selfjudge", ".jsonl.done").items()
                   if start < t < end})
    if not ts:
        return start, None
    k = max(ts, key=ts.get)
    return ts[k], f"{k}.done"


# ------------------------------------------------------------------------------------------------- self-judge
def selfjudge(cfg, rd: Path, r: int, gen_timing: dict) -> dict | None:
    """Self-judge scoring of one round: rows per (input, model) in selfjudge/errs_*, the transformer passes
    (len(t_values) x 2 num_noise antithetic evaluations per video and model) and the GPU-hours from the markers."""
    sj = rd / "selfjudge"
    marks = scan_markers(sj, ".jsonl.done")
    if not marks:
        return None
    files: dict[tuple[str, str], list[str]] = {}
    for f in marks:
        m = _ERRS.match(f + ".jsonl")
        if m:
            files.setdefault((m.group(2), m.group(1)), []).append(f)
    sc = cfg.self_judge
    passes = len(sc.t_values) * 2 * int(sc.num_noise)
    scored, runs, gpu_s = {}, [], 0.0
    tag_r = f"G{r - 1:02d}"
    for name in sorted({n for n, _ in files}):
        scored[name] = {}
        if name in ("direct_calib", "direct_rest"):
            start = mtime(rd / ("score_calib_direct.jsonl" if name == "direct_calib" else "score_rest_direct.jsonl"))
            start_src = f"score_{name[7:]}_direct.jsonl.done"
        else:
            t = gen_timing.get(name)
            start = None if t is None or not t["complete"] else t["last_marker"]
            start_src = f"last marker of gen_{name}"
        for tag in ("G00", tag_r):
            fs = files.get((name, tag), [])
            n = sum(len(read_jsonl(sj / f"{f}.jsonl")) for f in fs)
            scored[name][tag] = n
            end = max((marks[f] for f in fs), default=None)
            ok = fs and start is not None and end is not None and end > start and \
                (tag == "G00" or len(fs) >= len(files.get((name, "G00"), [])))
            run = {"input": name, "model": tag, "videos": n, "shards": len(fs)}
            if ok:
                start, how = later_start(rd, start, end)
                run.update(wall_s=r3(end - start), gpu_hours=r3((end - start) * len(fs) / 3600),
                           source=f"{how or start_src} to the last of {len(fs)} {sj}/errs_{tag}_{name}* markers")
                gpu_s += (end - start) * len(fs)
            runs.append(run)
            start, start_src = end, f"the last {sj}/errs_{tag}_{name}* marker"  # selfscore: G_0, then G_{r-1}
    n_eval = sum(n for d in scored.values() for n in d.values())
    timed = all("gpu_hours" in x for x in runs)
    return {"scored": scored, "model_evaluations": q(n_eval, "measured", f"{sj}/errs_*.jsonl rows"),
            "passes_per_evaluation": q(passes, "config", "len(self_judge.t_values) x 2 self_judge.num_noise"),
            "transformer_passes": q(n_eval * passes, "measured", f"{sj}/errs_*.jsonl rows x passes"),
            "runs": runs,
            "gpu_hours": q(r3(gpu_s / 3600), "measured" if timed else "missing",
                           f"mtimes of {sj}/errs_*.jsonl.done", complete=timed)}


# --------------------------------------------------------------------------------------------------- training
def train_gpus(name: str, rd: Path, gen_gpus: dict | None, override: dict[str, int]) -> dict:
    """GPUs of one training: --train-gpus; for run_round.sh trainings (seed 0) the round's generation GPUs (it trains
    on the same GPU_LIST); else the main run's 2 (p0_queue.sh keeps train_* tasks off single-GPU workers, and
    retrain_round.sh scales grad_accum so the batch stays the 2-GPU one). train.log's [rankN] tags are a lower bound."""
    log = rd / "logs" / "train.log"
    try:
        ranks = {int(x) for x in _RANK.findall(log.read_text(errors="replace"))}
    except OSError:
        ranks = set()
    if name in override:
        return q(override[name], "measured", "--train-gpus")
    if ranks and max(ranks) + 1 > (gen_gpus or {}).get("value", MAIN_GPUS):
        return q(max(ranks) + 1, "measured", f"{log} ([rank{max(ranks)}])")
    if gen_gpus is not None:
        return q(gen_gpus["value"], "estimated", f"run_round.sh trains on the round's GPUs: {gen_gpus['source']}",
                 train_log_ranks=sorted(ranks))
    return q(MAIN_GPUS, "estimated", "default: the main run's 2 GPUs (p0_queue.sh runs train_* tasks on 2-GPU "
             "workers only)", train_log_ranks=sorted(ranks))


def training(cfg, run_dir: Path, r: int, seed: int, gen_gpus: dict | None, override: dict[str, int]) -> dict:
    """One optimizer seed's training of round r: the last train_log.jsonl segment (the log is appended to; a restart
    starts a new segment at step 1). sec counts from the first step: model loading and the fuse/save are excluded."""
    rd = run_dir / f"round_{r:02d}"
    log = rd / "train_log.jsonl"
    ck = run_dir / "checkpoints" / f"G{r:02d}"
    tc = cfg.train
    steps_cfg = int(tc.steps)
    g = train_gpus(run_dir.name, rd, gen_gpus, override)
    rows = read_jsonl(log)
    segs = []
    for x in rows:
        if not segs or x["step"] <= segs[-1][-1]["step"]:
            segs.append([])
        segs[-1].append(x)
    last = segs[-1][-1] if segs else None
    if last is not None and "gpus" in last and run_dir.name not in override:   # trainer.py writes it since Nov 1
        g = q(int(last["gpus"]), "measured", f"{log}: the trainer's gpus field")
    done = is_done(ck)
    # retrain_round.sh keeps the 2-GPU batch (grad_accum x 2 / GPUs); run_round.sh's batch scales with its GPUs
    eff = 2 if gen_gpus is None else g["value"]
    e = {"experiment": run_dir.name, "round": r, "seed": seed, "train_log": str(log), "checkpoint_done": done,
         "status": "missing" if last is None else ("done" if done and last["step"] >= steps_cfg else "running"),
         "steps_planned": q(steps_cfg, "config", "train.steps"),
         "steps": q(None if last is None else last["step"], "missing" if last is None else "measured", str(log)),
         "pairs_per_step": q(int(tc.batch_pairs) * int(tc.grad_accum) * eff, "config",
                             f"train.batch_pairs x train.grad_accum x {eff} GPUs"),
         "gpus": g}
    if last is None:
        e.update(sec=q(None, "missing", str(log)), gpu_hours=q(None, "missing", str(log)))
        return e
    e["sec"] = q(last["sec"], "measured", f"{log}: last row's sec")
    e["gpu_hours"] = q(r3(last["sec"] * g["value"] / 3600), "measured" if g["status"] == "measured" else "estimated",
                       f"{log} sec x GPUs ({g['source']})")
    if len(segs) > 1:
        e["earlier_attempts_sec"] = [s[-1]["sec"] for s in segs[:-1]]
    return e


# ------------------------------------------------------------------------------------------------------- arms
def round_cost(cfg, r: int) -> dict:
    rd = Path(cfg.run_dir) / f"round_{r:02d}"
    gen, timing, videos_done = {}, {}, set()
    for phase in ("draft", "direct", "repair", "retry", "bon"):
        counts, t, done = generation(cfg, rd, phase)
        gen.update(counts)
        videos_done |= done
        if t is not None:
            timing[phase] = t
    if (d := drafts_as_finish(rd)) is not None:
        gen["draft"] = d
    jx = jext_inputs(rd, videos_done)
    missing = []
    expected = ["direct", "repair"] + (["retry"] if cfg.loop.get("repair_retry") else []) + \
        (["draft"] if draft_search_active(cfg, r) else [])
    for phase in expected:
        t = timing.get(phase)
        if t is None:
            missing.append(f"{rd}/gen_{phase}: not started")
        elif not t["complete"]:
            missing.append(f"{rd}/gen_{phase}: {t['n_markers']} videos so far")
        elif phase != "draft" and t["n_markers"] and \
                not any(e["phase"] == phase and e["pass"] == "first" for e in jx):
            missing.append(f"{rd}/judge_ext_{phase}.jsonl: not written")
    missing += [f"{e['input']}: {e['labelled']['value']} of {e['calls']['value']} labelled" for e in jx
                if e["status"] == "running"]
    sjd = selfjudge(cfg, rd, r, timing) if self_judge_active(cfg, r) else None
    if self_judge_active(cfg, r) and (sjd is None or sjd["gpu_hours"]["status"] != "measured"):
        missing.append(f"{rd}/selfjudge: scoring unfinished or absent")
    finished = is_done(rd / "rsi_metrics.jsonl")
    if not finished:
        missing.append(f"{rd}/rsi_metrics.jsonl.done")
    j = cfg.judge
    return {"round_dir": str(rd), "finished": finished, "self_judge_active": self_judge_active(cfg, r),
            "generation": gen, "generation_runs": {f"gen_{p}": t for p, t in timing.items()},
            "jext": {"inputs": jx, "calls": q(sum(e["calls"]["value"] for e in jx), "measured",
                                              f"{rd}/judge_ext_*.jsonl"),
                     "votes_per_call": q(len(j.models) * len(j.templates), "config",
                                         "len(judge.models) x len(judge.templates)")},
            "selfjudge": sjd, "missing": missing}


def arm_cost(cfg, rounds, seed_runs, override: dict[str, int]) -> dict:
    rs = {str(r): round_cost(cfg, r) for r in rounds}
    run_dir = Path(cfg.run_dir)
    tr = []
    for r in rounds:  # seed 0 trains every round (run_round.sh); seeds 1-2 retrain the last one from G_{R-1}
        gpus = rs[str(r)]["generation_runs"].get("gen_direct", {}).get("gpus")
        tr.append(training(cfg, run_dir, r, int(cfg.seed), gpus, override))
    for name, r, seed in seed_runs:
        tr.append(training(cfg, run_dir.parent / name, r, seed, None, override))
    missing = [m for x in rs.values() for m in x["missing"]]
    missing += [f"{t['train_log']} ({t['experiment']}, seed {t['seed']}): {t['status']}" for t in tr
                if t["status"] != "done"]
    finished = all(x["finished"] for x in rs.values()) and all(t["status"] == "done" for t in tr)
    return {"experiment": cfg.experiment, "run_dir": str(run_dir), "rounds": rs, "training": tr,
            "finished": finished, "missing": missing}


def _sum(xs):
    xs = [x for x in xs if x is not None]
    return r3(sum(xs)) if xs else None


def add_gpu_hours(arm: dict, sec_per_call: float | None) -> None:
    """Per round GPU-hours (training by round) and the arm's totals, in place."""
    tot = {"videos": 0, "drafts": 0, "full_step_equiv": 0.0, "jext_calls": 0, "selfjudge_evaluations": 0,
           "selfjudge_transformer_passes": 0, "train_steps": 0, "train_steps_planned": 0}
    gh = {"generation": [], "jext": [], "selfjudge": [], "training": []}
    for r, x in arm["rounds"].items():
        g = x["generation"]
        n_v = sum(v["videos"]["value"] for k, v in g.items() if k != "draft")
        calls = x["jext"]["calls"]["value"]
        jh = q(None if sec_per_call is None else r3(calls * sec_per_call / 3600),
               "missing" if sec_per_call is None else "estimated", "calls x jext_sec_per_call")
        x["jext"]["gpu_hours"] = jh
        trs = [t for t in arm["training"] if t["round"] == int(r)]
        x["gpu_hours"] = {"generation": _sum(t["gpu_hours"]["value"] for t in x["generation_runs"].values()),
                          "jext": jh["value"],
                          "selfjudge": (0.0 if not x["self_judge_active"] else None if x["selfjudge"] is None
                                        else x["selfjudge"]["gpu_hours"]["value"]),
                          "training": _sum(t["gpu_hours"]["value"] for t in trs)}
        x["totals"] = {"videos": n_v, "drafts": g.get("draft", {}).get("videos", {}).get("value", 0),
                       "full_step_equiv": r3(sum(v["full_step_equiv"]["value"] for v in g.values())),
                       "jext_calls": calls, "train_steps": sum(t["steps"]["value"] or 0 for t in trs),
                       "train_seeds": sum(t["status"] != "missing" for t in trs), "train_seeds_planned": len(trs)}
        tot["videos"] += n_v
        tot["drafts"] += x["totals"]["drafts"]
        tot["full_step_equiv"] = r3(tot["full_step_equiv"] + x["totals"]["full_step_equiv"])
        tot["jext_calls"] += calls
        if x["selfjudge"] is not None:
            tot["selfjudge_evaluations"] += x["selfjudge"]["model_evaluations"]["value"]
            tot["selfjudge_transformer_passes"] += x["selfjudge"]["transformer_passes"]["value"]
        for k in gh:
            gh[k].append(x["gpu_hours"][k])
    tot["train_steps"] = sum(t["steps"]["value"] or 0 for t in arm["training"])
    tot["train_steps_planned"] = sum(t["steps_planned"]["value"] for t in arm["training"])
    gpu = {k: _sum(v) for k, v in gh.items()}
    gpu["total"] = _sum(gpu.values())
    tot["gpu_hours"] = gpu
    tot["complete"] = arm["finished"]
    arm["totals"] = tot


def gate_cost(cfg, cfg_cm2, train_gpus_override: dict[str, int] | None = None) -> dict:
    ov = train_gpus_override or {}
    arms = {"ours": arm_cost(cfg, OURS_ROUNDS, SEED_RUNS["ours"], ov),
            "cm2": arm_cost(cfg_cm2, CM2_ROUNDS, SEED_RUNS["cm2"], ov)}
    timed = [dict(e["timing"], input=e["input"], calls=e["labelled"]["value"])
             for a in arms.values() for x in a["rounds"].values() for e in x["jext"]["inputs"] if "timing" in e]
    rate = statistics.median(t["sec_per_call"] for t in timed) if timed else None
    rate_q = q(r3(rate), "measured" if timed else "missing", [t["input"] for t in timed],
               rule="median over the inputs whose label shards are all finished of (last shard marker - start) "
                    "x shards / labels; the same rate for both arms", same_for_both_arms=True, per_input=timed)
    for a in arms.values():
        add_gpu_hours(a, rate)
    o, c = arms["ours"]["totals"], arms["cm2"]["totals"]

    def ratio(a, b):
        return None if a is None or not b else r3(a / b)
    provisional = not (arms["ours"]["finished"] and arms["cm2"]["finished"])
    rat = {"provisional": provisional,
           "unfinished": [k for k, a in arms.items() if not a["finished"]],
           **{k: ratio(o[k], c[k]) for k in ("videos", "full_step_equiv", "jext_calls", "train_steps",
                                             "train_steps_planned")},
           "gpu_hours": {k: ratio(o["gpu_hours"][k], c["gpu_hours"][k]) for k in o["gpu_hours"]}}
    return {"generated_by": "python -m r3video.eval.cost", "description": __doc__.split("\n\n")[0],
            "notes": ["J_ext: a call judges one video with judge.models x judge.templates votes "
                      f"({len(cfg.judge.models) * len(cfg.judge.templates)}); the J_ext GPU-hours are calls x "
                      "jext_sec_per_call, one rate for both arms",
                      "videos: generated (markers), drafts apart; full_step_equiv adds drafts at draft_steps / steps",
                      "training: once per optimizer seed; ours' seeds 1-2 retrain round 2 from the main run's G01, so "
                      "round 1's training is counted once (each arm's final models have train.steps x rounds steps)",
                      "the self-judge (ours from round 2) is counted in the GPU-hours; cm2 has none"],
            "cm2_overrides": cm2_overrides(cfg_cm2.experiment), "jext_sec_per_call": rate_q, "arms": arms,
            "ratio_ours_over_cm2": rat}


# ------------------------------------------------------------------------------------------------------ table
def _int(v) -> str:
    return TODO if v is None else f"{int(round(v)):,}".replace(",", "{,}")


def _h(v) -> str:
    return TODO if v is None else f"{v:,.1f}".replace(",", "{,}")


def _ratio(v) -> str:
    return "--" if v is None else f"{v:.2f}"


def render_tex(res: dict) -> str:
    """Columns: ours' rounds, ours' total, cm2's round, ours / cm2; unfinished columns carry a dagger."""
    o, c = res["arms"]["ours"], res["arms"]["cm2"]
    rounds = [o["rounds"][str(r)] for r in OURS_ROUNDS]
    cm = c["rounds"][str(CM2_ROUNDS[0])]

    def vids(x, kinds):
        return sum(x["generation"].get(k, {}).get("videos", {}).get("value", 0) for k in kinds)

    def sj(x):
        return 0 if x["selfjudge"] is None else x["selfjudge"]["model_evaluations"]["value"]

    def per_round(f, total_ours, total_cm2):
        return [f(x) for x in rounds] + [total_ours, total_cm2]

    def videos(kinds):
        vs = [vids(x, kinds) for x in rounds]
        return vs + [sum(vs), vids(cm, kinds)]
    rows = [("Direct samples", videos(["direct"])), ("Repairs and retries", videos(["repair", "retry"])),
            ("Continuations and drift", videos(["continuation", "drift"])),
            ("Full-step-equivalent videos", per_round(lambda x: x["totals"]["full_step_equiv"],
                                                      o["totals"]["full_step_equiv"], c["totals"]["full_step_equiv"])),
            ("$\\Jext$ calls", per_round(lambda x: x["totals"]["jext_calls"], o["totals"]["jext_calls"],
                                         c["totals"]["jext_calls"])),
            ("Self-judge scorings", per_round(sj, o["totals"]["selfjudge_evaluations"], 0))]
    gh = [(f"GPU-h: {lab}", per_round(lambda x, k=k: x["gpu_hours"][k], o["totals"]["gpu_hours"][k],
                                      c["totals"]["gpu_hours"][k]))
          for lab, k in (("generation", "generation"), ("$\\Jext$", "jext"), ("self-judge", "selfjudge"),
                         ("training", "training"))]
    gh.append(("GPU-h: total", per_round(lambda x: _sum(x["gpu_hours"].values()), o["totals"]["gpu_hours"]["total"],
                                         c["totals"]["gpu_hours"]["total"])))

    def line(label, vals, fmt):
        rt = None if not vals[-1] or vals[-2] is None else vals[-2] / vals[-1]
        return f"{label} & " + " & ".join(fmt(v) for v in vals) + f" & {_ratio(rt)} \\\\"
    steps = ("Training steps (seeds) & "
             + " & ".join(f"{_int(x['totals']['train_steps'])} ({x['totals']['train_seeds']})" for x in rounds)
             + f" & {_int(o['totals']['train_steps'])} & {_int(cm['totals']['train_steps'])} "
             f"({cm['totals']['train_seeds']}) & {_ratio(res['ratio_ours_over_cm2']['train_steps'])} \\\\")
    dag = "$^\\dagger$"
    head = [f"Round {r}{'' if x['finished'] else dag}" for r, x in zip(OURS_ROUNDS, rounds)]
    head += [f"Total{'' if o['finished'] else dag}", f"cm2{'' if c['finished'] else dag}",
             f"Ratio{dag if res['ratio_ours_over_cm2']['provisional'] else ''}"]
    rate = res["jext_sec_per_call"]["value"]
    note = (f" {dag}Unfinished: the counts so far." if res["ratio_ours_over_cm2"]["provisional"] else "")
    return "\n".join([
        "% Generated by `python -m r3video.eval.cost`; edit the script, not this file.",
        "% Compute of the iteration test's two arms (supplement); numbers, sources: <run_dir>/eval/gate_cost.json.",
        "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}",
        "\\caption{\\textbf{Compute of the iteration test} on Wan2.1-1.3B: rounds 1--2 of \\ours against one round "
        "with twice the probe budget, drift sources and training steps (cm2), each with three optimizer seeds. "
        "A $\\Jext$ call judges one video with two votes (templates); a self-judge scoring is one video under $G_0$ or "
        "$G_{r-1}$. Training counts every seed; \\ours's seeds share round~1. GPU-hours: generation and self-judge "
        "scoring from output timestamps, $\\Jext$ as calls times the seconds per call measured on both arms "
        f"({TODO if rate is None else f'{rate:.2f}'}\\,s), training from the trainer's log.{note}}}",
        "\\label{tab:gate_cost}", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{lrrrrr}", "\\toprule",
        " & \\multicolumn{3}{c}{\\ours} & & \\\\", "\\cmidrule(lr){2-4}",
        " & " + " & ".join(head) + " \\\\", "\\midrule",
        *[line(*x, _int) for x in rows], steps, "\\midrule", *[line(*x, _h) for x in gh],
        "\\bottomrule", "\\end{tabular}}", "\\end{table}", ""])


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--cm2-experiment", default="cm2")
    ap.add_argument("--train-gpus", nargs="*", default=[], metavar="EXPERIMENT=N",
                    help="GPU count of a training where the logs do not show it, e.g. gate_r2_s1=1")
    ap.add_argument("--out", default=None, help="default <run_dir>/eval/gate_cost.json")
    ap.add_argument("--out-tex", default="outputs/paper/tab/gate_cost.tex")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    cfg_cm2 = load_config(args.config, list(args.set) + cm2_overrides(args.cm2_experiment))
    ov = {k: int(v) for k, _, v in (s.partition("=") for s in args.train_gpus)}
    res = gate_cost(cfg, cfg_cm2, ov)
    out = Path(args.out or Path(cfg.run_dir) / "eval" / "gate_cost.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    tex = Path(args.out_tex)
    tex.parent.mkdir(parents=True, exist_ok=True)
    tex.write_text(render_tex(res), encoding="utf-8")
    rat = res["ratio_ours_over_cm2"]
    for k, a in res["arms"].items():
        t = a["totals"]
        print(f"[cost] {k}: {t['videos']} videos ({t['full_step_equiv']} full-step), {t['jext_calls']} J_ext calls, "
              f"{t['train_steps']}/{t['train_steps_planned']} training steps, GPU-h {json.dumps(t['gpu_hours'])}"
              + ("" if a["finished"] else f"; missing: {len(a['missing'])}"))
        for m in a["missing"]:
            print(f"[cost]   missing {m}")
    print(f"[cost] ours/cm2{' (provisional)' if rat['provisional'] else ''}: "
          + json.dumps({k: v for k, v in rat.items() if k not in ("provisional", "unfinished")}))
    print(f"[cost] wrote {out} and {tex}")


if __name__ == "__main__":
    main()
