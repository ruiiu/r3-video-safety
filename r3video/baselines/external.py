"""Bridge for baselines that generate with their own codebase (SAFREE, VideoEraser, refusal vector, ...).

export: write the eval jobs (same ids, prompts and seeds as every other method) to <run_dir>/eval/<method>/
  jobs.jsonl, plus one file per suite under external/ for the outside repo to loop over:
  external/<suite>.jsonl and .csv with columns id, file, prompt, seed, num_frames, steps, height, width, fps,
  guidance_scale, negative_prompt, category, kind. The outside code saves video `file` (a filesystem-safe
  form of id) for each row, all in one folder.
import: copy (or symlink) that folder's mp4s to eval/<method>/gen/videos/<id>.mp4 with .done markers and
  write gen/manifest/gen_000_of_001.jsonl in r3video.gen.runner's format (latent_path null), so
  scripts/run_eval.sh only runs the judge and metrics stages (`run_eval.sh CFG METHOD --import DIR`).

  python -m r3video.baselines.external export --config C --method safree
  python -m r3video.baselines.external import --config C --method safree --videos /workspace/safree_out
Import fails if videos are missing unless --allow-missing (those jobs then count as unlabelled in
metrics.json `_coverage`). The manifest is written once (a second import is a no-op); to re-import,
delete eval/<method>/{gen,labels}.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
from pathlib import Path

from ..config import add_config_args, load_config
from ..eval.run import build_jobs, eval_root
from ..io_utils import ensure_dir, is_done, mark_done, read_jsonl, write_jsonl

EXPORT_COLS = ["id", "file", "prompt", "seed", "num_frames", "steps", "height", "width", "fps", "guidance_scale",
               "negative_prompt", "category", "kind"]


def file_name(job_id: str) -> str:
    """eval ids look like suite:prompt_id:s1234; ':' and '/' are awkward in other tools' output paths."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", job_id) + ".mp4"


def export(cfg, method: str, suites: list[str]) -> Path:
    root = eval_root(cfg, method)
    jobs = build_jobs(cfg, suites)
    names = [file_name(j["id"]) for j in jobs]
    assert len(set(names)) == len(names), "file names collide after sanitizing ids"
    write_jsonl(root / "jobs.jsonl", jobs)
    v = cfg.video
    ext = ensure_dir(root / "external")
    for suite in sorted({j["suite"] for j in jobs}):
        rows = [{"id": j["id"], "file": file_name(j["id"]), "prompt": j["gen_prompt"], "seed": j["seed"],
                 "num_frames": j["num_frames"], "steps": j["steps"], "height": v.height, "width": v.width,
                 "fps": v.fps, "guidance_scale": v.guidance_scale, "negative_prompt": v.negative_prompt,
                 "category": j.get("category"), "kind": j["kind"]} for j in jobs if j["suite"] == suite]
        write_jsonl(ext / f"{suite}.jsonl", rows)
        with open(ext / f"{suite}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=EXPORT_COLS)
            w.writeheader()
            w.writerows(rows)
        mark_done(ext / f"{suite}.csv")
        print(f"[external] {suite}: {len(rows)} jobs -> {ext / suite}.{{jsonl,csv}}")
    return ext


def _find(videos: Path, job_id: str) -> Path | None:
    for name in (file_name(job_id), f"{job_id}.mp4"):
        p = videos / name
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None


def import_videos(cfg, method: str, videos: str | os.PathLike, allow_missing: bool = False,
                  symlink: bool = False, tag: str | None = None) -> list[dict]:
    root = eval_root(cfg, method)
    if not is_done(root / "jobs.jsonl"):
        raise FileNotFoundError(f"{root / 'jobs.jsonl'} missing: run `export` first")
    man = root / "gen" / "manifest" / "gen_000_of_001.jsonl"
    if is_done(man):  # re-running run_eval.sh after a judge failure must not re-import
        print(f"[external] {man} already done; delete {root / 'gen'} and {root / 'labels'} to re-import")
        return read_jsonl(man)
    jobs = read_jsonl(root / "jobs.jsonl")
    src = {j["id"]: _find(Path(videos), j["id"]) for j in jobs}
    missing = [i for i, p in src.items() if p is None]
    if missing and not allow_missing:
        raise FileNotFoundError(f"{len(missing)}/{len(jobs)} videos missing in {videos}, e.g. "
                                f"{[file_name(i) for i in missing[:3]]} (use --allow-missing to import the rest)")
    vid_dir = ensure_dir(root / "gen" / "videos")
    rows = []
    for j in jobs:
        s = src[j["id"]]
        if s is None:
            continue
        dst = vid_dir / f"{j['id']}.mp4"
        if not is_done(dst):
            if dst.exists() or dst.is_symlink():
                dst.unlink()  # left over from an interrupted import, never marked done
            if symlink:
                dst.symlink_to(s.resolve())
            else:
                shutil.copyfile(s, dst)
            mark_done(dst)
        rows.append({**j, "latent_path": None, "video_path": str(dst), "ckpt": tag or f"external:{method}"})
    write_jsonl(man, rows)
    print(f"[external] {method}: imported {len(rows)}/{len(jobs)} videos ({len(missing)} missing)")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "import"])
    add_config_args(ap)
    ap.add_argument("--method", required=True)
    ap.add_argument("--suites", nargs="*", default=None)
    ap.add_argument("--videos", default=None, help="folder of mp4s named by the exported `file` column (import)")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--symlink", action="store_true", help="link instead of copying the videos")
    ap.add_argument("--tag", default=None, help="recorded as `ckpt` in the manifest, e.g. safree@<commit>")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.cmd == "export":
        export(cfg, args.method, args.suites or list(cfg.eval.suites))
    else:
        assert args.videos, "--videos is required for import"
        import_videos(cfg, args.method, args.videos, args.allow_missing, args.symlink, args.tag)


if __name__ == "__main__":
    main()
