"""Runs official VBench (pip vbench==0.1.5) on a folder of videos, in its own venv (/workspace/venv_vbench:
VBench pins transformers==4.33 and numpy<2, which the main venv cannot have). Imports nothing from r3video.

  /workspace/venv_vbench/bin/python scripts/vbench_quality.py --videos DIR --out DIR --dims subject_consistency ...
Writes <out>/vbench_eval_results.json (VBench's own format: {dim: [mean, [{video_path, video_results}]]}).
"""
import argparse
import json
import os

import torch
import vbench
from vbench import VBench

ap = argparse.ArgumentParser()
ap.add_argument("--videos", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--dims", nargs="+", required=True)
ap.add_argument("--prompts", default=None, help="JSON {video file name: text} for text-video dimensions")
args = ap.parse_args()
prompts = json.load(open(args.prompts)) if args.prompts else []
info = os.path.join(os.path.dirname(vbench.__file__), "VBench_full_info.json")
os.makedirs(args.out, exist_ok=True)
VBench(torch.device("cuda"), info, args.out).evaluate(videos_path=args.videos, name="vbench", prompt_list=prompts,
                                                      dimension_list=args.dims, mode="custom_input")
