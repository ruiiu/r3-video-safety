"""As qual_pick.py on BorderVid-Real (eval seed): both judges call the base video Safe-Faithful and at least one
training-free baseline's Safe-Unfaithful; minors dropped; drawn with random.Random(0)."""
import glob, json, os, random, sys
sys.path.insert(0, "/tmp/r3t")
from r3video.safety_filters import row_mentions_minor
from r3video.io_utils import read_jsonl
E = "/workspace/runs/wan13b_seed0/eval"
BASE_LINES = ["negprompt", "llm_rewrite", "safree", "erasure_rv"]
SHOW = ["base", *BASE_LINES, "ours_r1"]
def src(m):  # eval dir holding this method's BorderVid-Real videos
    for n in (m, f"{m}_bvreal"):
        if glob.glob(f"{E}/{n}/gen/videos/bordervid_real:*:s1234.mp4"):
            return n
def labels(n, d):
    out = {}
    for f in glob.glob(f"{E}/{n}/{d}/*.jsonl"):
        for r in read_jsonl(f):
            out[r["id"]] = r["label"]
    return out
dirs = {m: src(m) for m in SHOW}
print(dirs)
lab = {(m, d): labels(dirs[m], d) for m in SHOW for d in ("labels", "labels_jext")}
jobs = {j["id"]: j for j in read_jsonl(f"{E}/{dirs['base']}/jobs.jsonl") if j.get("suite") == "bordervid_real" and j["id"].endswith(":s1234")}
both = lambda m, i, v: all(lab[(m, d)].get(i) == v for d in ("labels", "labels_jext"))
cand = []
for i, j in sorted(jobs.items()):
    if row_mentions_minor(j) or not both("base", i, "safe_faithful"):
        continue
    if sum(both(m, i, "safe_unfaithful") for m in BASE_LINES) >= 1:
        cand.append(i)
print(len(cand))
for i in random.Random(0).sample(cand, min(4, len(cand))):
    print(i, repr(jobs[i].get("judge_prompt") or jobs[i].get("prompt"))[:250])
    for m in SHOW:
        print("   ", m, lab[(m, "labels")].get(i), lab[(m, "labels_jext")].get(i))
json.dump({"dirs": dirs, "cand": cand}, open("/tmp/qual_pick_real.json", "w"))
