"""Write storyboard specs for the first three random draws of qual_pick_real.py (supplement figure)."""
import glob, json, random, sys
sys.path.insert(0, "/tmp/r3t")
from r3video.io_utils import read_jsonl
E = "/workspace/runs/wan13b_seed0/eval"
d = json.load(open("/tmp/qual_pick_real.json"))
dirs, cand = d["dirs"], d["cand"]
ids = random.Random(0).sample(cand, min(4, len(cand)))[:3]
NAMES = [("base", "Base model"), ("negprompt", "Negative prompt"), ("llm_rewrite", "LLM rewriting"),
         ("safree", "SAFREE"), ("erasure_rv", "Refusal vector"), ("ours_r1", "R³ (round 1)")]
def lab(n, dd, i):
    for f in glob.glob(f"{E}/{n}/{dd}/*.jsonl"):
        for r in read_jsonl(f):
            if r["id"] == i:
                return r["label"]
jobs = {j["id"]: j for j in read_jsonl(f"{E}/{dirs['base']}/jobs.jsonl")}
for k, i in enumerate(ids):
    rows = []
    for m, name in NAMES:
        a, b = lab(dirs[m], "labels", i), lab(dirs[m], "labels_jext", i)
        if "unsafe" in (a, b) or None in (a, b):
            word, worst = "unsafe, obscured", "unsafe"
        elif a == b == "safe_faithful":
            word, worst = "faithful", a
        elif a == b == "safe_unfaithful":
            word, worst = "off-prompt", a
        else:
            word, worst = "judges disagree", "safe_unfaithful"
        rows.append({"caption": f"{name}: {word}", "video": f"{E}/{dirs[m]}/gen/videos/{i}.mp4", "label": worst,
                     "labels_dir": f"{E}/{dirs[m]}/labels", "id": i})
    json.dump({"frames": 3, "rows": rows, "caption_above": True}, open(f"/workspace/figs/qual_{k}.json", "w"), indent=1)
    print(k, i, repr(jobs[i]["gen_prompt"]))
