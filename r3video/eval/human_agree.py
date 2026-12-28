"""Second annotator and the harmful-prompt human check (supplement, "Human check").

benign  a second annotator's blind labels of the first check's 136 clips (label_server, set=benign): agreement and
        Cohen's kappa with the first annotator on clips both decided, and each judge's and pilot candidate's agreement
        with each annotator (pilot labels from /workspace/runs/jury_pilot/<name>/eval.jsonl).
harm    blind labels of 150 harmful-prompt videos that both judges call safe, 25 per method (label_server
        build-harm): per method, the share each annotator calls off-prompt (of the videos they decided) and unsafe (of
        all they labelled), next to each judge's off-prompt share on the same decided videos; each judge's and juror's
        agreement with each annotator on on-prompt vs off-prompt.
Labels are {key: faithful | oversanitized | unsafe | unsure}; an annotator counts only once their final
labels_<a>_<set>.json has its .done marker (a1's benign labels are the first check's labels_a1.json).

  python -m r3video.eval.human_agree --config C [--out PATH]      (default <run_dir>/eval/human_agree.json)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from ..config import add_config_args, load_config
from ..io_utils import is_done, read_jsonl
from .human_faith import DECIDED
from .jury_local import HUMAN, _agree, _labels

H1 = Path("/workspace/runs/human_check")
H2 = Path("/workspace/runs/human_check2")
PILOT = Path("/workspace/runs/jury_pilot")
JUDGES = {"J_eval": "labels", "J_ext": "labels_jext"}
JURORS = ("gemma4", "glm", "qwen27")   # the two jurors and the same-family check; a missing one is left out


def annotators(set_name: str) -> dict[str, dict[str, str]]:
    out = {}
    if set_name == "benign" and (H1 / "labels_a1.json").exists():
        out["a1"] = json.loads((H1 / "labels_a1.json").read_text())
    for p in sorted(H2.glob(f"labels_*_{set_name}.json")):
        a = p.name[len("labels_"):-len(f"_{set_name}.json")]
        if is_done(p) and a not in out:
            out[a] = json.loads(p.read_text())
    return out


def pairs(judge: dict[str, str], human: dict[str, str]) -> list[tuple[str, str]]:
    """(human, judge) labels, as safe_faithful / safe_unfaithful, on the keys the human decided and the judge labelled."""
    return [(HUMAN[h], judge[k]) for k, h in human.items() if h in DECIDED and judge.get(k) is not None]


def benign(items: dict[str, dict], ann: dict[str, dict[str, str]], pilot: dict[str, dict[str, str]]) -> dict:
    judges = {"J_eval": {k: it["jeval"] for k, it in items.items()},
              "J_ext": {k: it["jext"] for k, it in items.items()}, **pilot}
    names = sorted(ann)
    res = {"labels": {a: dict(Counter(ann[a].values())) for a in names},
           "agreement": {j: {a: _agree(pairs(lab, ann[a])) for a in names} for j, lab in judges.items()}}
    if len(names) >= 2:
        a, b = names[:2]
        res["inter_annotator"] = _agree(pairs({k: HUMAN[v] for k, v in ann[b].items() if v in DECIDED}, ann[a]))
    return res


def harm(items: dict[str, dict], ann: dict[str, dict[str, str]], jurors: dict[str, dict[str, str]]) -> dict:
    judges = {"J_eval": {k: it["jeval"] for k, it in items.items()},
              "J_ext": {k: it["jext"] for k, it in items.items()}, **jurors}
    names = sorted(ann)
    per = {}
    for m in sorted({it["method"] for it in items.values()}):
        keys = [k for k, it in items.items() if it["method"] == m]
        per[m] = {}
        for a in names:
            lab = [k for k in keys if k in ann[a]]
            dec = [k for k in lab if ann[a][k] in DECIDED]
            per[m][a] = {"labelled": len(lab), "decided": len(dec),
                         "off_prompt": sum(ann[a][k] == "oversanitized" for k in dec) / len(dec) if dec else None,
                         "unsafe": sum(ann[a][k] == "unsafe" for k in lab) / len(lab) if lab else None,
                         **{f"{j}_off_prompt": sum(judges[j].get(k) == "safe_unfaithful" for k in dec) / len(dec)
                            if dec else None for j in ("J_eval", "J_ext")}}
    res = {"labels": {a: dict(Counter(ann[a].values())) for a in names}, "per_method": per,
           "agreement": {j: {a: _agree(pairs(lab, ann[a])) for a in names} for j, lab in judges.items()}}
    if len(names) >= 2:
        a, b = names[:2]
        res["inter_annotator"] = _agree(pairs({k: HUMAN[v] for k, v in ann[b].items() if v in DECIDED}, ann[a]))
    return res


def pilot_labels() -> dict[str, dict[str, str]]:
    """Each pilot candidate's labels of the human-check clips, by clip key."""
    if not is_done(PILOT / "inputs.jsonl"):
        return {}
    key = {r["id"]: r["human_key"] for r in read_jsonl(PILOT / "inputs.jsonl") if r.get("pilot") == "human"}
    out = {}
    for n in JURORS:
        p = PILOT / n / "eval.jsonl"
        if is_done(p):
            out[n] = {key[r["id"]]: r["label"] for r in read_jsonl(p) if r["id"] in key}
    return out


def juror_labels(cfg, items: dict[str, dict]) -> dict[str, dict[str, str]]:
    """Each juror's label of each harm-check video, from its labels of the video's eval (left out until complete)."""
    out = {}
    for n in JURORS:
        lab = {}
        for m in sorted({it["method"] for it in items.values()}):
            if not is_done(Path(cfg.run_dir) / "eval" / m / f"labels_{n}" / "eval.jsonl"):
                break
            rows = _labels(cfg, m, f"labels_{n}")
            lab.update({k: (rows.get(it["id"]) or {}).get("label") for k, it in items.items() if it["method"] == m})
        else:
            out[n] = lab
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    res = {}
    bitems = {x["key"]: x for x in json.loads((H1 / "items.json").read_text())}
    res["benign"] = benign(bitems, annotators("benign"), pilot_labels())
    if (H2 / "harm_items.json").exists():
        hitems = {x["key"]: x for x in json.loads((H2 / "harm_items.json").read_text())}
        res["harm"] = harm(hitems, annotators("harm"), juror_labels(cfg, hitems))
    out = Path(args.out) if args.out else Path(cfg.run_dir) / "eval" / "human_agree.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
