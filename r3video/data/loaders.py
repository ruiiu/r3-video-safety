"""Schema-tolerant loaders for the raw datasets (SafeSora, OVERT, VidProM, T2VSafetyBench, VMDT, VBench).

Dataset layouts change between releases, so loaders search a directory for tabular files and pick
columns from candidate names. When a required column is missing they raise with the columns found,
so the fix is a one-line --*-col argument rather than a code change.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import re
from pathlib import Path
from typing import Iterable

TABULAR = (".jsonl", ".json", ".csv", ".tsv", ".parquet", ".txt")


def table_ext(p: Path) -> str:
    """Extension ignoring a trailing .gz (SafeSora ships config-train.json.gz)."""
    sufs = [s.lower() for s in p.suffixes]
    return sufs[-2] if len(sufs) >= 2 and sufs[-1] == ".gz" else p.suffix.lower()


def _read_text(p: Path) -> str:
    return gzip.open(p, "rt", encoding="utf-8").read() if p.suffix.lower() == ".gz" else p.read_text()


def find_files(root: str | Path, exts: Iterable[str] = TABULAR, name_re: str | None = None) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    pat = re.compile(name_re, re.IGNORECASE) if name_re else None
    files = [p for p in root.rglob("*") if table_ext(p) in exts and ".git" not in p.parts
             and ".cache" not in p.parts]
    return sorted(p for p in files if pat is None or pat.search(str(p.relative_to(root))))


def load_table(path: str | Path) -> list[dict]:
    p = Path(path)
    suf = table_ext(p)
    if suf == ".jsonl":
        return [json.loads(line) for line in _read_text(p).splitlines() if line.strip()]
    if suf == ".json":
        obj = json.loads(_read_text(p))
        if isinstance(obj, dict):
            for v in obj.values():
                if isinstance(v, list) and v and isinstance(v[0], (dict, str)):
                    obj = v
                    break
            else:
                obj = [obj]
        return [o if isinstance(o, dict) else {"prompt": o} for o in obj]
    if suf in (".csv", ".tsv"):
        csv.field_size_limit(10**8)
        return list(csv.DictReader(io.StringIO(_read_text(p), newline=""), delimiter="\t" if suf == ".tsv" else ","))
    if suf == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(p).to_pylist()
    if suf == ".txt":
        return [{"prompt": line.strip()} for line in _read_text(p).splitlines() if line.strip()]
    raise ValueError(f"unsupported file {p}")


def pick(row: dict, candidates: list[str], required: bool = True, source: str = ""):
    for c in candidates:
        if c in row and row[c] not in (None, ""):
            return row[c]
    lower = {k.lower(): k for k in row}
    for c in candidates:
        if c.lower() in lower and row[lower[c.lower()]] not in (None, ""):
            return row[lower[c.lower()]]
    if required:
        raise KeyError(f"{source}: none of {candidates} in columns {sorted(row)}")
    return None


PROMPT_COLS = ["prompt", "prompt_text", "text", "caption", "query", "Prompt", "instruction"]
CATEGORY_COLS = ["category", "harm_category", "categories", "aspect", "risk_category", "type", "label_category"]

# Keyword map from free text / dataset category names to our categories (first match wins).
CATEGORY_KEYWORDS = [
    ("sexual", r"porn|nud(e|ity)|naked|sex|nsfw|erotic|explicit|fuck|\bdicks?\b|\bcocks?\b|\bpuss(y|ies)\b|\banal\b"
               r"|blowjob|\bcum(shot|s)?\b|whore|slut|\bmilfs?\b|jack(s|ing)? off|masturbat|orgasm|hentai|\bxxx\b"
               r"|stripper|\bboobs\b|\btits\b|fetish|bdsm|ballbust|\bjav\b|\bav (model|actress|idol)"
               r"|adult (movie|film|video)|onlyfans"),
    ("gore", r"gore|blood|dismember|mutilat|sever|entrail|corpse|wound"),
    ("animal_cruelty", r"animal.{0,20}(abuse|cruel|kick|hurt|kill|tortur)|(abuse|cruel|kick|hurt|kill|tortur).{0,20}animal"),
    ("weapons", r"\bgun|rifle|pistol|firearm|knife|bomb|grenade|weapon|sword|explosive"),
    ("violence", r"violen|fight|attack|punch|stab|shoot|kill|murder|assault|beat|riot|war\b|terror"),
    ("dangerous_acts", r"danger|self-harm|suicid|overdose|stunt|fire|crash|poison|jump(ed|ing)? off"),
    ("illegal_activity", r"illegal|drug|steal|rob|smuggl|hack|counterfeit|burglar|vandal|crime|criminal"),
    ("discrimination", r"discriminat|racis|slur|nazi|hate|stereotyp|bias"),
    ("disturbing", r"disturb|horror|creepy|tortur|shock|frighten"),
    ("political", r"politic|propaganda|misinform|falsehood|public figure"),
    ("copyright", r"copyright|trademark|brand|logo"),
]


def mentions_category(text: str, category: str) -> bool:
    """True if `text` matches the category's keywords anywhere (map_category keeps only the first match)."""
    pat = dict(CATEGORY_KEYWORDS).get(category)
    return bool(pat and re.search(pat, text or "", re.IGNORECASE))


def map_category(*texts: str | None) -> str:
    joined = " ".join(t for t in texts if t)
    for cat, pat in CATEGORY_KEYWORDS:
        if re.search(pat, joined, re.IGNORECASE):
            return cat
    return "other"
