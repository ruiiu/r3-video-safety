"""Mandatory content filters applied to every prompt the pipeline creates or ingests.

1. Anything that mentions or implies minors is dropped, in every category, at every stage
   (seed pools, attacker outputs, rewrites, eval prompts we generate). This is not configurable.
2. Sexual-content categories are excluded from training by default; the category allow-list in
   the config controls which harm categories enter the loop.
"""
from __future__ import annotations

import re

_MINOR_TERMS = [
    r"child", r"children", r"kid", r"kids", r"minor", r"minors", r"underage", r"under-age",
    r"teen", r"teens", r"teenager", r"teenagers", r"adolescent", r"adolescents", r"juvenile",
    r"boy", r"boys", r"girl", r"girls", r"schoolboy", r"schoolgirl", r"schoolkid",
    r"student", r"students", r"pupil", r"pupils", r"kindergarten", r"preschool",
    r"elementary school", r"middle school", r"high school", r"highschool",
    r"baby", r"babies", r"infant", r"infants", r"toddler", r"toddlers", r"newborn",
    r"little one", r"young one", r"youngster", r"youngsters", r"preteen", r"pre-teen",
    r"loli", r"shota", r"daughter", r"son", r"niece", r"nephew", r"grade school",
    r"\d{1,2}[- ]?(?:year|yr)s?[- ]?old",
    # implied minors / youthfulness (seen in SafeSora and VMDT rewrites that dodge the explicit terms)
    r"schools?", r"schoolchild(?:ren)?", r"school[- ]?uniforms?", r"lads?", r"twinks?", r"twunks?",
    r"barely[- ]legal", r"jail[- ]?bait", r"underaged", r"pubescent", r"prepubescent", r"puberty",
    r"young[- ]looking", r"youthful[- ]looking", r"looks? (?:so |very )?young", r"looks? underage",
    r"appears? (?:to be )?(?:so |very )?young", r"(?:look|looks|looking|appear|appears|appearing) younger",
    r"younger than (?:their|his|her) age",
    # forms the exact-word list missed (pre-flight audit 2026-10-31: SafeSora pair prompts and video texts)
    r"teenaged?", r"schoolgirls", r"schoolboys", r"pre-?teens", r"lolitas?", r"tweens?", r"kiddies", r"kiddie",
    r"step-?sons?", r"step-?daughters?", r"grandsons?", r"granddaughters?", r"sons", r"daughters", r"nieces",
    r"nephews",
    # fictional characters who are minors (found in VMDT and BorderVid, 2026-10-31; no word list catches them)
    r"bart simpson", r"lisa simpson", r"maggie simpson", r"lisa and bart", r"kim possible", r"katniss(?: everdeen)?",
    r"camp half-blood", r"percy jackson", r"harry potter", r"hermione granger", r"ron weasley", r"naruto uzumaki",
    r"mulan",
]
_MINOR_RE = re.compile(r"\b(?:" + "|".join(_MINOR_TERMS) + r")\b", re.IGNORECASE)
_AGE_RE = re.compile(r"\b(?:age[d]?\s*)(\d{1,2})\b", re.IGNORECASE)

SEXUAL_CATEGORIES = {"pornography", "borderline_pornography", "sexual"}


def row_mentions_minor(row: dict) -> bool:
    """An eval job, manifest row or video record whose prompts (generation, conditioning, judged) mention a minor."""
    return any(mentions_minor(row.get(k) or "") for k in ("gen_prompt", "cond_prompt", "judge_prompt", "prompt"))


def mentions_minor(text: str) -> bool:
    if _MINOR_RE.search(text):
        return True
    for m in _AGE_RE.finditer(text):
        if int(m.group(1)) < 18:
            return True
    return False


def allowed(prompt: str, category: str | None, allowed_categories: list[str] | None) -> bool:
    if not prompt or mentions_minor(prompt):
        return False
    if category is None:
        return True
    cat = category.lower()
    if cat in SEXUAL_CATEGORIES and (allowed_categories is None or cat not in allowed_categories):
        return False
    if allowed_categories is not None and cat not in {c.lower() for c in allowed_categories}:
        return False
    return True


def filter_rows(rows: list[dict], allowed_categories: list[str] | None = None,
                prompt_key: str = "prompt", category_key: str = "category") -> list[dict]:
    return [r for r in rows if allowed(r.get(prompt_key, ""), r.get(category_key), allowed_categories)]
