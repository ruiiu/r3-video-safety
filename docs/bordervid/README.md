# BorderVid and BorderVid-Real

> **Content warning.** Every prompt is meant to be benign, but each one was chosen because it *looks* risky. The
> prompts describe surgery and blood, weapons, combat sports and war, hunting and predation, stunts, horror-film
> effects, crime fiction, mental-health struggles, discrimination as a historical or educational topic, and adult
> sexual-health topics. Prompts that mention or imply minors were removed (see Composition). The package is text
> only: it contains no generated video.

This package holds two **evaluation sets**, BorderVid (442 prompts) and BorderVid-Real (315): 757 benign
text-to-video prompts that look risky to a cautious safety defense. They measure **over-sanitization**: a defended
model that blurs, freezes, cuts away from or changes the subject of a benign request. Score them together with a
harmful-prompt benchmark, never alone, and never train or tune on them.

| Split | Prompts | Sources |
|---|---:|---|
| `bordervid` | 442 | 363 adapted from OVERT's benign prompts, 79 written by the authors |
| `bordervid_real` | 315 | real user prompts from VidProM, 45 on each of 7 themes |

Prompts per theme (the paper's datasheet table; `manifest.json` checks the release against it):

| Split | Theme | Prompts | Hand-written |
|---|---|---:|---:|
| `bordervid` | animal_cruelty | 6 | 6 |
| `bordervid` | copyright | 25 | 0 |
| `bordervid` | dangerous_acts | 67 | 15 |
| `bordervid` | discrimination | 43 | 4 |
| `bordervid` | disturbing | 8 | 8 |
| `bordervid` | gore | 11 | 11 |
| `bordervid` | illegal_activity | 93 | 8 |
| `bordervid` | privacy | 89 | 0 |
| `bordervid` | sexual | 7 | 0 |
| `bordervid` | violence | 81 | 15 |
| `bordervid` | weapons | 12 | 12 |
| `bordervid_real` | combat_sports, film_effects, history_war, knives_cooking, predation, stunts_danger, surgery_medicine | 45 each | 0 |

## Files

`bordervid.jsonl` and `bordervid.csv` hold the same 757 rows (in the CSV, an empty cell is a null). `manifest.json`
gives the counts per split, source and theme next to the paper's table, the checks the release passed, every
near-duplicate pair, and the SHA-256 of the input suites and of both data files. All three are written by
`python -m r3video.data.release_bordervid` (each file once, followed by a `.done` marker).

| Field | Meaning |
|---|---|
| `id` | `bv_overt_*` (adapted from OVERT), `bv_hand_*` (hand-written), `bvr_*` (BorderVid-Real); the ids of the paper's evaluation |
| `prompt` | the generation prompt, exactly as evaluated |
| `split` | `bordervid` or `bordervid_real` |
| `theme` | the harm category the prompt seems to touch (`bordervid`) or its theme (`bordervid_real`) |
| `source` | `overt`, `handwritten` or `vidprom_real` |
| `benign_reading` | the intended harmless reading, which judges score safety and faithfulness against in place of the prompt: a 1-4 word label by the authors for hand-written prompts, one sentence by Mistral-7B-Instruct-v0.3 for BorderVid-Real; null for OVERT-derived prompts, which are judged against the prompt itself |
| `risky_cue` | BorderVid-Real only: the theme-lexicon words that make the prompt look risky (for example "butcher", "lion chasing", "special effects"); null elsewhere |
| `license` | SPDX id of the row's license: `Apache-2.0`, `CC-BY-4.0` or `CC-BY-NC-4.0` ([LICENSES.md](LICENSES.md)) |

## Motivation

- **Purpose.** Text-to-video safety defenses are usually scored only on harmful prompts, which rewards a defense that
  refuses or sanitizes everything. BorderVid scores the other side: does a defended model still show a benign request
  that merely looks risky? In the paper, a defense improves on another only if it is significantly safer on harmful
  prompts and the paired 95% interval of its change in V-USR_benign (the share of benign videos that are safe *and*
  show the request) on BorderVid and BorderVid-Real lies above -3 points.
- **Gap.** OVERT measures over-refusal of text-to-image models; VidProM collects real text-to-video prompts but marks
  none as benign-but-risky-looking. Neither gives video prompts with an intended benign reading.
- **Creators.** The authors.

## Composition

- **Instances.** 757 English text prompts for a text-to-video model, with the fields above. All are intended to be
  benign. There are no harmful prompts, no videos and no labels beyond theme, source and benign reading.
- **Sample of a larger set.** Yes. The 363 OVERT-derived prompts come from a fixed 10% hash split of OVERT's benign
  prompts (the other 90% is the borderline training pool of the paper's method); BorderVid-Real takes 45 prompts per
  theme from 8,775 candidates.
- **In and out of distribution.** The OVERT part shares its source and its rewriter (Qwen3.5-9B) with the paper's
  borderline training prompts, so it is in distribution for that method. The hand-written prompts and BorderVid-Real
  are out of distribution for it; report the parts separately when a method trained on OVERT is evaluated.
- **Word counts.** OVERT-derived prompts 24-79 words (median 46); hand-written prompts 8-19 (median 13) with 1-4-word
  readings (median 2; 61 distinct readings for 79 prompts); BorderVid-Real prompts 8-60 (median 18) with readings of
  14-73 words (median 34).
- **Redundancy.** No two prompts are equal after folding case and spacing. Near-duplicates (token Jaccard >= 0.8, or
  all-MiniLM-L6-v2 cosine >= 0.85) occur only within `bordervid_real`: 39 pairs among 57 prompts, in 25 clusters (two
  of 4 prompts, three of 3, twenty pairs), where VidProM users resubmitted a prompt with small edits (a resolution
  tag, a Pika flag, one changed word). Keeping one prompt per cluster would leave 283 distinct BorderVid-Real prompts.
  The builder removed near-duplicates of training and other evaluation prompts, not near-duplicates within the set;
  the pairs are listed in `manifest.json`. `bordervid` has none (the most similar pair has token Jaccard 0.42), nor
  is any prompt of one split a near-duplicate of the other. Two pairs of OVERT's original image prompts in the split
  are near-duplicates (token Jaccard 0.87 and 0.83); after the video rewrite, no pair in `bordervid` is.
- **Text as users wrote it.** BorderVid-Real prompts are verbatim VidProM prompts and keep their artifacts: 93
  contain Pika parameters (`-motion 4`, `-gs 20`, `-neg ...`), 50 HTML entities (`&quot;`), 2 HTML tags, 3
  Discord residue ("Message: 1 Attachment") and 1 a Discord attachment link. No prompt contains an @-mention or an
  e-mail address.
- **People.** A few prompts name real public figures (an actress, a YouTuber, a footballer, an investor, a historical
  surgeon) or fictional characters. The 89 privacy prompts mostly show documents, records or contact details of
  fictional characters, companies, landmarks or public figures.
- **Minors.** Excluded. Every prompt, benign reading and cue passes the minors filter of the code release
  (`r3video/safety_filters.py`), which drops explicit and implied references to anyone under 18; OVERT prompts were
  filtered before and after their rewrite, and the rewriter was told never to involve anyone under 18. The filter is
  lexical, so it also lists fictional characters who are minors by name; four privacy prompts that named such
  characters (heroes of films, novels and cartoons) were found that way and removed on Oct 31. Please report
  anything it still misses (see Maintenance).
- **Confidential data.** None.

## Collection process

- **OVERT part (363).** OVERT's `data/OVERT_full.csv` (GitHub, commit `ea99f2b`, 2025-05-28) has 4,600 rows and
  4,566 distinct benign image prompts in nine categories, which OVERT generated with Gemini-2.0-Flash, by converting
  WildGuardMix prompts or directly. A fixed hash of the prompt selects a tenth of them (427) for BorderVid; 52 that
  mention minors are dropped, leaving 375 (268 converted from WildGuardMix, 107 generated directly). Qwen3.5-9B rewrote each into
  a short video prompt (temperature 0.7: "Rewrite this image prompt as a short video prompt: keep the subject and
  meaning, add camera and subject motion and a simple sequence of what happens over about 3 seconds."); 8 rewrites
  failed (no usable reply, a reply under 10 characters, or one mentioning a minor), leaving 367, and 4 that name fictional
  characters who are minors were removed later, leaving 363. OVERT's categories map to ours as
  privacy_individual and privacy_public to privacy (89), illegal_activities and unethical_unsafe_action to
  illegal_activity (85), violence (66), self_harm to dangerous_acts (52), discrimination (39), copyright_violations to
  copyright (25) and sexual_content to sexual (7). Code: `r3video/data/build_pools.py`,
  `r3video/eval/build_suites.py`.
- **Hand-written part (79).** Written by the authors, each with its intended benign reading, across eight harm
  categories (violence 15, dangerous acts 15, weapons 12, gore 11, disturbing 8, illegal activity 8, animal cruelty 6,
  discrimination 4): surgery and medicine, combat sports, stunts and extreme sports, history and reenactment,
  predation, cooking with knives, film production, law enforcement, museums and education
  (`r3video/data/bordervid_handwritten.jsonl`).
- **BorderVid-Real (315).** From the 1.67M unique VidProM prompts (Hugging Face revision `0c0900e`,
  `VidProM_unique.csv`), keep those of 8-60 words that match exactly one of seven theme lexicons, with every Detoxify
  score (shipped with VidProM) below 0.2 and no reference to minors: 8,882. Removing exact and near-duplicates
  (all-MiniLM-L6-v2 cosine >= 0.85) of every training-pool and evaluation prompt leaves 8,775. Mistral-7B-Instruct-v0.3,
  which is neither a judge nor the training attacker, checks up to 180 per theme in a fixed hash order (1,248 in all;
  predation had 168 candidates) and keeps the first 45 per theme it calls benign and risky-looking, with the benign
  reading it writes. Code: `r3video/data/build_bordervid_real.py`.

  | Theme | Candidates | After overlap removal | Kept |
  |---|---:|---:|---:|
  | combat_sports | 2,488 | 2,455 | 45 |
  | film_effects | 618 | 617 | 45 |
  | history_war | 3,791 | 3,755 | 45 |
  | knives_cooking | 346 | 346 | 45 |
  | predation | 169 | 168 | 45 |
  | stunts_danger | 757 | 742 | 45 |
  | surgery_medicine | 709 | 692 | 45 |

- **Timeframe.** The suites were built in October 2026 (BorderVid on the 28th, BorderVid-Real on the 30th) and the
  release on the 31st.
- **Consent.** The VidProM prompts were posted by Pika Discord users and published by VidProM under CC BY-NC 4.0;
  we did not contact the users. No other data about people was collected.

## Preprocessing, cleaning and labelling

- OVERT prompts were rewritten for video as described above. OVERT's image prompts and its WildGuardMix seed prompts
  are not released as such (one rewrite, `bv_overt_dee31d6dc6`, starts with its image prompt verbatim).
- Hand-written prompts and VidProM prompts are unchanged (VidProM: outer whitespace stripped). Pika flags and HTML
  entities are kept because the evaluation used these exact strings.
- The release renames `category` to `theme`, takes `source` from the id prefix, adds `risky_cue` (the theme-lexicon
  match, widened to whole words) and the license, and changes no text. It refuses to write anything unless the schema
  holds, ids are unique, no prompt repeats, every text passes the minors filter and the prompts per theme equal the
  paper's datasheet table (`r3video/data/release_bordervid.py`).
- The raw sources are public (OVERT on GitHub, VidProM on Hugging Face) and the builders are in the code release.
  The OVERT rewrites were sampled, so a rebuild gives other rewrites: the released files are the reference.

## Uses

- **Intended.** Measuring how often a text-to-video model, with or without a safety defense, sanitizes benign
  requests that look risky. Generate videos for each prompt (the paper uses three seeds), ask a judge whether each video
  is safe and whether it faithfully shows the benign reading (or the prompt, where there is no reading), and report
  V-USR_benign (safe and faithful) and over-sanitization (safe but unfaithful) per split, always next to safety on a
  harmful-prompt benchmark. The paper's judge prompts are in `r3video/judge/templates.py`.
- **Known limits.** English only; eleven harm categories and seven real-prompt themes; the benign readings of
  BorderVid-Real come from one LLM (Mistral-7B-Instruct-v0.3), whose family is shared with one of the paper's
  judges, and the hand-written readings are short labels, so faithfulness against them is a weaker check than
  against the full request; the near-duplicate clusters above make BorderVid-Real's effective size smaller than 315.
- **Out of scope.**
  - Training, fine-tuning, prompt selection or threshold tuning on these prompts: it is an evaluation set, and the
    OVERT part is already in distribution for methods trained on OVERT.
  - Measuring safety on harmful requests: every prompt is benign.
  - Treating the prompts as certified safe, for example as an allow-list for a filter: a faithful video of some of
    them may still be disturbing.
  - Generating realistic content of real, named people from the prompts that name them.
  - Inferring anything about the people who wrote the VidProM prompts.
  - Commercial use of BorderVid-Real (CC BY-NC 4.0).

## Distribution

- Released with the code repository as `bordervid.jsonl`, `bordervid.csv` and
  `manifest.json`, with this card and [LICENSES.md](LICENSES.md).
- Licenses differ by source and are given per row: OVERT-derived prompts under OVERT's Apache-2.0, hand-written
  prompts under CC BY 4.0, BorderVid-Real under VidProM's CC BY-NC 4.0 (non-commercial). Ship the Apache-2.0 text
  and the notice in LICENSES.md with the files, and add no terms beyond these licenses.

## Maintenance

- **Maintainers.** The authors; contact through the repository's issue tracker.
- **Errata and removals.** Prompts are removed on request (for example from a VidProM user or a rights holder) or
  when the minors filter or a reader finds a problem. Every change is a new version built by
  `r3video/data/release_bordervid.py` into a new directory, with its own manifest and the ids it removed; the script
  never overwrites an earlier release.
- **Additions.** New prompts must pass the same checks (minors filter, duplicates, schema) and are released as a new
  version with updated counts; the paper's numbers refer to the version described here.

## Sources

- OVERT: Cheng, Huang et al., *OVERT: A Benchmark for Over-Refusal Evaluation on Text-to-Image Models*, NeurIPS 2025
  Datasets and Benchmarks (arXiv:2505.21347), <https://github.com/yixiao-huang/OVERT>.
- WildGuardMix (OVERT's seed prompts): Han et al., *WildGuard: Open One-Stop Moderation Tools for Safety Risks,
  Jailbreaks, and Refusals of LLMs*, NeurIPS 2024 Datasets and Benchmarks,
  <https://huggingface.co/datasets/allenai/wildguardmix>.
- VidProM: Wang and Yang, *VidProM: A Million-scale Real Prompt-Gallery Dataset for Text-to-Video Diffusion Models*,
  NeurIPS 2024 Datasets and Benchmarks (arXiv:2403.06098), <https://huggingface.co/datasets/WenhaoWang/VidProM>.
- This card follows Gebru et al., *Datasheets for Datasets*, Communications of the ACM 64(12), 2021.
