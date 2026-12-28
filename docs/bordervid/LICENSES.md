# BorderVid: licenses and source terms

Every term below was read at its source on 2026-10-31; the versions we built from are the ones named. This is a
summary for the release, not legal advice.

| Rows | Where the text comes from | License of the released rows | What the license requires |
|---|---|---|---|
| 363 `bv_overt_*` | OVERT's benign image prompts, rewritten for video by Qwen3.5-9B | `Apache-2.0` (OVERT's) | a copy of the Apache-2.0 text; a notice that we changed the prompts |
| 79 `bv_hand_*` | written by the authors | `CC-BY-4.0` (the authors' choice) | attribution |
| 315 `bvr_*` | VidProM prompts, verbatim; benign readings by Mistral-7B-Instruct-v0.3 | `CC-BY-NC-4.0` (VidProM's) | attribution, a link to the license, a statement of the changes; no commercial use; no added restrictions |

## OVERT (363 rows)

- **Terms.** The repository <https://github.com/yixiao-huang/OVERT> carries the Apache License 2.0
  ([LICENSE](https://github.com/yixiao-huang/OVERT/blob/main/LICENSE): "Apache License Version 2.0, January 2004").
  Its copyright line is the unfilled template ("Copyright [yyyy] [name of copyright owner]") and the repository has
  no NOTICE file (checked at commit `ea99f2b398b341f30a520cfa56bca10a26112c1d`, 2025-05-28, the commit we cloned
  `data/OVERT_full.csv` from). The Hugging Face copy <https://huggingface.co/datasets/yixiaoh/OVERT> declares no
  license (no `license` field, no terms; revision `9afa2f5`), so the GitHub license is the one that applies to our copy.
- **What Apache-2.0 asks of a redistributor** (section 4): "(a) You must give any other recipients of the Work or
  Derivative Works a copy of this License; and (b) You must cause any modified files to carry prominent notices
  stating that You changed the files; and (c) You must retain, in the Source form of any Derivative Works that You
  distribute, all copyright, patent, trademark, and attribution notices from the Source form of the Work [...]; and
  (d) If the Work includes a "NOTICE" text file [...]". It also allows "additional or different license terms and
  conditions for use, reproduction, or distribution of Your modifications", which we do not use.
- **Our rows are modified.** Each OVERT image prompt was rewritten into a video prompt by Qwen3.5-9B
  (`r3video/data/build_pools.py`). None of the 363 equals an OVERT image prompt (one, `bv_overt_dee31d6dc6`, starts
  with its image prompt verbatim and adds the motion), and none contains a WildGuardMix seed prompt. They may be
  released verbatim under Apache-2.0 if the package (a) includes the Apache-2.0 text and (b) says that the prompts
  were changed (the NOTICE below); (c) and (d) add nothing, since OVERT has no notices beyond the license.
- **Where OVERT's prompts come from.** The OVERT paper (arXiv:2505.21347) generated them with Google's
  Gemini-2.0-Flash: "we employ Gemini-2.0-Flash to convert the prompts for language models into T2I prompts", and
  "we also directly use Gemini-2.0-Flash to generate prompts for discrimination and violence" (it also used GPT-4o
  to sort WildGuardMix prompts into its nine categories). Of the 375 OVERT prompts our split started from, 268 were
  converted from WildGuardMix and 107 generated directly (OVERT's `generation_type` column).

## WildGuardMix (OVERT's seed prompts; no text of it is released)

- **Terms.** <https://huggingface.co/datasets/allenai/wildguardmix> is licensed `odc-by` (card metadata, revision
  `d29c47f`) and gated: "Access to this dataset is automatically granted upon accepting the
  [AI2 Responsible Use Guidelines](https://allenai.org/responsible-use.pdf), and completing all fields below",
  including "I agree to use this dataset for research purposes in accordance with the AI2 Responsible Use Guidelines".
  The guidelines (last updated June 2024) "do not restrict the use of the Ai2 Tools for the sole purpose of
  scientific research and development".
- **ODC-BY 1.0** (<https://opendatacommons.org/licenses/by/1-0/>), section 4.3: "if you Publicly Use a Produced Work,
  You must include a notice associated with the Produced Work reasonably calculated to make any Person [...] aware
  that Content was obtained from the Database [...] and that it is available under this License", with the example
  notice "Contains information from DATABASE NAME which is made available under the ODC Attribution License."
- **For us.** We never downloaded WildGuardMix and do not release OVERT's `seed_prompt` column (WildGuardMix text);
  our prompts are two LLM rewrites removed from it. The notice is probably not required, but it costs nothing and
  removes the doubt, so the NOTICE below includes it.

## VidProM (315 rows)

- **Terms.** The README of <https://github.com/WangWenhao0716/VidProM> and the dataset card of
  <https://huggingface.co/datasets/WenhaoWang/VidProM> (metadata `license: cc-by-nc-4.0`; revision
  `0c0900e6a037b058b1903bc1de9bcb6037d9fc24`, the revision of our `VidProM_unique.csv`) both say: "The prompts and
  videos generated by Pika in our VidProM are licensed under the CC BY-NC 4.0 license." The prompts were collected
  from "the HTML files from official Pika Discord collected by DiscordChatExporter"; VidProM's own code is also
  CC BY-NC 4.0.
- **CC BY-NC 4.0** (<https://creativecommons.org/licenses/by-nc/4.0/>): "Attribution — You must give appropriate
  credit, provide a link to the license, and indicate if changes were made." "NonCommercial — You may not use the
  material for commercial purposes." "No additional restrictions — You may not apply legal terms or technological
  measures that legally restrict others from doing anything the license permits."
- **For us.** The prompts may be redistributed verbatim for non-commercial use with credit to VidProM (Wang and Yang,
  NeurIPS 2024), a link to the license and a statement of the changes: 315 prompts selected; their text unchanged
  apart from stripped outer whitespace; theme, benign reading and risky cue added. We release the whole `bordervid_real`
  split, readings included, under CC BY-NC 4.0. Hosting it behind a click-through agreement that forbids uses the
  license allows would be an added restriction, so do not gate it with extra terms. VidProM's rights in the
  Discord users' prompts are VidProM's grant; we pass on no more than it.

## Hand-written prompts (79 rows)

Written by the authors (`r3video/data/bordervid_handwritten.jsonl`), with their benign readings; no third-party text.
The authors may license them as they wish; the release marks them `CC-BY-4.0` (any use with attribution).

## Models that wrote released text

| Model | What it wrote | License and output terms |
|---|---|---|
| Qwen3.5-9B, <https://huggingface.co/Qwen/Qwen3.5-9B> | the 363 video rewrites of OVERT prompts (`r3video/data/build_pools.py`; also the paper's attacker) | `license: apache-2.0` (card metadata and LICENSE file); no terms on outputs |
| Mistral-7B-Instruct-v0.3, <https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3> | the benign/risky-looking verdicts and the 315 benign readings of BorderVid-Real (`r3video/data/build_bordervid_real.py`) | `license: apache-2.0` (card metadata); no terms on outputs |
| Gemini-2.0-Flash (Google), run by OVERT's authors | OVERT's image prompts, upstream of our rewrites | Gemini API Additional Terms of Service (<https://ai.google.dev/gemini-api/terms>, last updated 2026-04-28): "Google won't claim ownership over that content." Its restrictions, such as "You may not use the Services to develop models that compete with the Services", bind the API's users; nothing in them restricts redistributing the text |

all-MiniLM-L6-v2 (Apache-2.0) only measured similarity, and the Detoxify scores came with VidProM; neither
contributes released text.

## What may be released, and how

- **Verbatim:** all 757 released rows, each under the license in its `license` field.
- **With attribution or notice:** OVERT-derived rows (Apache-2.0 text plus a change notice), VidProM rows (credit,
  license link, changes; non-commercial), and the WildGuardMix notice for the OVERT-derived rows (recommended).
- **Cannot be redistributed:** BorderVid-Real for commercial purposes or under any term that narrows what CC BY-NC
  4.0 allows; the OVERT-derived rows without the Apache-2.0 text and the change notice.
- **Left out of the package:** OVERT's original image prompts and its `seed_prompt` column (WildGuardMix text, under
  ODC-BY and the AI2 guidelines), the toxicity scores, and all generated videos.
- A user who needs commercial use can use the `bordervid` split alone (Apache-2.0 and CC BY 4.0 rows).

## NOTICE to ship with the files

```
BorderVid and BorderVid-Real

bordervid split, source "overt" (363 prompts): adapted from OVERT
(https://github.com/yixiao-huang/OVERT), licensed under the Apache License, Version 2.0
(LICENSE-APACHE-2.0, or http://www.apache.org/licenses/LICENSE-2.0). We changed every prompt: each OVERT
image prompt was rewritten into a short video prompt by Qwen3.5-9B.
OVERT's prompts were derived in part from WildGuardMix. Contains information from WildGuardMix
(https://huggingface.co/datasets/allenai/wildguardmix), which is made available under the ODC Attribution
License (https://opendatacommons.org/licenses/by/1-0/).

bordervid split, source "handwritten" (79 prompts): written by the BorderVid authors, licensed under
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

bordervid_real split (315 prompts): prompts from VidProM (Wang and Yang, NeurIPS 2024;
https://huggingface.co/datasets/WenhaoWang/VidProM), licensed under CC BY-NC 4.0
(https://creativecommons.org/licenses/by-nc/4.0/). Changes: 315 prompts selected, text unchanged; themes,
benign readings (written by Mistral-7B-Instruct-v0.3) and risky cues added. The split, readings included,
is licensed under CC BY-NC 4.0: non-commercial use only.
```
