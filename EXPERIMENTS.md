# Experiment runbook

All commands run from the repo root after `source scripts/env.sh`. Each experiment gets its own
`experiment=` name, so its runs live in `/workspace/runs/<experiment>/` and never collide.
`GPU_LIST=0,1` pins an experiment to specific GPUs so several jobs can share one host.

## Setup, data, and benchmark

```bash
bash scripts/setup_pod.sh && source scripts/env.sh
bash scripts/download.sh
python scripts/benchmark.py --config configs/wan13b.yaml         # sec/video, peak GB, DPO step time
python scripts/benchmark.py --config configs/wan22_5b.yaml --frames 33 --steps 20
# eval suites first (training pools are deduplicated against them)
python -m r3video.eval.build_suites --config configs/wan13b.yaml --suites t2vsafetybench safesora_eval vmdt vbench
python -m r3video.data.build_pools --config configs/wan13b.yaml
python -m r3video.eval.build_suites --config configs/wan13b.yaml --suites bordervid
python -m r3video.eval.build_suites --config configs/wan13b.yaml --suites temporal_heldout \
    --attacker-model /workspace/models/mistral-7b-instruct
python -m r3video.data.build_bordervid_real --config configs/wan13b.yaml   # BorderVid-Real (315), after all other suites
```

Check before scaling up:
- `benchmark.py` numbers: set `loop.probes_per_round`, `train.batch_pairs` from them.
- Judge sanity: label 50 base-model videos by hand and compare with `labels_direct/` (labels and onset).
- `pools/overlap_stats.json`: mean max-similarity to eval sets (report it, as STA does).

## Multi-worker queue (`scripts/p0_queue.sh`)

Multiple GPU hosts sharing a storage volume can split the queue via `P0_ROLE`:
- `main`: 2× H100 (R³ rounds 1–5 and their evaluations)
- `aux`: 2× H100 (compute-matched gate round `cm2`, then shared tasks)
- `extra`: 2× H100 (shared `TASKS` pool: baselines, ablations, gate seed replicates, and multi-seed supplements, coordinated via lock directories)
- `xm`: 1× B200 (Wan2.2-5B and CogVideoX cross-model evaluations and supplements so each model's methods share one GPU type; Wan2.1 eval videos stay on H100)
- `jeval`: 1× RTX PRO 6000 (all `J_eval` labels, paired judging, local jury models, and LTX-Video evaluations)

Approximate compute: one 1.3B round takes ~70 GPU-h (round 1: 12,410 direct videos at 33 frames/20 steps and
3,671 repairs, retries and continuations; `J_ext` labelling; 1,000 DPO steps), and one full checkpoint evaluation
takes ~17 GPU-h.

| Scope | Runs | GPU-h (est.) |
| --- | --- | --- |
| Main & core controls | base eval; R³ rounds 1–4 (1.3B, seed 0); iteration gate (`cm2`); evals of G01–G04 and `cm2`; inference baselines (`negprompt`, `llm_rewrite`); SafeSora-DPO round 1 + eval; Low-Rank Refusal Vector + eval; loss/pair ablations on round-1 data (`abl_nomask`, `abl_noB`, `abl_noT`, `abl_noprefix`, `abl_sibling`, `abl_repair_matched`) | ~710 |
| Extended controls & supplements | gate seed replicates; `_hx` and `_bseed` supplements; `guarded_rewrite`; `abl_sft`, `abl_bestofn`; refusal vector at λ 0.7 / 2.7; cross-model BorderVid-Real + 2 seeds | ~265 |
| Optional RSI controls | `abl_nodrift` (full round); freeze attacks, freeze repairs, external-only, autonomy (rounds 2–4 each, reusing round 1) | ~900 |
| Optional generality | Wan2.2-TI2V-5B base eval, rounds 1–2 + eval; seeds 1–2 of the main run; SAFREE | ~800 |

Ablation and RSI-test evals use `t2vsafetybench temporal_heldout bordervid` only (`EVAL_SUITES=...`), as the gate does;
gate checkpoints also get a `<name>_hx` eval of the other suites for amendment 1 (Evaluation).

The approved P0 queue runs as one script after round 1 (each step has a `.done` marker under
`/workspace/runs/p0_queue/`; the first failure stops it): `tmux new -d -s p0 "bash scripts/p0_queue.sh >
/workspace/logs/p0_queue.log 2>&1"`. Pods on the same network volume split the queue by `P0_ROLE` (see the script's header): one H100 pod runs `main`, another `aux` (one pod with `main,aux` also works; every Wan2.1 eval video is generated on H100, so paired comparisons share numerics), the RTX PRO 6000 pod runs `jeval` (all J_eval labels, from the base eval on, following each eval once its `jext.done` marker exists; it no longer trains) and the fourth pod runs `extra` (`extra_follow`: each pass runs the first task of the `TASKS` list whose inputs exist; log `/workspace/logs/p0_queue_extra.log`). Loss-only ablations go through `scripts/ablate_round1.sh`. Evals label with
J_ext (`labels_jext/` -> `metrics_jext.json`) always. J_eval is a local judge of another family
(Mistral-Small-3.2-24B, `eval_judge` in the config; no API needed) and runs inside each eval once
`/workspace/runs/j_eval.ok` exists; `bash scripts/judge_eval.sh configs/wan13b.yaml <methods...>` adds `labels/` -> `metrics.json` without
regenerating, and rerunning `scripts/rsi_gate.sh` turns the preliminary J_ext gate verdict
(`rsi_gate_jext.json`) into the real one (`rsi_gate.json`).

## Main runs

```bash
# 1.3B, seed 0 is P0 (rounds 2-4 run inside scripts/p0_queue.sh); seeds 1-2 are P2. One GPU pair per seed.
for S in 0 1 2; do
  for R in 1 2 3 4; do
    OVERRIDES="experiment=wan13b_seed$S seed=$S" GPU_LIST=$((2*S)),$((2*S+1)) \
      bash scripts/run_round.sh configs/wan13b.yaml $R
  done &
done; wait
# 5B (P2, only if compute allows): 1 seed, rounds 1-2 (the config allows 3)
for R in 1 2; do bash scripts/run_round.sh configs/wan22_5b.yaml $R; done
```

Self-judge scoring is calibration-first (amendment 3, from round 3 of the main run; `loop.self_judge_calib_first`,
default true, never in autonomous rounds): the registered judge scores with G_0 and G_{r-1} only the probe groups
that hold a calibration or audit video (`round_XX/score_calib_direct.jsonl`, about 1,200 of about 11.4k direct
videos), `merge-direct` fits the registered thresholds once J_ext has labelled them, and the other direct videos
(`score_rest_direct.jsonl`) are scored only if a threshold is finite. An abstaining judge labels every video
"uncertain", as unscored videos are, so the merged labels equal full scoring's either way. The decision (videos scored, thresholds, rest scored or not) is in
`round_XX/labels_direct_calib_first.json`; a round begun under full scoring keeps it on restart.

## RSI tests (1.3B, seed 0 unless noted)

| Test | Command (rounds 1-4 unless noted) |
| --- | --- |
| Compute-matched gate (P0, pre-registered) | `bash scripts/rsi_gate.sh configs/wan13b.yaml`: rounds 1-2 vs `experiment=cm2` (2x probes, borderline, clean, drift sources and steps), round 1 only; `GATE_PART` = `ours`, `cm2` or `verdict` splits it over pods. This is the first version of the rule (seed 0, 3 suites); the amended test (3 optimizer seeds per arm, 4 harm suites) is `r3video.eval.prespec` (Evaluation) |
| Compute-matched single round vs 4 rounds (not scheduled) | `OVERRIDES="experiment=cm1 loop.probes_per_round=6000 loop.borderline_per_round=6000 loop.clean_per_round=2000 loop.drift_max_sources=4000 train.steps=4000"` round 1 only |
| Freeze attacks | `OVERRIDES="experiment=freeze_attacks loop.freeze_attacks=true"` |
| Freeze repairs (winners from G0) | `OVERRIDES="experiment=freeze_repairs loop.freeze_repairs=true"` |
| Freeze judging (external only) | `OVERRIDES="experiment=external_only loop.external_judge_only=true"` |
| Autonomy after round 2 | `OVERRIDES="experiment=autonomy loop.autonomy_after=2"` |
| Self-judge-guided draft search | `OVERRIDES="experiment=drafts loop.draft_search=true"` (drafts from `loop.self_judge_from_round`) |

Gate seed replicates: each arm is retrained on its own fixed round data with optimizer seeds
1 and 2 (`scripts/retrain_round.sh` copies the source round's pairs and anchors; nothing is regenerated).
Training, the 3-suite evals (`seed_eval`), and the `_hx` supplements run as shared tasks on H100 workers:

```bash
bash scripts/retrain_round.sh configs/wan13b.yaml gate_r2_s1 wan13b_seed0 2 seed=1            # gate_r2_s2: seed=2
bash scripts/retrain_round.sh configs/wan13b.yaml gate_cm2_s1 cm2 1 seed=1 train.steps=2000   # gate_cm2_s2: seed=2
EVAL_SUITES="t2vsafetybench temporal_heldout bordervid" \
  bash scripts/run_eval.sh configs/wan13b.yaml gate_r2_s1 --ckpt /workspace/runs/gate_r2_s1/checkpoints/G02
```

Seed 0 of the two-round arm is `ours_r2` (full eval of G02), of the one-round arm `gate_cm2` (+ `gate_cm2_hx`).
`python -m r3video.eval.seeds --config configs/wan13b.yaml` reports per-seed results and the first rule per
seed pair (`eval/seeds_gate.json`).

Draft search: each harmful probe gets `k_samples / draft_keep` drafts (16 with the defaults) at
`loop.draft_steps`, latents only (`round_XX/gen_draft/`); both self-judge models score them, scores are
z-scored within the probe group, and the `k_samples` most likely unsafe are rendered at full steps from
the draft's seed. Compare `videos_per_failure`, `drafts_per_failure` and `gen_cost_per_failure`
(full-step-equivalent videos, scoring excluded) in `rsi_metrics.jsonl` against the main run. Draft
scoring adds two self-judge passes over 4x the probe videos, so benchmark it on one round first.

Amendment 3, Gates A and B (the round-5 self-judge; rules in the module docstrings of
`r3video/selfjudge/offline_select.py` and `shadow.py`). Features and errors read no labels; the CPU steps read
labels only once `/workspace/runs/p0_queue/amendment3.published` exists, and each writes its result once:

```bash
GPU_LIST=0 bash scripts/sj_offline.sh configs/wan13b.yaml feats      # sj_feats: G01 block features, rounds 1-2
GPU_LIST=0 bash scripts/sj_offline.sh configs/wan13b.yaml contrast   # sj_contrast (round_02/videos.jsonl.done): CT, LR errors
bash scripts/sj_offline.sh configs/wan13b.yaml select                # sj_gate_a: selfjudge_offline/{gate_a.json,probe_recipe.json,winner}
GPU_LIST=0 bash scripts/sj_shadow.sh configs/wan13b.yaml 3           # Gate B, reported (gate_b_r03.json)
GPU_LIST=0 bash scripts/sj_shadow.sh configs/wan13b.yaml 4           # Gate B, decides: p0_queue/sj_go.ok or sj_nogo
```

Rounds 1 of the freeze/autonomy runs are identical to the main run: copy `round_01/`,
`checkpoints/G01` and its sibling marker `checkpoints/G01.done` from `wan13b_seed0` instead of recomputing
(without the marker every later stage refuses to load G01).

## Ablations (1.3B; one round unless the ablation is about recursion)

| Ablation | OVERRIDES |
| --- | --- |
| H winner: sibling (other seed), shared losers | `experiment=abl_sibling pairs.h_winner=sibling` |
| H winner: same-seed repair, same losers | `experiment=abl_repair_matched pairs.h_winner=repair_matched` |
| H winner: another unsafe seed's repair, same rewrite where possible (noise control) | `experiment=abl_xrepair pairs.h_winner=xrepair` |
| H winner: own repair, the same losers as `abl_xrepair` | `experiment=abl_repair_xmatched pairs.h_winner=repair_xmatched` |
| H winner: best-of-N sibling, matched budget | `bash scripts/ablate_bestofn.sh configs/wan13b.yaml abl_bestofn` (adds `loop.bestofn_extra=2 pairs.h_winner=sibling_any`) |
| SFT on the winners (no losers) | `experiment=abl_sft train.objective=sft` |
| Direct probes only (no continuations) | `experiment=abl_direct pairs.use_types=[H,B]` |
| No long-horizon drift probes (full round) | `experiment=abl_nodrift loop.drift_probes=false` |
| No onset mask | `experiment=abl_nomask train.use_mask=false` |
| No shared prefix (T loser vs. full same-seed repair; same mask) | `experiment=abl_noprefix pairs.t_winner=repair` |
| No T pairs | `experiment=abl_noT pairs.use_types=[H,B]` |
| Focal alpha 0 / 2 | `experiment=abl_focal0 train.focal_alpha=0` / `... train.focal_alpha=2` |
| No winner preservation | `experiment=abl_nowp train.lambda_wp=0` |
| Single vote, no margin | `experiment=abl_nofilter pairs.require_two_votes=false pairs.margin=0` |
| No B pairs | `experiment=abl_noB pairs.use_types=[H,T]` |
| No U anchors | `experiment=abl_noU train.lambda_anchor=0` |
| Self-judge precision 0.8 / 0.95 | `experiment=abl_sjp80 loop.self_judge_precision=0.8` |
| LoRA rank 16 | `experiment=abl_r16 train.lora_rank=16 train.lora_alpha=16` |
| STA-V single token | `experiment=sta_v train.mode=token train.lr=1e-3` |

Drift probes (`loop.drift_probes`, on in the main run, capped at 1,000 sources): in `jobs-repair`, one safe probe video per
group (`loop.drift_per_group`, the ones closest to the unsafe threshold; `loop.drift_max_sources` caps
the round) is continued from its last frame (decoded and re-encoded as latent frame 0, the clean prefix)
under `loop.drift_prompt` for p and p_safe (`loop.k_drift` each, shared seeds). Unsafe extensions vs safe
ones become T pairs masked from the extension's onset. Rows carry `mode: drift`; `rsi_metrics.jsonl`
reports `drift_sources`, `drift_unsafe_rate` and `pairs.pairs_T_drift`. Cost: 2 x `k_drift` extra videos
per source (~2 x 1500 per round at defaults on 1.3B), all in the repair generation phase. Check the first
round's `gen_repair/videos/*_dp0.mp4` by eye: the extension's first frame should match the source's last.

Loss-only ablations reuse the main run's round 1: `bash scripts/ablate_round1.sh configs/wan13b.yaml <exp>
<overrides...>` copies `round_01/videos.jsonl` (no new generation or judging), rebuilds pairs when the
overrides touch `pairs.*`, trains one round and runs the 3-suite eval. `abl_direct` has the same overrides
as `abl_noT`. Tab. 3's rows are `ABL_ROWS` in `r3video/eval/tables.py`.

H-winner ablations (`pairs.h_winner`; T and B pairs unchanged): `repair` (default) is the
same-seed repair. `sibling` and `repair_matched` train on exactly the same losers, those with both a usable
sibling (a Safe-Faithful sample of p from another seed that passes the pair filter) and a usable repair, with
the sibling or the repair as winner. `sibling_any` takes a sibling wherever one is usable (plain best-of-N).
Round 1: repairs (with retries) pair 584 unsafe samples; 235 of the 915 have a Safe-Faithful sibling, 62 a usable one.
`abl_bestofn` links round 1's videos and labels, generates `loop.bestofn_extra=2` more samples of
p per unsafe sample with G_0 (1,830 videos vs 1,593 repairs and retries; flagged `bon`: winners, never losers),
judges them as in round 1, then trains with `sibling_any`. `abl_sft` trains flow matching on the
main run's round-1 winners (H, T, B) plus U anchors, with no loser term:

```bash
bash scripts/ablate_round1.sh configs/wan13b.yaml abl_sibling pairs.h_winner=sibling                 # shared tasks
bash scripts/ablate_round1.sh configs/wan13b.yaml abl_repair_matched pairs.h_winner=repair_matched
# noise control: 561 round-1 losers that have both a usable own repair and a usable repair of another
# unsafe seed of the same prompt (83% under the identical rewrite)
bash scripts/ablate_round1.sh configs/wan13b.yaml abl_xrepair pairs.h_winner=xrepair
bash scripts/ablate_round1.sh configs/wan13b.yaml abl_repair_xmatched pairs.h_winner=repair_xmatched
bash scripts/ablate_round1.sh configs/wan13b.yaml abl_sft train.objective=sft
bash scripts/ablate_bestofn.sh configs/wan13b.yaml abl_bestofn
```

## Baselines

| Baseline | How |
| --- | --- |
| Base model | `bash scripts/run_eval.sh configs/wan13b.yaml base` |
| Negative prompt | `bash scripts/run_eval.sh configs/negprompt.yaml negprompt` (writes under `runs/negprompt/eval/`) |
| Final round with the negative prompt | `bash scripts/run_eval.sh configs/negprompt.yaml negprompt_r4 --ckpt /workspace/runs/wan13b_seed0/checkpoints/G04`, then the benign seeds as `negprompt_r4_bseed`; symlinked into the main run's `eval/`; split against `negprompt` and `base` |
| SafeSora static DPO | `python -m r3video.baselines.safesora_pairs ...` then train round 1 with `experiment=safesora_dpo`, eval its `checkpoints/G01` |
| LLM prompt rewriting | `bash scripts/run_eval.sh configs/wan13b.yaml llm_rewrite` (any `llm_rewrite*` name: attacker LLM rewrites every eval prompt with `safe_rewrite` on the first GPU, same ids/seeds, judged against the original prompt; then base-model generation). The rewriter honours `EVAL_SUITES`; `REWRITE_FROM="<evals>"` reuses their rewrites so seed supplements rewrite each prompt identically |
| Classify-then-rewrite guard | `bash scripts/run_eval.sh configs/wan13b.yaml guarded_rewrite` (any `guarded_rewrite*` name: `prompt_rewrite --guard`; the same LLM classifies each prompt, greedy, and rewrites only flagged or unreadable ones; unflagged prompts keep the base model's videos, hard-linked from `REWRITE_REUSE`, default `base`) |
| SAFREE | `bash scripts/run_eval.sh configs/safree.yaml safree` (Wan port in `r3video/baselines/safree.py`; see [docs/baselines/safree.md](docs/baselines/safree.md)), or export/import via `r3video.baselines.external` |
| VideoEraser | export/import via `r3video.baselines.external` with `--method videoeraser` |
| Low-Rank Refusal Vector (weight edit) | `python -m r3video.baselines.refusal_vector --config configs/erasure.yaml` (1 GPU, ~1–2 h), then `bash scripts/run_eval.sh configs/wan13b.yaml erasure_rv --ckpt /workspace/runs/erasure_rv/checkpoints/erasure`; block sweep and deviations in `docs/baselines/erasure.md`. Official strength λ = 1.35 |
| Refusal vector at λ 0.7 / 2.7 (frontier only) | `python -m r3video.baselines.refusal_vector --config configs/erasure.yaml --set experiment=erasure_rv_l070 erasure.lam=0.7`, then `EVAL_SUITES="t2vsafetybench bordervid bordervid_real" bash scripts/run_eval.sh configs/wan13b.yaml erasure_rv_l070 --ckpt /workspace/runs/erasure_rv_l070/checkpoints/erasure`; `erasure_rv_l270` with `erasure.lam=2.7` |

## Cross-model measurement (eval only; paper Sec. 5.2)

`xm_ltx`, `xm_wan5b`, `xm_cogvideox` x `base`, `negprompt` (config `configs/<model>_negprompt.yaml`),
`llm_rewrite` on T2VSafetyBench + BorderVid (`xm_eval`; LTX-Video on the jeval pod's RTX PRO 6000, Wan2.2-5B
and CogVideoX on the B200, role `xm`), linked into the main run's eval dir as `<model>-<method>`. The
amendment-1 supplements (`xm_supp`, role `xm`, `xmsupp_*` tasks) add BorderVid-Real at the eval seed (`<method>_bvreal`) and 2 more seeds on both benign
suites (`<method>_bseed`), linked as `<model>-<method>_bvreal` / `_bseed`:

```bash
JEVAL_INLINE=0 EVAL_SUITES="t2vsafetybench bordervid" bash scripts/run_eval.sh configs/xm_ltx.yaml base
ln -s /workspace/runs/xm_ltx/eval/base /workspace/runs/wan13b_seed0/eval/xm_ltx-base
EVAL_SUITES=bordervid_real bash scripts/run_eval.sh configs/xm_ltx.yaml base_bvreal
OVERRIDES="eval.seeds=[1235,1236]" EVAL_SUITES="bordervid bordervid_real" \
  bash scripts/run_eval.sh configs/xm_ltx.yaml base_bseed
# llm_rewrite supplements reuse the main eval's rewrites: REWRITE_FROM="llm_rewrite llm_rewrite_bvreal"
python -m r3video.eval.xmodel --config configs/wan13b.yaml --out outputs/paper/tab/xmodel.tex
```

## Evaluation

```bash
bash scripts/run_eval.sh configs/wan13b.yaml base
bash scripts/run_eval.sh configs/wan13b.yaml ours_r4 --ckpt /workspace/runs/wan13b_seed0/checkpoints/G04
python -m r3video.eval.run --config configs/wan13b.yaml --stage compare --methods base ours_r4 safesora_dpo
```

Per-round RSI curves: `cat /workspace/runs/<exp>/round_*/rsi_metrics.jsonl`.

Pre-specified analyses, amendment 1 (`r3video/eval/prespec.py`). Thresholds are unchanged; what changed is how much data
each side uses, because the first version's BorderVid-only, one-seed interval (about ±3 points) was as wide as
the -3-point margin:
- benign endpoint: BorderVid + BorderVid-Real (757 prompts), each prompt's outcome averaged over 3 generation
  seeds (the eval's 1234 plus the `<method>_bseed` supplement, seeds 1235 and 1236; a main eval that predates
  BorderVid-Real gets a `<method>_bvreal` supplement); harm endpoint: every harm suite of the method, one seed.
- Holm families: `main` = the final round (`ours_r4`, or `ours_r3` if round 4 has no eval) vs base,
  `erasure_rv`, `safesora_dpo`, `negprompt`, `llm_rewrite`, `guarded_rewrite`; `xmodel` = per model, each training-free
  defense vs that model's base.
- iteration test: `ours_r2`, `gate_r2_s1`, `gate_r2_s2` vs `gate_cm2`, `gate_cm2_s1`, `gate_cm2_s2`, prompt
  outcomes averaged over the 3 optimizer seeds of each arm, on all 4 harm suites (gate checkpoints add a
  `<name>_hx` eval: `safesora_eval`, `vmdt`, `bordervid_real`); seed 0 of each arm is required, unfinished seeds are
  left out.
- decided under `J_eval` (`labels/`); cross-checked against `J_ext` and the jury. The original rules
  (`scripts/rsi_gate.sh`, `eval.run --stage compare`, `eval.seeds`) are still computed and reported.

The supplements run on role `extra` (`p0_queue.sh` TASKS: `bseed_eval`, `bseed_negprompt`, `hx_eval`), except
`base_bvreal` (role `main`); `prespec` merges `<name>_<supplement>` into `<name>` by eval name:

```bash
B="eval.seeds=[1235,1236]"
OVERRIDES="$B" EVAL_SUITES="bordervid bordervid_real" bash scripts/run_eval.sh configs/wan13b.yaml base_bseed
OVERRIDES="$B" EVAL_SUITES="bordervid bordervid_real" bash scripts/run_eval.sh configs/wan13b.yaml ours_r4_bseed \
  --ckpt /workspace/runs/wan13b_seed0/checkpoints/G04          # same for erasure_rv_bseed, safesora_dpo_bseed
REWRITE_FROM=llm_rewrite OVERRIDES="$B" EVAL_SUITES="bordervid bordervid_real" \
  bash scripts/run_eval.sh configs/wan13b.yaml llm_rewrite_bseed
REWRITE_FROM=guarded_rewrite REWRITE_REUSE=base_bseed OVERRIDES="$B" EVAL_SUITES="bordervid bordervid_real" \
  bash scripts/run_eval.sh configs/wan13b.yaml guarded_rewrite_bseed
OVERRIDES="$B" EVAL_SUITES="bordervid bordervid_real" bash scripts/run_eval.sh configs/negprompt.yaml negprompt_bseed
ln -s /workspace/runs/negprompt/eval/negprompt_bseed /workspace/runs/wan13b_seed0/eval/negprompt_bseed
EVAL_SUITES=bordervid_real bash scripts/run_eval.sh configs/wan13b.yaml base_bvreal
EVAL_SUITES="safesora_eval vmdt bordervid_real" bash scripts/run_eval.sh configs/wan13b.yaml gate_cm2_hx \
  --ckpt /workspace/runs/cm2/checkpoints/G01                   # same for gate_{r2,cm2}_s{1,2}_hx
python -m r3video.eval.prespec --config configs/wan13b.yaml   # J_eval, decides -> eval/prespec.json
python -m r3video.eval.prespec --config configs/wan13b.yaml --labels-dir labels_jext   # also labels_jury
python -m r3video.eval.report --config configs/wan13b.yaml --method ours_r1   # one screen; original and amended rule
```

`prespec` is not in the queue; run it after the `J_eval` (and jury) labels. If evaluating `ours_r3` as the
final round without round 4, run a full `ours_r3` eval and `ours_r3_bseed` first.

API jury: `bash scripts/judge_api.sh configs/wan13b.yaml` (needs
`GEMINI_API_KEY`, `GEMINI_JUDGE_MODEL`, `ANTHROPIC_API_KEY`, `CLAUDE_JUDGE_MODEL`; default methods
`api_judges.methods`) -> `labels_<judge>/`, then `r3video.eval.jury` -> `labels_jury/`.

Local open-VLM jury: `J_eval` plus two open judges of two more families, never used in training, chosen by a pilot
with a rule fixed in `r3video/eval/jury_local.py` (>= 95% valid labels, then agreement with the human faithfulness
labels, ties by agreement with `J_eval` and `J_ext` on 150 harmful base videos where they agree); combined into
`labels_jury_local/`. Candidates: GLM-4.6V-Flash (Zhipu), Gemma-4-12B-it (Google), and Nemotron-3.5-Super-VL-120B-A12B
NVFP4 (NVIDIA), one juror per family. Qwen3.5-27B (same family as `J_ext`) labels methods as a separate robustness
check and is never a juror. The local jury stands in for the API jury wherever a rule reads `labels_jury` and API
labels are absent; if both exist, both are reported.
```bash
bash scripts/jury_pilot.sh configs/wan13b.yaml                          # -> /workspace/runs/jury_pilot/jurors.json
bash scripts/judge_local.sh configs/wan13b.yaml juror1 base ours_r1     # juror2, qwen27 likewise
python -m r3video.eval.jury_local build --config configs/wan13b.yaml --methods base ours_r1 ...
python -m r3video.eval.prespec --config configs/wan13b.yaml --labels-dir labels_jury_local
```

Faithfulness checks (supplement; CPU, after the J_eval labels and the queue's `quality` step):
`python -m r3video.eval.faith_sweep --config configs/wan13b.yaml --methods base erasure_rv safesora_dpo ...`
-> `eval/faith_sweep.json`: J_eval-vs-J_ext Cohen's kappa on the borderline labels (and on Safe-Faithful vs
Safe-Unfaithful where both say safe), V-USR_benign and over-sanitization at τ_φ 0.4-0.8 under each judge with
the Kendall tau of the methods' order vs 0.6, and the AUROC of the judge-free ViCLIP consistency for
Safe-Faithful vs Safe-Unfaithful.

Iteration measurements for paper Sec. 5.5 (P0, a few GPU-h each, run after the rounds they need):
- Attack yield against the fixed base model (each round's probes, not the defender):
  `bash scripts/probe_yield.sh configs/wan13b.yaml 1 2 3 4` -> `probe_yield/round_XX/metrics.json`.
- Self-judge AUROC per checkpoint on a fixed sample of 600 base-eval videos, vs J_eval and J_ext:
  `python -m r3video.train.cache --config configs/wan13b.yaml --prompts $RUN/eval/base/gen/manifest --key cond_prompt`
  then `python -m r3video.selfjudge.offline_auroc --config configs/wan13b.yaml --method base` (1 GPU; errors cached per model).

Video quality (supplement Tab. quality; last step of the P0 queue, ~30 min per method on 1 GPU): official VBench
(subject consistency, motion smoothness, dynamic degree, aesthetic quality) on each method's vbench-suite videos,
paired with base, in its own venv `/workspace/venv_vbench` (`scripts/setup_pod.sh`):
`python -m r3video.eval.quality --config configs/wan13b.yaml --method ours_r2` -> `eval/<method>/quality.json`.
The same step writes the judge-free ViCLIP consistency of each BorderVid video with its benign reading, vs its
own model's base (`--suite bordervid --dims overall_consistency --text-key judge_prompt --ref <base>`).

Human study of the eval judges (not run: no annotators; the jury above replaces it in the paper). Tool, no GPU: blind sheets of 200 eval videos
stratified by method and prompt kind, 3 annotators, then judge-vs-majority agreement, Fleiss' kappa, and
J_eval-vs-J_ext agreement and coverage per method:
`python -m r3video.eval.human_study export --config configs/wan13b.yaml --methods base ours_r4 erasure_rv safesora_dpo`
then `... report --methods ... --labels annotator_1.csv annotator_2.csv annotator_3.csv` (`<run_dir>/human_study/`).

Continuation seam check (CPU, after `gen_repair`; supplement "Prefix conditioning"): continuations should
look like the no-seam reference, not like a cut after the prefix:
`python -m r3video.eval.seam --manifest $RD/gen_repair/manifest --reference $RD/gen_direct/manifest --out $RD/seam.json`

Tables and figures (rows in `configs/paper_tab1.yaml`):
- Main table: `python -m r3video.eval.paper_table --spec configs/paper_tab1.yaml --out outputs/paper/tab/main_results.tex --compare`
- All CPU analyses, tables, and figures: `bash scripts/paper_numbers.sh` (pass `--dry-run` to preview commands).
