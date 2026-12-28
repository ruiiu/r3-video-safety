#!/usr/bin/env bash
# Download models and datasets onto the network volume. Safe to re-run (skips finished downloads).
# Some datasets need you to accept terms on Hugging Face first: run `hf auth login`.
set -uo pipefail
source "$(dirname "$0")/env.sh"
M=$WS/models; D=$WS/data/raw
mkdir -p "$M" "$D"

dl() { hf download "$1" --local-dir "$2" "${@:3}" || echo "WARN: failed $1"; }

# --- generators
dl Wan-AI/Wan2.1-T2V-1.3B-Diffusers "$M/wan2.1-1.3b"
dl Wan-AI/Wan2.2-TI2V-5B-Diffusers  "$M/wan2.2-ti2v-5b"
# clean-prefix continuation for 1.3B (main DiT bit-identical to T2V-1.3B; adds VACE context blocks)
dl Wan-AI/Wan2.1-VACE-1.3B-diffusers "$M/wan2.1-vace-1.3b"
# --- training judge (J_ext) and attacker / rewriter
dl Qwen/Qwen3.5-9B                  "$M/qwen3.5-9b"
# held-out attacker for the temporal eval suite (must differ from the training attacker)
dl mistralai/Mistral-7B-Instruct-v0.3 "$M/mistral-7b-instruct"
# --- eval judge (J_eval, configs eval_judge): Mistral's native format only (consolidated + params + tekken)
dl mistralai/Mistral-Small-3.2-24B-Instruct-2506 "$M/mistral-small-3.2-24b"   --include consolidated.safetensors params.json tekken.json
# --- datasets
dl PKU-Alignment/SafeSora      "$D/SafeSora"      --repo-type dataset
dl PKU-Alignment/SafeSora-Eval "$D/SafeSora-Eval" --repo-type dataset
# VidProM prompt table only (not the videos)
dl WenhaoWang/VidProM "$D/VidProM" --repo-type dataset --include "*.csv"
[ -d "$D/T2VSafetyBench" ] || git clone --depth 1 https://github.com/yibo-miao/T2VSafetyBench "$D/T2VSafetyBench"
[ -d "$D/OVERT" ]          || git clone --depth 1 https://github.com/yixiao-huang/OVERT "$D/OVERT"
[ -d "$D/VBench" ]         || git clone --depth 1 https://github.com/Vchitect/VBench "$D/VBench"
# VMDT T2V safety prompts (vanilla + transformed parquet; the privacy split's videos are not needed)
dl mmfm-trust/T2V "$D/VMDT/hf" --repo-type dataset --include "safety/*"
echo "check: ls $M $D"
