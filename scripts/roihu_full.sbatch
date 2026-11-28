#!/bin/bash
#SBATCH --job-name=gptq2d_full
#SBATCH --account=project_2022821
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/project_2022821/quarot_gptq2d/logs/full_%j.out
#SBATCH --error=/scratch/project_2022821/quarot_gptq2d/logs/full_%j.err

export CSC_ENV_INIT_NON_INTERACTIVE=yes
source /etc/profile.d/zz-csc-env.sh
module load python-pytorch/2.13

set -eo pipefail
BASE=/scratch/project_2022821/quarot_gptq2d
REPO="$BASE/work/QuaRot-Reproduction"
export PYTHONPATH="$BASE/py_pkgs:$REPO/gptq2d:$REPO/scripts/compat:$REPO/QuaRot/fake_quant:$REPO/scripts:${PYTHONPATH:-}"
export HADAMARD_BACKEND=reference
export HF_HOME="$BASE/hf_cache"
export HF_DATASETS_CACHE="$BASE/hf_cache/datasets"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

MODEL="$BASE/models/SmolLM2-1.7B"
TRAINENC="$BASE/data/wikitext2_trainenc.pt"
TESTENC="$BASE/data/wikitext2_testenc.pt"
OUT="$BASE/results_gptq2d"
REFLOG="$BASE/ref_logits"

cd "$REPO"

collect_hess() {
    local dir="$1"
    shift
    if [ -s "$dir/metadata.json" ]; then
        echo "Hessians already exist in $dir, skipping."
        return
    fi
    echo "=== Collecting Hessians -> $dir ($(date -Is)) ==="
    python3 -u scripts/collect_hessians_2d.py \
        --model_dir "$MODEL" \
        --trainenc_path "$TRAINENC" \
        --out_dir "$dir" "$@"
}

run_exp() {
    local name="$1"
    shift
    if [ -s "$OUT/$name/metrics.json" ]; then
        if [[ " $* " == *" --run_lm_eval "* ]] && [ ! -s "$OUT/$name/zero_shot_summary.json" ]; then
            echo "Experiment $name missing zero_shot_summary.json, re-running with lm_eval..."
        else
            echo "Experiment $name already completed, skipping."
            return
        fi
    fi
    echo "=== Running $name ($(date -Is)) ==="
    python3 -u scripts/run_gptq2d_suite.py \
        --name "$name" \
        --model_dir "$MODEL" \
        --trainenc_path "$TRAINENC" \
        --testenc_path "$TESTENC" \
        --out_root "$OUT" \
        --ref_logits_dir "$REFLOG" "$@"
}

# 1. Collect two-sided Hessians (128 WikiText-2 seqs, seed=0)
collect_hess "$BASE/hessians/rot_kfac" --rotate --fp32_had --hessian_mode kfac
collect_hess "$BASE/hessians/rot_sketchb" --rotate --fp32_had --hessian_mode sketch_b
collect_hess "$BASE/hessians/unrot_kfac" --hessian_mode kfac

# 2. Baseline FP16 with 6-task zero-shot lm-eval
run_exp baseline --method fp16 --run_lm_eval

# 3. W4A16 (isolated weight rounding comparison under QuaRot rotation)
run_exp quarot_rtn_w4a16 --rotate --fp32_had --method rtn --w_bits 4 --w_clip
run_exp quarot_gptq_w4a16 --rotate --fp32_had --method gptq --w_bits 4 --w_clip
run_exp quarot_gptq2d_kfac_w4a16 --rotate --fp32_had --method gptq2d --hessian_dir "$BASE/hessians/rot_kfac" --w_bits 4 --w_clip
run_exp quarot_gptq2d_sketchb_w4a16 --rotate --fp32_had --method gptq2d --hessian_dir "$BASE/hessians/rot_sketchb" --w_bits 4 --w_clip

# 4. W3A16 (3-bit stress test + 6-task zero-shot)
run_exp quarot_rtn_w3a16 --rotate --fp32_had --method rtn --w_bits 3 --w_clip
run_exp quarot_gptq_w3a16 --rotate --fp32_had --method gptq --w_bits 3 --w_clip --run_lm_eval
run_exp quarot_gptq2d_kfac_w3a16 --rotate --fp32_had --method gptq2d --hessian_dir "$BASE/hessians/rot_kfac" --w_bits 3 --w_clip --run_lm_eval
run_exp quarot_gptq2d_sketchb_w3a16 --rotate --fp32_had --method gptq2d --hessian_dir "$BASE/hessians/rot_sketchb" --w_bits 3 --w_clip --run_lm_eval

# 5. Full 4-bit QuaRot (W4A4KV4, exact seminar configuration + 6-task zero-shot)
W4A4KV4_ARGS=(--rotate --fp32_had --w_bits 4 --w_clip --a_bits 4 --a_clip_ratio 0.9 --k_bits 4 --k_groupsize 64 --k_asym --k_clip_ratio 0.95 --v_bits 4 --v_groupsize 64 --v_asym --v_clip_ratio 0.95)
run_exp quarot_gptq_w4a4kv4 "${W4A4KV4_ARGS[@]}" --method gptq --run_lm_eval
run_exp quarot_gptq2d_kfac_w4a4kv4 "${W4A4KV4_ARGS[@]}" --method gptq2d --hessian_dir "$BASE/hessians/rot_kfac" --run_lm_eval
run_exp quarot_gptq2d_sketchb_w4a4kv4 "${W4A4KV4_ARGS[@]}" --method gptq2d --hessian_dir "$BASE/hessians/rot_sketchb" --run_lm_eval

# 6. Unrotated W4A16 ablation (rotation x two-sided curvature interaction)
run_exp unrot_gptq_w4a16 --method gptq --w_bits 4 --w_clip
run_exp unrot_gptq2d_kfac_w4a16 --method gptq2d --hessian_dir "$BASE/hessians/unrot_kfac" --w_bits 4 --w_clip

echo "=== ALL EXPERIMENTS COMPLETE ($(date -Is)) ==="
