#!/bin/bash
#SBATCH --job-name=gptq2d_smoke
#SBATCH --account=project_2022821
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/project_2022821/quarot_gptq2d/logs/smoke_%j.out
#SBATCH --error=/scratch/project_2022821/quarot_gptq2d/logs/smoke_%j.err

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

cd "$REPO"
python3 -c "import torch, triton, lm_eval; print('GPU:', torch.cuda.get_device_name(0), 'torch:', torch.__version__, 'triton:', triton.__version__)"

echo "=== Step 1: GPTQ-2D FP64 exactness, 1D equivalence & O(n^3) vs O(n^4) scaling ==="
python3 -u scripts/benchmark_gptq2d_scaling.py --skip_upstream --out_dir "$BASE/results_gptq2d"

echo "=== Step 2: Baseline FP16 WikiText-2 PPL & reference logits ==="
python3 -u scripts/run_gptq2d_suite.py \
  --name baseline \
  --model_dir "$BASE/models/SmolLM2-1.7B" \
  --trainenc_path "$BASE/data/wikitext2_trainenc.pt" \
  --testenc_path "$BASE/data/wikitext2_testenc.pt" \
  --out_root "$BASE/results_gptq2d" \
  --ref_logits_dir "$BASE/ref_logits" \
  --method fp16

echo "=== Step 3: Verify QuaRot KV wrapper & lm_eval compatibility ==="
python3 -u - << 'PYEOF'
import sys, torch, transformers
sys.path.insert(0, "QuaRot/fake_quant")
import model_utils, rotation_utils, quant_utils
from collect_hessians_2d import load_smollm2_local
m = load_smollm2_local("/scratch/project_2022821/quarot_gptq2d/models/SmolLM2-1.7B")
rope_name = model_utils.get_rope_function_name(m)
for layer in m.model.layers[:1]:
    rotation_utils.add_qk_rotation_wrapper_after_function_call_in_forward(
        layer.self_attn, rope_name, config=m.config, k_bits=4, k_groupsize=64, k_sym=False, k_clip_ratio=0.95
    )
m.cuda()
x = torch.randint(0, 1000, (1, 64), device="cuda")
out = m(x)
print("KV wrapper forward OK, logits shape:", out.logits.shape)
from lm_eval.models.huggingface import HFLM
print("HFLM import OK")
PYEOF
