"""Collect two-sided Kronecker Hessian factors (G, H) on SmolLM2-1.7B (rotated or unrotated).

Supports two curvature estimators:
  - kfac: Sampled-logit Fisher (true KL curvature). Computes:
      H = E[x_t x_t^T]  (exact same input second moment as GPTQ)
      G = E[g_t g_t^T]  where g_t = d/dy_t CE(logits, y_hat), y_hat ~ softmax(logits)
  - sketch_b: YAQA Sketch B (single-pass unbiased Kronecker Fisher approximation).
      Per sequence s, D_s = grad_output_s^T @ input_s = dL_s / dW,
      H += D_s^T @ D_s, G += D_s @ D_s^T.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("HADAMARD_BACKEND", "reference") == "reference":
    sys.path.insert(0, str(ROOT / "scripts" / "compat"))
sys.path.insert(0, str(ROOT / "QuaRot" / "fake_quant"))

import torch
import torch.nn.functional as F
import transformers

import hadamard_utils
import model_utils
import quant_utils
import rotation_utils
import utils

TARGET_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.up_proj",
    "mlp.gate_proj",
    "mlp.down_proj",
)


def pack_tril(mat: torch.Tensor) -> torch.Tensor:
    idx = torch.tril_indices(mat.shape[0], mat.shape[1], device=mat.device)
    return mat[idx[0], idx[1]].cpu()


def unpack_tril(vec: torch.Tensor, n: int, device: str = "cpu", dtype: torch.dtype = torch.float64) -> torch.Tensor:
    mat = torch.zeros((n, n), device=device, dtype=dtype)
    idx = torch.tril_indices(n, n, device=device)
    v = vec.to(device=device, dtype=dtype)
    mat[idx[0], idx[1]] = v
    mat[idx[1], idx[0]] = v
    return mat


def load_smollm2_local(model_dir: Path) -> transformers.LlamaForCausalLM:
    model = transformers.LlamaForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model.seqlen = 2048
    model.config.use_cache = False
    if model.config.tie_word_embeddings:
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
        model.config.tie_word_embeddings = False
    return model


def apply_quarot_rotation(model: transformers.LlamaForCausalLM, fp32_had: bool = True, seed: int = 0) -> None:
    transformers.set_seed(seed)
    args = argparse.Namespace(rotate_mode="hadamard", fp32_had=fp32_had)
    rotation_utils.fuse_layer_norms(model)
    rotation_utils.rotate_model(model, args)
    utils.cleanup_memory(verbos=False)

    quant_utils.add_actquant(model)
    qlayers = quant_utils.find_qlayers(model)
    for name, mod in qlayers.items():
        if "down_proj" in name:
            had_K, K = hadamard_utils.get_hadK(model.config.intermediate_size)
            mod.online_full_had = True
            mod.had_K = had_K
            mod.K = K
            mod.fp32_had = fp32_had
        if "o_proj" in name:
            had_K, K = hadamard_utils.get_hadK(model.config.num_attention_heads)
            mod.online_partial_had = True
            mod.had_K = had_K
            mod.K = K
            mod.had_dim = model.config.hidden_size // model.config.num_attention_heads
            mod.fp32_had = fp32_had


def build_calibration_batches(trainenc_path: Path, nsamples: int = 128, seqlen: int = 2048, seed: int = 0) -> torch.Tensor:
    import random

    trainenc = torch.load(trainenc_path, map_location="cpu", weights_only=False)
    input_ids = trainenc.input_ids if hasattr(trainenc, "input_ids") else trainenc
    random.seed(seed)
    samples = []
    for _ in range(nsamples):
        i = random.randint(0, input_ids.shape[1] - seqlen - 1)
        samples.append(input_ids[:, i : i + seqlen])
    return torch.cat(samples, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--trainenc_path", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--hessian_mode", choices=["kfac", "sketch_b"], default="kfac")
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--fp32_had", action="store_true", default=True)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu_offload_hessian", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    t0 = time.monotonic()

    print(f"Loading model from {args.model_dir} (rotate={args.rotate}, mode={args.hessian_mode})...")
    model = load_smollm2_local(args.model_dir)
    if args.rotate:
        apply_quarot_rotation(model, fp32_had=args.fp32_had, seed=args.seed)
    else:
        quant_utils.add_actquant(model)

    # Identify the 168 target Linear modules (inside ActQuantWrapper.module)
    target_modules: dict[str, torch.nn.Linear] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and any(
            name.endswith(suf + ".module") or name.endswith(suf) for suf in TARGET_SUFFIXES
        ):
            # Normalize name by stripping trailing '.module' so it works cleanly across wrappers
            norm_name = name[:-7] if name.endswith(".module") else name
            target_modules[norm_name] = mod

    print(f"Discovered {len(target_modules)} target linear layers.")
    assert len(target_modules) == len(model.model.layers) * len(TARGET_SUFFIXES)

    # Enable gradient flow through frozen weights (we only need activations & activation grads,
    # NOT weight parameter gradients, except we register backward hooks on module outputs!).
    # Setting requires_grad_(False) on weights avoids allocating parameter .grad buffers!
    for p in model.parameters():
        p.requires_grad_(False)

    # Ensure embeddings produce a tensor with requires_grad=True so autograd builds graph through layers
    def make_emb_require_grad(mod, inp, out):
        if isinstance(out, tuple):
            return (out[0].requires_grad_(True),) + out[1:]
        return out.requires_grad_(True)

    emb_hook = model.model.embed_tokens.register_forward_hook(make_emb_require_grad)

    model.to(device)
    model.eval()
    if args.cpu_offload_hessian:
        model.gradient_checkpointing_enable()

    acc_dev = "cpu" if args.cpu_offload_hessian else device
    H_acc: dict[str, torch.Tensor] = {}
    G_acc: dict[str, torch.Tensor] = {}
    tok_counts: dict[str, int] = {}
    last_inp: dict[str, torch.Tensor] = {}

    for lname, mod in target_modules.items():
        m_dim, n_dim = mod.weight.shape
        H_acc[lname] = torch.zeros((n_dim, n_dim), device=acc_dev, dtype=torch.float32)
        G_acc[lname] = torch.zeros((m_dim, m_dim), device=acc_dev, dtype=torch.float32)
        tok_counts[lname] = 0

    def make_fwd_hook(lname: str):
        def fwd_hook(mod, inp):
            x = inp[0].detach()
            if args.cpu_offload_hessian:
                last_inp[lname] = x.cpu()
            else:
                last_inp[lname] = x
        return fwd_hook

    def make_bwd_hook(lname: str):
        def bwd_hook(mod, grad_inp, grad_out):
            g = grad_out[0].detach()
            x = last_inp.pop(lname)
            if x.device != g.device:
                x = x.to(g.device)
            # Reshape [B, T, D] -> [B*T, D]
            x2d = x.reshape(-1, x.shape[-1]).float()
            g2d = g.reshape(-1, g.shape[-1]).float()
            ntok = x2d.shape[0]
            if args.hessian_mode == "kfac":
                h_upd = x2d.T @ x2d
                g_upd = g2d.T @ g2d
                if acc_dev == "cpu":
                    h_upd = h_upd.cpu()
                    g_upd = g_upd.cpu()
                H_acc[lname] += h_upd
                G_acc[lname] += g_upd
                tok_counts[lname] += ntok
            else:  # sketch_b: per sequence D_s = g^T @ x -> H += D^T D, G += D D^T
                # Assume batch size 1 per backward pass so x2d, g2d represent one sequence
                d_w = g2d.T @ x2d  # [m, n]
                h_upd = d_w.T @ d_w
                g_upd = d_w @ d_w.T
                if acc_dev == "cpu":
                    h_upd = h_upd.cpu()
                    g_upd = g_upd.cpu()
                H_acc[lname] += h_upd
                G_acc[lname] += g_upd
                tok_counts[lname] += x.shape[0] if x.dim() == 3 else 1
        return bwd_hook

    handles = [emb_hook]
    for lname, mod in target_modules.items():
        handles.append(mod.register_forward_pre_hook(make_fwd_hook(lname)))
        handles.append(mod.register_full_backward_hook(make_bwd_hook(lname)))

    cal = build_calibration_batches(args.trainenc_path, args.nsamples, args.seqlen, args.seed)
    cal_sha = hashlib.sha256(cal.numpy().tobytes()).hexdigest()
    print(f"Calibration tensor shape={tuple(cal.shape)}, sha256={cal_sha}")

    torch.cuda.reset_peak_memory_stats()
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed + 1337)

    for idx in range(cal.shape[0]):
        seq = cal[idx : idx + 1].to(device)
        out = model(seq, use_cache=False)
        logits = out.logits[:, :-1, :].float()  # [1, T-1, V]
        with torch.no_grad():
            probs = F.softmax(logits.reshape(-1, logits.shape[-1]), dim=-1)
            sampled = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), sampled, reduction="mean")
        loss.backward()
        last_inp.clear()
        if (idx + 1) % 16 == 0 or idx == cal.shape[0] - 1:
            print(f"Processed {idx + 1}/{cal.shape[0]} sequences (elapsed {time.monotonic() - t0:.1f}s)")

    for h in handles:
        h.remove()

    # Save compressed lower-triangular Hessians + condition diagnostics
    diag_stats = {}
    for lname in sorted(target_modules):
        denom = float(tok_counts[lname])
        H_mean = (H_acc[lname] / denom).float()
        G_mean = (G_acc[lname] / denom).float()
        # Symmetrize numerically
        H_mean = 0.5 * (H_mean + H_mean.T)
        G_mean = 0.5 * (G_mean + G_mean.T)

        torch.save(
            {
                "H_tril": pack_tril(H_mean),
                "G_tril": pack_tril(G_mean),
                "n": H_mean.shape[0],
                "m": G_mean.shape[0],
                "count": tok_counts[lname],
            },
            args.out_dir / f"{lname}.pt",
        )
        h_diag = torch.diag(H_mean)
        g_diag = torch.diag(G_mean)
        diag_stats[lname] = {
            "h_diag_mean": float(h_diag.mean()),
            "h_diag_min": float(h_diag.min()),
            "g_diag_mean": float(g_diag.mean()),
            "g_diag_min": float(g_diag.min()),
            "count": tok_counts[lname],
        }

    meta = {
        "hessian_mode": args.hessian_mode,
        "rotate": args.rotate,
        "fp32_had": args.fp32_had,
        "nsamples": args.nsamples,
        "seqlen": args.seqlen,
        "seed": args.seed,
        "calibration_token_sha256": cal_sha,
        "elapsed_seconds": time.monotonic() - t0,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "gpu": torch.cuda.get_device_name(0),
        "num_layers": len(target_modules),
        "diag_stats": diag_stats,
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Done collecting Hessians in {meta['elapsed_seconds']:.1f}s (peak VRAM {meta['peak_cuda_allocated_bytes']/2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
