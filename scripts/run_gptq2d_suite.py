"""Unified evaluation runner for QuaRot + GPTQ-2D on SmolLM2-1.7B.

Measures:
  1. WikiText-2 Perplexity (exact token-for-token parity with QuaRot-Reproduction)
  2. Exact WikiText-2 next-token KL divergence D_KL(p_FP16 || p_quant)
  3. Per-layer two-sided objective ||A (Z - X) B||_F^2 relative to RTN (when method == gptq2d)
  4. Quantization & evaluation runtime + peak GPU memory
  5. Optional 6-task zero-shot lm-eval accuracy (piqa, winogrande, hellaswag, arc_easy, arc_challenge, lambada_openai)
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
sys.path.insert(0, str(ROOT / "scripts"))

import torch
import torch.nn.functional as F
import transformers

import eval_utils
import gptq_utils
import gptq2d_utils
import hadamard_utils
import model_utils
import quant_utils
import rotation_utils
import utils
from collect_hessians_2d import build_calibration_batches, load_smollm2_local


def configure_act_and_kv(model, args) -> None:
    if args.a_bits < 16 or args.v_bits < 16:
        qlayers = quant_utils.find_qlayers(model, layers=[quant_utils.ActQuantWrapper])
        down_proj_groupsize = -1
        if args.a_groupsize > 0:
            down_proj_groupsize = utils.llama_down_proj_groupsize(model, args.a_groupsize)
        for name in qlayers:
            layer_input_bits = args.a_bits
            layer_groupsize = args.a_groupsize
            if "v_proj" in name and args.v_bits < 16:
                qlayers[name].out_quantizer.configure(
                    bits=args.v_bits,
                    groupsize=args.v_groupsize,
                    sym=not args.v_asym,
                    clip_ratio=args.v_clip_ratio,
                )
            if "lm_head" in name:
                layer_input_bits = 16
            if "down_proj" in name:
                if args.int8_down_proj:
                    layer_input_bits = 8
                layer_groupsize = down_proj_groupsize
            qlayers[name].quantizer.configure(
                bits=layer_input_bits,
                groupsize=layer_groupsize,
                sym=not args.a_asym,
                clip_ratio=args.a_clip_ratio,
            )

    if args.k_bits < 16:
        rope_function_name = model_utils.get_rope_function_name(model)
        layers = model_utils.get_layers(model)
        k_quant_config = {
            "k_bits": args.k_bits,
            "k_groupsize": args.k_groupsize,
            "k_sym": not args.k_asym,
            "k_clip_ratio": args.k_clip_ratio,
        }
        for layer in layers:
            rotation_utils.add_qk_rotation_wrapper_after_function_call_in_forward(
                layer.self_attn,
                rope_function_name,
                config=model.config,
                **k_quant_config,
            )


@torch.no_grad()
def evaluate_ppl_and_logits(
    model,
    testenc_ids: torch.Tensor,
    dev: str,
    ref_logits_dir: Path | None = None,
    save_ref_logits: bool = False,
) -> tuple[float, float]:
    """Evaluate WikiText-2 PPL and exact mean next-token KL divergence vs FP16 baseline.

    Streams layer-by-layer on GPU, matching QuaRot's eval_utils.evaluator, and computes
    exact FP32 softmax KL divergence against cached FP16 reference logits.
    """
    model.eval()
    use_cache = model.config.use_cache
    model.config.use_cache = False

    layers = model.model.layers
    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb = model.model.rotary_emb.to(dev)
    layers[0] = layers[0].to(dev)

    nsamples = testenc_ids.numel() // model.seqlen
    input_ids = testenc_ids[:, : nsamples * model.seqlen].view(nsamples, model.seqlen).to(dev)
    batches = [input_ids[i : i + 1] for i in range(nsamples)]
    inps = [None] * nsamples
    cache = {"i": 0, "attention_mask": None, "position_ids": None, "cache_position": None, "position_embeddings": None}

    class Catcher(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs.get("attention_mask")
            cache["position_ids"] = kwargs.get("position_ids")
            cache["cache_position"] = kwargs.get("cache_position")
            cache["position_embeddings"] = kwargs.get("position_embeddings")
            raise ValueError

    layers[0] = Catcher(layers[0])
    for b in batches:
        try:
            model(b)
        except ValueError:
            pass
    layers[0] = layers[0].module
    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    torch.cuda.empty_cache()

    layer_kwargs = {}
    for k in ["attention_mask", "position_ids", "cache_position", "position_embeddings"]:
        if cache[k] is not None:
            layer_kwargs[k] = cache[k]
    if "position_embeddings" not in layer_kwargs and hasattr(model.model, "rotary_emb"):
        pos_ids = cache["position_ids"]
        if pos_ids is None:
            pos_ids = torch.arange(model.seqlen, device=dev).unsqueeze(0)
        layer_kwargs["position_embeddings"] = model.model.rotary_emb(inps[0], pos_ids)

    outs = [None] * nsamples
    for i in range(len(layers)):
        layer = layers[i].to(dev)
        for j in range(nsamples):
            out = layer(inps[j], **layer_kwargs)
            outs[j] = out[0] if isinstance(out, tuple) else out
        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    if model.model.norm is not None:
        model.model.norm = model.model.norm.to(dev)
    model.lm_head = model.lm_head.to(dev)

    if save_ref_logits and ref_logits_dir is not None:
        ref_logits_dir.mkdir(parents=True, exist_ok=True)

    nlls = []
    kls = []
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
    for i in range(nsamples):
        hidden = inps[i]
        if model.model.norm is not None:
            hidden = model.model.norm(hidden)
        lm_logits = model.lm_head(hidden)
        shift_logits = lm_logits[:, :-1, :].float()
        shift_labels = batches[i][:, 1:]
        loss = loss_fct(shift_logits.permute(0, 2, 1), shift_labels)
        nlls.append(loss.mean(dim=1))

        # Compute exact token-averaged KL(p_fp16 || p_quant) on first 32 sequences (or all if cached)
        # Caching all 148 sequences in FP16 takes 148 * 2047 * 49152 * 2 bytes ~= 29.8 GB,
        # so we compute exact KL over the first 32 evaluation sequences (~65,504 tokens, ~6.4 GB disk).
        if i < 32:
            log_probs_q = F.log_softmax(shift_logits, dim=-1)
            if save_ref_logits and ref_logits_dir is not None:
                torch.save(log_probs_q.half().cpu(), ref_logits_dir / f"seq_{i:03d}.pt")
                kls.append(0.0)
            elif ref_logits_dir is not None and (ref_logits_dir / f"seq_{i:03d}.pt").exists():
                log_probs_p = torch.load(ref_logits_dir / f"seq_{i:03d}.pt", map_location=dev, weights_only=False).float()
                probs_p = log_probs_p.exp()
                kl_tok = torch.sum(probs_p * (log_probs_p - log_probs_q), dim=-1)
                kls.append(float(kl_tok.mean().item()))

    if model.model.norm is not None:
        model.model.norm = model.model.norm.cpu()
    model.lm_head = model.lm_head.cpu()
    torch.cuda.empty_cache()

    ppl = float(torch.exp(torch.cat(nlls).mean()).item())
    mean_kl = float(sum(kls) / len(kls)) if kls else float("nan")
    model.config.use_cache = use_cache
    return ppl, mean_kl


def run_lm_eval(model, model_dir: Path, batch_size: str = "auto:4") -> dict:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    model.to("cuda")
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_dir), use_fast=False)
    hflm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    tasks = ["piqa", "winogrande", "hellaswag", "arc_easy", "arc_challenge", "lambada_openai"]
    res = lm_eval.simple_evaluate(hflm, tasks=tasks, num_fewshot=0, batch_size=batch_size)
    model.cpu()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--trainenc_path", type=Path, required=True)
    parser.add_argument("--testenc_path", type=Path, required=True)
    parser.add_argument("--out_root", type=Path, required=True)
    parser.add_argument("--ref_logits_dir", type=Path, required=True)
    parser.add_argument("--method", choices=["fp16", "rtn", "gptq", "gptq2d"], required=True)
    parser.add_argument("--hessian_dir", type=Path, default=None)
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--fp32_had", action="store_true", default=True)
    parser.add_argument("--w_bits", type=int, default=16)
    parser.add_argument("--w_asym", action="store_true")
    parser.add_argument("--w_clip", action="store_true")
    parser.add_argument("--w_groupsize", type=int, default=-1)
    parser.add_argument("--a_bits", type=int, default=16)
    parser.add_argument("--a_asym", action="store_true")
    parser.add_argument("--a_clip_ratio", type=float, default=1.0)
    parser.add_argument("--a_groupsize", type=int, default=-1)
    parser.add_argument("--k_bits", type=int, default=16)
    parser.add_argument("--k_asym", action="store_true")
    parser.add_argument("--k_groupsize", type=int, default=64)
    parser.add_argument("--k_clip_ratio", type=float, default=0.95)
    parser.add_argument("--v_bits", type=int, default=16)
    parser.add_argument("--v_asym", action="store_true")
    parser.add_argument("--v_groupsize", type=int, default=64)
    parser.add_argument("--v_clip_ratio", type=float, default=0.95)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--percdamp", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no_seq_update", action="store_true")
    parser.add_argument("--run_lm_eval", action="store_true")
    parser.add_argument("--lm_eval_batch_size", type=str, default="auto:4")
    args = parser.parse_args()

    # Patch upstream QuaRot for transformers 5.x compatibility
    gptq2d_utils.patch_quarot_for_transformers5()

    outdir = args.out_root / args.name
    outdir.mkdir(parents=True, exist_ok=True)
    metrics_path = outdir / "metrics.json"

    t_start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    transformers.set_seed(args.seed)

    model = load_smollm2_local(args.model_dir)
    if args.rotate:
        q_args = argparse.Namespace(rotate_mode="hadamard", fp32_had=args.fp32_had)
        rotation_utils.fuse_layer_norms(model)
        rotation_utils.rotate_model(model, q_args)
        utils.cleanup_memory(verbos=False)
        quant_utils.add_actquant(model)
        qlayers = quant_utils.find_qlayers(model)
        for lname, mod in qlayers.items():
            if "down_proj" in lname:
                had_K, K = hadamard_utils.get_hadK(model.config.intermediate_size)
                mod.online_full_had = True
                mod.had_K = had_K
                mod.K = K
                mod.fp32_had = args.fp32_had
            if "o_proj" in lname:
                had_K, K = hadamard_utils.get_hadK(model.config.num_attention_heads)
                mod.online_partial_had = True
                mod.had_K = had_K
                mod.K = K
                mod.had_dim = model.config.hidden_size // model.config.num_attention_heads
                mod.fp32_had = args.fp32_had
    else:
        quant_utils.add_actquant(model)
        # Match seminar repo strict unrotated control: disable residual Q/K Hadamard
        rotation_utils.hadamard_transform = lambda x, scale=1.0: x.contiguous()

    # Build calibration dataloader matching QuaRot data_utils
    cal_tensor = build_calibration_batches(args.trainenc_path, args.nsamples, model.seqlen, args.seed)
    trainloader = [(cal_tensor[i : i + 1], cal_tensor[i : i + 1]) for i in range(args.nsamples)]

    q_args_full = argparse.Namespace(
        model=str(args.model_dir),
        w_bits=args.w_bits,
        w_asym=args.w_asym,
        w_clip=args.w_clip,
        w_groupsize=args.w_groupsize,
        a_bits=args.a_bits,
        a_asym=args.a_asym,
        a_clip_ratio=args.a_clip_ratio,
        a_groupsize=args.a_groupsize,
        k_bits=args.k_bits,
        k_asym=args.k_asym,
        k_groupsize=args.k_groupsize,
        k_clip_ratio=args.k_clip_ratio,
        v_bits=args.v_bits,
        v_asym=args.v_asym,
        v_groupsize=args.v_groupsize,
        v_clip_ratio=args.v_clip_ratio,
        nsamples=args.nsamples,
        percdamp=args.percdamp,
        act_order=False,
        int8_down_proj=False,
        k_pre_rope=False,
        bsz=1,
    )

    quant_seconds = 0.0
    layer_records = []
    if args.w_bits < 16 and args.method != "fp16":
        t_q = time.monotonic()
        if args.method == "rtn":
            gptq_utils.rtn_fwrd(model, "cuda", q_args_full)
        elif args.method == "gptq":
            gptq_utils.gptq_fwrd(model, trainloader, "cuda", q_args_full)
        elif args.method == "gptq2d":
            assert args.hessian_dir is not None, "--hessian_dir is required for gptq2d"
            _, layer_records = gptq2d_utils.gptq2d_fwrd(
                model,
                trainloader,
                "cuda",
                q_args_full,
                args.hessian_dir,
                seq_update_H=not args.no_seq_update,
                use_triton=True,
            )
        quant_seconds = time.monotonic() - t_q

    configure_act_and_kv(model, q_args_full)

    testenc = torch.load(args.testenc_path, map_location="cpu", weights_only=False)
    test_ids = testenc.input_ids if hasattr(testenc, "input_ids") else testenc
    test_sha = hashlib.sha256(test_ids.numpy().tobytes()).hexdigest()

    t_eval = time.monotonic()
    ppl, mean_kl = evaluate_ppl_and_logits(
        model,
        test_ids,
        "cuda",
        ref_logits_dir=args.ref_logits_dir,
        save_ref_logits=(args.method == "fp16" and not args.rotate),
    )
    eval_seconds = time.monotonic() - t_eval

    if layer_records:
        (outdir / "layer_objectives.json").write_text(json.dumps(layer_records, indent=2), encoding="utf-8")

    summary_obj = {}
    if layer_records:
        r_1d = [r["ratio_1d_over_rtn"] for r in layer_records]
        r_2d = [r["ratio_2d_over_rtn"] for r in layer_records]
        r_2d1d = [r["ratio_2d_over_1d"] for r in layer_records]
        summary_obj = {
            "mean_ratio_1d_over_rtn": sum(r_1d) / len(r_1d),
            "mean_ratio_2d_over_rtn": sum(r_2d) / len(r_2d),
            "mean_ratio_2d_over_1d": sum(r_2d1d) / len(r_2d1d),
            "layers_2d_better_than_1d": sum(1 for x in r_2d1d if x < 1.0),
            "total_layers": len(layer_records),
        }

    zero_shot_summary = None
    if args.run_lm_eval:
        t_zs = time.monotonic()
        zs_res = run_lm_eval(model, args.model_dir, batch_size=args.lm_eval_batch_size)
        zs_sec = time.monotonic() - t_zs
        compact = {}
        accs = []
        for task, vals in zs_res.get("results", {}).items():
            acc = vals.get("acc,none", vals.get("acc_norm,none"))
            compact[task] = {
                "acc_percent": float(acc) * 100.0 if acc is not None else None,
                "stderr_percent": float(vals.get("acc_stderr,none", 0.0)) * 100.0,
            }
            if acc is not None:
                accs.append(float(acc) * 100.0)
        zero_shot_summary = {
            "tasks": compact,
            "mean_accuracy_percent": sum(accs) / len(accs) if accs else None,
            "seconds": zs_sec,
        }
        (outdir / "zero_shot_summary.json").write_text(json.dumps(zero_shot_summary, indent=2), encoding="utf-8")

    metrics = {
        "name": args.name,
        "method": args.method,
        "rotate": args.rotate,
        "w_bits": args.w_bits,
        "a_bits": args.a_bits,
        "k_bits": args.k_bits,
        "v_bits": args.v_bits,
        "w_clip": args.w_clip,
        "percdamp": args.percdamp,
        "seq_update": not args.no_seq_update,
        "hessian_dir": str(args.hessian_dir) if args.hessian_dir else None,
        "wikitext2_ppl": ppl,
        "wikitext2_kl_32seq": mean_kl,
        "quant_seconds": quant_seconds,
        "eval_seconds": eval_seconds,
        "total_seconds": time.monotonic() - t_start,
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / (2**30),
        "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / (2**30),
        "evaluation_token_sha256": test_sha,
        "two_sided_objective_summary": summary_obj,
        "zero_shot": zero_shot_summary,
        "gpu": torch.cuda.get_device_name(0),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[{args.name}] PPL={ppl:.4f} | KL={mean_kl:.5f} | quant={quant_seconds:.1f}s | peakVRAM={metrics['peak_cuda_allocated_gib']:.2f} GiB")


if __name__ == "__main__":
    main()
