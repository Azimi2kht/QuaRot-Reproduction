"""Drop-in GPTQ-2D weight quantization and transformers 5.x compatibility utilities for QuaRot."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "gptq2d") not in sys.path:
    sys.path.insert(0, str(ROOT / "gptq2d"))

import gptq_2d
import gptq_2d_reference as ref
import quantizer_int as qint
import quant_utils


def unpack_tril(vec: torch.Tensor, n: int, device: str | torch.device, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    mat = torch.zeros((n, n), device=device, dtype=dtype)
    idx = torch.tril_indices(n, n, device=device)
    v = vec.to(device=device, dtype=dtype)
    mat[idx[0], idx[1]] = v
    mat[idx[1], idx[0]] = v
    return mat


def compute_damped_ldl_factor(
    gram: torch.Tensor,
    percdamp: float = 0.01,
    *,
    upper: bool = False,
) -> tuple[torch.Tensor, float]:
    """Compute unit triangular feedback factor from Gram matrix G or H in FP64.

    If Cholesky fails at `percdamp`, geometrically increases damping up to 0.5 and logs
    the effective damping used so every fallback is explicit and auditable.
    Returns (factor_fp32, effective_percdamp).
    """
    n = gram.shape[0]
    device = gram.device
    G64 = 0.5 * (gram.double() + gram.double().T)
    diag_idx = torch.arange(n, device=device)
    dead = torch.diag(G64) <= 0
    if torch.any(dead):
        G64[dead, dead] = 1.0

    mean_diag = torch.mean(torch.diag(G64)).clamp(min=1e-12)
    cur_damp = percdamp
    for attempt in range(8):
        M = G64.clone()
        M[diag_idx, diag_idx] += cur_damp * mean_diag
        try:
            factor = ref.ldl_of_inverse(M)
            if upper:
                factor = factor.t()
            if torch.isnan(factor).any() or torch.isinf(factor).any():
                raise RuntimeError("NaN/Inf in LDL factor")
            return factor.float().contiguous(), cur_damp
        except RuntimeError:
            cur_damp = max(cur_damp * 2.5, 1e-4)
    raise RuntimeError(f"LDL factorization failed even after damping={cur_damp}")


def two_sided_objective(R: torch.Tensor, G: torch.Tensor, H: torch.Tensor) -> float:
    """Compute ||A (Z - X) B||_F^2 = tr(G * R * H * R^T) in FP64."""
    R64 = R.double()
    G64 = G.double()
    H64 = H.double()
    # tr(G @ R @ H @ R^T) = sum((G @ R) * (R @ H))
    val = torch.sum((G64 @ R64) * (R64 @ H64))
    return float(val.item())


def patch_quarot_for_transformers5() -> None:
    """Patch QuaRot's eval_utils and gptq_utils in-memory to forward `position_embeddings`
    if running under transformers >= 4.45 / 5.x, without altering upstream files on disk."""
    import eval_utils
    import gptq_utils
    import model_utils
    import utils
    from tqdm import tqdm

    @torch.no_grad()
    def patched_evaluator(model, testenc, dev, args):
        model.eval()
        llama_type = isinstance(model, model_utils.LLAMA_MODEL)
        opt_type = isinstance(model, model_utils.OPT_MODEL)
        if not (llama_type or opt_type):
            raise ValueError(f"Unknown model {args.model}")

        use_cache = model.config.use_cache
        model.config.use_cache = False

        layers = model.model.layers if llama_type else model.model.decoder.layers
        if llama_type:
            model.model.embed_tokens = model.model.embed_tokens.to(dev)
            if hasattr(model.model, "rotary_emb"):
                model.model.rotary_emb = model.model.rotary_emb.to(dev)
        layers[0] = layers[0].to(dev)

        input_ids = testenc.input_ids
        nsamples = input_ids.numel() // model.seqlen
        input_ids = input_ids[:, : nsamples * model.seqlen].view(nsamples, model.seqlen).to(dev)
        batch_size = args.bsz
        batches = [input_ids[i : i + batch_size] for i in range(0, nsamples, batch_size)]
        nbatches = len(batches)

        inps = [None] * nbatches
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
        for i in range(nbatches):
            try:
                model(batches[i])
            except ValueError:
                pass
        layers[0] = layers[0].module
        layers[0] = layers[0].cpu()
        if llama_type:
            model.model.embed_tokens = model.model.embed_tokens.cpu()
        torch.cuda.empty_cache()

        outs = [None] * nbatches
        layer_kwargs = {}
        if cache["attention_mask"] is not None:
            layer_kwargs["attention_mask"] = cache["attention_mask"]
        if cache["position_ids"] is not None:
            layer_kwargs["position_ids"] = cache["position_ids"]
        if cache["cache_position"] is not None:
            layer_kwargs["cache_position"] = cache["cache_position"]
        if cache["position_embeddings"] is not None:
            layer_kwargs["position_embeddings"] = cache["position_embeddings"]
        elif llama_type and hasattr(model.model, "rotary_emb"):
            pos_ids = cache["position_ids"]
            if pos_ids is None:
                pos_ids = torch.arange(model.seqlen, device=dev).unsqueeze(0)
            layer_kwargs["position_embeddings"] = model.model.rotary_emb(inps[0], pos_ids)

        for i in tqdm(range(len(layers)), desc="(Eval) Layers"):
            layer = layers[i].to(dev)
            for j in range(nbatches):
                out = layer(inps[j], **layer_kwargs)
                outs[j] = out[0] if isinstance(out, tuple) else out
            layers[i] = layer.cpu()
            del layer
            torch.cuda.empty_cache()
            inps, outs = outs, inps

        if llama_type and model.model.norm is not None:
            model.model.norm = model.model.norm.to(dev)
        model.lm_head = model.lm_head.to(dev)

        nlls = []
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        for i in range(nbatches):
            hidden_states = inps[i]
            if llama_type and model.model.norm is not None:
                hidden_states = model.model.norm(hidden_states)
            lm_logits = model.lm_head(hidden_states)
            shift_logits = lm_logits[:, :-1, :]
            shift_labels = batches[i][:, 1:]
            loss = loss_fct(shift_logits.permute(0, 2, 1), shift_labels)
            nlls.append(loss.float().mean(dim=1))
        ppl = torch.exp(torch.cat(nlls).mean())
        model.config.use_cache = use_cache
        return ppl.item()

    @torch.no_grad()
    def patched_gptq_fwrd(model, dataloader, dev, args):
        use_cache = model.config.use_cache
        model.config.use_cache = False
        layers = model.model.layers

        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        if hasattr(model.model, "rotary_emb"):
            model.model.rotary_emb = model.model.rotary_emb.to(dev)
        model.model.norm = model.model.norm.to(dev)
        layers[0] = layers[0].to(dev)

        dtype = next(iter(model.parameters())).dtype
        inps = torch.zeros((args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev)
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
        for batch in dataloader:
            try:
                model(batch[0].to(dev))
            except ValueError:
                pass
        layers[0] = layers[0].module
        layers[0] = layers[0].cpu()
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.norm = model.model.norm.cpu()
        torch.cuda.empty_cache()

        outs = torch.zeros_like(inps)
        layer_kwargs = {}
        if cache["attention_mask"] is not None:
            layer_kwargs["attention_mask"] = cache["attention_mask"]
        if cache["position_ids"] is not None:
            layer_kwargs["position_ids"] = cache["position_ids"]
        if cache["cache_position"] is not None:
            layer_kwargs["cache_position"] = cache["cache_position"]
        if cache["position_embeddings"] is not None:
            layer_kwargs["position_embeddings"] = cache["position_embeddings"]
        elif hasattr(model.model, "rotary_emb"):
            pos_ids = cache["position_ids"]
            if pos_ids is None:
                pos_ids = torch.arange(model.seqlen, device=dev).unsqueeze(0)
            layer_kwargs["position_embeddings"] = model.model.rotary_emb(inps[0].unsqueeze(0), pos_ids)

        quantizers = {}
        sequential = [
            ["self_attn.k_proj.module", "self_attn.v_proj.module", "self_attn.q_proj.module"],
            ["self_attn.o_proj.module"],
            ["mlp.up_proj.module", "mlp.gate_proj.module"],
            ["mlp.down_proj.module"],
        ]
        for i in range(len(layers)):
            layer = layers[i].to(dev)
            full = quant_utils.find_qlayers(layer, layers=[torch.nn.Linear])
            for names in sequential:
                subset = {n: full[n] for n in names}
                gptq = {}
                for name in subset:
                    layer_weight_bits = 8 if (args.int8_down_proj and "down_proj" in name) else args.w_bits
                    gptq[name] = gptq_utils.GPTQ(subset[name])
                    gptq[name].quantizer = quant_utils.WeightQuantizer()
                    gptq[name].quantizer.configure(
                        layer_weight_bits, perchannel=True, sym=not args.w_asym, mse=args.w_clip
                    )

                def add_batch(name):
                    def tmp(_, inp, out):
                        gptq[name].add_batch(inp[0].data, out.data)
                    return tmp

                handles = [subset[name].register_forward_hook(add_batch(name)) for name in subset]
                for j in range(args.nsamples):
                    out = layer(inps[j].unsqueeze(0), **layer_kwargs)
                    outs[j] = out[0] if isinstance(out, tuple) else out
                for h in handles:
                    h.remove()

                for name in subset:
                    gptq[name].fasterquant(
                        percdamp=args.percdamp, groupsize=args.w_groupsize, actorder=args.act_order, static_groups=False
                    )
                    quantizers[f"model.layers.{i}.{name}"] = gptq[name].quantizer
                    gptq[name].free()

            for j in range(args.nsamples):
                out = layer(inps[j].unsqueeze(0), **layer_kwargs)
                outs[j] = out[0] if isinstance(out, tuple) else out
            layers[i] = layer.cpu()
            del layer, gptq
            torch.cuda.empty_cache()
            inps, outs = outs, inps

        model.config.use_cache = use_cache
        utils.cleanup_memory(verbos=False)
        return quantizers

    eval_utils.evaluator = patched_evaluator
    gptq_utils.gptq_fwrd = patched_gptq_fwrd


@torch.no_grad()
def gptq2d_fwrd(
    model,
    dataloader,
    dev,
    args,
    hessian_dir: Path,
    *,
    seq_update_H: bool = True,
    use_triton: bool = True,
) -> tuple[dict, list[dict]]:
    """Quantize decoder linear layers using GPTQ-2D with precomputed output Hessians G
    and either sequential input Hessians H (seq_update_H=True) or precomputed H (seq_update_H=False).

    Also computes per-layer two-sided objective ||A (Z - X) B||_F^2 for RTN, 1D-GPTQ, and GPTQ-2D
    under the exact same (G, H) matrices for direct layerwise verification.
    """
    import gptq_utils
    import utils

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    layer_kwargs = {}
    inps = None
    if seq_update_H:
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        if hasattr(model.model, "rotary_emb"):
            model.model.rotary_emb = model.model.rotary_emb.to(dev)
        layers[0] = layers[0].to(dev)
        dtype = next(iter(model.parameters())).dtype
        inps = torch.zeros((args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev)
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
        for batch in dataloader:
            try:
                model(batch[0].to(dev))
            except ValueError:
                pass
        layers[0] = layers[0].module
        layers[0] = layers[0].cpu()
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        torch.cuda.empty_cache()

        outs = torch.zeros_like(inps)
        for k in ["attention_mask", "position_ids", "cache_position", "position_embeddings"]:
            if cache[k] is not None:
                layer_kwargs[k] = cache[k]
        if "position_embeddings" not in layer_kwargs and hasattr(model.model, "rotary_emb"):
            pos_ids = cache["position_ids"]
            if pos_ids is None:
                pos_ids = torch.arange(model.seqlen, device=dev).unsqueeze(0)
            layer_kwargs["position_embeddings"] = model.model.rotary_emb(inps[0].unsqueeze(0), pos_ids)

    quantizers = {}
    layer_records = []
    sequential = [
        ["self_attn.k_proj.module", "self_attn.v_proj.module", "self_attn.q_proj.module"],
        ["self_attn.o_proj.module"],
        ["mlp.up_proj.module", "mlp.gate_proj.module"],
        ["mlp.down_proj.module"],
    ]

    for i in range(len(layers)):
        layer = layers[i].to(dev)
        full = quant_utils.find_qlayers(layer, layers=[torch.nn.Linear])
        for names in sequential:
            subset = {n: full[n] for n in names}

            # Optional sequential input Hessian collection
            H_seq = {}
            if seq_update_H:
                cnt_seq = {n: 0 for n in subset}
                for n, mod in subset.items():
                    H_seq[n] = torch.zeros((mod.weight.shape[1], mod.weight.shape[1]), device=dev, dtype=torch.float32)

                def make_hook(name):
                    def tmp(_, inp, out):
                        x = inp[0].detach()
                        if x.dim() == 2:
                            x = x.unsqueeze(0)
                        b = x.shape[0]
                        x2d = x.reshape(-1, x.shape[-1]).float()
                        H_seq[name].mul_(cnt_seq[name] / (cnt_seq[name] + b))
                        cnt_seq[name] += b
                        scale_f = (2.0 / cnt_seq[name]) ** 0.5
                        x2d_s = x2d * scale_f
                        H_seq[name].add_(x2d_s.T @ x2d_s)
                    return tmp

                handles = [subset[n].register_forward_hook(make_hook(n)) for n in subset]
                for j in range(args.nsamples):
                    out = layer(inps[j].unsqueeze(0), **layer_kwargs)
                    outs[j] = out[0] if isinstance(out, tuple) else out
                for h in handles:
                    h.remove()

            for name, mod in subset.items():
                norm_sub = name[:-7] if name.endswith(".module") else name
                full_lname = f"model.layers.{i}.{norm_sub}"
                h_path = hessian_dir / f"{full_lname}.pt"
                h_data = torch.load(h_path, map_location="cpu", weights_only=False)
                m_dim, n_dim = mod.weight.shape
                assert m_dim == h_data["m"] and n_dim == h_data["n"]

                G = unpack_tril(h_data["G_tril"], m_dim, dev, dtype=torch.float32)
                if seq_update_H:
                    H = H_seq[name]
                else:
                    H = unpack_tril(h_data["H_tril"], n_dim, dev, dtype=torch.float32)

                layer_weight_bits = 8 if (args.int8_down_proj and "down_proj" in name) else args.w_bits
                wq = quant_utils.WeightQuantizer()
                wq.configure(layer_weight_bits, perchannel=True, sym=not args.w_asym, mse=args.w_clip)
                W_orig = mod.weight.data.float().clone()
                wq.find_params(W_orig)

                # RTN baseline on same grid
                W_rtn = wq.quantize(W_orig)

                # 1D GPTQ diagnostic on same H (for fair layerwise two-sided objective comparison)
                tmp_lin = torch.nn.Linear(n_dim, m_dim, bias=False, device=dev, dtype=torch.float16)
                tmp_lin.weight.data.copy_(mod.weight.data)
                g1d = gptq_utils.GPTQ(tmp_lin)
                g1d.H = H.clone()
                g1d.quantizer = wq
                g1d.fasterquant(percdamp=args.percdamp, groupsize=-1, actorder=False, static_groups=False)
                W_1d = tmp_lin.weight.data.float().clone()
                del tmp_lin, g1d

                # Compute L from G and U from H in FP64
                L_fp32, damp_G = compute_damped_ldl_factor(G, percdamp=args.percdamp, upper=False)
                U_fp32, damp_H = compute_damped_ldl_factor(H, percdamp=args.percdamp, upper=True)

                scale_mat = wq.scale.reshape(m_dim, 1).expand(m_dim, n_dim).contiguous().float()
                zero_mat = wq.zero.reshape(m_dim, 1).expand(m_dim, n_dim).contiguous().float()
                if wq.sym:
                    qmin = -int(wq.maxq.item()) - 1
                    qmax = int(wq.maxq.item())
                else:
                    qmin = 0
                    qmax = int(wq.maxq.item())

                t_q0 = time.perf_counter()
                if use_triton and W_orig.is_cuda:
                    def q_fn(y_flat, sl, *, out):
                        qint.affine_quantizer_torch(y_flat, sl, scale_mat, zero_mat, out=out, qmin=qmin, qmax=qmax)

                    W_2d = gptq_2d.gptq_2d(
                        W_orig, L_fp32, U_fp32, quantizer=q_fn, inner_block_size=32, outer_block_size=512
                    )
                else:
                    def q_fn_torch(y_flat, sl, *, out):
                        qint.affine_quantizer_torch(y_flat, sl, scale_mat, zero_mat, out=out, qmin=qmin, qmax=qmax)

                    W_2d = gptq_2d.gptq_2d_torch(W_orig, L_fp32, U_fp32, quantizer=q_fn_torch)
                q_time = time.perf_counter() - t_q0

                # Evaluate two-sided loss under (G, H)
                loss_rtn = two_sided_objective(W_rtn - W_orig, G, H)
                loss_1d = two_sided_objective(W_1d - W_orig, G, H)
                loss_2d = two_sided_objective(W_2d - W_orig, G, H)

                layer_records.append(
                    {
                        "layer": full_lname,
                        "shape": [m_dim, n_dim],
                        "bits": layer_weight_bits,
                        "damp_G": damp_G,
                        "damp_H": damp_H,
                        "loss_rtn": loss_rtn,
                        "loss_gptq1d": loss_1d,
                        "loss_gptq2d": loss_2d,
                        "ratio_1d_over_rtn": loss_1d / max(loss_rtn, 1e-30),
                        "ratio_2d_over_rtn": loss_2d / max(loss_rtn, 1e-30),
                        "ratio_2d_over_1d": loss_2d / max(loss_1d, 1e-30),
                        "quant_seconds": q_time,
                    }
                )

                mod.weight.data = W_2d.to(mod.weight.data.dtype)
                quantizers[full_lname] = wq
                del G, H, L_fp32, U_fp32, W_orig, W_rtn, W_1d, W_2d

        if seq_update_H:
            for j in range(args.nsamples):
                out = layer(inps[j].unsqueeze(0), **layer_kwargs)
                outs[j] = out[0] if isinstance(out, tuple) else out
            inps, outs = outs, inps

        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()

    model.config.use_cache = use_cache
    utils.cleanup_memory(verbos=False)
    return quantizers, layer_records
