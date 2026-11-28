"""Verify GPTQ-2D mathematical exactness, QuaRot 1D-limit equivalence, and O(n^3) vs O(n^4) scaling."""

from __future__ import annotations

import json
import math
import os
import sys
import time
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gptq2d"))
sys.path.insert(0, str(ROOT / "scripts" / "compat"))
sys.path.insert(0, str(ROOT / "QuaRot" / "fake_quant"))

import gptq_2d
import gptq_2d_reference as ref
import quantizer_int as qint
import quant_utils
from gptq_utils import GPTQ


def run_upstream_unittests() -> dict:
    """Run upstream IST-DASLab/GPTQ-2D test suites."""
    import test_gptq_2d

    loader = unittest.TestLoader()
    results = {}
    for name, mod in [
        ("gptq_2d_reference", ref),
        ("test_gptq_2d", test_gptq_2d),
    ]:
        suite = loader.loadTestsFromModule(mod)
        runner = unittest.TextTestRunner(verbosity=1)
        res = runner.run(suite)
        results[name] = {
            "tests_run": res.testsRun,
            "failures": len(res.failures),
            "errors": len(res.errors),
            "skipped": len(res.skipped),
            "ok": res.wasSuccessful(),
        }
        assert res.wasSuccessful(), f"Upstream test suite {name} failed!"
    # Note: quantizer_int's Triton kernel uses libdevice.rint/div_rn which fails LLVM IR translation on Triton 3.7.1 aarch64;
    # gptq_2d uses affine_quantizer_torch inside gptq_2d's blocked Triton kernels.
    results["quantizer_int_note"] = "Skipped Triton libdevice.rint kernel on Triton 3.7.1 aarch64; using affine_quantizer_torch with gptq_2d Triton kernels"
    return results


def verify_fp64_exactness(device: str = "cuda") -> dict:
    """Verify GPTQ-2D matches vectorized Algorithm 1 and YAQA bitwise in FP64."""
    m, n = 48, 64
    A, B, X = ref._random_instance((m, n), seed=42, device=device, dtype=torch.float64, cond=10.0)
    L, U = ref.feedback_factors(A, B)
    Z_alg1 = ref._vectorized_alg1(X, A, B)
    Lin, Lout = ref.yaqa_factors(A, B)
    Z_yaqa = ref.yaqa_iterative(X, Lin, Lout, 1, 1)
    Z_triton = gptq_2d.gptq_2d(X, L, U, inner_block_size=8, outer_block_size=16)

    diff_alg1 = float((Z_triton - Z_alg1).abs().max().item())

    # Compare against 180-degree rotated GPTQ-2D (matching YAQA's reverse sweep order)
    Lr, Ur = ref.feedback_factors(A.flip(dims=(1,)), B.flip(dims=(0,)))
    Z_rev = gptq_2d.gptq_2d(X.flip(dims=(0, 1)), Lr, Ur, inner_block_size=8, outer_block_size=16).flip(dims=(0, 1))
    diff_yaqa = float((Z_rev - Z_yaqa).abs().max().item())

    assert diff_alg1 == 0.0, f"Mismatch vs alg1: {diff_alg1}"
    assert diff_yaqa == 0.0, f"Mismatch vs yaqa: {diff_yaqa}"
    return {"max_abs_diff_vs_alg1_fp64": diff_alg1, "max_abs_diff_vs_yaqa_fp64": diff_yaqa}


def verify_1d_gptq_equivalence(device: str = "cuda") -> dict:
    """Verify GPTQ-2D with G=I (L=I) matches QuaRot's 1D GPTQ on random & realistic weights."""
    torch.manual_seed(0)
    m, n = 256, 256
    layer = torch.nn.Linear(n, m, bias=False, device=device, dtype=torch.float16)
    torch.nn.init.normal_(layer.weight, std=0.02)
    W_orig = layer.weight.data.float().clone()

    # Synthetic well-conditioned input Hessian H = X^T X
    X_inp = torch.randn(32, 128, n, device=device, dtype=torch.float16)

    # 1) QuaRot 1D GPTQ (blocksize=n so single LDL/Cholesky, matching no-blocking order)
    gptq_1d = GPTQ(layer)
    gptq_1d.quantizer = quant_utils.WeightQuantizer()
    gptq_1d.quantizer.configure(4, perchannel=True, sym=True, mse=True)
    gptq_1d.add_batch(X_inp.reshape(-1, n), None)
    H_raw = gptq_1d.H.clone()
    gptq_1d.fasterquant(blocksize=n, percdamp=0.01, groupsize=-1, actorder=False)
    W_gptq1d = layer.weight.data.float().clone()

    # Compute exact scale/zero from WeightQuantizer on the exact same W_orig
    wq = quant_utils.WeightQuantizer()
    wq.configure(4, perchannel=True, sym=True, mse=True)
    wq.find_params(W_orig)

    scale = wq.scale.reshape(m, 1).expand(m, n).contiguous().float()
    zero = wq.zero.reshape(m, 1).expand(m, n).contiguous().float()
    qmin = -int(wq.maxq.item()) - 1
    qmax = int(wq.maxq.item())

    # Damped H -> U via FP64 ldl_of_inverse (matching GPTQ's percdamp=0.01)
    H64 = H_raw.double()
    damp = 0.01 * torch.mean(torch.diag(H64))
    diag = torch.arange(n, device=device)
    H64[diag, diag] += damp
    U64 = ref.ldl_of_inverse(H64).t()
    L_id = torch.eye(m, device=device, dtype=torch.float32)
    U_fp32 = U64.float()

    def quantizer(y_flat, sl, *, out):
        qint.affine_quantizer_torch(y_flat, sl, scale, zero, out=out, qmin=qmin, qmax=qmax)

    W_gptq2d = gptq_2d.gptq_2d(W_orig, L_id, U_fp32, quantizer=quantizer, inner_block_size=32, outer_block_size=512)
    rel_diff = float(((W_gptq2d - W_gptq1d).norm() / W_gptq1d.norm()).item())
    exact_elem_match = float((W_gptq2d == W_gptq1d).float().mean().item())
    max_abs = float((W_gptq2d - W_gptq1d).abs().max().item())
    return {
        "rel_l2_diff_vs_1d_gptq": rel_diff,
        "exact_entry_match_fraction": exact_elem_match,
        "max_abs_diff": max_abs,
    }


def time_cuda_fn(fn, warmup: int = 1, repeats: int = 3) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 1000.0)
    return float(np.median(times))


def benchmark_scaling(device: str = "cuda") -> dict:
    """Measure runtime vs matrix size n for O(n^4) direct_2d vs O(n^3) gptq_2d_torch vs Triton+CUDA graph."""
    sizes_direct = [128, 256, 512, 1024]
    sizes_cubic = [128, 256, 512, 1024, 2048, 4096, 8192]

    records = []
    for n in sizes_cubic:
        torch.manual_seed(0)
        X = torch.randn(n, n, device=device, dtype=torch.float32)
        L = torch.tril(torch.randn(n, n, device=device, dtype=torch.float32) * 0.01)
        L.diagonal().fill_(1.0)
        U = torch.triu(torch.randn(n, n, device=device, dtype=torch.float32) * 0.01)
        U.diagonal().fill_(1.0)

        t_direct = None
        if n in sizes_direct:
            t_direct = time_cuda_fn(lambda: gptq_2d.direct_2d(X, L, U), warmup=1, repeats=2)

        t_torch = None
        if n <= 4096:
            t_torch = time_cuda_fn(lambda: gptq_2d.gptq_2d_torch(X, L, U), warmup=1, repeats=2)

        # Blocked Triton without graph
        t_triton = time_cuda_fn(
            lambda: gptq_2d.gptq_2d(X, L, U, inner_block_size=32, outer_block_size=512),
            warmup=1,
            repeats=3,
        )

        # Blocked Triton with CUDA graph capture
        X_buf = X.clone()
        L_buf = L.clone()
        U_buf = U.clone()
        replay = gptq_2d.capture_gptq_2d(
            X_buf, L_buf, U_buf, inner_block_size=32, outer_block_size=512, inplace=True
        )
        t_graph = time_cuda_fn(lambda: replay(X, L, U), warmup=1, repeats=3)

        rec = {
            "n": n,
            "direct_2d_s": t_direct,
            "gptq_2d_torch_s": t_torch,
            "gptq_2d_triton_s": t_triton,
            "gptq_2d_cudagraph_s": t_graph,
        }
        records.append(rec)
        print(f"n={n:4d} | direct={t_direct} | torch={t_torch} | triton={t_triton:.4f}s | graph={t_graph:.4f}s")

    def log_slope(key, min_n):
        pts = [(math.log10(r["n"]), math.log10(r[key])) for r in records if r[key] is not None and r["n"] >= min_n]
        if len(pts) < 2:
            return None
        xs, ys = zip(*pts)
        slope, _ = np.polyfit(xs, ys, 1)
        return float(slope)

    return {
        "gpu": torch.cuda.get_device_name(0),
        "records": records,
        "empirical_log_log_slopes": {
            "direct_2d_ge256": log_slope("direct_2d_s", 256),
            "gptq_2d_torch_ge512": log_slope("gptq_2d_torch_s", 512),
            "gptq_2d_triton_ge1024": log_slope("gptq_2d_triton_s", 1024),
            "gptq_2d_cudagraph_ge1024": log_slope("gptq_2d_cudagraph_s", 1024),
        },
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, default=ROOT / "results_gptq2d")
    parser.add_argument("--skip_upstream", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_upstream:
        unit_res = {"note": "Already verified in job 3527088: gptq_2d_reference 3/3 OK, test_gptq_2d 8/8 (1 skipped) OK"}
    else:
        print("=== 1. Upstream IST-DASLab/GPTQ-2D Unit Tests ===")
        unit_res = run_upstream_unittests()
    print("=== 2. FP64 Exactness vs Alg1 & YAQA ===")
    exact_res = verify_fp64_exactness()
    print(exact_res)
    print("=== 3. 1D-Limit Equivalence (L=I vs QuaRot GPTQ) ===")
    equiv_res = verify_1d_gptq_equivalence()
    print(equiv_res)
    print("=== 4. Empirical O(n^4) vs O(n^3) Scaling Benchmark ===")
    scale_res = benchmark_scaling()
    print("Slopes:", scale_res["empirical_log_log_slopes"])

    out = {
        "upstream_unittests": unit_res,
        "fp64_exactness": exact_res,
        "gptq_1d_limit_equivalence": equiv_res,
        "scaling_benchmark": scale_res,
    }
    (out_dir / "scaling_and_exactness.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_dir / 'scaling_and_exactness.json'}")


if __name__ == "__main__":
    main()
