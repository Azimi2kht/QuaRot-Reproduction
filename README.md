# QuaRot seminar reproduction (+ GPTQ-2D extension)

One model: **SmolLM2-1.7B base**, on RTX 4080 16 GB (seminar baseline on `main`) and CSC Roihu NVIDIA GH200 120 GB (`feat/gptq2d-extension`). See [REPORT.md](REPORT.md) for the seminar baseline, and the [GPTQ-2D extension](#gptq-2d-extension-featgptq2d-extension) section below for the two-sided adaptive rounding experiments.

## Measured results

We evaluated **SmolLM2-1.7B base on an RTX 4080 (16 GB)**. This reproduces the QuaRot method on a smaller model; the scores are not a replication of the paper's Llama results. W4A4KV4 denotes 4-bit weights, activations, keys and values, evaluated through floating-point quantization simulation.

### WikiText-2 perplexity

Full test evaluation uses 148 complete sequences of 2,048 tokens. Lower perplexity is better.

| Configuration | Perplexity ↓ |
|---|---:|
| FP16 baseline | 8.1103 |
| Rotation only (FP16) | 8.1113 |
| Unrotated W4A4KV4 control | 135,309,056.0000 |
| QuaRot W4A4KV4 | 11.3301 |

Rotation alone leaves perplexity nearly unchanged. QuaRot prevents the catastrophic collapse of the unrotated 4-bit control, but its perplexity remains **39.70% above FP16**.

![FP16 and QuaRot perplexity comparison](figures/perplexity_quality_gap.png)

### Full six-task zero-shot accuracy

All **21,848 evaluation examples** were scored with zero few-shot examples. Values are percentages; the mean is the unweighted arithmetic mean across tasks. `acc_norm` is length-normalized accuracy, following the upstream evaluation convention.

| Task | Examples | Metric | FP16 (%) ↑ | QuaRot (%) ↑ | Change (pp) |
|---|---:|---|---:|---:|---:|
| PIQA | 1,838 | acc_norm | 77.64 | 71.98 | -5.66 |
| WinoGrande | 1,267 | acc | 66.06 | 57.14 | -8.92 |
| HellaSwag | 10,042 | acc_norm | 71.42 | 62.69 | -8.73 |
| ARC-Easy | 2,376 | acc_norm | 73.48 | 65.32 | -8.16 |
| ARC-Challenge | 1,172 | acc_norm | 47.53 | 38.65 | -8.87 |
| LAMBADA OpenAI | 5,153 | acc | 67.59 | 52.78 | -14.81 |
| **Mean** | — | — | **67.29** | **58.09** | **-9.19** |

QuaRot retains **86.34%** of FP16 mean accuracy.

![Full six-task accuracy comparison](figures/zero_shot_accuracy.png)

### Effect on activation outliers

A controlled comparison on the same normalized activation tensor (256 token positions at the tenth block's FFN input) isolates the geometric effect of rotation:

| Measure | Before rotation | After rotation |
|---|---:|---:|
| Maximum magnitude / RMS ↓ | 44.91 | 4.36 |
| Normalized INT4 reconstruction MSE ↓ | 0.310818 | 0.015851 |
| Signal-to-quantization-noise ratio ↑ | 5.07 dB | 18.00 dB |

The local reconstruction error falls by **19.6×**. This single-layer measurement explains the reduction in outliers; end-to-end quality is measured separately above.

![Activation magnitude envelopes](figures/activation_envelopes.png)

These results cover one model and one calibration/rotation seed. Packed INT4 inference throughput and memory savings were not measured. See the [full report](REPORT.md) and [machine-readable summary](figures/summary.json) for methodology and limitations.

## Repository contents and setup

Git includes the Markdown report, figures, scripts, dependency lock, compact measured results and validation records. Model weights, datasets, tensor dumps, raw per-example benchmark outputs, logs and the local environment are excluded. These files remain on the original machine. The compact six-task scores and split counts are retained in `references/full-task-validation.json` and `figures/summary.json`.

Fetch the pinned upstream code and apply the compatibility changes before running:

```bash
git clone https://github.com/spcl/QuaRot.git QuaRot
git -C QuaRot checkout 5008669b08c1f11f9b64d52d16fddd47ca754c5a
git -C QuaRot apply ../references/upstream-changes.patch
python3.10 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-lock.txt
```

The lock targets Linux, Python 3.10 and the recorded CUDA/PyTorch environment; its native Hadamard wheel is platform specific. Download the model below and prefetch task datasets with `.venv/bin/python scripts/prefetch_tasks.py` before the offline zero-shot script. Regenerating every plot requires the excluded local activation tensors and raw benchmark dumps, produced by the experiments. Published plots and compact measurements can be viewed without those artifacts.

## Run

The dedicated environment is `.venv` (Python 3.10). Exact resolved dependencies are in `requirements-lock.txt`; upstream code is in `QuaRot/`. Run commands from this directory.

```bash
bash scripts/run_suite.sh
bash scripts/run_zero_shot.sh
.venv/bin/python scripts/plot_results.py
```

The suite skips configurations with existing `metrics.json`. To intentionally rerun a configuration, move its result directory first. Zero-shot runs require the checkpoint saved by the QuaRot perplexity run. They use all examples in the six benchmark evaluation splits. The harness selects batch sizes automatically under a GPU memory limit; both configurations use SDPA attention and zero few-shot examples.

Model source: `HuggingFaceTB/SmolLM2-1.7B` at revision `effd688a12921b4cc83e3312b6feb579f70f9c71`. Download with `hf download` and `--local-dir models/SmolLM2-1.7B`. Use the same revision when reproducing.

## Outputs

- `results/<configuration>/metrics.json`: measured perplexity, timing, GPU allocation, configuration.
- `results/<configuration>/zero_shot.json`: full harness output, including task definitions, scores and per-example results.
- `results/<configuration>/ffn_input.pt`: first 256 token positions, tenth decoder block, FFN input before activation quantization.
- `results/rotation_only/rotation_matrix.pt`: actual global rotation for the paired geometric test.
- `data/`: tokenized WikiText-2 calibration/evaluation inputs from quantization runs, with hashes in their metrics.
- `figures/`: plots and quantitative `summary.json` generated from available completed runs.
- `logs/`: process output. `logs/suite.log` records run transitions.

## Interpretation

These are floating-point simulations of quantization. Perplexity/GPTQ used the exact PyTorch FWHT fallback. The final QuaRot task run uses the official prebuilt fast Hadamard CUDA kernel, validated bitwise against the reference at this model’s dimensions. Set HADAMARD_BACKEND=reference or native to select the backend. Do not present its runtime or floating-point tensor storage as real INT4 inference speed or memory savings. KV quantization is emulated on attention tensors; no packed cache deployment is benchmarked.

The RMSNorm scales are fused into adjacent weights for rotation. Hook plots therefore include this equivalent reparameterization. `isolated_rotation` in `figures/summary.json` quantizes the same normalized tensor before and after the saved orthogonal transform to isolate the geometric effect.

SmolLM2 ties embeddings to the output head. The loader makes an identical copy before independently transforming the two matrices. Quantization settings otherwise follow the paper, adapting KV group size from 128 to this model's 64-element attention heads. Differences from upstream are retained in `references/upstream-changes.patch`.

## GPTQ-2D extension (`feat/gptq2d-extension`)

This branch extends our seminar QuaRot reproduction on `HuggingFaceTB/SmolLM2-1.7B` (`effd688a12921b4cc83e3312b6feb579f70f9c71`) by replacing 1D **GPTQ** with **GPTQ-2D** (`arXiv:2607.27042`, vendored in `gptq2d/` from `IST-DASLab/GPTQ-2D` commit `aa1b428`). Instead of minimizing only the input-side objective $\lVert(Z - X)B\rVert_F^2$, GPTQ-2D minimizes the two-sided Kronecker loss $\lVert A(Z - X)B\rVert_F^2 = \mathrm{tr}(G(Z-X)H(Z-X)^\top)$ in cubic time $O(mn\max(m, n))$ using two-sided Hessians $(G, H)$ collected directly in the QuaRot-rotated basis (either sampled-logit **K-FAC** over 262,016 tokens or **YAQA Sketch B** over 128 sequences). `main` (`149bda3`) is left untouched.

> **Bottom line:** Replacing QuaRot's 1D GPTQ with GPTQ-2D (K-FAC) on `SmolLM2-1.7B` cuts layer-level rounding error on all `168/168` layers (~41%–42% lower) at ~1.5×–1.7× quantization time, but produces only tiny, mixed end-to-end gains on standard per-channel 4-bit/3-bit quantization:
>
> - **Where 2D helps:** Full 4-bit `W4A4KV4` WikiText-2 perplexity (`11.26` vs. `11.27`), next-token KL (`0.321` vs. `0.324`), and LAMBADA next-word prediction (`+1.38 pp` at `W4A4KV4`, `+2.83 pp` at `W3A16`).
> - **Where 1D still edges ahead:** 6-task zero-shot mean accuracy (`55.88%` vs. `55.32%` at `W4A4KV4`; `58.68%` vs. `58.53%` at `W3A16`).
> - **Two key scientific takeaways:**
>   1. QuaRot's Hadamard rotation already does most of the work at 4-bit on 1.7B (leaving very little headroom for 2D rounding over 1D GPTQ, unlike 2-bit quantization).
>   2. Rotation is mandatory for GPTQ-2D: without Hadamard rotation, GPTQ-2D collapses (`32,825` PPL vs. `22.84` for 1D) because ill-conditioned outliers cause two-sided error feedback to cascade into clipping saturation. Also, with 128 calibration sequences, K-FAC generalizes better than Sketch B.

### Verification and GH200 scaling

Executed on CSC Roihu (`NVIDIA GH200 120GB`, PyTorch `2.13.0+cu130`, Triton `3.7.1`, Transformers `5.16.1`, `lm-eval 0.4.7`):

- Upstream `gptq_2d_reference` (`3/3`) and `test_gptq_2d` (`8/8`, 1 skipped) passed.
- FP64 max-diff vs. vectorized Algorithm 1 and YAQA is `0.0`; 1D-limit equivalence ($L=I$) vs. QuaRot 1D GPTQ on `256x256` is `2.05e-4` relative $L_2$.
- An `8192x8192` blocked-Triton sweep runs in `1.100 s` (`141.4 ms` with CUDA graphs); end-to-end 168-layer `SmolLM2-1.7B` quantization takes `~408-458 s` vs. `~263 s` for 1D GPTQ (`1.6-1.7x`).

### Measured results (`SmolLM2-1.7B`)

All perplexity and KL runs use 148 complete WikiText-2 test sequences (2,048 tokens). Six-task zero-shot evaluation uses uniform `acc,none` across PIQA, WinoGrande, HellaSwag, ARC-Easy, ARC-Challenge, and LAMBADA OpenAI (note: the seminar table above used `acc_norm` on four tasks, giving `67.29%` FP16 vs. `64.49%` here).

| Configuration | Precision | Method | WikiText-2 PPL ↓ | Next-Token KL ↓ | 6-Task Mean (`acc,none`) ↑ | 2D/1D Layer Loss (Won) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `baseline` | W16A16KV16 | FP16 | 8.1103 | 0.00000 | 64.49% | — |
| `quarot_gptq_w4a16` | W4A16KV16 | 1D GPTQ | 8.5208 | 0.05195 | — | 1.000 |
| `quarot_gptq2d_kfac_w4a16` | W4A16KV16 | GPTQ-2D (K-FAC) | 8.6034 | 0.05739 | — | 0.581 (`168/168`) |
| `quarot_gptq2d_sketchb_w4a16` | W4A16KV16 | GPTQ-2D (Sketch B) | 8.6609 | 0.06634 | — | 0.318 (`168/168`) |
| `quarot_gptq_w3a16` | W3A16KV16 | 1D GPTQ | 9.9649 | 0.20094 | 58.68% | 1.000 |
| `quarot_gptq2d_kfac_w3a16` | W3A16KV16 | GPTQ-2D (K-FAC) | 10.0059 | 0.20088 | 58.53% | 0.589 (`168/168`) |
| `quarot_gptq2d_sketchb_w3a16` | W3A16KV16 | GPTQ-2D (Sketch B) | 10.4042 | 0.24113 | 57.59% | 0.328 (`168/168`) |
| `quarot_gptq_w4a4kv4` | W4A4KV4 | 1D GPTQ | 11.2695 | 0.32439 | 55.88% | 1.000 |
| `quarot_gptq2d_kfac_w4a4kv4` | W4A4KV4 | GPTQ-2D (K-FAC) | **11.2556** | **0.32073** | 55.32% | 0.581 (`168/168`) |
| `quarot_gptq2d_sketchb_w4a4kv4` | W4A4KV4 | GPTQ-2D (Sketch B) | 11.3820 | 0.33655 | 55.41% | 0.318 (`168/168`) |
| `unrot_gptq_w4a16` | W4A16 (Unrot) | 1D GPTQ | 22.8449 | 0.96240 | — | 1.000 |
| `unrot_gptq2d_kfac_w4a16` | W4A16 (Unrot) | GPTQ-2D (K-FAC) | 32,825.47 | 8.11819 | — | 0.569 (`168/168`) |

Key takeaways: GPTQ-2D (K-FAC) lowers layerwise two-sided loss on all 168 layers and beats 1D GPTQ on full 4-bit `W4A4KV4` perplexity (`11.2556` vs. `11.2695`) and KL divergence (`0.32073` vs. `0.32439`), as well as `lambada_openai` (`+1.38 pp` at `W4A4KV4`, `+2.83 pp` at `W3A16`). Without Hadamard rotation (`unrot_kfac`), severe Hessian ill-conditioning (`h_min = 5.26e-11` vs. `2.24e-4` rotated) causes bidirectional error feedback to saturate fixed `[-8, 7]` INT4 clipping.

### Direct comparison: QuaRot (1D GPTQ) vs. QuaRot + GPTQ-2D (K-FAC)

In plain terms, adding GPTQ-2D (K-FAC) on top of QuaRot slightly improves next-token prediction under full 4-bit `W4A4KV4` (`-0.0139` PPL, `-0.00366` KL, `+1.38 pp` on LAMBADA) while staying nearly tied on the 6-task zero-shot average (`-0.56 pp` at `W4A4KV4`, `-0.15 pp` at `W3A16`), at `1.6-1.7x` the quantization runtime.

![Direct QuaRot vs. GPTQ-2D Comparison](results_gptq2d/figures/quarot_vs_gptq2d_direct_comparison.png)

| Metric / Task | FP16 | QuaRot 1D (W4A4KV4) | GPTQ-2D (W4A4KV4) | Δ (2D − 1D) | QuaRot 1D (W3A16) | GPTQ-2D (W3A16) | Δ (2D − 1D) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| WikiText-2 PPL ↓ | 8.1103 | 11.2695 | **11.2556** | **-0.0139** | **9.9649** | 10.0059 | +0.0410 |
| Next-Token KL ↓ | 0.00000 | 0.32439 | **0.32073** | **-0.00366** | 0.20094 | **0.20088** | **-0.00006** |
| PIQA (`acc`) ↑ | 77.04% | **73.67%** | 71.38% | -2.29 pp | **72.80%** | 72.31% | -0.49 pp |
| WinoGrande (`acc`) ↑ | 66.46% | **55.41%** | 55.25% | -0.16 pp | **61.64%** | 60.14% | -1.50 pp |
| HellaSwag (`acc`) ↑ | 53.45% | **47.15%** | 46.82% | -0.33 pp | **47.58%** | 47.40% | -0.18 pp |
| ARC-Easy (`acc`) ↑ | 77.82% | **69.82%** | 68.98% | -0.84 pp | **72.73%** | 71.34% | -1.39 pp |
| ARC-Challenge (`acc`) ↑ | 44.54% | **36.86%** | 35.75% | -1.11 pp | **37.12%** | 36.95% | -0.17 pp |
| LAMBADA OpenAI (`acc`) ↑ | 67.63% | 52.38% | **53.76%** | **+1.38 pp** | 60.20% | **63.03%** | **+2.83 pp** |
| **6-Task Mean (`acc`)** ↑ | **64.49%** | **55.88%** | 55.32% | -0.56 pp | **58.68%** | 58.53% | -0.15 pp |

Generated figures live in `results_gptq2d/figures/`:
- [quarot_vs_gptq2d_direct_comparison.png](results_gptq2d/figures/quarot_vs_gptq2d_direct_comparison.png)
- [gptq2d_scaling_cubic_vs_quartic.png](results_gptq2d/figures/gptq2d_scaling_cubic_vs_quartic.png)
- [gptq2d_layerwise_two_sided_loss.png](results_gptq2d/figures/gptq2d_layerwise_two_sided_loss.png)
- [gptq2d_ppl_kl_comparison.png](results_gptq2d/figures/gptq2d_ppl_kl_comparison.png)
- [gptq2d_zero_shot_comparison.png](results_gptq2d/figures/gptq2d_zero_shot_comparison.png)

### Running the GPTQ-2D extension

The new scripts live in `scripts/` and compact JSON outputs + plots are committed under `results_gptq2d/`:

```bash
# Quick verification & GH200 scaling benchmark (CSC Roihu)
sbatch scripts/roihu_smoke.sbatch

# Full pipeline: Hessian collection (rot_kfac, rot_sketchb, unrot_kfac) + 14 quant/eval runs + 6-task lm-eval
sbatch scripts/roihu_full.sbatch

# Regenerate plots from results_gptq2d JSON files
python scripts/plot_gptq2d_results.py
```

Key files added on `feat/gptq2d-extension`: `gptq2d/` (vendored solver), `scripts/benchmark_gptq2d_scaling.py`, `scripts/collect_hessians_2d.py`, `scripts/gptq2d_utils.py`, `scripts/run_gptq2d_suite.py`, `scripts/plot_gptq2d_results.py`, `scripts/roihu_smoke.sbatch`, and `scripts/roihu_full.sbatch`.

