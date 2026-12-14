# AdaZ-Sampling: Adaptive Curvature-Aware Zigzag & Step-Skipping Acceleration

A modular, zero-training inference framework built on Hugging Face `diffusers` for accelerating high-fidelity, anti-hallucination text-to-image generation across **Rectified Flow (SD3.5-Medium / SD3.5-Large)** and **Diffusion / DDIM (SDXL)** backbones.

---

## Motivation & Method Overview

Standard Classifier-Free Guidance (CFG) relies solely on instantaneous local gradients and frequently produces compositional hallucinations (missing objects, attribute leakage, structural distortions). **Z-Sampling** (ICLR 2025) introduces explicit forward-backward zigzag self-reflection to probe data-manifold curvature, but inflates NFE by **2.0×–3.0×**. **$Z^2$-Sampling** (ACM MM 2026) approximates zigzag trajectories via a Temporal Semantic Surrogate at `1.0×` standard compute, yet remains static across all steps and prompts without accelerating below standard sampling.

**AdaZ-Sampling** unifies three zero-extra-NFE online trajectory signals—**guidance curvature** $C_i = \|g_i - g_{i-1}\|_2 / \|g_i\|_2$, **velocity smoothness** $S_i = \|v_i - v_{i-1}\|_2 / \|v_i\|_2$, and **relative guidance energy** $E_i = \|g_i\|_2 / \|v_c\|_2$—to dynamically route every denoising step inside a single outer sampling loop:

1. **M1 — Curvature-Gated Hybrid Reflection**: Triggers exact explicit Zigzag reflection (`5 NFE`) *only* at rare early semantic-bifurcation spikes ($C_i > \tau_{\text{exact}}$); applies a calibrated zero-cost $Z^2$ Temporal Semantic Surrogate (`2 NFE`, $\eta = 0.25$) on normal steps.
2. **M2 — Adaptive Unconditional Branch Pruning (`2 -> 1 NFE`)**: Dynamically drops the unconditional forward pass in late low-curvature / low-energy steps while smoothly decaying cached guidance via $v_{\text{eff}} = v_c + (\gamma_1 - 1) \cdot \alpha g_{\text{cache}}$.
3. **M3 — Stability-Guided Step Skipping & Forecasting (`2 -> 0 NFE`)**: Skips full model evaluations on locally smooth ODE segments ($S_i < \tau_{\text{skip}}$) using outer-loop finite-difference Taylor extrapolation.

<p align="center">
  <img src="assets/zigzag_2d_sd35m.png" width="96%" alt="2D Latent Zigzag Trajectory Comparison on SD3.5-Medium"/>
  <br/>
  <em>Actual 2D latent zigzag trajectories on SD3.5-Medium: explicit Z-Sampling runs blind zigzags every step (107 NFE), Z<sup>2</sup>-Sampling glides via surrogate (56 NFE), while AdaZ-Balanced triggers only targeted early M1 zigzags followed by M3 Taylor skips and M2 pruning.</em>
</p>

---

## Key Experimental Results

All experiments below were run in native half-precision (zero quantization; SDXL FP16 peak **6.90 GB VRAM**, SD3.5-Medium BF16 with post-encoding text-encoder offload peak **5.00 GB VRAM**), with every NFE strictly verified by a PyTorch `forward_pre_hook` attached to the denoiser backbone.

### 1. SDXL-Base-1.0 (`prompts/debug_20.json`, 30-step DDIM, 1024×1024)

| Method | Mean NFE (Hook-Verified) | Speedup vs. Std | PickScore ↑ | PickScore Win-Rate vs. Std ↑ | CLIPScore ↑ | LPIPS vs. Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `standard` | `60.00 ± 0.00` | 1.00× | 23.01 | — | 29.70 | 0.000 |
| `standard_fast` (18 steps) | `36.00 ± 0.00` | 1.66× | 22.74 | 35% | 29.16 | 0.246 |
| `z2_fast` (18 steps) | `36.00 ± 0.00` | 1.65× | 22.75 | 40% | 29.26 | 0.239 |
| `z_sampling` (ICLR 2025) | `120.00 ± 0.00` | 0.49× | **23.35** | 70% | **29.83** | 0.325 |
| `z2_sampling` (ACM MM 2026) | `60.00 ± 0.00` | 0.98× | 23.23 | 70% | 29.42 | 0.120 |
| `static_hybrid` (fixed schedule) | `55.00 ± 0.00` | 1.08× | 23.19 | 65% | 29.78 | 0.164 |
| **`adaz_fast` (Ours)** | **`47.45 ± 6.82`** | **1.25× (2.52× vs. Z)** | **23.15** | **80%** | **29.66** | 0.152 |
| **`adaz_balanced` (Ours)** | **`56.70 ± 8.97`** | **1.04× (2.10× vs. Z)** | **23.19** | **70%** | **29.70** | 0.168 |

### 2. SD3.5-Medium (`prompts/debug_20.json`, 28-step Rectified Flow, 1024×1024, $\eta=0.25$)

| Method | Mean NFE (Hook-Verified) | Speedup vs. Std | PickScore ↑ | PickScore Win-Rate vs. Std ↑ | CLIPScore ↑ | LPIPS vs. Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `standard` | `56.00 ± 0.00` | 1.00× | 23.08 | — | **29.90** | 0.000 |
| `z_sampling` (ICLR 2025) | `107.00 ± 0.00` | 0.54× | **23.26** | 55% | 29.47 | 0.384 |
| `z2_sampling` (ACM MM 2026) | `56.00 ± 0.00` | 1.06× | 23.08 | 55% | 29.42 | 0.113 |
| **`adaz_fast` (Ours)** | **`45.95 ± 7.02`** | **1.28× (2.38× vs. Z)** | **23.11** | **55%** | 29.45 | 0.187 |
| **`adaz_balanced` (Ours)** | **`56.45 ± 6.47`** | **1.04× (1.94× vs. Z)** | **23.12** | 50% | 29.38 | 0.217 |

### Diagnostics & Qualitative Highlights

<p align="center">
  <img src="assets/nfe_by_category_sdxl.png" width="48%" alt="Adaptive NFE by Prompt Category"/>
  <img src="assets/pareto_sdxl.png" width="48%" alt="Quality vs Efficiency Pareto Frontier"/>
</p>

<p align="center">
  <img src="assets/policy_timeline_counting_01.png" width="90%" alt="Per-Step Policy Trigger Timeline"/>
</p>

<p align="center">
  <img src="assets/grid_counting_01_sdxl.png" width="96%" alt="Qualitative Comparison SDXL counting_01"/>
  <img src="assets/grid_complex_01_sd35m.png" width="96%" alt="Qualitative Comparison SD3.5-Medium complex_01"/>
</p>

---

## Repository Structure

```text
AdaZ-Sample/
├── assets/                     # Curated diagnostic plots & qualitative comparison grids
├── configs/                    # Calibrated YAML configs (SD3.5-Medium, SD3.5-Large, SDXL)
├── prompts/                    # Diagnostic 20-prompt set, DrawBench (200), and GenEval (553)
├── src/
│   ├── models/                 # Unified adapters (SD35Adapter, SDXLAdapter, MockModelAdapter)
│   ├── samplers/               # solver_ops, Standard, Z-Sampling, Z^2-Sampling, AdaZ-Sampling
│   ├── utils/                  # Deterministic seeds, CUDA Event profiler, hook NFE verifier
│   └── eval/                   # PickScore/CLIPScore/HPSv2/ImageReward/LPIPS, GenEval, plotting
└── scripts/
    ├── sanity_check.py         # Offline unit tests + optional live GPU VRAM/NFE check
    ├── calibrate_thresholds.py # Quantile-based trajectory threshold calibration
    ├── verify_z2_sign.py       # Sign & magnitude verification for Z^2 surrogate (eta sweep)
    ├── run_single.py           # Single-prompt multi-method comparison strip generator
    ├── run_benchmark.py        # Resumable batch benchmark runner with JSONL telemetry
    ├── visualize_zigzag_trajectory.py  # 2D latent zigzag trajectory visualizer
    ├── download_models.py      # Resumable Hugging Face model downloader
    └── download_prompts.py     # Public benchmark prompt fetcher (GenEval & DrawBench)
```

---

## Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
# For gated SD3.5 checkpoints, authenticate with Hugging Face first:
huggingface-cli login
```

### 2. Offline Unit & Sanity Checks (Zero Model Download)
```bash
python scripts/sanity_check.py
```

### 3. Live GPU Calibration & Single-Prompt Comparison
```bash
# Calibrate C_i / S_i / E_i quantiles on a small calibration set (16GB GPU friendly)
python scripts/calibrate_thresholds.py \
  --config configs/sd35_medium.yaml \
  --prompts prompts/debug_20.json \
  --out outputs/calib_sd35m/quantiles.json

# Generate side-by-side comparison strip
python scripts/run_single.py \
  --config configs/sd35_medium.yaml \
  --out-dir outputs/demo_sd35m
```

### 4. Batch Benchmark, Scoring & Diagnostic Visualization
```bash
# Run multi-method benchmark (resumable via telemetry.jsonl)
python scripts/run_benchmark.py \
  --config configs/sd35_medium.yaml \
  --prompts prompts/drawbench_200.json \
  --methods standard,standard_fast,z_sampling,z2_sampling,z2_fast,static_hybrid,adaz_fast,adaz_balanced \
  --out-dir outputs/bench_sd35m_drawbench200

# Automated preference & fidelity scoring (PickScore, CLIPScore, LPIPS, Win-Rate)
python -m src.eval.metrics_pref \
  --run-dir outputs/bench_sd35m_drawbench200 \
  --metrics pickscore,clipscore,lpips

# Generate Pareto curves, C_i/S_i/E_i overlays, policy trigger timelines & visual grids
python -m src.eval.plot_analysis \
  --run-dir outputs/bench_sd35m_drawbench200 \
  --config configs/sd35_medium.yaml \
  --method adaz_balanced \
  --metric-key pickscore

# Plot 2D latent zigzag trajectory comparison
python scripts/visualize_zigzag_trajectory.py \
  --config configs/sd35_medium.yaml \
  --out outputs/bench_sd35m_drawbench200/figures/zigzag_2d.png
```

### 5. GenEval Export & Evaluation
```bash
python -m src.eval.eval_geneval export \
  --run-dir outputs/bench_sd35m_geneval553 \
  --metadata prompts/geneval_metadata.jsonl \
  --method adaz_balanced \
  --out-dir outputs/geneval_export/adaz_balanced
```
Evaluate exported folders with the official [GenEval](https://github.com/djghosh13/geneval) pipeline and summarize per-category accuracy via:
```bash
python -m src.eval.eval_geneval summarize --results path/to/results.jsonl
```

---

## References
- **Z-Sampling**: Bai et al., *Zigzag Diffusion Sampling: Diffusion Models Can Self-Improve via Self-Reflection*, ICLR 2025 (`arXiv:2412.10891`).
- **$Z^2$-Sampling**: Li et al., *$Z^2$-Sampling: Zero-Cost Zigzag Trajectories for Semantic Alignment in Diffusion Models*, ACM MM 2026 (`arXiv:2604.23536`).
- **Limited Interval Guidance**: Kynkäänniemi et al., *Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models*, NeurIPS 2024 (`arXiv:2404.07724`).
- **SADA / TaylorSeer**: Jiang et al., ICML 2025 (`arXiv:2507.17135`); Liu et al., ICCV 2025 (`arXiv:2503.06923`).
