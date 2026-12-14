from __future__ import annotations

import argparse
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.mock_adapter import MockModelAdapter
from src.samplers import (
    AdaZConfig,
    AdaZSampler,
    StandardSampler,
    Z2SamplingSampler,
    ZSamplingSampler,
    build_sampler,
)
from src.samplers.solver_ops import forecast_prediction, step_forward, step_inverse
from src.utils.io_utils import load_yaml


def check_solver_invertibility() -> None:
    print("[1/4] Checking exact forward/inverse ODE invertibility (Flow Matching & DDIM)...")
    torch.manual_seed(0)
    x = torch.randn(1, 4, 16, 16, dtype=torch.float32)
    pred = torch.randn_like(x)

    # Flow matching exact check (FP32 & BF16)
    x_next = step_forward(x, pred, g_curr=0.75, g_next=0.65, mode="flow_matching")
    x_rec = step_inverse(x_next, pred, g_next=0.65, g_curr=0.75, mode="flow_matching")
    err_flow = (x - x_rec).abs().max().item()
    assert err_flow < 1e-5, f"Flow invertibility error too large: {err_flow}"

    # DDIM exact check (FP32)
    x_next_d = step_forward(x, pred, g_curr=0.40, g_next=0.52, mode="ddim")
    x_rec_d = step_inverse(x_next_d, pred, g_next=0.52, g_curr=0.40, mode="ddim")
    err_ddim = (x - x_rec_d).abs().max().item()
    assert err_ddim < 1e-5, f"DDIM invertibility error too large: {err_ddim}"

    # FP16 tolerance check
    x16 = x.half()
    p16 = pred.half()
    err_flow16 = (x16 - step_inverse(step_forward(x16, p16, 0.75, 0.65, "flow_matching"), p16, 0.65, 0.75, "flow_matching")).abs().max().item()
    assert err_flow16 < 1e-2, f"Flow FP16 invertibility error too large: {err_flow16}"
    print(f"      PASS (flow_fp32={err_flow:.2e}, ddim_fp32={err_ddim:.2e}, flow_fp16={err_flow16:.2e})")


def check_taylor_forecasting() -> None:
    print("[2/4] Checking finite-difference Taylor forecasting (order 0, 1, 2)...")
    # Monotonic quadratic velocity field v(g) = 2*g^2 + 3*g + 1
    grids = [0.9, 0.8, 0.7]
    preds = [torch.full((1, 4, 4, 4), 2.0 * g * g + 3.0 * g + 1.0) for g in grids]
    g_target = 0.6
    true_val = 2.0 * g_target * g_target + 3.0 * g_target + 1.0

    p0 = forecast_prediction(preds, grids, g_target, order=0).mean().item()
    p1 = forecast_prediction(preds, grids, g_target, order=1).mean().item()
    p2 = forecast_prediction(preds, grids, g_target, order=2).mean().item()
    assert abs(p2 - true_val) < 1e-5, f"Order-2 forecast should be exact on quadratic field, got err={abs(p2 - true_val)}"
    assert abs(p1 - true_val) < abs(p0 - true_val), "Order-1 should beat Order-0 on smooth curve"
    print(f"      PASS (true={true_val:.4f}, o0={p0:.4f}, o1={p1:.4f}, o2={p2:.4f})")


def check_all_samplers_and_nfe_hooks() -> None:
    print("[3/4] Checking all 4 samplers + ground-truth PyTorch NFECounterHook on Flow & DDIM...")
    for mode in ("flow_matching", "ddim"):
        adapter = MockModelAdapter(mode=mode, device="cpu")
        prompt = "three red apples and two green pears arranged on a white plate"
        T = 20

        s_std = StandardSampler(adapter, num_steps=T, gamma_1=5.5)
        r_std = s_std.sample(prompt, seed=42, decode=False, verify_nfe=True)
        assert r_std.telemetry.total_nfe == 2 * T
        assert r_std.telemetry.hook_verified_nfe == 2 * T

        s_z = ZSamplingSampler(adapter, num_steps=T, gamma_1=5.5, gamma_2=0.0, lambda_step=10)
        r_z = s_z.sample(prompt, seed=42, decode=False, verify_nfe=True)
        # 10 exact zigzag steps * 5 NFE + 10 standard steps * 2 NFE = 70 NFE
        assert r_z.telemetry.total_nfe == 10 * 5 + 10 * 2
        assert r_z.telemetry.hook_verified_nfe == r_z.telemetry.total_nfe

        s_z2 = Z2SamplingSampler(adapter, num_steps=T, gamma_1=5.5, gamma_2=0.0, z2_eta=0.5)
        r_z2 = s_z2.sample(prompt, seed=42, decode=False, verify_nfe=True)
        assert r_z2.telemetry.total_nfe == 2 * T
        assert r_z2.telemetry.hook_verified_nfe == 2 * T

        # AdaZ with aggressive thresholds to ensure all 3 modules exercise cleanly
        cfg = AdaZConfig(
            gamma_1=5.5,
            tau_exact=0.10,
            max_exact_reflections=3,
            pruning_start_ratio=0.55,
            tau_branch_curv=1.5,
            tau_branch_energy=2.0,
            tau_skip=0.60,
            max_consecutive_skips=1,
            forecast_order=1,
        )
        s_adaz = AdaZSampler(adapter, num_steps=T, config=cfg)
        r_adaz = s_adaz.sample(prompt, seed=42, decode=False, verify_nfe=True)
        assert r_adaz.telemetry.hook_verified_nfe == r_adaz.telemetry.total_nfe
        assert torch.isfinite(r_adaz.latents).all()

        print(
            f"      mode={mode:<13s} | std={r_std.telemetry.total_nfe:2d} | "
            f"z={r_z.telemetry.total_nfe:2d} | z2={r_z2.telemetry.total_nfe:2d} | "
            f"adaz={r_adaz.telemetry.total_nfe:2d} {r_adaz.telemetry.nfe_breakdown}"
        )


def check_adaptive_difficulty_behavior() -> None:
    print("[4/4] Checking prompt-adaptive behavior (simple vs. complex curvature allocation)...")
    adapter = MockModelAdapter(mode="flow_matching", device="cpu")
    cfg = AdaZConfig(
        gamma_1=4.5,
        tau_exact=0.18,
        max_exact_reflections=4,
        tau_skip=0.15,
        max_consecutive_skips=2,
        tau_branch_curv=0.20,
        tau_branch_energy=1.0,
    )
    sampler = AdaZSampler(adapter, num_steps=28, config=cfg)
    r_simple = sampler.sample("a photo of a red apple on a wooden table", seed=42, decode=False)
    r_hard = sampler.sample("three red apples and two green pears on the left of a blue cube", seed=42, decode=False)

    print(
        f"      simple NFE={r_simple.telemetry.total_nfe} (exact={r_simple.telemetry.extra['exact_reflection_count']}, "
        f"skips={r_simple.telemetry.nfe_breakdown['skipped_steps']}) | "
        f"hard NFE={r_hard.telemetry.total_nfe} (exact={r_hard.telemetry.extra['exact_reflection_count']}, "
        f"skips={r_hard.telemetry.nfe_breakdown['skipped_steps']})"
    )
    assert r_hard.telemetry.extra["exact_reflection_count"] >= r_simple.telemetry.extra["exact_reflection_count"]
    print("      PASS")


def check_live_gpu_config(config_path: str) -> None:
    print(f"[Live GPU Check] Loading real backbone from {config_path}...")
    cfg = load_yaml(config_path)
    mcfg = cfg["model"]
    if mcfg["adapter"] == "sd35":
        from src.models.sd35_adapter import SD35Adapter

        adapter = SD35Adapter(
            model_id=mcfg["model_id"],
            dtype=mcfg["dtype"],
            offload_text_encoders=bool(mcfg.get("offload_text_encoders", True)),
        )
    else:
        from src.models.sdxl_adapter import SDXLAdapter

        adapter = SDXLAdapter(
            model_id=mcfg["model_id"],
            dtype=mcfg["dtype"],
            height=int(mcfg["height"]),
            width=int(mcfg["width"]),
        )

    prompt = "three red apples and two green pears arranged on a white plate"
    cond = adapter.encode_prompt(prompt)
    for name in ("standard", "z2_sampling", "adaz_balanced"):
        sampler = build_sampler(adapter, name, cfg["baselines"][name], cfg["sampling"])
        res = sampler.sample(
            prompt,
            height=int(mcfg["height"]),
            width=int(mcfg["width"]),
            seed=42,
            cond=cond,
            decode=False,
            verify_nfe=True,
        )
        t = res.telemetry
        print(
            f"      {name:<14s} | NFE={t.total_nfe:3d} (hook={t.hook_verified_nfe:3d}) | "
            f"latency={t.denoise_latency_ms:7.1f} ms | peak_vram={t.peak_vram_gb:.2f} GB"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AdaZ-Sampling unit & sanity checks.")
    parser.add_argument("--config", type=str, default="", help="Optional YAML config for live GPU VRAM/NFE check")
    args = parser.parse_args()

    check_solver_invertibility()
    check_taylor_forecasting()
    check_all_samplers_and_nfe_hooks()
    check_adaptive_difficulty_behavior()

    if args.config:
        check_live_gpu_config(args.config)

    print("\nALL SANITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
