from __future__ import annotations

import math
import torch


def step_forward(
    x: torch.Tensor,
    pred: torch.Tensor,
    g_curr: float,
    g_next: float,
    mode: str,
) -> torch.Tensor:
    """
    Deterministic single-step forward denoising from grid point g_curr to g_next.
    Computation is performed in FP32 for numerical stability, then cast back to x.dtype.
    """
    orig_dtype = x.dtype
    xf = x.float()
    pf = pred.float()

    if mode == "flow_matching":
        dt = float(g_next) - float(g_curr)  # negative (sigma decreases 1 -> 0)
        out = xf + dt * pf
    elif mode == "ddim":
        a_curr = max(float(g_curr), 1e-8)
        a_next = max(float(g_next), 1e-8)
        sqrt_a_curr = math.sqrt(a_curr)
        sqrt_one_minus_a_curr = math.sqrt(max(1.0 - a_curr, 0.0))
        sqrt_a_next = math.sqrt(a_next)
        sqrt_one_minus_a_next = math.sqrt(max(1.0 - a_next, 0.0))
        pred_x0 = (xf - sqrt_one_minus_a_curr * pf) / sqrt_a_curr
        out = sqrt_a_next * pred_x0 + sqrt_one_minus_a_next * pf
    else:
        raise ValueError(f"Unsupported solver mode: {mode}")

    return out.to(orig_dtype)


def step_inverse(
    x_next: torch.Tensor,
    pred_inv: torch.Tensor,
    g_next: float,
    g_curr: float,
    mode: str,
) -> torch.Tensor:
    """
    Deterministic single-step ODE inversion from g_next back to noisier state g_curr.
    Exact algebraic inverse of `step_forward` when `pred_inv == pred`.
    """
    orig_dtype = x_next.dtype
    xf = x_next.float()
    pf = pred_inv.float()

    if mode == "flow_matching":
        dt_inv = float(g_curr) - float(g_next)  # positive (sigma increases)
        out = xf + dt_inv * pf
    elif mode == "ddim":
        a_next = max(float(g_next), 1e-8)
        a_curr = max(float(g_curr), 1e-8)
        sqrt_a_next = math.sqrt(a_next)
        sqrt_one_minus_a_next = math.sqrt(max(1.0 - a_next, 0.0))
        sqrt_a_curr = math.sqrt(a_curr)
        sqrt_one_minus_a_curr = math.sqrt(max(1.0 - a_curr, 0.0))
        pred_x0 = (xf - sqrt_one_minus_a_next * pf) / sqrt_a_next
        out = sqrt_a_curr * pred_x0 + sqrt_one_minus_a_curr * pf
    else:
        raise ValueError(f"Unsupported solver mode: {mode}")

    return out.to(orig_dtype)


def predict_x0(
    x: torch.Tensor,
    pred: torch.Tensor,
    g_curr: float,
    mode: str,
) -> torch.Tensor:
    """One-step clean latent estimate x_hat_0 from current state and prediction."""
    orig_dtype = x.dtype
    xf = x.float()
    pf = pred.float()

    if mode == "flow_matching":
        out = xf - float(g_curr) * pf
    elif mode == "ddim":
        a_curr = max(float(g_curr), 1e-8)
        out = (xf - math.sqrt(max(1.0 - a_curr, 0.0)) * pf) / math.sqrt(a_curr)
    else:
        raise ValueError(f"Unsupported solver mode: {mode}")

    return out.to(orig_dtype)


def forecast_prediction(
    history_preds: list[torch.Tensor],
    history_grids: list[float],
    g_target: float,
    order: int = 1,
) -> torch.Tensor:
    """
    Outer-loop finite-difference Taylor forecasting of the effective velocity/noise
    prediction at grid point `g_target` using cached past evaluations.

    - order == 0: zero-order reuse (latest prediction)
    - order == 1: first-order linear extrapolation in grid coordinate
    - order == 2: second-order quadratic extrapolation (Newton divided differences)
    """
    assert len(history_preds) >= 1 and len(history_preds) == len(history_grids)
    eff_order = min(int(order), len(history_preds) - 1)
    orig_dtype = history_preds[-1].dtype

    if eff_order <= 0:
        return history_preds[-1]

    p1 = history_preds[-1].float()
    g1 = float(history_grids[-1])
    p0 = history_preds[-2].float()
    g0 = float(history_grids[-2])

    dg10 = g1 - g0
    if abs(dg10) < 1e-8:
        return history_preds[-1]

    d1 = (p1 - p0) / dg10
    if eff_order == 1:
        pred = p1 + (float(g_target) - g1) * d1
        return pred.to(orig_dtype)

    # Second-order Newton divided difference using (g_m2, g0, g1)
    pm2 = history_preds[-3].float()
    gm2 = float(history_grids[-3])
    dg0m2 = g0 - gm2
    dg1m2 = g1 - gm2
    if abs(dg0m2) < 1e-8 or abs(dg1m2) < 1e-8:
        pred = p1 + (float(g_target) - g1) * d1
        return pred.to(orig_dtype)

    d0 = (p0 - pm2) / dg0m2
    d2 = (d1 - d0) / dg1m2
    dt1 = float(g_target) - g1
    dt0 = float(g_target) - g0
    pred = p1 + dt1 * d1 + dt1 * dt0 * d2
    return pred.to(orig_dtype)
