from __future__ import annotations

from typing import Optional, Tuple
import torch

from ..models.base_adapter import BaseModelAdapter, PromptConditioning, ScheduleSpec
from ..utils.profiler import SamplingTelemetry
from .base_sampler import BaseSampler, compute_relative_diff, compute_relative_energy
from .solver_ops import step_forward


def compute_tss_correction(
    g_curr: torch.Tensor,
    g_prev: Optional[torch.Tensor],
    gamma_1: float,
    gamma_2: float,
    eta: float = 0.5,
    max_norm_ratio: float = 0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Temporal Semantic Surrogate (TSS) curvature correction inspired by
    Z^2-Sampling (arXiv:2604.23536, ACM MM 2026).

    Approximates the directional semantic curvature probed by a zigzag micro-cycle
    using consecutive guidance vectors (g_curr, g_prev) at ZERO extra NFE.
    A norm clamp relative to ||g_curr|| prevents numerical overshoot on sharp early steps.

    NOTE: Verify exact sign / weighting convention against arXiv:2604.23536 Section 3
    when calibrating `eta` on target checkpoints (SDXL / SD3.5).
    """
    if g_prev is None or abs(eta) < 1e-8:
        return torch.zeros_like(g_curr)

    orig_dtype = g_curr.dtype
    gc = g_curr.float()
    gp = g_prev.float()

    # Scale proportional to guidance gap (gamma_1 - gamma_2) * temporal guidance derivative
    delta_g = gc - gp
    raw_corr = float(eta) * (float(gamma_1) - float(gamma_2)) * delta_g

    # Safety clamp: keep surrogate perturbation bounded relative to current guidance norm
    g_norm = torch.linalg.vector_norm(gc).item()
    c_norm = torch.linalg.vector_norm(raw_corr).item()
    max_allowed = float(max_norm_ratio) * abs(float(gamma_1)) * (g_norm + eps)
    if c_norm > max_allowed and c_norm > eps:
        raw_corr = raw_corr * (max_allowed / c_norm)

    return raw_corr.to(orig_dtype)


class Z2SamplingSampler(BaseSampler):
    """
    Zero-Cost Implicit Zigzag Sampling (Z^2-Sampling baseline, ACM MM 2026).
    Maintains strict 2-NFE/step standard compute (total 2*T NFE) while injecting
    the Temporal Semantic Surrogate correction inside the configured active window.
    """

    method_name = "z2_sampling"

    def __init__(
        self,
        adapter: BaseModelAdapter,
        num_steps: int = 28,
        gamma_1: float = 5.5,
        gamma_2: float = 0.0,
        window: Tuple[float, float] = (0.0, 0.85),
        z2_eta: float = 0.5,
        max_norm_ratio: float = 0.5,
    ) -> None:
        super().__init__(adapter=adapter, num_steps=num_steps, gamma_1=gamma_1, gamma_2=gamma_2)
        self.window = (float(window[0]), float(window[1]))
        self.z2_eta = float(z2_eta)
        self.max_norm_ratio = float(max_norm_ratio)

    def _run_loop(
        self,
        latents: torch.Tensor,
        schedule: ScheduleSpec,
        cond: PromptConditioning,
        telemetry: SamplingTelemetry,
    ) -> torch.Tensor:
        x = latents
        prev_g: Optional[torch.Tensor] = None
        prev_v: Optional[torch.Tensor] = None
        total_steps = schedule.num_steps

        for i in range(total_steps):
            progress = i / max(total_steps - 1, 1)
            t_curr = schedule.timesteps[i]
            g_curr = float(schedule.grid[i].item())
            g_next = float(schedule.grid[i + 1].item())

            v_u, v_c = self._predict_dual(x, t_curr, cond, telemetry)
            g_vec = v_c - v_u

            curv = compute_relative_diff(g_vec, prev_g)
            energy = compute_relative_energy(g_vec, v_c)

            in_window = self.window[0] <= progress <= self.window[1] and prev_g is not None
            if in_window:
                tss = compute_tss_correction(
                    g_curr=g_vec,
                    g_prev=prev_g,
                    gamma_1=self.gamma_1,
                    gamma_2=self.gamma_2,
                    eta=self.z2_eta,
                    max_norm_ratio=self.max_norm_ratio,
                )
                v_eff = v_u + self.gamma_1 * g_vec + tss
                telemetry.nfe_breakdown["z2_surrogate_steps"] += 1
                telemetry.step_actions.append("z2_surrogate")
            else:
                v_eff = v_u + self.gamma_1 * g_vec
                telemetry.nfe_breakdown["dual_steps"] += 1
                telemetry.step_actions.append("standard_dual")

            smooth = compute_relative_diff(v_eff, prev_v)
            x = step_forward(x, v_eff, g_curr, g_next, mode=schedule.mode)

            telemetry.curvature_trace.append(curv)
            telemetry.smoothness_trace.append(smooth)
            telemetry.energy_trace.append(energy)

            prev_g = g_vec
            prev_v = v_eff

        return x
