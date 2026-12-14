from __future__ import annotations

from typing import Optional
import torch

from ..models.base_adapter import BaseModelAdapter, PromptConditioning, ScheduleSpec
from ..utils.profiler import SamplingTelemetry
from .base_sampler import BaseSampler, compute_relative_diff, compute_relative_energy
from .solver_ops import step_forward, step_inverse


class ZSamplingSampler(BaseSampler):
    """
    Explicit Zigzag Diffusion Sampling (Z-Sampling, ICLR 2025, arXiv:2412.10891).

    For the first `lambda_step` steps (excluding the terminal step where sigma_next=0):
      1. Strong-CFG forward denoise (t -> t_next) with gamma_1          [+2 NFE]
      2. Weak-CFG deterministic inversion (t_next -> t) with gamma_2    [+1 NFE if gamma_2 in {0,1}, else +2 NFE]
      3. Strong-CFG re-denoise (t -> t_next) with gamma_1               [+2 NFE]
    """

    method_name = "z_sampling"

    def __init__(
        self,
        adapter: BaseModelAdapter,
        num_steps: int = 28,
        gamma_1: float = 5.5,
        gamma_2: float = 0.0,
        lambda_step: Optional[int] = None,
    ) -> None:
        super().__init__(adapter=adapter, num_steps=num_steps, gamma_1=gamma_1, gamma_2=gamma_2)
        self.lambda_step = int(lambda_step) if lambda_step is not None else max(num_steps - 1, 0)

    def _predict_with_gamma(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        cond: PromptConditioning,
        gamma: float,
        telemetry: SamplingTelemetry,
    ) -> torch.Tensor:
        if abs(gamma) < 1e-8:
            return self._predict_single(x, timestep, cond, telemetry, use_cond=False)
        if abs(gamma - 1.0) < 1e-8:
            return self._predict_single(x, timestep, cond, telemetry, use_cond=True)
        v_u, v_c = self._predict_dual(x, timestep, cond, telemetry)
        return v_u + gamma * (v_c - v_u)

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
        max_reflect_idx = min(self.lambda_step, schedule.num_steps - 1)

        for i in range(schedule.num_steps):
            t_curr = schedule.timesteps[i]
            g_curr = float(schedule.grid[i].item())
            g_next = float(schedule.grid[i + 1].item())

            v_u, v_c = self._predict_dual(x, t_curr, cond, telemetry)
            g_vec = v_c - v_u
            v_g1 = v_u + self.gamma_1 * g_vec

            curv = compute_relative_diff(g_vec, prev_g)
            energy = compute_relative_energy(g_vec, v_c)

            if i < max_reflect_idx:
                # 1. Forward denoise with strong guidance gamma_1
                x_tilde = step_forward(x, v_g1, g_curr, g_next, mode=schedule.mode)

                # 2. Deterministic inversion back to t_curr with weak guidance gamma_2
                t_next = schedule.timesteps[i + 1]
                v_inv = self._predict_with_gamma(x_tilde, t_next, cond, self.gamma_2, telemetry)
                x_hat = step_inverse(x_tilde, v_inv, g_next, g_curr, mode=schedule.mode)

                # 3. Re-denoise from reflected latent x_hat with strong guidance gamma_1
                v_u2, v_c2 = self._predict_dual(x_hat, t_curr, cond, telemetry)
                g_vec2 = v_c2 - v_u2
                v_eff = v_u2 + self.gamma_1 * g_vec2
                x = step_forward(x_hat, v_eff, g_curr, g_next, mode=schedule.mode)

                smooth = compute_relative_diff(v_eff, prev_v)
                telemetry.nfe_breakdown["exact_reflections"] += 1
                telemetry.step_actions.append("exact_zigzag")
                prev_g = g_vec2
                prev_v = v_eff
            else:
                x = step_forward(x, v_g1, g_curr, g_next, mode=schedule.mode)
                smooth = compute_relative_diff(v_g1, prev_v)
                telemetry.nfe_breakdown["dual_steps"] += 1
                telemetry.step_actions.append("standard_dual")
                prev_g = g_vec
                prev_v = v_g1

            telemetry.curvature_trace.append(curv)
            telemetry.smoothness_trace.append(smooth)
            telemetry.energy_trace.append(energy)

        return x
