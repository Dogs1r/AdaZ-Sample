from __future__ import annotations

from typing import Optional
import torch

from ..models.base_adapter import BaseModelAdapter, PromptConditioning, ScheduleSpec
from ..utils.profiler import SamplingTelemetry
from .base_sampler import BaseSampler, compute_relative_diff, compute_relative_energy
from .solver_ops import step_forward


class StandardSampler(BaseSampler):
    """Standard deterministic CFG baseline (2 NFE/step, total 2*T NFE)."""

    method_name = "standard"

    def __init__(
        self,
        adapter: BaseModelAdapter,
        num_steps: int = 28,
        gamma_1: float = 5.5,
        gamma_2: float = 0.0,
    ) -> None:
        super().__init__(adapter=adapter, num_steps=num_steps, gamma_1=gamma_1, gamma_2=gamma_2)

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

        for i in range(schedule.num_steps):
            t_curr = schedule.timesteps[i]
            g_curr = float(schedule.grid[i].item())
            g_next = float(schedule.grid[i + 1].item())

            v_u, v_c = self._predict_dual(x, t_curr, cond, telemetry)
            g_vec = v_c - v_u
            v_eff = v_u + self.gamma_1 * g_vec

            curv = compute_relative_diff(g_vec, prev_g)
            smooth = compute_relative_diff(v_eff, prev_v)
            energy = compute_relative_energy(g_vec, v_c)

            x = step_forward(x, v_eff, g_curr, g_next, mode=schedule.mode)

            telemetry.nfe_breakdown["dual_steps"] += 1
            telemetry.curvature_trace.append(curv)
            telemetry.smoothness_trace.append(smooth)
            telemetry.energy_trace.append(energy)
            telemetry.step_actions.append("standard_dual")

            prev_g = g_vec
            prev_v = v_eff

        return x
