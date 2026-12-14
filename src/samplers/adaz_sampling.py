from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import torch

from ..models.base_adapter import BaseModelAdapter, PromptConditioning, ScheduleSpec
from ..utils.profiler import SamplingTelemetry
from .base_sampler import BaseSampler, compute_relative_diff, compute_relative_energy
from .solver_ops import forecast_prediction, step_forward, step_inverse
from .z2_sampling import compute_tss_correction


@dataclass
class AdaZConfig:
    """Complete ablation-ready configuration for AdaZ-Sampling."""

    gamma_1: float = 5.5
    gamma_2: float = 0.0

    # Module 1: Curvature-gated hybrid exact Zigzag <-> Z^2 surrogate reflection
    enable_m1_hybrid_reflection: bool = True
    reflection_window: Tuple[float, float] = (0.05, 0.60)
    tau_exact: float = 0.18
    max_exact_reflections: int = 4
    z2_eta: float = 0.5
    z2_max_norm_ratio: float = 0.5

    # Module 2: Adaptive unconditional branch pruning (2 NFE -> 1 NFE)
    enable_m2_branch_pruning: bool = True
    pruning_start_ratio: float = 0.65
    tau_branch_curv: float = 0.08
    tau_branch_energy: float = 0.25
    cached_guidance_decay: float = 0.85

    # Module 3: Stability-guided step skipping & finite-difference forecasting (2 NFE -> 0 NFE)
    enable_m3_step_skipping: bool = True
    protected_first_steps: int = 3
    protected_last_steps: int = 2
    tau_skip: float = 0.08
    max_consecutive_skips: int = 1
    forecast_order: int = 1  # 0=zero-order reuse, 1=linear, 2=quadratic

    # Optional static ablation mode (fixed schedule at matched NFE, disables online adaptation)
    static_mode: bool = False
    static_exact_steps: List[int] = field(default_factory=list)
    static_skip_steps: List[int] = field(default_factory=list)
    static_single_start: Optional[int] = None


class AdaZSampler(BaseSampler):
    """
    AdaZ-Sampling: Adaptive Curvature-Aware Zigzag & Step-Skipping Acceleration.

    Unifies three orthogonal zero-training mechanisms inside a single outer sampling loop:
      - M1 (Hybrid Reflection): Triggers exact Z-Sampling only on high-curvature semantic
        bifurcation steps (C_i > tau_exact, capped at max_exact_reflections); uses zero-cost
        Z^2 Temporal Semantic Surrogate on normal steps.
      - M2 (Adaptive Branch Pruning): Drops the unconditional branch (2 -> 1 NFE) in late
        low-curvature/low-energy steps while decaying cached guidance smoothly to avoid
        color/contrast shift.
      - M3 (Stability-Guided Step Skipping): Skips full forward evaluations (2 -> 0 NFE) on
        locally linear ODE segments via outer-loop Taylor/finite-difference forecasting.
    """

    method_name = "adaz_sampling"

    def __init__(
        self,
        adapter: BaseModelAdapter,
        num_steps: int = 28,
        config: Optional[AdaZConfig] = None,
        method_tag: str = "adaz_sampling",
    ) -> None:
        self.cfg = config if config is not None else AdaZConfig()
        super().__init__(
            adapter=adapter,
            num_steps=num_steps,
            gamma_1=self.cfg.gamma_1,
            gamma_2=self.cfg.gamma_2,
        )
        self.method_name = method_tag

    def _predict_inv(
        self,
        x_tilde: torch.Tensor,
        t_next: torch.Tensor,
        cond: PromptConditioning,
        telemetry: SamplingTelemetry,
    ) -> torch.Tensor:
        if abs(self.cfg.gamma_2) < 1e-8:
            return self._predict_single(x_tilde, t_next, cond, telemetry, use_cond=False)
        if abs(self.cfg.gamma_2 - 1.0) < 1e-8:
            return self._predict_single(x_tilde, t_next, cond, telemetry, use_cond=True)
        v_u, v_c = self._predict_dual(x_tilde, t_next, cond, telemetry)
        return v_u + self.cfg.gamma_2 * (v_c - v_u)

    def _run_loop(
        self,
        latents: torch.Tensor,
        schedule: ScheduleSpec,
        cond: PromptConditioning,
        telemetry: SamplingTelemetry,
    ) -> torch.Tensor:
        cfg = self.cfg
        x = latents
        total_steps = schedule.num_steps

        # Online cached states
        prev_g: Optional[torch.Tensor] = None
        prev_v: Optional[torch.Tensor] = None
        cached_g: Optional[torch.Tensor] = None
        last_curv: Optional[float] = None
        last_smooth: Optional[float] = None
        last_energy: Optional[float] = None

        # Forecasting history (only real computed steps, kept to last 3 entries)
        hist_preds: List[torch.Tensor] = []
        hist_grids: List[float] = []

        exact_count = 0
        consecutive_skips = 0
        accumulated_smooth = 0.0
        just_reflected = False
        branch_pruned_active = False

        static_exact_set = set(cfg.static_exact_steps)
        static_skip_set = set(cfg.static_skip_steps)

        for i in range(total_steps):
            progress = i / max(total_steps - 1, 1)
            t_curr = schedule.timesteps[i]
            g_curr = float(schedule.grid[i].item())
            g_next = float(schedule.grid[i + 1].item())

            # ------------------------------------------------------------------
            # Module 3: Stability-Guided Step Skipping (2 NFE -> 0 NFE)
            # ------------------------------------------------------------------
            can_skip_pos = (
                i >= cfg.protected_first_steps
                and i < total_steps - cfg.protected_last_steps
                and len(hist_preds) >= 2
                and not just_reflected
            )
            if cfg.static_mode:
                do_skip = can_skip_pos and (i in static_skip_set)
            else:
                do_skip = (
                    cfg.enable_m3_step_skipping
                    and can_skip_pos
                    and consecutive_skips < cfg.max_consecutive_skips
                    and last_smooth is not None
                    and (accumulated_smooth + last_smooth) < cfg.tau_skip
                )

            if do_skip:
                v_forecast = forecast_prediction(
                    history_preds=hist_preds,
                    history_grids=hist_grids,
                    g_target=g_curr,
                    order=cfg.forecast_order,
                )
                x = step_forward(x, v_forecast, g_curr, g_next, mode=schedule.mode)

                consecutive_skips += 1
                accumulated_smooth += float(last_smooth or 0.0)
                just_reflected = False

                telemetry.nfe_breakdown["skipped_steps"] += 1
                telemetry.curvature_trace.append(None)
                telemetry.smoothness_trace.append(None)
                telemetry.energy_trace.append(None)
                telemetry.step_actions.append(f"skip_o{cfg.forecast_order}")
                continue

            # Reset skip streak whenever a real forward evaluation happens
            consecutive_skips = 0
            accumulated_smooth = 0.0

            # ------------------------------------------------------------------
            # Module 2: Adaptive Unconditional Branch Pruning (2 NFE -> 1 NFE)
            # ------------------------------------------------------------------
            if cfg.static_mode:
                do_single = (
                    cfg.static_single_start is not None
                    and i >= cfg.static_single_start
                    and cached_g is not None
                )
            else:
                if (
                    cfg.enable_m2_branch_pruning
                    and not branch_pruned_active
                    and progress >= cfg.pruning_start_ratio
                    and cached_g is not None
                    and last_curv is not None
                    and last_energy is not None
                    and last_curv < cfg.tau_branch_curv
                    and last_energy < cfg.tau_branch_energy
                ):
                    branch_pruned_active = True
                do_single = branch_pruned_active and cached_g is not None

            if do_single:
                v_c = self._predict_single(x, t_curr, cond, telemetry, use_cond=True)
                # Smoothly decay cached guidance: v_u + gamma*(v_c - v_u) == v_c + (gamma - 1)*g
                cached_g = cached_g * float(cfg.cached_guidance_decay)
                v_eff = v_c + (cfg.gamma_1 - 1.0) * cached_g

                smooth = compute_relative_diff(v_eff, prev_v)
                x = step_forward(x, v_eff, g_curr, g_next, mode=schedule.mode)

                telemetry.nfe_breakdown["single_steps"] += 1
                telemetry.curvature_trace.append(None)
                telemetry.smoothness_trace.append(smooth)
                telemetry.energy_trace.append(None)
                telemetry.step_actions.append("single_pruned")

                last_smooth = smooth
                prev_v = v_eff
                just_reflected = False
                self._push_history(hist_preds, hist_grids, v_eff, g_curr)
                continue

            # ------------------------------------------------------------------
            # Standard Dual Forward (2 NFE) + Module 1 Hybrid Reflection
            # ------------------------------------------------------------------
            v_u, v_c = self._predict_dual(x, t_curr, cond, telemetry)
            g_vec = v_c - v_u
            v_g1 = v_u + cfg.gamma_1 * g_vec

            curv = compute_relative_diff(g_vec, prev_g)
            energy = compute_relative_energy(g_vec, v_c)

            in_reflect_win = (
                cfg.reflection_window[0] <= progress <= cfg.reflection_window[1]
                and i < total_steps - 1
            )

            if cfg.static_mode:
                do_exact_reflect = (i in static_exact_set) and (i < total_steps - 1)
            else:
                do_exact_reflect = (
                    cfg.enable_m1_hybrid_reflection
                    and in_reflect_win
                    and exact_count < cfg.max_exact_reflections
                    and curv is not None
                    and curv > cfg.tau_exact
                )

            if do_exact_reflect:
                # High-curvature bifurcation step: run exact explicit Zigzag reflection
                x_tilde = step_forward(x, v_g1, g_curr, g_next, mode=schedule.mode)
                t_next = schedule.timesteps[i + 1]
                v_inv = self._predict_inv(x_tilde, t_next, cond, telemetry)
                x_hat = step_inverse(x_tilde, v_inv, g_next, g_curr, mode=schedule.mode)

                v_u2, v_c2 = self._predict_dual(x_hat, t_curr, cond, telemetry)
                g_vec2 = v_c2 - v_u2
                v_eff = v_u2 + cfg.gamma_1 * g_vec2
                x = step_forward(x_hat, v_eff, g_curr, g_next, mode=schedule.mode)

                exact_count += 1
                just_reflected = True
                smooth = compute_relative_diff(v_eff, prev_v)

                telemetry.nfe_breakdown["exact_reflections"] += 1
                telemetry.step_actions.append("exact_zigzag")

                prev_g = g_vec2
                cached_g = g_vec2
                prev_v = v_eff
                last_curv = curv
                last_smooth = smooth
                last_energy = energy
                self._push_history(hist_preds, hist_grids, v_eff, g_curr)
            else:
                # Normal step: apply zero-cost Z^2 Temporal Semantic Surrogate if enabled
                use_surrogate = (
                    (cfg.enable_m1_hybrid_reflection or cfg.static_mode)
                    and prev_g is not None
                    and progress <= 0.85
                )
                if use_surrogate:
                    tss = compute_tss_correction(
                        g_curr=g_vec,
                        g_prev=prev_g,
                        gamma_1=cfg.gamma_1,
                        gamma_2=cfg.gamma_2,
                        eta=cfg.z2_eta,
                        max_norm_ratio=cfg.z2_max_norm_ratio,
                    )
                    v_eff = v_g1 + tss
                    telemetry.nfe_breakdown["z2_surrogate_steps"] += 1
                    telemetry.step_actions.append("dual_z2")
                else:
                    v_eff = v_g1
                    telemetry.nfe_breakdown["dual_steps"] += 1
                    telemetry.step_actions.append("standard_dual")

                smooth = compute_relative_diff(v_eff, prev_v)
                x = step_forward(x, v_eff, g_curr, g_next, mode=schedule.mode)

                just_reflected = False
                prev_g = g_vec
                cached_g = g_vec
                prev_v = v_eff
                last_curv = curv
                last_smooth = smooth
                last_energy = energy
                self._push_history(hist_preds, hist_grids, v_eff, g_curr)

            telemetry.curvature_trace.append(curv)
            telemetry.smoothness_trace.append(smooth)
            telemetry.energy_trace.append(energy)

        telemetry.extra["exact_reflection_count"] = exact_count
        telemetry.extra["branch_pruning_triggered"] = branch_pruned_active
        return x

    @staticmethod
    def _push_history(
        hist_preds: List[torch.Tensor],
        hist_grids: List[float],
        pred: torch.Tensor,
        grid_val: float,
        max_len: int = 3,
    ) -> None:
        hist_preds.append(pred)
        hist_grids.append(grid_val)
        if len(hist_preds) > max_len:
            hist_preds.pop(0)
            hist_grids.pop(0)
