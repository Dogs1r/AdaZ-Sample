from __future__ import annotations

from typing import Any, Dict
from ..models.base_adapter import BaseModelAdapter
from .base_sampler import BaseSampler
from .standard import StandardSampler
from .z_sampling import ZSamplingSampler
from .z2_sampling import Z2SamplingSampler
from .adaz_sampling import AdaZConfig, AdaZSampler


def build_sampler(
    adapter: BaseModelAdapter,
    baseline_name: str,
    baseline_cfg: Dict[str, Any],
    global_sampling_cfg: Dict[str, Any],
) -> BaseSampler:
    """Instantiate a configured sampler strategy from YAML config dictionaries."""
    method = str(baseline_cfg["method"]).lower()
    num_steps = int(baseline_cfg.get("num_steps", global_sampling_cfg.get("num_steps", 28)))
    gamma_1 = float(baseline_cfg.get("gamma_1", global_sampling_cfg.get("gamma_1", 5.5)))
    gamma_2 = float(baseline_cfg.get("gamma_2", global_sampling_cfg.get("gamma_2", 0.0)))

    if method == "standard":
        sampler = StandardSampler(
            adapter=adapter, num_steps=num_steps, gamma_1=gamma_1, gamma_2=gamma_2
        )
        sampler.method_name = baseline_name
        return sampler

    if method == "z_sampling":
        sampler = ZSamplingSampler(
            adapter=adapter,
            num_steps=num_steps,
            gamma_1=gamma_1,
            gamma_2=gamma_2,
            lambda_step=baseline_cfg.get("lambda_step"),
        )
        sampler.method_name = baseline_name
        return sampler

    if method == "z2_sampling":
        win = baseline_cfg.get("window", [0.0, 0.85])
        sampler = Z2SamplingSampler(
            adapter=adapter,
            num_steps=num_steps,
            gamma_1=gamma_1,
            gamma_2=gamma_2,
            window=(float(win[0]), float(win[1])),
            z2_eta=float(baseline_cfg.get("z2_eta", 0.5)),
            max_norm_ratio=float(baseline_cfg.get("max_norm_ratio", 0.5)),
        )
        sampler.method_name = baseline_name
        return sampler

    if method == "adaz_sampling":
        ref_win = baseline_cfg.get("reflection_window", [0.05, 0.60])
        cfg = AdaZConfig(
            gamma_1=gamma_1,
            gamma_2=gamma_2,
            enable_m1_hybrid_reflection=bool(baseline_cfg.get("enable_m1_hybrid_reflection", True)),
            reflection_window=(float(ref_win[0]), float(ref_win[1])),
            tau_exact=float(baseline_cfg.get("tau_exact", 0.18)),
            max_exact_reflections=int(baseline_cfg.get("max_exact_reflections", 4)),
            z2_eta=float(baseline_cfg.get("z2_eta", 0.5)),
            z2_max_norm_ratio=float(baseline_cfg.get("z2_max_norm_ratio", 0.5)),
            enable_m2_branch_pruning=bool(baseline_cfg.get("enable_m2_branch_pruning", True)),
            pruning_start_ratio=float(baseline_cfg.get("pruning_start_ratio", 0.65)),
            tau_branch_curv=float(baseline_cfg.get("tau_branch_curv", 0.08)),
            tau_branch_energy=float(baseline_cfg.get("tau_branch_energy", 0.25)),
            cached_guidance_decay=float(baseline_cfg.get("cached_guidance_decay", 0.85)),
            enable_m3_step_skipping=bool(baseline_cfg.get("enable_m3_step_skipping", True)),
            protected_first_steps=int(baseline_cfg.get("protected_first_steps", 3)),
            protected_last_steps=int(baseline_cfg.get("protected_last_steps", 2)),
            tau_skip=float(baseline_cfg.get("tau_skip", 0.08)),
            max_consecutive_skips=int(baseline_cfg.get("max_consecutive_skips", 1)),
            forecast_order=int(baseline_cfg.get("forecast_order", 1)),
            static_mode=bool(baseline_cfg.get("static_mode", False)),
            static_exact_steps=list(baseline_cfg.get("static_exact_steps", [])),
            static_skip_steps=list(baseline_cfg.get("static_skip_steps", [])),
            static_single_start=baseline_cfg.get("static_single_start"),
        )
        return AdaZSampler(
            adapter=adapter,
            num_steps=num_steps,
            config=cfg,
            method_tag=baseline_name,
        )

    raise ValueError(f"Unknown sampling method: {method}")
