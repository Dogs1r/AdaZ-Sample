from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple
import torch
from PIL import Image

from ..models.base_adapter import BaseModelAdapter, PromptConditioning, ScheduleSpec
from ..utils.profiler import DenoiseProfiler, NFECounterHook, SamplingTelemetry


def compute_relative_diff(curr: torch.Tensor, prev: Optional[torch.Tensor], eps: float = 1e-6) -> Optional[float]:
    """Compute normalized L2 change ||curr - prev||_2 / (||curr||_2 + eps) in FP32."""
    if prev is None:
        return None
    c = curr.float()
    p = prev.float()
    num = torch.linalg.vector_norm(c - p).item()
    den = torch.linalg.vector_norm(c).item() + eps
    return float(num / den)


def compute_relative_energy(g: torch.Tensor, v_cond: torch.Tensor, eps: float = 1e-6) -> float:
    """Compute relative guidance energy ||g||_2 / (||v_cond||_2 + eps) in FP32."""
    num = torch.linalg.vector_norm(g.float()).item()
    den = torch.linalg.vector_norm(v_cond.float()).item() + eps
    return float(num / den)


@dataclass
class SamplerResult:
    image: Optional[Image.Image]
    latents: torch.Tensor
    telemetry: SamplingTelemetry


class BaseSampler(ABC):
    """
    Base class wrapping all sampling strategies with identical:
    - deterministic latent initialization
    - pure-denoising CUDA Event profiling
    - PyTorch forward_pre_hook ground-truth NFE verification
    - structured Telemetry logging
    """

    method_name: str = "base"

    def __init__(
        self,
        adapter: BaseModelAdapter,
        num_steps: int = 28,
        gamma_1: float = 5.5,
        gamma_2: float = 0.0,
    ) -> None:
        self.adapter = adapter
        self.num_steps = int(num_steps)
        self.gamma_1 = float(gamma_1)
        self.gamma_2 = float(gamma_2)

    def _predict_dual(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        cond: PromptConditioning,
        telemetry: SamplingTelemetry,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        telemetry.total_nfe += 2
        return self.adapter.predict_dual(x, timestep, cond)

    def _predict_single(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        cond: PromptConditioning,
        telemetry: SamplingTelemetry,
        use_cond: bool = True,
    ) -> torch.Tensor:
        telemetry.total_nfe += 1
        return self.adapter.predict_single(x, timestep, cond, use_cond=use_cond)

    @abstractmethod
    def _run_loop(
        self,
        latents: torch.Tensor,
        schedule: ScheduleSpec,
        cond: PromptConditioning,
        telemetry: SamplingTelemetry,
    ) -> torch.Tensor:
        """Execute the denoising loop and return final clean latent x_0."""

    @torch.inference_mode()
    def sample(
        self,
        prompt: str,
        height: int = 1024,
        width: int = 1024,
        seed: int = 42,
        negative_prompt: str = "",
        cond: Optional[PromptConditioning] = None,
        prompt_id: str = "",
        category: str = "",
        decode: bool = True,
        verify_nfe: bool = True,
    ) -> SamplerResult:
        if cond is None:
            cond = self.adapter.encode_prompt(prompt, negative_prompt=negative_prompt)

        latents = self.adapter.prepare_latents(height=height, width=width, seed=seed)
        schedule = self.adapter.get_schedule(self.num_steps)

        telemetry = SamplingTelemetry(
            prompt_id=prompt_id,
            prompt=prompt,
            category=category,
            method=self.method_name,
            model_id=self.adapter.model_id,
            seed=seed,
            num_steps=schedule.num_steps,
        )

        with NFECounterHook(self.adapter.denoiser_module) as nfe_hook:
            with DenoiseProfiler(self.adapter.device) as prof:
                x0 = self._run_loop(latents, schedule, cond, telemetry)

        telemetry.denoise_latency_ms = prof.latency_ms
        telemetry.peak_vram_gb = prof.peak_vram_gb
        telemetry.hook_verified_nfe = nfe_hook.actual_nfe

        if verify_nfe and telemetry.total_nfe != nfe_hook.actual_nfe:
            raise RuntimeError(
                f"NFE accounting mismatch in {self.method_name}: "
                f"self-reported={telemetry.total_nfe} vs hook={nfe_hook.actual_nfe}"
            )

        image = self.adapter.decode_latents(x0) if decode else None
        return SamplerResult(image=image, latents=x0, telemetry=telemetry)
