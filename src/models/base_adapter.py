from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import torch
import torch.nn as nn
from PIL import Image


@dataclass
class PromptConditioning:
    """Model-agnostic container holding conditional, unconditional, and batched-dual inputs."""

    prompt: str
    negative_prompt: str
    cond_kwargs: Dict[str, Any]
    uncond_kwargs: Dict[str, Any]
    dual_kwargs: Dict[str, Any]


@dataclass
class ScheduleSpec:
    """
    Unified schedule representation across Flow Matching (SD3.5) and DDIM (SDXL).

    - For mode == "flow_matching":
        timesteps: shape [T], passed directly to transformer
        grid:      sigmas of shape [T + 1], strictly decreasing from ~1.0 to 0.0
    - For mode == "ddim":
        timesteps: shape [T], integer timesteps passed directly to UNet
        grid:      alphas_cumprod of shape [T + 1], strictly increasing to 1.0
    """

    mode: str
    timesteps: torch.Tensor
    grid: torch.Tensor

    @property
    def num_steps(self) -> int:
        return int(len(self.timesteps))


class BaseModelAdapter(ABC):
    """Unified interface decoupling sampling algorithms from concrete diffusion/flow backbones."""

    model_type: str  # "flow_matching" | "ddim"
    model_id: str
    device: torch.device
    dtype: torch.dtype

    @property
    @abstractmethod
    def denoiser_module(self) -> nn.Module:
        """Return the underlying UNet or MMDiT nn.Module for ground-truth NFE hook attachment."""

    @abstractmethod
    def encode_prompt(self, prompt: str, negative_prompt: str = "") -> PromptConditioning:
        """Encode a single text prompt (and negative prompt) into model conditioning tensors."""

    def encode_prompts_batch(
        self, prompts: List[str], negative_prompt: str = ""
    ) -> List[PromptConditioning]:
        """
        Encode multiple prompts up front. Subclasses like SD35Adapter override this
        to offload heavy text encoders (T5-XXL) once after encoding all prompts.
        """
        return [self.encode_prompt(p, negative_prompt=negative_prompt) for p in prompts]

    @abstractmethod
    def prepare_latents(self, height: int, width: int, seed: int) -> torch.Tensor:
        """Generate deterministic initial noise latent x_T for fair cross-method comparison."""

    @abstractmethod
    def get_schedule(self, num_steps: int) -> ScheduleSpec:
        """Construct the deterministic timestep/sigma or timestep/alpha_bar schedule."""

    @abstractmethod
    def predict_dual(
        self, x: torch.Tensor, timestep: torch.Tensor, cond: PromptConditioning
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one batched-2 forward pass returning (pred_uncond, pred_cond). Counts as +2 NFE."""

    @abstractmethod
    def predict_single(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        cond: PromptConditioning,
        use_cond: bool = True,
    ) -> torch.Tensor:
        """Run one batch-1 forward pass returning either pred_cond or pred_uncond. Counts as +1 NFE."""

    @abstractmethod
    def decode_latents(self, x0: torch.Tensor) -> Image.Image:
        """Decode final latent x_0 into a PIL RGB image (excluded from denoising latency)."""

    def scale_model_input(self, x: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """Optional scheduler input scaling hook (identity for FlowMatch and DDIM)."""
        return x
