from __future__ import annotations

from typing import List, Tuple
import torch
import torch.nn as nn
from PIL import Image

from .base_adapter import BaseModelAdapter, PromptConditioning, ScheduleSpec
from ..utils.seed import make_generator


class _MockDenoiser(nn.Module):
    """
    Lightweight deterministic synthetic denoiser used for offline unit tests and
    sanity checks. Produces realistic smooth/curved velocity or noise fields so
    NFE hooks, invertibility, and adaptive routing can be verified without GPUs
    or multi-GB checkpoints.
    """

    def __init__(self, channels: int = 4) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        nn.init.eye_(self.conv2.weight.squeeze(-1).squeeze(-1))
        with torch.no_grad():
            self.conv1.weight.zero_()
            for c in range(channels):
                self.conv1.weight[c, c, 1, 1] = 0.35

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        cond_scale: torch.Tensor,
        complexity: torch.Tensor,
    ) -> torch.Tensor:
        # Smooth spatial transformation + time-dependent curvature modulation
        t_norm = (timestep.float() / 1000.0).view(-1, 1, 1, 1).to(hidden_states.dtype)
        base = self.conv2(torch.tanh(self.conv1(hidden_states)))
        # Guidance direction rotates faster when complexity > 0.5 (simulates hard prompts)
        freq = 1.0 + 10.0 * complexity.view(-1, 1, 1, 1).to(hidden_states.dtype)
        angle = freq * (1.0 - t_norm)
        guide_dir = (
            torch.sin(angle) * hidden_states
            + torch.cos(angle) * torch.roll(hidden_states, shifts=1, dims=1)
        )
        scale = cond_scale.view(-1, 1, 1, 1).to(hidden_states.dtype)
        return 0.6 * hidden_states + 0.25 * base + 0.35 * scale * (0.2 + 0.8 * t_norm) * guide_dir


class MockModelAdapter(BaseModelAdapter):
    """
    Zero-download mock adapter supporting both `flow_matching` and `ddim` modes.
    """

    def __init__(
        self,
        mode: str = "flow_matching",
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        latent_channels: int = 4,
        latent_size: int = 16,
    ) -> None:
        assert mode in ("flow_matching", "ddim"), f"Unknown mode: {mode}"
        self.model_type = mode
        self.model_id = f"mock-{mode}"
        self.device = torch.device(device)
        self.dtype = dtype
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        self._denoiser = _MockDenoiser(channels=latent_channels).to(self.device, dtype=self.dtype).eval()

    @property
    def denoiser_module(self) -> nn.Module:
        return self._denoiser

    def encode_prompt(self, prompt: str, negative_prompt: str = "") -> PromptConditioning:
        low = prompt.lower()
        is_complex = any(
            k in low
            for k in ("three", "four", "five", "two", "left", "right", "wearing", "holding", "fingers", "mars")
        )
        comp_val = 0.9 if is_complex else 0.15
        cond_kwargs = {
            "cond_scale": torch.tensor([1.0], device=self.device, dtype=self.dtype),
            "complexity": torch.tensor([comp_val], device=self.device, dtype=self.dtype),
        }
        uncond_kwargs = {
            "cond_scale": torch.tensor([0.0], device=self.device, dtype=self.dtype),
            "complexity": torch.tensor([comp_val], device=self.device, dtype=self.dtype),
        }
        dual_kwargs = {
            "cond_scale": torch.tensor([0.0, 1.0], device=self.device, dtype=self.dtype),
            "complexity": torch.tensor([comp_val, comp_val], device=self.device, dtype=self.dtype),
        }
        return PromptConditioning(
            prompt=prompt,
            negative_prompt=negative_prompt,
            cond_kwargs=cond_kwargs,
            uncond_kwargs=uncond_kwargs,
            dual_kwargs=dual_kwargs,
        )

    def prepare_latents(self, height: int, width: int, seed: int) -> torch.Tensor:
        gen = make_generator(seed, self.device)
        return torch.randn(
            (1, self.latent_channels, self.latent_size, self.latent_size),
            generator=gen,
            device=self.device,
            dtype=self.dtype,
        )

    def get_schedule(self, num_steps: int) -> ScheduleSpec:
        if self.model_type == "flow_matching":
            sigmas = torch.linspace(1.0, 0.0, num_steps + 1, device=self.device, dtype=torch.float32)
            timesteps = sigmas[:-1] * 1000.0
            return ScheduleSpec(mode="flow_matching", timesteps=timesteps, grid=sigmas)
        else:
            timesteps = torch.linspace(999, 0, num_steps, device=self.device).long()
            # Realistic monotonic cosine-like alpha_bar schedule
            s = torch.linspace(0.0, 1.0, num_steps + 1, device=self.device, dtype=torch.float32)
            alphas_bar = torch.clamp(0.01 + 0.99 * (s ** 1.6), min=1e-4, max=1.0)
            alphas_bar[-1] = 1.0
            return ScheduleSpec(mode="ddim", timesteps=timesteps, grid=alphas_bar)

    @torch.inference_mode()
    def predict_dual(
        self, x: torch.Tensor, timestep: torch.Tensor, cond: PromptConditioning
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_in = torch.cat([x, x], dim=0)
        t_in = timestep.reshape(1).expand(2).to(self.device)
        out = self._denoiser(x_in, t_in, **cond.dual_kwargs)
        pred_uncond, pred_cond = out.chunk(2, dim=0)
        return pred_uncond, pred_cond

    @torch.inference_mode()
    def predict_single(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        cond: PromptConditioning,
        use_cond: bool = True,
    ) -> torch.Tensor:
        t_in = timestep.reshape(1).to(self.device)
        kwargs = cond.cond_kwargs if use_cond else cond.uncond_kwargs
        return self._denoiser(x, t_in, **kwargs)

    def decode_latents(self, x0: torch.Tensor) -> Image.Image:
        img = x0[0, :3].detach().float().cpu()
        img = (img - img.min()) / (img.max() - img.min() + 1e-6)
        arr = (img.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype("uint8")
        return Image.fromarray(arr).resize((256, 256), Image.Resampling.NEAREST)
