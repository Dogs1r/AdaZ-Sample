from __future__ import annotations

from typing import List, Tuple
import torch
import torch.nn as nn
from PIL import Image

from .base_adapter import BaseModelAdapter, PromptConditioning, ScheduleSpec
from ..utils.seed import make_generator


def _parse_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping[dtype.lower()]


class SD35Adapter(BaseModelAdapter):
    """
    Adapter for Stable Diffusion 3 / 3.5 Medium & Large (MMDiT + Rectified Flow).

    Memory-safe design for 16GB GPUs (SD3.5-Medium) & 24GB GPUs (SD3.5-Large):
    When `offload_text_encoders=True`, text encoders (CLIP-L, CLIP-G, T5-XXL) are moved
    to CPU immediately after prompt encoding, keeping ONLY the MMDiT resident on GPU
    during the entire denoising loop for distortion-free wall-clock timing.
    """

    def __init__(
        self,
        model_id: str = "stabilityai/stable-diffusion-3.5-medium",
        device: str = "cuda",
        dtype: str | torch.dtype = "bfloat16",
        offload_text_encoders: bool = True,
        enable_vae_slicing: bool = True,
        enable_vae_tiling: bool = False,
    ) -> None:
        from pathlib import Path
        import glob, os
        from diffusers import StableDiffusion3Pipeline

        self.model_type = "flow_matching"
        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = _parse_dtype(dtype)
        self.offload_text_encoders = offload_text_encoders

        resolved_source = model_id
        if not Path(model_id).exists():
            from huggingface_hub.constants import HF_HUB_CACHE

            cache_dir = Path(HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}" / "snapshots"
            snaps = sorted(glob.glob(str(cache_dir / "*")))
            for snap in reversed(snaps):
                if (Path(snap) / "model_index.json").exists() and (Path(snap) / "transformer").exists():
                    resolved_source = snap
                    break

        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            resolved_source,
            torch_dtype=self.dtype,
        )
        if enable_vae_slicing:
            self.pipe.vae.enable_slicing()
        if enable_vae_tiling:
            self.pipe.vae.enable_tiling()

        if self.offload_text_encoders:
            # Keep transformer resident on GPU; move heavy text encoders on demand
            self.pipe.transformer.to(self.device)
            self.pipe.vae.to("cpu")
            self._move_text_encoders("cpu")
        else:
            self.pipe.to(self.device)

    @property
    def denoiser_module(self) -> nn.Module:
        return self.pipe.transformer

    def _move_text_encoders(self, target: str | torch.device) -> None:
        for attr in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            enc = getattr(self.pipe, attr, None)
            if enc is not None:
                enc.to(target)
        if str(target) == "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def encode_prompt(self, prompt: str, negative_prompt: str = "") -> PromptConditioning:
        if self.offload_text_encoders:
            # Temporarily move transformer to CPU only if VRAM is very tight (SD3.5-Large on 24GB)
            self.pipe.transformer.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._move_text_encoders(self.device)

        (
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
        ) = self.pipe.encode_prompt(
            prompt=prompt,
            prompt_2=prompt,
            prompt_3=prompt,
            negative_prompt=negative_prompt,
            negative_prompt_2=negative_prompt,
            negative_prompt_3=negative_prompt,
            do_classifier_free_guidance=True,
            device=self.device,
        )

        cond = self._pack_conditioning(
            prompt,
            negative_prompt,
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
        )

        if self.offload_text_encoders:
            self._move_text_encoders("cpu")
            self.pipe.transformer.to(self.device)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return cond

    @torch.inference_mode()
    def encode_prompts_batch(
        self, prompts: List[str], negative_prompt: str = ""
    ) -> List[PromptConditioning]:
        """Encode all prompts in one GPU pass, then permanently keep only MMDiT on GPU."""
        if self.offload_text_encoders:
            self.pipe.transformer.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._move_text_encoders(self.device)

        results: List[PromptConditioning] = []
        for prompt in prompts:
            (
                prompt_embeds,
                negative_prompt_embeds,
                pooled_prompt_embeds,
                negative_pooled_prompt_embeds,
            ) = self.pipe.encode_prompt(
                prompt=prompt,
                prompt_2=prompt,
                prompt_3=prompt,
                negative_prompt=negative_prompt,
                negative_prompt_2=negative_prompt,
                negative_prompt_3=negative_prompt,
                do_classifier_free_guidance=True,
                device=self.device,
            )
            # Store embeddings on CPU until each sample runs if many prompts, or directly on GPU
            results.append(
                self._pack_conditioning(
                    prompt,
                    negative_prompt,
                    prompt_embeds.to("cpu"),
                    negative_prompt_embeds.to("cpu"),
                    pooled_prompt_embeds.to("cpu"),
                    negative_pooled_prompt_embeds.to("cpu"),
                )
            )

        if self.offload_text_encoders:
            self._move_text_encoders("cpu")
            self.pipe.transformer.to(self.device)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return results

    def _pack_conditioning(
        self,
        prompt: str,
        negative_prompt: str,
        prompt_embeds: torch.Tensor,
        negative_prompt_embeds: torch.Tensor,
        pooled_prompt_embeds: torch.Tensor,
        negative_pooled_prompt_embeds: torch.Tensor,
    ) -> PromptConditioning:
        cond_kwargs = {
            "encoder_hidden_states": prompt_embeds,
            "pooled_projections": pooled_prompt_embeds,
        }
        uncond_kwargs = {
            "encoder_hidden_states": negative_prompt_embeds,
            "pooled_projections": negative_pooled_prompt_embeds,
        }
        dual_kwargs = {
            "encoder_hidden_states": torch.cat([negative_prompt_embeds, prompt_embeds], dim=0),
            "pooled_projections": torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0),
        }
        return PromptConditioning(
            prompt=prompt,
            negative_prompt=negative_prompt,
            cond_kwargs=cond_kwargs,
            uncond_kwargs=uncond_kwargs,
            dual_kwargs=dual_kwargs,
        )

    def _to_device_kwargs(self, kwargs: dict) -> dict:
        return {
            k: (v.to(self.device, dtype=self.dtype) if isinstance(v, torch.Tensor) else v)
            for k, v in kwargs.items()
        }

    def prepare_latents(self, height: int, width: int, seed: int) -> torch.Tensor:
        vae_scale = self.pipe.vae_scale_factor
        num_channels = self.pipe.transformer.config.in_channels
        shape = (1, num_channels, height // vae_scale, width // vae_scale)
        gen = make_generator(seed, self.device)
        return torch.randn(shape, generator=gen, device=self.device, dtype=self.dtype)

    def get_schedule(self, num_steps: int) -> ScheduleSpec:
        self.pipe.scheduler.set_timesteps(num_steps, device=self.device)
        timesteps = self.pipe.scheduler.timesteps.to(self.device)
        sigmas = self.pipe.scheduler.sigmas.to(self.device, dtype=torch.float32)
        return ScheduleSpec(mode="flow_matching", timesteps=timesteps, grid=sigmas)

    @torch.inference_mode()
    def predict_dual(
        self, x: torch.Tensor, timestep: torch.Tensor, cond: PromptConditioning
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_in = torch.cat([x, x], dim=0).to(self.device, dtype=self.dtype)
        t_in = timestep.reshape(1).expand(2).to(self.device)
        kwargs = self._to_device_kwargs(cond.dual_kwargs)
        noise_pred = self.pipe.transformer(
            hidden_states=x_in,
            timestep=t_in,
            return_dict=False,
            **kwargs,
        )[0]
        pred_uncond, pred_cond = noise_pred.chunk(2, dim=0)
        return pred_uncond, pred_cond

    @torch.inference_mode()
    def predict_single(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        cond: PromptConditioning,
        use_cond: bool = True,
    ) -> torch.Tensor:
        x_in = x.to(self.device, dtype=self.dtype)
        t_in = timestep.reshape(1).to(self.device)
        raw_kwargs = cond.cond_kwargs if use_cond else cond.uncond_kwargs
        kwargs = self._to_device_kwargs(raw_kwargs)
        return self.pipe.transformer(
            hidden_states=x_in,
            timestep=t_in,
            return_dict=False,
            **kwargs,
        )[0]

    @torch.inference_mode()
    def decode_latents(self, x0: torch.Tensor) -> Image.Image:
        if self.offload_text_encoders:
            self.pipe.vae.to(self.device)
        latents = (x0 / self.pipe.vae.config.scaling_factor) + self.pipe.vae.config.shift_factor
        image = self.pipe.vae.decode(latents.to(self.pipe.vae.dtype), return_dict=False)[0]
        pil_img = self.pipe.image_processor.postprocess(image, output_type="pil")[0]
        if self.offload_text_encoders:
            self.pipe.vae.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return pil_img
