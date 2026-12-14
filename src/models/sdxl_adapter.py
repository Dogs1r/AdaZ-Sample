from __future__ import annotations

from typing import Tuple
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


class SDXLAdapter(BaseModelAdapter):
    """
    Adapter for Stable Diffusion XL (U-Net + deterministic DDIMScheduler).
    Fits comfortably inside 16GB GPU VRAM (~7GB FP16) with zero CPU offload.
    """

    def __init__(
        self,
        model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
        device: str = "cuda",
        dtype: str | torch.dtype = "float16",
        height: int = 1024,
        width: int = 1024,
        enable_vae_slicing: bool = True,
        enable_vae_tiling: bool = False,
    ) -> None:
        from pathlib import Path
        import glob, os
        from diffusers import StableDiffusionXLPipeline, DDIMScheduler

        self.model_type = "ddim"
        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = _parse_dtype(dtype)
        self.default_height = height
        self.default_width = width

        # Prefer local HF snapshot directly when already cached (avoids Hub check on unused files like vae_1_0)
        resolved_source = model_id
        if not Path(model_id).exists():
            from huggingface_hub.constants import HF_HUB_CACHE

            cache_dir = Path(HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}" / "snapshots"
            snaps = sorted(glob.glob(str(cache_dir / "*")))
            for snap in reversed(snaps):
                if (Path(snap) / "model_index.json").exists() and (Path(snap) / "unet").exists():
                    resolved_source = snap
                    break

        load_kwargs = {"torch_dtype": self.dtype, "use_safetensors": True}
        if self.dtype == torch.float16:
            load_kwargs["variant"] = "fp16"
        try:
            self.pipe = StableDiffusionXLPipeline.from_pretrained(resolved_source, **load_kwargs)
        except Exception:
            load_kwargs.pop("variant", None)
            self.pipe = StableDiffusionXLPipeline.from_pretrained(resolved_source, **load_kwargs)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        if enable_vae_slicing:
            self.pipe.vae.enable_slicing()
        if enable_vae_tiling:
            self.pipe.vae.enable_tiling()
        self.pipe.to(self.device)
        if self.pipe.vae.dtype == torch.float16 and getattr(self.pipe.vae.config, "force_upcast", False):
            self.pipe.vae.to(dtype=torch.float32)

    @property
    def denoiser_module(self) -> nn.Module:
        return self.pipe.unet

    @torch.inference_mode()
    def encode_prompt(self, prompt: str, negative_prompt: str = "") -> PromptConditioning:
        (
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
        ) = self.pipe.encode_prompt(
            prompt=prompt,
            prompt_2=prompt,
            device=self.device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
            negative_prompt=negative_prompt,
            negative_prompt_2=negative_prompt,
        )

        text_encoder_proj_dim = (
            self.pipe.text_encoder_2.config.projection_dim
            if getattr(self.pipe, "text_encoder_2", None) is not None
            else int(pooled_prompt_embeds.shape[-1])
        )
        add_time_ids = self.pipe._get_add_time_ids(
            (self.default_height, self.default_width),
            (0, 0),
            (self.default_height, self.default_width),
            dtype=prompt_embeds.dtype,
            text_encoder_projection_dim=text_encoder_proj_dim,
        ).to(self.device)

        cond_kwargs = {
            "encoder_hidden_states": prompt_embeds,
            "added_cond_kwargs": {
                "text_embeds": pooled_prompt_embeds,
                "time_ids": add_time_ids,
            },
        }
        uncond_kwargs = {
            "encoder_hidden_states": negative_prompt_embeds,
            "added_cond_kwargs": {
                "text_embeds": negative_pooled_prompt_embeds,
                "time_ids": add_time_ids,
            },
        }
        dual_kwargs = {
            "encoder_hidden_states": torch.cat([negative_prompt_embeds, prompt_embeds], dim=0),
            "added_cond_kwargs": {
                "text_embeds": torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0),
                "time_ids": torch.cat([add_time_ids, add_time_ids], dim=0),
            },
        }
        return PromptConditioning(
            prompt=prompt,
            negative_prompt=negative_prompt,
            cond_kwargs=cond_kwargs,
            uncond_kwargs=uncond_kwargs,
            dual_kwargs=dual_kwargs,
        )

    def prepare_latents(self, height: int, width: int, seed: int) -> torch.Tensor:
        vae_scale = self.pipe.vae_scale_factor
        num_channels = self.pipe.unet.config.in_channels
        shape = (1, num_channels, height // vae_scale, width // vae_scale)
        gen = make_generator(seed, self.device)
        latents = torch.randn(shape, generator=gen, device=self.device, dtype=self.dtype)
        return latents * self.pipe.scheduler.init_noise_sigma

    def get_schedule(self, num_steps: int) -> ScheduleSpec:
        self.pipe.scheduler.set_timesteps(num_steps, device=self.device)
        timesteps = self.pipe.scheduler.timesteps.to(self.device)
        alphas_all = self.pipe.scheduler.alphas_cumprod.to(self.device, dtype=torch.float32)
        step_alphas = alphas_all[timesteps.long()]
        final_alpha = torch.tensor([1.0], device=self.device, dtype=torch.float32)
        grid = torch.cat([step_alphas, final_alpha], dim=0)
        return ScheduleSpec(mode="ddim", timesteps=timesteps, grid=grid)

    @torch.inference_mode()
    def predict_dual(
        self, x: torch.Tensor, timestep: torch.Tensor, cond: PromptConditioning
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_in = torch.cat([x, x], dim=0).to(self.device, dtype=self.dtype)
        noise_pred = self.pipe.unet(
            x_in,
            timestep,
            encoder_hidden_states=cond.dual_kwargs["encoder_hidden_states"],
            added_cond_kwargs=cond.dual_kwargs["added_cond_kwargs"],
            return_dict=False,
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
        kwargs = cond.cond_kwargs if use_cond else cond.uncond_kwargs
        return self.pipe.unet(
            x_in,
            timestep,
            encoder_hidden_states=kwargs["encoder_hidden_states"],
            added_cond_kwargs=kwargs["added_cond_kwargs"],
            return_dict=False,
        )[0]

    @torch.inference_mode()
    def decode_latents(self, x0: torch.Tensor) -> Image.Image:
        latents = x0.to(self.pipe.vae.dtype)
        image = self.pipe.vae.decode(
            latents / self.pipe.vae.config.scaling_factor, return_dict=False
        )[0]
        return self.pipe.image_processor.postprocess(image, output_type="pil")[0]
