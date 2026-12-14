from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.mock_adapter import MockModelAdapter
from src.samplers import build_sampler
from src.utils.io_utils import load_yaml, make_comparison_grid
from src.utils.seed import set_deterministic_seed


def create_adapter(cfg: dict, use_mock: bool, device: str):
    mcfg = cfg["model"]
    if use_mock:
        mode = "flow_matching" if mcfg["adapter"] == "sd35" else "ddim"
        return MockModelAdapter(mode=mode, device=device)

    if mcfg["adapter"] == "sd35":
        from src.models.sd35_adapter import SD35Adapter

        return SD35Adapter(
            model_id=mcfg["model_id"],
            device=device,
            dtype=mcfg["dtype"],
            offload_text_encoders=bool(mcfg.get("offload_text_encoders", True)),
            enable_vae_slicing=bool(mcfg.get("enable_vae_slicing", True)),
            enable_vae_tiling=bool(mcfg.get("enable_vae_tiling", False)),
        )
    if mcfg["adapter"] == "sdxl":
        from src.models.sdxl_adapter import SDXLAdapter

        return SDXLAdapter(
            model_id=mcfg["model_id"],
            device=device,
            dtype=mcfg["dtype"],
            height=int(mcfg["height"]),
            width=int(mcfg["width"]),
            enable_vae_slicing=bool(mcfg.get("enable_vae_slicing", True)),
            enable_vae_tiling=bool(mcfg.get("enable_vae_tiling", False)),
        )
    raise ValueError(f"Unsupported adapter: {mcfg['adapter']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-prompt side-by-side visual comparison.")
    parser.add_argument("--config", type=str, default="configs/sd35_medium.yaml")
    parser.add_argument(
        "--prompt",
        type=str,
        default="three red apples and two green pears arranged on a white plate, photorealistic",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="standard,z_sampling,z2_sampling,adaz_fast,adaz_balanced",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-dir", type=str, default="outputs/single_demo")
    parser.add_argument("--mock", action="store_true", help="Use offline mock adapter for dry-run testing")
    args = parser.parse_args()

    set_deterministic_seed(args.seed)
    cfg = load_yaml(args.config)
    device = "cpu" if args.mock else args.device
    adapter = create_adapter(cfg, use_mock=args.mock, device=device)

    methods: List[str] = [m.strip() for m in args.methods.split(",") if m.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cond = adapter.encode_prompt(args.prompt, negative_prompt=cfg["sampling"].get("negative_prompt", ""))
    height = int(cfg["model"]["height"])
    width = int(cfg["model"]["width"])

    images = []
    labels = []
    print(f"\nPrompt: {args.prompt}")
    print("-" * 86)
    print(f"{'Method':<16s} | {'NFE':>5s} | {'Hook':>5s} | {'Latency (ms)':>12s} | {'VRAM (GB)':>9s} | Breakdown")
    print("-" * 86)

    for m in methods:
        if m not in cfg["baselines"]:
            raise KeyError(f"Method '{m}' not found in {args.config} baselines.")
        sampler = build_sampler(adapter, m, cfg["baselines"][m], cfg["sampling"])
        res = sampler.sample(
            prompt=args.prompt,
            height=height,
            width=width,
            seed=args.seed,
            cond=cond,
            prompt_id="single",
            decode=True,
            verify_nfe=True,
        )
        t = res.telemetry
        assert res.image is not None
        res.image.save(out_dir / f"{m}.png")
        images.append(res.image)
        labels.append(f"{m} | NFE={t.total_nfe} | {t.denoise_latency_ms:.0f}ms")
        print(
            f"{m:<16s} | {t.total_nfe:5d} | {t.hook_verified_nfe:5d} | "
            f"{t.denoise_latency_ms:12.1f} | {t.peak_vram_gb:9.2f} | {t.nfe_breakdown}"
        )

    grid = make_comparison_grid(images, labels, title=f"Prompt: {args.prompt}")
    grid_path = out_dir / "comparison_grid.png"
    grid.save(grid_path)
    print("-" * 86)
    print(f"Saved individual outputs & grid to: {grid_path}")


if __name__ == "__main__":
    main()
