from __future__ import annotations

import argparse
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable model downloader with hf-xet hang protection.")
    parser.add_argument(
        "--model",
        type=str,
        default="sdxl",
        choices=["sdxl", "sd35_medium", "sd35_large", "pickscore", "clip"],
    )
    parser.add_argument("--mirror", action="store_true", help="Use https://hf-mirror.com instead of huggingface.co")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    # Disable hf-xet to prevent 0-MB proxy hangs on Windows
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    if args.mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    from huggingface_hub import snapshot_download

    specs = {
        "sdxl": {
            "repo_id": "stabilityai/stable-diffusion-xl-base-1.0",
            "allow_patterns": ["*.json", "*.txt", "*merges*", "*vocab*", "*fp16.safetensors"],
            "ignore_patterns": ["*onnx*", "*flax*", "*openvino*"],
        },
        "sd35_medium": {
            "repo_id": "stabilityai/stable-diffusion-3.5-medium",
            "allow_patterns": None,
            "ignore_patterns": ["*.bin", "*onnx*", "*flax*"],
        },
        "sd35_large": {
            "repo_id": "stabilityai/stable-diffusion-3.5-large",
            "allow_patterns": None,
            "ignore_patterns": ["*.bin", "*onnx*", "*flax*"],
        },
        "pickscore": {
            "repo_id": "yuvalkirstain/PickScore_v1",
            "allow_patterns": None,
            "ignore_patterns": None,
        },
        "clip": {
            "repo_id": "openai/clip-vit-large-patch14",
            "allow_patterns": ["*.json", "*.txt", "*merges*", "*vocab*", "*.safetensors", "pytorch_model.bin"],
            "ignore_patterns": ["*.h5", "*.msgpack", "*.ot"],
        },
    }

    spec = specs[args.model]
    print(f"Downloading {spec['repo_id']} (HF_HUB_DISABLE_XET=1, mirror={args.mirror})...")
    path = snapshot_download(
        repo_id=spec["repo_id"],
        allow_patterns=spec["allow_patterns"],
        ignore_patterns=spec["ignore_patterns"],
        max_workers=args.workers,
    )
    print(f"Done! Cached at: {path}")


if __name__ == "__main__":
    main()
