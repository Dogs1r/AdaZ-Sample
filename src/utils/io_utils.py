from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence
import yaml
from PIL import Image, ImageDraw, ImageFont


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_prompts(path: str | Path) -> List[Dict[str, str]]:
    """
    Load prompts from JSON (list of dicts or strings), JSONL, or plain text file.
    Normalized output: [{"id": ..., "category": ..., "prompt": ...}, ...]
    """
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        items = []
        with open(p, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                items.append(_normalize_prompt_item(obj, idx))
        return items

    if p.suffix.lower() == ".json":
        with open(p, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, list):
            return [_normalize_prompt_item(obj, idx) for idx, obj in enumerate(raw)]
        raise ValueError(f"Unsupported JSON prompt format in {path}")

    items = []
    with open(p, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if line:
                items.append({"id": f"p_{idx:04d}", "category": "general", "prompt": line})
    return items


def _normalize_prompt_item(obj: Any, idx: int) -> Dict[str, str]:
    if isinstance(obj, str):
        return {"id": f"p_{idx:04d}", "category": "general", "prompt": obj}
    if isinstance(obj, dict):
        return {
            "id": str(obj.get("id", f"p_{idx:04d}")),
            "category": str(obj.get("category", obj.get("tag", "general"))),
            "prompt": str(obj["prompt"]),
        }
    raise ValueError(f"Invalid prompt entry at index {idx}: {obj!r}")


def append_jsonl(path: str | Path, record: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_comparison_grid(
    images: Sequence[Image.Image],
    labels: Sequence[str],
    title: str = "",
    tile_size: int = 512,
    header_height: int = 44,
    title_height: int = 38,
) -> Image.Image:
    """Create a horizontal labeled comparison strip for qualitative visual inspection."""
    n = len(images)
    assert n == len(labels) and n > 0
    top_pad = title_height if title else 0
    canvas = Image.new("RGB", (tile_size * n, top_pad + header_height + tile_size), color=(245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    if title:
        draw.text((12, 10), title[:140], fill=(20, 20, 20), font=font)

    for idx, (img, label) in enumerate(zip(images, labels)):
        x0 = idx * tile_size
        resized = img.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x0, top_pad + header_height))
        draw.rectangle([x0, top_pad, x0 + tile_size, top_pad + header_height], fill=(30, 30, 35))
        draw.text((x0 + 10, top_pad + 12), label, fill=(255, 255, 255), font=font)

    return canvas
