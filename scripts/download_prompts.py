from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import requests


ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = ROOT / "prompts"


def download_geneval() -> None:
    url = "https://raw.githubusercontent.com/djghosh13/geneval/main/prompts/evaluation_metadata.jsonl"
    out_raw = PROMPTS_DIR / "geneval_metadata.jsonl"
    out_norm = PROMPTS_DIR / "geneval_553.json"
    print(f"Downloading GenEval metadata from {url} ...")
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    out_raw.write_text(resp.text, encoding="utf-8")

    items = []
    for idx, line in enumerate(resp.text.splitlines()):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        items.append(
            {
                "id": f"geneval_{idx:04d}",
                "category": str(obj.get("tag", "general")),
                "prompt": str(obj["prompt"]),
            }
        )
    out_norm.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved GenEval: {len(items)} prompts -> {out_norm} & {out_raw}")


def download_drawbench() -> None:
    urls = [
        "https://huggingface.co/datasets/sayakpaul/drawbench/resolve/main/DrawBench%20Prompts%20-%20Sheet1.csv",
        "https://raw.githubusercontent.com/shashankvkt/DrawBench/main/DrawBench%20Prompts.csv",
    ]
    out_norm = PROMPTS_DIR / "drawbench_200.json"
    last_err = None
    for url in urls:
        try:
            print(f"Downloading DrawBench CSV from {url} ...")
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            reader = csv.DictReader(io.StringIO(resp.text))
            items = []
            for idx, row in enumerate(reader):
                prompt = (row.get("Prompts") or row.get("Prompt") or row.get("prompt") or "").strip()
                cat = (row.get("Category") or row.get("category") or "general").strip()
                if prompt:
                    items.append(
                        {
                            "id": f"drawbench_{idx:04d}",
                            "category": cat.lower().replace(" ", "_"),
                            "prompt": prompt,
                        }
                    )
            if len(items) >= 150:
                PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
                out_norm.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"Saved DrawBench: {len(items)} prompts -> {out_norm}")
                return
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to download DrawBench CSV: {last_err}")


def main() -> None:
    download_geneval()
    try:
        download_drawbench()
    except Exception as e:
        print(f"[WARN] DrawBench download skipped: {e}")


if __name__ == "__main__":
    main()
