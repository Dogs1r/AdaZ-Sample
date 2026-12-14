from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from ..utils.io_utils import load_jsonl


def export_geneval_layout(run_dir: Path, geneval_metadata_jsonl: Path, method: str, out_dir: Path) -> None:
    """
    Convert benchmark output images for a given `method` into the official GenEval
    directory structure expected by `evaluation/evaluate_images.py`:
      out_dir/
        00000/
          metadata.jsonl
          samples/0000.png
    """
    rows = [r for r in load_jsonl(run_dir / "telemetry.jsonl") if r.get("method") == method]
    by_prompt = {r["prompt"]: r for r in rows}

    meta_lines = load_jsonl(geneval_metadata_jsonl)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported = 0

    for idx, meta in enumerate(meta_lines):
        rec = by_prompt.get(meta["prompt"])
        if rec is None:
            continue
        img_rel = rec.get("extra", {}).get("image_path")
        if not img_rel:
            continue
        img_path = Path(img_rel)
        if not img_path.is_absolute():
            img_path = run_dir / img_path
        if not img_path.exists():
            continue

        item_dir = out_dir / f"{idx:05d}"
        sample_dir = item_dir / "samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        with open(item_dir / "metadata.jsonl", "w", encoding="utf-8") as f:
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
        shutil.copy2(img_path, sample_dir / "0000.png")
        exported += 1

    print(f"Exported {exported}/{len(meta_lines)} images for method='{method}' into {out_dir}")


def summarize_geneval_results(results_jsonl: Path) -> Dict[str, float]:
    """Parse official GenEval `results.jsonl` into per-category and overall accuracy."""
    rows = load_jsonl(results_jsonl)
    by_tag: Dict[str, List[float]] = defaultdict(list)
    for row in rows:
        tag = str(row.get("tag", "unknown"))
        correct = 1.0 if row.get("correct", False) else 0.0
        by_tag[tag].append(correct)

    summary = {tag: (sum(v) / max(len(v), 1)) for tag, v in sorted(by_tag.items())}
    if summary:
        summary["overall"] = sum(summary.values()) / len(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="GenEval export & result summarizer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--run-dir", type=str, required=True)
    p_exp.add_argument("--metadata", type=str, required=True, help="Official GenEval evaluation_metadata.jsonl")
    p_exp.add_argument("--method", type=str, required=True)
    p_exp.add_argument("--out-dir", type=str, required=True)

    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--results", type=str, required=True, help="GenEval output results.jsonl")

    args = parser.parse_args()
    if args.cmd == "export":
        export_geneval_layout(Path(args.run_dir), Path(args.metadata), args.method, Path(args.out_dir))
    elif args.cmd == "summarize":
        res = summarize_geneval_results(Path(args.results))
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
