from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_single import create_adapter
from src.samplers import build_sampler
from src.utils.io_utils import append_jsonl, load_jsonl, load_prompts, load_yaml
from src.utils.seed import set_deterministic_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full multi-method benchmark with resume & exact profiling.")
    parser.add_argument("--config", type=str, default="configs/sd35_medium.yaml")
    parser.add_argument("--prompts", type=str, default="prompts/debug_20.json")
    parser.add_argument(
        "--methods",
        type=str,
        default="standard,standard_fast,z_sampling,z2_sampling,z2_fast,adaz_fast,adaz_balanced",
    )
    parser.add_argument("--max-prompts", type=int, default=0, help="0 means run all prompts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs before timing")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-dir", type=str, default="outputs/bench_run")
    parser.add_argument("--mock", action="store_true", help="Offline dry-run with MockModelAdapter")
    args = parser.parse_args()

    set_deterministic_seed(args.seed)
    cfg = load_yaml(args.config)
    prompt_items = load_prompts(args.prompts)
    if args.max_prompts > 0:
        prompt_items = prompt_items[: args.max_prompts]

    methods: List[str] = [m.strip() for m in args.methods.split(",") if m.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = out_dir / "telemetry.jsonl"

    # Resume support: detect already completed (prompt_id, method) pairs
    completed: Set[Tuple[str, str]] = set()
    for row in load_jsonl(telemetry_path):
        completed.add((str(row["prompt_id"]), str(row["method"])))
    if completed:
        print(f"Resuming run: {len(completed)} (prompt_id, method) pairs already completed.")

    device = "cpu" if args.mock else args.device
    adapter = create_adapter(cfg, use_mock=args.mock, device=device)

    # Batch-encode all prompts up front so SD3.5 offloads T5-XXL ONCE before denoising!
    neg_prompt = str(cfg["sampling"].get("negative_prompt", ""))
    print(f"Encoding {len(prompt_items)} prompts...")
    conds = adapter.encode_prompts_batch([p["prompt"] for p in prompt_items], negative_prompt=neg_prompt)

    height = int(cfg["model"]["height"])
    width = int(cfg["model"]["width"])

    # GPU Warmup (excluded from recorded telemetry)
    if args.warmup > 0 and prompt_items:
        warm_sampler = build_sampler(adapter, "standard", cfg["baselines"]["standard"], cfg["sampling"])
        for _ in range(args.warmup):
            warm_sampler.sample(
                prompt=prompt_items[0]["prompt"],
                height=height,
                width=width,
                seed=args.seed,
                cond=conds[0],
                decode=False,
                verify_nfe=True,
            )

    summary_nfe: Dict[str, List[int]] = defaultdict(list)
    summary_ms: Dict[str, List[float]] = defaultdict(list)

    for m in methods:
        if m not in cfg["baselines"]:
            raise KeyError(f"Method '{m}' not defined in {args.config}")
        sampler = build_sampler(adapter, m, cfg["baselines"][m], cfg["sampling"])
        img_dir = out_dir / "images" / m
        img_dir.mkdir(parents=True, exist_ok=True)

        pbar = tqdm(zip(prompt_items, conds), total=len(prompt_items), desc=f"Method: {m}")
        for item, cond in pbar:
            pid = item["id"]
            if (pid, m) in completed:
                continue

            res = sampler.sample(
                prompt=item["prompt"],
                height=height,
                width=width,
                seed=args.seed,
                cond=cond,
                prompt_id=pid,
                category=item["category"],
                decode=True,
                verify_nfe=True,
            )
            rel_img_path = Path("images") / m / f"{pid}.png"
            assert res.image is not None
            res.image.save(out_dir / rel_img_path)

            t = res.telemetry
            t.extra["image_path"] = rel_img_path.as_posix()
            append_jsonl(telemetry_path, t.to_dict())

            summary_nfe[m].append(t.total_nfe)
            summary_ms[m].append(t.denoise_latency_ms)
            pbar.set_postfix({"nfe": t.total_nfe, "ms": f"{t.denoise_latency_ms:.0f}"})

    print("\n=== Benchmark Efficiency Summary (Newly Completed) ===")
    for m in methods:
        if summary_nfe[m]:
            print(
                f"{m:<16s} | n={len(summary_nfe[m]):4d} | "
                f"mean_NFE={np.mean(summary_nfe[m]):6.2f} +/- {np.std(summary_nfe[m]):5.2f} | "
                f"mean_latency={np.mean(summary_ms[m]):7.1f} ms"
            )
    print(f"All telemetry saved to: {telemetry_path}")


if __name__ == "__main__":
    main()
