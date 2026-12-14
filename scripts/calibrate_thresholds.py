from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_single import create_adapter
from src.samplers import StandardSampler, Z2SamplingSampler
from src.utils.io_utils import load_prompts, load_yaml
from src.utils.seed import set_deterministic_seed


def main() -> None:
    """
    Principled quantile-based hyperparameter calibration on a small calibration set
    (e.g. prompts/debug_20.json). Runs Standard CFG once to collect real C_i, S_i, E_i
    distributions and outputs recommended AdaZ thresholds (Fast / Balanced / Quality)
    without tuning on test benchmarks.
    """
    parser = argparse.ArgumentParser(description="Calibrate AdaZ thresholds via trajectory quantiles.")
    parser.add_argument("--config", type=str, default="configs/sdxl_base.yaml")
    parser.add_argument("--prompts", type=str, default="prompts/debug_20.json")
    parser.add_argument("--max-prompts", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out", type=str, default="outputs/calibration/quantiles.json")
    parser.add_argument("--sweep-eta", action="store_true", help="Also run quick Z^2 eta sweep images")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    set_deterministic_seed(args.seed)
    cfg = load_yaml(args.config)
    items = load_prompts(args.prompts)[: args.max_prompts]
    device = "cpu" if args.mock else args.device
    adapter = create_adapter(cfg, use_mock=args.mock, device=device)

    T = int(cfg["sampling"]["num_steps"])
    gamma_1 = float(cfg["sampling"]["gamma_1"])
    neg = str(cfg["sampling"].get("negative_prompt", ""))
    height = int(cfg["model"]["height"])
    width = int(cfg["model"]["width"])

    conds = adapter.encode_prompts_batch([x["prompt"] for x in items], negative_prompt=neg)
    sampler = StandardSampler(adapter=adapter, num_steps=T, gamma_1=gamma_1)

    early_curvs: List[float] = []
    late_curvs: List[float] = []
    late_energies: List[float] = []
    mid_smooths: List[float] = []
    simple_curvs: List[float] = []
    complex_curvs: List[float] = []

    for item, cond in zip(items, conds):
        res = sampler.sample(
            prompt=item["prompt"],
            height=height,
            width=width,
            seed=args.seed,
            cond=cond,
            prompt_id=item["id"],
            category=item["category"],
            decode=False,
            verify_nfe=True,
        )
        t = res.telemetry
        for i in range(T):
            prog = i / max(T - 1, 1)
            c = t.curvature_trace[i]
            s = t.smoothness_trace[i]
            e = t.energy_trace[i]
            if c is not None:
                if 0.05 <= prog <= 0.60:
                    early_curvs.append(float(c))
                    if item["category"] == "simple":
                        simple_curvs.append(float(c))
                    else:
                        complex_curvs.append(float(c))
                if prog >= 0.65:
                    late_curvs.append(float(c))
            if e is not None and prog >= 0.65:
                late_energies.append(float(e))
            if s is not None and 3 <= i < T - 2:
                mid_smooths.append(float(s))

    def q(vals: List[float], pcts: List[int]) -> dict:
        if not vals:
            return {}
        arr = np.array(vals, dtype=float)
        return {f"p{p}": round(float(np.percentile(arr, p)), 4) for p in pcts}

    stats = {
        "model_id": cfg["model"]["model_id"],
        "num_prompts": len(items),
        "num_steps": T,
        "early_curvature_C": q(early_curvs, [25, 50, 70, 80, 90]),
        "early_curv_simple_mean": round(float(np.mean(simple_curvs)), 4) if simple_curvs else None,
        "early_curv_complex_mean": round(float(np.mean(complex_curvs)), 4) if complex_curvs else None,
        "late_curvature_C": q(late_curvs, [25, 50, 75]),
        "late_energy_E": q(late_energies, [25, 50, 75]),
        "mid_smoothness_S": q(mid_smooths, [15, 25, 35, 50, 65]),
    }

    recommended = {
        "adaz_fast": {
            "tau_exact": stats["early_curvature_C"].get("p90", 0.22),
            "max_exact_reflections": 2,
            "tau_branch_curv": stats["late_curvature_C"].get("p75", 0.12),
            "tau_branch_energy": stats["late_energy_E"].get("p75", 0.35),
            "tau_skip": stats["mid_smoothness_S"].get("p50", 0.12),
            "max_consecutive_skips": 2,
        },
        "adaz_balanced": {
            "tau_exact": stats["early_curvature_C"].get("p80", 0.16),
            "max_exact_reflections": 4,
            "tau_branch_curv": stats["late_curvature_C"].get("p50", 0.08),
            "tau_branch_energy": stats["late_energy_E"].get("p50", 0.25),
            "tau_skip": stats["mid_smoothness_S"].get("p35", 0.08),
            "max_consecutive_skips": 1,
        },
        "adaz_quality": {
            "tau_exact": stats["early_curvature_C"].get("p70", 0.12),
            "max_exact_reflections": 6,
            "tau_branch_curv": stats["late_curvature_C"].get("p25", 0.06),
            "tau_branch_energy": stats["late_energy_E"].get("p25", 0.20),
            "tau_skip": stats["mid_smoothness_S"].get("p15", 0.04),
            "max_consecutive_skips": 1,
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"stats": stats, "recommended_thresholds": recommended}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(json.dumps(payload, indent=2, ensure_ascii=False))

    if args.sweep_eta:
        eta_dir = out_path.parent / "eta_sweep"
        eta_dir.mkdir(parents=True, exist_ok=True)
        for eta in (0.1, 0.25, 0.5, 0.8):
            z2 = Z2SamplingSampler(adapter=adapter, num_steps=T, gamma_1=gamma_1, z2_eta=eta)
            for item, cond in zip(items[:4], conds[:4]):
                res = z2.sample(
                    prompt=item["prompt"],
                    height=height,
                    width=width,
                    seed=args.seed,
                    cond=cond,
                    decode=True,
                    verify_nfe=True,
                )
                assert res.image is not None
                res.image.save(eta_dir / f"{item['id']}_eta{eta:.2f}.png")
        print(f"Saved Z^2 eta sweep images to {eta_dir}")


if __name__ == "__main__":
    main()
