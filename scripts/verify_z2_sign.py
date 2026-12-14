from __future__ import annotations

import argparse
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_single import create_adapter
from src.eval.metrics_pref import PreferenceScorer
from src.samplers import StandardSampler, Z2SamplingSampler, ZSamplingSampler
from src.utils.io_utils import load_prompts, load_yaml
from src.utils.seed import set_deterministic_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Z^2 TSS sign (+eta vs -eta) against true Z-Sampling.")
    parser.add_argument("--config", type=str, default="configs/sdxl_base.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_deterministic_seed(args.seed)
    cfg = load_yaml(args.config)
    adapter = create_adapter(cfg, use_mock=False, device="cuda")

    T = int(cfg["sampling"]["num_steps"])
    g1 = float(cfg["sampling"]["gamma_1"])
    g2 = float(cfg["sampling"]["gamma_2"])
    lam = int(cfg["baselines"]["z_sampling"].get("lambda_step", int(0.6 * T)))
    h, w = int(cfg["model"]["height"]), int(cfg["model"]["width"])

    target_ids = ("counting_01", "counting_02", "color_attr_03", "color_attr_04", "spatial_01")
    items = [p for p in load_prompts("prompts/debug_20.json") if p["id"] in target_ids]
    conds = adapter.encode_prompts_batch([p["prompt"] for p in items])

    out = Path("outputs") / f"z2_sign_check_{cfg['model']['adapter']}"
    out.mkdir(parents=True, exist_ok=True)

    std_lat, z_lat = {}, {}
    for it, c in zip(items, conds):
        r_s = StandardSampler(adapter, T, g1).sample(it["prompt"], h, w, args.seed, cond=c, decode=True)
        r_z = ZSamplingSampler(adapter, T, g1, g2, lam).sample(it["prompt"], h, w, args.seed, cond=c, decode=True)
        std_lat[it["id"]] = r_s.latents.float().flatten().cpu()
        z_lat[it["id"]] = r_z.latents.float().flatten().cpu()
        assert r_s.image is not None and r_z.image is not None
        r_s.image.save(out / f"{it['id']}_std.png")
        r_z.image.save(out / f"{it['id']}_z.png")

    # Free adapter GPU memory if needed before loading scorer on 16GB GPU
    candidates = [
        ("standard", None),
        ("z_sampling", "z"),
        ("z2_eta_-0.50", -0.50),
        ("z2_eta_-0.25", -0.25),
        ("z2_eta_-0.15", -0.15),
        ("z2_eta_+0.15", +0.15),
        ("z2_eta_+0.25", +0.25),
        ("z2_eta_+0.50", +0.50),
    ]
    cos_records = {}
    for name, eta in candidates:
        cos_list = []
        for it, c in zip(items, conds):
            if eta is None:
                cos_list.append(0.0)
            elif eta == "z":
                cos_list.append(1.0)
            else:
                r = Z2SamplingSampler(adapter, T, g1, g2, (0.0, 0.85), z2_eta=float(eta)).sample(
                    it["prompt"], h, w, args.seed, cond=c, decode=True
                )
                assert r.image is not None
                r.image.save(out / f"{it['id']}_{name}.png")
                d_z = z_lat[it["id"]] - std_lat[it["id"]]
                d_m = r.latents.float().flatten().cpu() - std_lat[it["id"]]
                cos = float(torch.nn.functional.cosine_similarity(d_m.unsqueeze(0), d_z.unsqueeze(0)).item())
                cos_list.append(cos)
        cos_records[name] = sum(cos_list) / len(cos_list)

    del adapter
    torch.cuda.empty_cache()

    scorer = PreferenceScorer(["pickscore", "clipscore"], device="cuda")
    print(f"\n=== Z^2 Sign Verification on {cfg['model']['model_id']} (5 hard prompts) ===")
    print(f"{'Method':<14s} | {'cos_to_Z':>9s} | {'PickScore':>9s} | {'CLIPScore':>9s}")
    print("-" * 52)
    for name, eta in candidates:
        ps, cs = [], []
        for it in items:
            suffix = "std" if eta is None else ("z" if eta == "z" else name)
            sc = scorer.score_one(out / f"{it['id']}_{suffix}.png", it["prompt"])
            ps.append(sc["pickscore"])
            cs.append(sc["clipscore"])
        print(
            f"{name:<14s} | {cos_records[name]:+9.4f} | "
            f"{sum(ps)/len(ps):9.3f} | {sum(cs)/len(cs):9.3f}"
        )


if __name__ == "__main__":
    main()
