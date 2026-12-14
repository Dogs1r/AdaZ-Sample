from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List
import torch
from PIL import Image

from ..utils.io_utils import load_jsonl


class PreferenceScorer:
    """
    Modular wrapper for common human-preference & text-alignment metrics:
      - PickScore (`yuvalkirstain/PickScore_v1`)
      - CLIPScore (`laion/CLIP-ViT-H-14-laion2B-s32B-b79K` or open_clip)
      - HPSv2 (`hpsv2` package)
      - ImageReward (`ImageReward` package)

    Each scorer is lazily loaded so you only need to install the metrics you use.
    """

    def __init__(self, metrics: List[str], device: str = "cuda") -> None:
        self.metrics = [m.lower() for m in metrics]
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self._models: Dict[str, object] = {}

        if "pickscore" in self.metrics:
            self._init_pickscore()
        if "clipscore" in self.metrics:
            self._init_clipscore()
        if "hpsv2" in self.metrics:
            self._init_hpsv2()
        if "imagereward" in self.metrics:
            self._init_imagereward()
        if "lpips" in self.metrics:
            self._init_lpips()

    def _init_lpips(self) -> None:
        import lpips  # type: ignore

        self._models["lpips"] = lpips.LPIPS(net="alex").eval().to(self.device)

    @torch.inference_mode()
    def score_lpips_pair(self, img_path: Path, ref_path: Path) -> float:
        import numpy as np

        if "lpips" not in self._models:
            return float("nan")
        fn = self._models["lpips"]
        def _load(p: Path) -> torch.Tensor:
            arr = np.array(Image.open(p).convert("RGB").resize((512, 512)), dtype=np.float32) / 127.5 - 1.0
            return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return float(fn(_load(img_path), _load(ref_path)).item())

    def _init_pickscore(self) -> None:
        from transformers import AutoModel, AutoProcessor

        proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
        model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").eval().to(self.device)
        self._models["pickscore"] = (proc, model)

    def _init_clipscore(self) -> None:
        from transformers import CLIPModel, CLIPProcessor

        model_id = "openai/clip-vit-large-patch14"
        proc = CLIPProcessor.from_pretrained(model_id)
        model = CLIPModel.from_pretrained(model_id).eval().to(self.device)
        self._models["clipscore"] = (proc, model)

    def _init_hpsv2(self) -> None:
        import hpsv2  # type: ignore

        self._models["hpsv2"] = hpsv2

    def _init_imagereward(self) -> None:
        import ImageReward as RM  # type: ignore

        self._models["imagereward"] = RM.load("ImageReward-v1.0", device=self.device)

    @torch.inference_mode()
    def score_one(self, image_path: Path, prompt: str) -> Dict[str, float]:
        img = Image.open(image_path).convert("RGB")
        out: Dict[str, float] = {}

        if "pickscore" in self._models:
            proc, model = self._models["pickscore"]
            img_in = proc(images=img, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
            txt_in = proc(text=prompt, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
            img_emb = model.get_image_features(**img_in)
            if not isinstance(img_emb, torch.Tensor):
                img_emb = img_emb.pooler_output
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
            txt_emb = model.get_text_features(**txt_in)
            if not isinstance(txt_emb, torch.Tensor):
                txt_emb = txt_emb.pooler_output
            txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
            score = (model.logit_scale.exp() * (txt_emb @ img_emb.T)).item()
            out["pickscore"] = float(score)

        if "clipscore" in self._models:
            proc, model = self._models["clipscore"]
            inputs = proc(text=[prompt], images=img, return_tensors="pt", padding=True, truncation=True).to(self.device)
            outputs = model(**inputs)
            out["clipscore"] = float(outputs.logits_per_image[0, 0].item())

        if "hpsv2" in self._models:
            hpsv2 = self._models["hpsv2"]
            res = hpsv2.score(str(image_path), prompt, hps_version="v2.1")
            out["hpsv2"] = float(res[0] if isinstance(res, (list, tuple)) else res)

        if "imagereward" in self._models:
            rm = self._models["imagereward"]
            out["imagereward"] = float(rm.score(prompt, str(image_path)))

        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute PickScore / HPSv2 / ImageReward / CLIPScore on benchmark outputs.")
    parser.add_argument("--run-dir", type=str, required=True, help="Directory containing telemetry.jsonl and images/")
    parser.add_argument("--metrics", type=str, default="pickscore,clipscore", help="Comma-separated metric names")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    rows = load_jsonl(run_dir / "telemetry.jsonl")
    if not rows:
        raise FileNotFoundError(f"No records found in {run_dir / 'telemetry.jsonl'}")

    metric_list = [m.strip() for m in args.metrics.split(",") if m.strip()]
    scorer = PreferenceScorer(metric_list, device=args.device)

    # Map reference image path per prompt_id from `standard` baseline for LPIPS computation
    ref_img_by_pid: Dict[str, Path] = {}
    for row in rows:
        if row.get("method") == "standard":
            img_rel = row.get("extra", {}).get("image_path")
            if img_rel:
                p = Path(img_rel)
                if not p.is_absolute():
                    p = run_dir / p
                if p.exists():
                    ref_img_by_pid[row["prompt_id"]] = p

    per_method: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    scored_rows = []
    for row in rows:
        img_rel = row.get("extra", {}).get("image_path")
        if not img_rel:
            continue
        img_path = Path(img_rel)
        if not img_path.is_absolute():
            img_path = run_dir / img_path
        if not img_path.exists():
            continue

        scores = scorer.score_one(img_path, row["prompt"])
        if "lpips" in metric_list and row["prompt_id"] in ref_img_by_pid:
            if row["method"] == "standard":
                scores["lpips_vs_std"] = 0.0
            else:
                scores["lpips_vs_std"] = scorer.score_lpips_pair(img_path, ref_img_by_pid[row["prompt_id"]])
        rec = {
            "prompt_id": row["prompt_id"],
            "method": row["method"],
            "total_nfe": row["total_nfe"],
            "denoise_latency_ms": row["denoise_latency_ms"],
            **scores,
        }
        scored_rows.append(rec)
        for k, v in scores.items():
            per_method[row["method"]][k].append(v)
        per_method[row["method"]]["total_nfe"].append(float(row["total_nfe"]))
        per_method[row["method"]]["denoise_latency_ms"].append(float(row["denoise_latency_ms"]))

    summary = {}
    for method, mdict in per_method.items():
        summary[method] = {k: sum(vals) / max(len(vals), 1) for k, vals in mdict.items()}

    # Compute per-metric Win-Rate against the `standard` baseline (key metric in Z-Sampling paper)
    std_by_pid = {r["prompt_id"]: r for r in scored_rows if r["method"] == "standard"}
    if std_by_pid:
        win_counts: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        for r in scored_rows:
            if r["method"] == "standard" or r["prompt_id"] not in std_by_pid:
                continue
            base = std_by_pid[r["prompt_id"]]
            for mk in metric_list:
                if mk in r and mk in base:
                    win_counts[r["method"]][mk].append(1.0 if r[mk] > base[mk] else 0.0)
        for method, wdict in win_counts.items():
            for mk, wins in wdict.items():
                summary[method][f"{mk}_winrate_vs_std"] = sum(wins) / max(len(wins), 1)

    out_path = Path(args.out) if args.out else (run_dir / "metrics_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_sample": scored_rows}, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved metrics summary to {out_path}")


if __name__ == "__main__":
    main()
