from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

from ..utils.io_utils import load_jsonl, load_yaml, make_comparison_grid


METHOD_COLORS = {
    "standard": "#4b5563",
    "standard_fast": "#9ca3af",
    "z_sampling": "#7c3aed",
    "z2_sampling": "#2563eb",
    "z2_fast": "#60a5fa",
    "static_hybrid": "#d97706",
    "adaz_fast": "#10b981",
    "adaz_balanced": "#dc2626",
    "adaz_quality": "#991b1b",
}

ACTION_COLORS = {
    "standard_dual": "#9ca3af",
    "dual_z2": "#3b82f6",
    "z2_surrogate": "#3b82f6",
    "exact_zigzag": "#dc2626",
    "single_pruned": "#f59e0b",
    "skip_o0": "#10b981",
    "skip_o1": "#10b981",
    "skip_o2": "#059669",
}

ACTION_LABELS = {
    "standard_dual": "Standard Dual (2 NFE)",
    "dual_z2": "Z^2 Surrogate (2 NFE)",
    "exact_zigzag": "M1 Exact Zigzag (5 NFE)",
    "single_pruned": "M2 Single Pruned (1 NFE)",
    "skip_o1": "M3 Skip + Taylor (0 NFE)",
}


def _trace_to_arr(traces: List[List[Optional[float]]]) -> np.ndarray:
    max_len = max(len(t) for t in traces)
    arr = np.full((len(traces), max_len), np.nan, dtype=float)
    for r, t in enumerate(traces):
        for c, v in enumerate(t):
            if v is not None:
                arr[r, c] = float(v)
    return arr


def plot_method_trajectories_overlay(
    rows: List[dict],
    methods: Sequence[str],
    out_path: Path,
) -> None:
    """
    Figure A: Compare mean +/- 0.5*std trajectories of C_i (curvature), S_i (smoothness),
    and E_i (relative guidance energy) across methods to visualize how strategies alter
    denoising dynamics.
    """
    by_method: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        m = str(r.get("method", ""))
        if m in methods:
            by_method[m].append(r)

    if not by_method:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    specs = [
        ("curvature_trace", r"Guidance Curvature $C_i = \|g_i - g_{i-1}\|_2 / \|g_i\|_2$", "Guidance Curvature $C_i$ Across Methods"),
        ("smoothness_trace", r"Trajectory Smoothness $S_i = \|v_i - v_{i-1}\|_2 / \|v_i\|_2$", "Velocity Smoothness $S_i$ Across Methods"),
        ("energy_trace", r"Relative Guidance Energy $E_i = \|g_i\|_2 / \|v_c\|_2$", "Relative Guidance Energy $E_i$ Across Methods"),
    ]

    for ax, (key, ylabel, title) in zip(axes, specs):
        for m in methods:
            mrows = by_method.get(m, [])
            traces = [r.get(key, []) for r in mrows if r.get(key)]
            if not traces:
                continue
            arr = _trace_to_arr(traces)
            valid = ~np.all(np.isnan(arr), axis=0)
            xs = np.arange(arr.shape[1])[valid]
            if len(xs) == 0:
                continue
            mean = np.nanmean(arr[:, valid], axis=0)
            std = np.nanstd(arr[:, valid], axis=0)
            color = METHOD_COLORS.get(m, "#111827")
            ls = "--" if m == "standard" else "-"
            lw = 2.4 if m.startswith("adaz") else 1.8
            ax.plot(xs, mean, label=m, color=color, linestyle=ls, linewidth=lw)
            ax.fill_between(xs, np.maximum(mean - 0.5 * std, 0.0), mean + 0.5 * std, color=color, alpha=0.10)

        ax.set_xlabel("Denoising Step Index $i$")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5, loc="best")

    fig.suptitle("Denoising Trajectory Dynamics Comparison Across Sampling Methods", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_policy_trigger_timeline(
    rows: List[dict],
    prompt_id: str,
    target_method: str,
    thresholds: Optional[Dict[str, Any]],
    out_path: Path,
) -> None:
    """
    Figure B: Proof of policy activation & curve effect on a specific prompt.
    4 aligned panels:
      1. C_i (Standard vs AdaZ) + tau_exact threshold + red stars where M1 Exact Zigzag fired
      2. S_i (Standard vs AdaZ) + tau_skip threshold + green shaded spans where M3 Skip fired
      3. E_i (Standard vs AdaZ) + tau_branch_energy + orange shaded span where M2 Pruning fired
      4. Step-by-step action strip comparing all available methods on this prompt
    """
    prows = {str(r["method"]): r for r in rows if str(r["prompt_id"]) == str(prompt_id)}
    if target_method not in prows:
        return

    ada = prows[target_method]
    std = prows.get("standard")
    T = int(ada["num_steps"])
    xs = np.arange(T)
    actions = ada.get("step_actions", [])

    def _to_float_list(vals):
        return np.array([np.nan if v is None else float(v) for v in vals], dtype=float)

    c_ada = _to_float_list(ada.get("curvature_trace", [None] * T))
    s_ada = _to_float_list(ada.get("smoothness_trace", [None] * T))
    e_ada = _to_float_list(ada.get("energy_trace", [None] * T))

    c_std = _to_float_list(std.get("curvature_trace", [None] * T)) if std else None
    s_std = _to_float_list(std.get("smoothness_trace", [None] * T)) if std else None
    e_std = _to_float_list(std.get("energy_trace", [None] * T)) if std else None

    exact_steps = [i for i, a in enumerate(actions) if a == "exact_zigzag"]
    skip_steps = [i for i, a in enumerate(actions) if a.startswith("skip")]
    prune_steps = [i for i, a in enumerate(actions) if a == "single_pruned"]

    fig, axes = plt.subplots(4, 1, figsize=(12.5, 10.2), gridspec_kw={"height_ratios": [1.2, 1.2, 1.1, 1.25]}, sharex=True)

    # Panel 1: Curvature C_i & M1 Exact Zigzag triggers
    ax = axes[0]
    if c_std is not None:
        ax.plot(xs, c_std, color="#6b7280", linestyle="--", linewidth=1.7, label="Standard CFG $C_i$")
    ax.plot(xs, c_ada, color="#dc2626", marker="o", markersize=3.5, linewidth=2.0, label=f"{target_method} $C_i$")
    if thresholds and "tau_exact" in thresholds:
        ax.axhline(float(thresholds["tau_exact"]), color="#dc2626", linestyle=":", linewidth=1.4, label=rf"$\tau_{{\mathrm{{exact}}}}={thresholds['tau_exact']}$")
    if thresholds and "reflection_window" in thresholds:
        w0, w1 = thresholds["reflection_window"]
        ax.axvspan(w0 * (T - 1), w1 * (T - 1), color="#fee2e2", alpha=0.35, label="M1 Reflection Window")
    for idx in exact_steps:
        if not np.isnan(c_ada[idx]):
            ax.scatter([idx], [c_ada[idx]], color="#b91c1c", marker="*", s=190, zorder=6, label="M1 Exact Zigzag Fired" if idx == exact_steps[0] else None)
    ax.set_ylabel(r"Curvature $C_i$")
    ax.set_title(f"Policy Activation & Curve Impact — [{prompt_id} | {ada.get('category', '')}] \"{ada.get('prompt', '')[:95]}\"", fontsize=10.8, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2, loc="upper right", ncol=2)

    # Panel 2: Smoothness S_i & M3 Step Skipping triggers
    ax = axes[1]
    if s_std is not None:
        ax.plot(xs, s_std, color="#6b7280", linestyle="--", linewidth=1.7, label="Standard CFG $S_i$")
    ax.plot(xs, s_ada, color="#2563eb", marker="o", markersize=3.5, linewidth=2.0, label=f"{target_method} $S_i$")
    if thresholds and "tau_skip" in thresholds:
        ax.axhline(float(thresholds["tau_skip"]), color="#059669", linestyle=":", linewidth=1.4, label=rf"$\tau_{{\mathrm{{skip}}}}={thresholds['tau_skip']}$")
    for k, idx in enumerate(skip_steps):
        ax.axvspan(idx - 0.4, idx + 0.4, color="#a7f3d0", alpha=0.55, label="M3 Skipped + Taylor Forecast (0 NFE)" if k == 0 else None)
    ax.set_ylabel(r"Smoothness $S_i$")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2, loc="upper right", ncol=2)

    # Panel 3: Relative Guidance Energy E_i & M2 Branch Pruning triggers
    ax = axes[2]
    if e_std is not None:
        ax.plot(xs, e_std, color="#6b7280", linestyle="--", linewidth=1.7, label="Standard CFG $E_i$")
    ax.plot(xs, e_ada, color="#7c3aed", marker="o", markersize=3.5, linewidth=2.0, label=f"{target_method} $E_i$")
    if thresholds and "tau_branch_energy" in thresholds:
        ax.axhline(float(thresholds["tau_branch_energy"]), color="#d97706", linestyle=":", linewidth=1.4, label=rf"$\tau_{{\mathrm{{energy}}}}={thresholds['tau_branch_energy']}$")
    if prune_steps:
        ax.axvspan(min(prune_steps) - 0.4, max(prune_steps) + 0.4, color="#fde68a", alpha=0.45, label="M2 Uncond Pruned (1 NFE)")
    ax.set_ylabel(r"Guidance Energy $E_i$")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2, loc="upper right", ncol=2)

    # Panel 4: Multi-method step action timeline comparison
    ax = axes[3]
    ordered = [m for m in ("standard", "z_sampling", "z2_sampling", "static_hybrid", "adaz_balanced", "adaz_fast") if m in prows]
    for row_idx, m in enumerate(ordered):
        r = prows[m]
        acts = r.get("step_actions", [])
        for step_i, act in enumerate(acts):
            c = ACTION_COLORS.get(act, "#d1d5db")
            ax.barh(row_idx, 0.86, left=step_i - 0.43, height=0.62, color=c, edgecolor="white", linewidth=0.5)
        ax.text(
            T + 0.2,
            row_idx,
            f"NFE={r['total_nfe']} ({r['denoise_latency_ms']:.0f}ms)",
            va="center",
            fontsize=8.5,
            fontweight="bold" if m.startswith("adaz") else "normal",
        )
    ax.set_yticks(range(len(ordered)))
    ax.set_yticklabels(ordered, fontsize=9)
    ax.set_xlim(-0.6, T + 5.8)
    ax.set_xlabel("Denoising Step Index $i$")
    ax.set_title("Per-Step Action Schedule Comparison (NFE & Pure Denoising Latency)", fontsize=10)
    patches = [mpatches.Patch(color=ACTION_COLORS[k], label=v) for k, v in ACTION_LABELS.items()]
    ax.legend(handles=patches, loc="lower center", bbox_to_anchor=(0.45, -0.58), ncol=5, fontsize=8.0, frameon=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_nfe_by_category(rows: List[dict], method: str, out_path: Path) -> None:
    """Figure: Prompt-adaptive NFE allocation across prompt difficulty categories."""
    cat_nfes: Dict[str, List[int]] = defaultdict(list)
    std_nfes: List[int] = []
    for r in rows:
        if r.get("method") == method:
            cat_nfes[str(r.get("category", "general"))].append(int(r["total_nfe"]))
        if r.get("method") == "standard":
            std_nfes.append(int(r["total_nfe"]))

    if not cat_nfes:
        return

    cats = sorted(cat_nfes.keys(), key=lambda c: float(np.mean(cat_nfes[c])))
    means = [float(np.mean(cat_nfes[c])) for c in cats]
    stds = [float(np.std(cat_nfes[c])) for c in cats]

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    x = np.arange(len(cats))
    colors = ["#10b981" if c == "simple" else "#3b82f6" for c in cats]
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.85, edgecolor="#1e3a8a")
    if std_nfes:
        std_mean = float(np.mean(std_nfes))
        ax.axhline(std_mean, color="#dc2626", linestyle="--", linewidth=1.8, label=f"Standard CFG ({std_mean:.0f} NFE)")
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2.0, m + 1.0, f"{m:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.set_ylabel("Total NFE (Hook-Verified)")
    ax.set_title(f"Adaptive Compute Allocation by Prompt Category ({method})")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_curvature_comparison(rows: List[dict], method: str, out_path: Path) -> None:
    """Figure: Trajectory curvature C_i & smoothness S_i comparing simple vs. complex prompts."""
    simple_c, complex_c = [], []
    simple_s, complex_s = [], []
    for r in rows:
        if r.get("method") != method:
            continue
        ctrace = r.get("curvature_trace", [])
        strace = r.get("smoothness_trace", [])
        cat = str(r.get("category", "")).lower()
        if cat == "simple":
            if ctrace:
                simple_c.append(ctrace)
            if strace:
                simple_s.append(strace)
        else:
            if ctrace:
                complex_c.append(ctrace)
            if strace:
                complex_s.append(strace)

    if not simple_c and not complex_c:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    for ax, s_list, c_list, ylabel, title in [
        (axes[0], simple_c, complex_c, r"Guidance Curvature $C_i$", f"Simple vs. Complex Curvature $C_i$ ({method})"),
        (axes[1], simple_s, complex_s, r"Velocity Smoothness $S_i$", f"Simple vs. Complex Smoothness $S_i$ ({method})"),
    ]:
        if s_list:
            arr = _trace_to_arr(s_list)
            valid = ~np.all(np.isnan(arr), axis=0)
            xs = np.arange(arr.shape[1])[valid]
            m = np.nanmean(arr[:, valid], axis=0)
            sd = np.nanstd(arr[:, valid], axis=0)
            ax.plot(xs, m, label=f"Simple Prompts (n={len(s_list)})", color="#10b981", linewidth=2.3)
            ax.fill_between(xs, np.maximum(m - 0.5 * sd, 0.0), m + 0.5 * sd, color="#10b981", alpha=0.14)
        if c_list:
            arr = _trace_to_arr(c_list)
            valid = ~np.all(np.isnan(arr), axis=0)
            xs = np.arange(arr.shape[1])[valid]
            m = np.nanmean(arr[:, valid], axis=0)
            sd = np.nanstd(arr[:, valid], axis=0)
            ax.plot(xs, m, label=f"Complex / Multi-Object Prompts (n={len(c_list)})", color="#ef4444", linewidth=2.3)
            ax.fill_between(xs, np.maximum(m - 0.5 * sd, 0.0), m + 0.5 * sd, color="#ef4444", alpha=0.14)
        ax.set_xlabel("Denoising Step Index $i$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_pareto_frontier(metrics_summary_path: Path, metric_key: str, out_path: Path) -> None:
    """Figure: Quality vs. Average NFE AND Wall-Clock Latency Pareto frontier."""
    with open(metrics_summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    summary = data.get("summary", {})
    if not summary:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for ax, x_key, xlabel in [
        (axes[0], "total_nfe", "Average NFE (Lower is Faster)"),
        (axes[1], "denoise_latency_ms", "Pure Denoising Latency (ms, Lower is Faster)"),
    ]:
        label_offsets = {
            "standard_fast": (6, -12),
            "z2_fast": (6, 6),
            "static_hybrid": (-58, 10),
            "adaz_balanced": (8, -2),
            "adaz_fast": (-18, -16),
            "z2_sampling": (8, 5),
            "z_sampling": (-68, -14),
            "standard": (8, -4),
        }
        for method, stats in summary.items():
            if metric_key not in stats or x_key not in stats:
                continue
            is_ours = method.startswith("adaz")
            marker = "*" if is_ours else "o"
            size = 240 if is_ours else 95
            color = METHOD_COLORS.get(method, "#2563eb")
            ax.scatter(stats[x_key], stats[metric_key], s=size, marker=marker, color=color, edgecolor="black", linewidth=0.6, zorder=4)
            dx, dy = label_offsets.get(method, (6, 5))
            ax.annotate(
                method,
                (stats[x_key], stats[metric_key]),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=8.8,
                fontweight="bold" if is_ours else "normal",
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"{metric_key} (Higher is Better)")
        ax.set_title(f"{metric_key} vs. {x_key}")
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(f"Quality vs. Efficiency Pareto Frontier ({metric_key})", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def export_representative_grids(
    run_dir: Path,
    rows: List[dict],
    prompt_ids: Sequence[str],
    methods: Sequence[str],
    metrics_per_sample: Optional[List[dict]],
    out_dir: Path,
) -> List[Path]:
    """Create publication-ready visual strips with NFE, latency, and score overlays."""
    score_map: Dict[tuple, dict] = {}
    if metrics_per_sample:
        for s in metrics_per_sample:
            score_map[(str(s["prompt_id"]), str(s["method"]))] = s

    by_pid: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_pid[str(r["prompt_id"])][str(r["method"])] = r

    saved: List[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for pid in prompt_ids:
        pmap = by_pid.get(pid, {})
        imgs, labels = [], []
        prompt_text = ""
        for m in methods:
            rec = pmap.get(m)
            if not rec:
                continue
            prompt_text = rec.get("prompt", prompt_text)
            rel = rec.get("extra", {}).get("image_path")
            if not rel:
                continue
            p = Path(rel)
            if not p.is_absolute():
                p = run_dir / p
            if not p.exists():
                continue
            imgs.append(Image.open(p).convert("RGB"))
            sc = score_map.get((pid, m), {})
            sc_str = ""
            if "pickscore" in sc:
                sc_str = f" | PS={sc['pickscore']:.2f}"
            elif "clipscore" in sc:
                sc_str = f" | CLIP={sc['clipscore']:.1f}"
            labels.append(f"{m} | NFE={rec['total_nfe']} | {rec['denoise_latency_ms']/1000:.2f}s{sc_str}")
        if imgs:
            grid = make_comparison_grid(imgs, labels, title=f"[{pid}] {prompt_text}", tile_size=448)
            out_p = out_dir / f"grid_{pid}.png"
            grid.save(out_p)
            saved.append(out_p)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper diagnostic plots & visual grids from telemetry.")
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--config", type=str, default="", help="Optional YAML config to draw exact threshold lines")
    parser.add_argument("--method", type=str, default="adaz_balanced")
    parser.add_argument("--metric-key", type=str, default="pickscore")
    parser.add_argument("--timeline-prompts", type=str, default="simple_01,counting_01,color_attr_02,anatomy_02")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    fig_dir = run_dir / "figures"
    rows = load_jsonl(run_dir / "telemetry.jsonl")
    if not rows:
        raise FileNotFoundError(f"No telemetry found in {run_dir / 'telemetry.jsonl'}")

    thresholds = None
    if args.config:
        cfg = load_yaml(args.config)
        thresholds = cfg.get("baselines", {}).get(args.method)

    all_methods = ["standard", "z_sampling", "z2_sampling", "static_hybrid", "adaz_balanced", "adaz_fast"]
    plot_method_trajectories_overlay(rows, methods=all_methods, out_path=fig_dir / "trajectories_overlay_methods.png")
    plot_nfe_by_category(rows, method=args.method, out_path=fig_dir / f"nfe_by_category_{args.method}.png")
    plot_curvature_comparison(rows, method="standard", out_path=fig_dir / "curvature_simple_vs_complex.png")

    pids = [p.strip() for p in args.timeline_prompts.split(",") if p.strip()]
    for pid in pids:
        plot_policy_trigger_timeline(
            rows,
            prompt_id=pid,
            target_method=args.method,
            thresholds=thresholds,
            out_path=fig_dir / f"policy_timeline_{pid}_{args.method}.png",
        )

    metrics_file = run_dir / "metrics_summary.json"
    per_sample = None
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as f:
            mdata = json.load(f)
        per_sample = mdata.get("per_sample")
        plot_pareto_frontier(metrics_file, metric_key=args.metric_key, out_path=fig_dir / f"pareto_{args.metric_key}.png")

    export_representative_grids(
        run_dir=run_dir,
        rows=rows,
        prompt_ids=pids,
        methods=["standard", "z_sampling", "z2_sampling", "adaz_balanced", "adaz_fast"],
        metrics_per_sample=per_sample,
        out_dir=fig_dir / "grids",
    )

    print(f"Saved all diagnostic figures and grids to {fig_dir}")


if __name__ == "__main__":
    main()
