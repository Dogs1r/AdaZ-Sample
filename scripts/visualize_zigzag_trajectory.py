from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_single import create_adapter
from src.samplers.adaz_sampling import AdaZConfig
from src.samplers.base_sampler import compute_relative_diff, compute_relative_energy
from src.samplers.solver_ops import forecast_prediction, step_forward, step_inverse
from src.samplers.z2_sampling import compute_tss_correction
from src.utils.io_utils import load_yaml
from src.utils.seed import set_deterministic_seed


def capture_trajectories(
    adapter,
    prompt: str,
    cfg: dict,
    seed: int = 42,
) -> Dict[str, List[Tuple[float, torch.Tensor, str]]]:
    """
    Capture exact intermediate latent trajectories (step_index_float, latent_cpu_fp32, event_tag)
    including explicit zigzag micro-cycles (t -> t+1_tilde -> t_hat -> t+1) for:
      - standard
      - z_sampling
      - z2_sampling
      - adaz_balanced
    """
    scfg = cfg["sampling"]
    T = int(scfg["num_steps"])
    gamma_1 = float(scfg["gamma_1"])
    gamma_2 = float(scfg["gamma_2"])
    h = int(cfg["model"]["height"])
    w = int(cfg["model"]["width"])

    cond = adapter.encode_prompt(prompt, negative_prompt=str(scfg.get("negative_prompt", "")))
    schedule = adapter.get_schedule(T)
    x_init = adapter.prepare_latents(h, w, seed)

    results: Dict[str, List[Tuple[float, torch.Tensor, str]]] = {}

    def _rec(buf, step_pos: float, tensor: torch.Tensor, tag: str) -> None:
        # Downsample spatially (4x4 avg pool) to keep PCA fast and capture global semantic trajectory
        pooled = torch.nn.functional.avg_pool2d(tensor.detach().float(), kernel_size=4).cpu().flatten()
        buf.append((float(step_pos), pooled, tag))

    # 1. Standard CFG
    buf = []
    x = x_init.clone()
    _rec(buf, 0.0, x, "start")
    for i in range(T):
        t_c = schedule.timesteps[i]
        gc, gn = float(schedule.grid[i]), float(schedule.grid[i + 1])
        vu, vc = adapter.predict_dual(x, t_c, cond)
        v = vu + gamma_1 * (vc - vu)
        x = step_forward(x, v, gc, gn, schedule.mode)
        _rec(buf, i + 1.0, x, "standard_dual")
    results["standard"] = buf

    # 2. Explicit Z-Sampling (capture full micro-cycle: x_t -> x_tilde -> x_hat -> x_{t+1})
    buf = []
    x = x_init.clone()
    _rec(buf, 0.0, x, "start")
    lam = int(cfg["baselines"]["z_sampling"].get("lambda_step", 20))
    for i in range(T):
        t_c = schedule.timesteps[i]
        gc, gn = float(schedule.grid[i]), float(schedule.grid[i + 1])
        vu, vc = adapter.predict_dual(x, t_c, cond)
        v1 = vu + gamma_1 * (vc - vu)
        if i < min(lam, T - 1):
            x_tilde = step_forward(x, v1, gc, gn, schedule.mode)
            _rec(buf, i + 1.0, x_tilde, "z_denoise1")
            v_inv = adapter.predict_single(x_tilde, schedule.timesteps[i + 1], cond, use_cond=False)
            x_hat = step_inverse(x_tilde, v_inv, gn, gc, schedule.mode)
            _rec(buf, float(i), x_hat, "z_invert")
            vu2, vc2 = adapter.predict_dual(x_hat, t_c, cond)
            v2 = vu2 + gamma_1 * (vc2 - vu2)
            x = step_forward(x_hat, v2, gc, gn, schedule.mode)
            _rec(buf, i + 1.0, x, "z_denoise2")
        else:
            x = step_forward(x, v1, gc, gn, schedule.mode)
            _rec(buf, i + 1.0, x, "standard_dual")
    results["z_sampling"] = buf

    # 3. Z^2-Sampling
    buf = []
    x = x_init.clone()
    _rec(buf, 0.0, x, "start")
    prev_g = None
    z2_eta = float(cfg["baselines"]["z2_sampling"].get("z2_eta", 0.5))
    for i in range(T):
        prog = i / max(T - 1, 1)
        t_c = schedule.timesteps[i]
        gc, gn = float(schedule.grid[i]), float(schedule.grid[i + 1])
        vu, vc = adapter.predict_dual(x, t_c, cond)
        g = vc - vu
        v = vu + gamma_1 * g
        if prog <= 0.85 and prev_g is not None:
            v = v + compute_tss_correction(g, prev_g, gamma_1, gamma_2, eta=z2_eta)
            tag = "z2_surrogate"
        else:
            tag = "standard_dual"
        x = step_forward(x, v, gc, gn, schedule.mode)
        _rec(buf, i + 1.0, x, tag)
        prev_g = g
    results["z2_sampling"] = buf

    # 4. AdaZ-Balanced (capture exact micro-cycles when M1 triggers, plus M2/M3 tags!)
    bcfg = cfg["baselines"]["adaz_balanced"]
    acfg = AdaZConfig(
        gamma_1=gamma_1,
        gamma_2=gamma_2,
        reflection_window=tuple(bcfg["reflection_window"]),
        tau_exact=float(bcfg["tau_exact"]),
        max_exact_reflections=int(bcfg["max_exact_reflections"]),
        z2_eta=float(bcfg["z2_eta"]),
        pruning_start_ratio=float(bcfg["pruning_start_ratio"]),
        tau_branch_curv=float(bcfg["tau_branch_curv"]),
        tau_branch_energy=float(bcfg["tau_branch_energy"]),
        cached_guidance_decay=float(bcfg["cached_guidance_decay"]),
        protected_first_steps=int(bcfg["protected_first_steps"]),
        protected_last_steps=int(bcfg["protected_last_steps"]),
        tau_skip=float(bcfg["tau_skip"]),
        max_consecutive_skips=int(bcfg["max_consecutive_skips"]),
        forecast_order=int(bcfg["forecast_order"]),
    )

    buf = []
    x = x_init.clone()
    _rec(buf, 0.0, x, "start")
    prev_g = prev_v = cached_g = None
    last_curv = last_smooth = last_energy = None
    hist_preds, hist_grids = [], []
    exact_cnt = consec_skips = 0
    acc_smooth = 0.0
    just_reflected = branch_pruned = False

    for i in range(T):
        prog = i / max(T - 1, 1)
        t_c = schedule.timesteps[i]
        gc, gn = float(schedule.grid[i]), float(schedule.grid[i + 1])

        can_skip = (
            i >= acfg.protected_first_steps
            and i < T - acfg.protected_last_steps
            and len(hist_preds) >= 2
            and not just_reflected
        )
        if can_skip and consec_skips < acfg.max_consecutive_skips and last_smooth is not None and (acc_smooth + last_smooth) < acfg.tau_skip:
            vf = forecast_prediction(hist_preds, hist_grids, gc, order=acfg.forecast_order)
            x = step_forward(x, vf, gc, gn, schedule.mode)
            _rec(buf, i + 1.0, x, "skip")
            consec_skips += 1
            acc_smooth += float(last_smooth)
            just_reflected = False
            continue

        consec_skips = 0
        acc_smooth = 0.0

        if (
            not branch_pruned
            and prog >= acfg.pruning_start_ratio
            and cached_g is not None
            and last_curv is not None
            and last_energy is not None
            and last_curv < acfg.tau_branch_curv
            and last_energy < acfg.tau_branch_energy
        ):
            branch_pruned = True

        if branch_pruned and cached_g is not None:
            vc = adapter.predict_single(x, t_c, cond, use_cond=True)
            cached_g = cached_g * acfg.cached_guidance_decay
            v_eff = vc + (acfg.gamma_1 - 1.0) * cached_g
            last_smooth = compute_relative_diff(v_eff, prev_v)
            x = step_forward(x, v_eff, gc, gn, schedule.mode)
            _rec(buf, i + 1.0, x, "single_pruned")
            prev_v = v_eff
            just_reflected = False
            hist_preds.append(v_eff); hist_grids.append(gc)
            if len(hist_preds) > 3: hist_preds.pop(0); hist_grids.pop(0)
            continue

        vu, vc = adapter.predict_dual(x, t_c, cond)
        g = vc - vu
        vg1 = vu + acfg.gamma_1 * g
        curv = compute_relative_diff(g, prev_g)
        energy = compute_relative_energy(g, vc)

        in_win = acfg.reflection_window[0] <= prog <= acfg.reflection_window[1] and i < T - 1
        if in_win and exact_cnt < acfg.max_exact_reflections and curv is not None and curv > acfg.tau_exact:
            x_tilde = step_forward(x, vg1, gc, gn, schedule.mode)
            _rec(buf, i + 1.0, x_tilde, "m1_denoise1")
            v_inv = adapter.predict_single(x_tilde, schedule.timesteps[i + 1], cond, use_cond=False)
            x_hat = step_inverse(x_tilde, v_inv, gn, gc, schedule.mode)
            _rec(buf, float(i), x_hat, "m1_invert")
            vu2, vc2 = adapter.predict_dual(x_hat, t_c, cond)
            g2 = vc2 - vu2
            v_eff = vu2 + acfg.gamma_1 * g2
            x = step_forward(x_hat, v_eff, gc, gn, schedule.mode)
            _rec(buf, i + 1.0, x, "m1_denoise2")
            exact_cnt += 1
            just_reflected = True
            last_smooth = compute_relative_diff(v_eff, prev_v)
            prev_g = cached_g = g2
            prev_v = v_eff
            last_curv, last_energy = curv, energy
            hist_preds.append(v_eff); hist_grids.append(gc)
            if len(hist_preds) > 3: hist_preds.pop(0); hist_grids.pop(0)
        else:
            if prev_g is not None and prog <= 0.85:
                v_eff = vg1 + compute_tss_correction(g, prev_g, acfg.gamma_1, acfg.gamma_2, eta=acfg.z2_eta)
                tag = "dual_z2"
            else:
                v_eff = vg1
                tag = "standard_dual"
            last_smooth = compute_relative_diff(v_eff, prev_v)
            x = step_forward(x, v_eff, gc, gn, schedule.mode)
            _rec(buf, i + 1.0, x, tag)
            just_reflected = False
            prev_g = cached_g = g
            prev_v = v_eff
            last_curv, last_energy = curv, energy
            hist_preds.append(v_eff); hist_grids.append(gc)
            if len(hist_preds) > 3: hist_preds.pop(0); hist_grids.pop(0)

    results["adaz_balanced"] = buf
    return results


def plot_zigzag_trajectories(
    trajs: Dict[str, List[Tuple[float, torch.Tensor, str]]],
    prompt: str,
    model_label: str,
    out_path: Path,
) -> None:
    """
    Paper-style 3-panel Zigzag trajectory visualization:
      1. Full 2D Zigzag Path: Remaining Noise Step (T - i) vs. Semantic Trajectory Projection (PC1)
         showing literal Z-shaped sawtooths of Z-Sampling vs sparse targeted Z-zigzags of AdaZ!
      2. Zoomed Early Semantic Bifurcation Phase (Steps 0..9): crystal-clear view of each
         (x_t -> x_tilde -> x_hat -> x_{t+1}) zigzag reflection vs. Z^2 smooth surrogate!
      3. Semantic Drift from Standard Path (||x_i(method) - x_i(standard)||) across steps:
         shows clearly how Z-Sampling pushes far away via 20 zigzags, Z^2 stays close, and
         AdaZ makes targeted jumps only at high-curvature bifurcation steps!
    """
    # Compute shared PCA basis across all captured latents (removing global radial shrinkage via centering)
    all_vecs = torch.stack([v for buf in trajs.values() for (_, v, _) in buf], dim=0).numpy()
    mean_vec = all_vecs.mean(axis=0, keepdims=True)
    centered = all_vecs - mean_vec
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pc1 = vt[0]
    pc2 = vt[1]

    # Also define a direct semantic shift axis: direction from standard x_0 to z_sampling x_0
    std_end = trajs["standard"][-1][1].numpy()
    z_end = trajs["z_sampling"][-1][1].numpy()
    sem_dir = z_end - std_end
    sem_dir = sem_dir / (np.linalg.norm(sem_dir) + 1e-8)

    def _proj(vec: torch.Tensor) -> Tuple[float, float, float]:
        arr = vec.numpy()
        c = arr - mean_vec[0]
        return float(c @ pc1), float(c @ pc2), float((arr - trajs["standard"][0][1].numpy()) @ sem_dir)

    T = int(max(s for s, _, _ in trajs["standard"]))

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.6))

    # --- Panel 1: Literal Z-Sampling Diagram (Vertical = Noise Level T - i, Horizontal = Semantic Shift Projection) ---
    ax = axes[0]
    # Count exact steps & actions dynamically for legend
    def _nfe_est(buf, name):
        if name == "standard":
            return 2 * T
        if name == "z2_sampling":
            return 2 * T
        if name == "z_sampling":
            nz = sum(1 for _, _, t in buf if t == "z_invert")
            return nz * 5 + (T - nz) * 2
        nz = sum(1 for _, _, t in buf if t == "m1_invert")
        ns = sum(1 for _, _, t in buf if t == "skip")
        np_ = sum(1 for _, _, t in buf if t == "single_pruned")
        nd = T - nz - ns - np_
        return nz * 5 + nd * 2 + np_

    nz_full = sum(1 for _, _, t in trajs["z_sampling"] if t == "z_invert")
    nz_ada = sum(1 for _, _, t in trajs["adaz_balanced"] if t == "m1_invert")
    styles = {
        "standard": ("#6b7280", "--", 2.0, f"Standard CFG ({_nfe_est(trajs['standard'], 'standard')} NFE, 0 Z)"),
        "z_sampling": ("#7c3aed", "-", 1.8, f"Z-Sampling ({_nfe_est(trajs['z_sampling'], 'z_sampling')} NFE, {nz_full} blind Zs)"),
        "z2_sampling": ("#2563eb", "-", 2.0, f"Z^2-Sampling ({_nfe_est(trajs['z2_sampling'], 'z2_sampling')} NFE, 0 explicit Z)"),
        "adaz_balanced": ("#dc2626", "-", 2.5, f"AdaZ-Balanced ({_nfe_est(trajs['adaz_balanced'], 'adaz_balanced')} NFE, {nz_ada} targeted Zs)"),
    }
    for name in ("standard", "z_sampling", "z2_sampling", "adaz_balanced"):
        buf = trajs[name]
        xs = [_proj(v)[2] for (_, v, _) in buf]
        ys = [T - s for (s, _, _) in buf]
        c, ls, lw, lab = styles[name]
        ax.plot(xs, ys, color=c, linestyle=ls, linewidth=lw, label=lab, alpha=0.92)
        if name == "adaz_balanced":
            for k in range(1, len(buf)):
                s_curr, v_curr, tag = buf[k]
                if tag == "m1_invert":
                    ax.scatter([xs[k]], [ys[k]], color="#b91c1c", marker="*", s=160, zorder=6)
                elif tag == "skip":
                    ax.scatter([xs[k]], [ys[k]], color="#10b981", marker="^", s=60, zorder=6)
                elif tag == "single_pruned":
                    ax.scatter([xs[k]], [ys[k]], color="#f59e0b", marker="s", s=35, zorder=5)

    ax.set_xlabel("Projection onto Semantic Alignment Shift Axis ($x_0^{Z} - x_0^{\mathrm{Std}}$)")
    ax.set_ylabel("Remaining Noise Step $(T - i)$  [Top = $x_T$, Bottom = $x_0$]")
    ax.set_title("1. Actual Zigzag (Z-Shape) Trajectory in Latent Space", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2, loc="lower left")

    # --- Panel 2: Zoomed Early Bifurcation (Steps 0..9) showing exact Z sawtooths ---
    ax = axes[1]
    for name in ("standard", "z_sampling", "z2_sampling", "adaz_balanced"):
        buf = [pt for pt in trajs[name] if pt[0] <= 9.0]
        xs = [_proj(v)[2] for (_, v, _) in buf]
        ys = [T - s for (s, _, _) in buf]
        c, ls, lw, lab = styles[name]
        ax.plot(xs, ys, color=c, linestyle=ls, linewidth=lw, marker="o", markersize=3.2, label=name, alpha=0.9)
        if name == "adaz_balanced":
            for k, (s_curr, v_curr, tag) in enumerate(buf):
                if tag == "m1_invert":
                    ax.annotate(
                        f"M1 Z-step (i={int(s_curr)})",
                        (xs[k], ys[k]),
                        textcoords="offset points",
                        xytext=(10, 4),
                        fontsize=8.5,
                        fontweight="bold",
                        color="#991b1b",
                        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.2),
                    )
    ax.set_xlabel("Semantic Shift Projection")
    ax.set_ylabel("Remaining Noise Step $(T - i)$")
    ax.set_title("2. Zoomed Early Phase (Steps 0-9): Blind Z vs. Targeted M1 Z", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2, loc="lower left")

    # --- Panel 3: Latent Deviation from Standard Trajectory ||x_i(method) - x_i(std)|| ---
    ax = axes[2]
    std_by_step = {int(s): v for (s, v, tag) in trajs["standard"]}
    for name in ("z_sampling", "z2_sampling", "adaz_balanced"):
        # Take the final state recorded at each integer step i (excluding intermediate denoise1/invert)
        end_by_step = {}
        for s, v, tag in trajs[name]:
            if tag not in ("z_denoise1", "z_invert", "m1_denoise1", "m1_invert"):
                end_by_step[int(s)] = (v, tag)
        steps = sorted(end_by_step.keys())
        dists = [float(torch.linalg.vector_norm(end_by_step[s][0] - std_by_step[s]).item()) for s in steps]
        c, ls, lw, _ = styles[name]
        ax.plot(steps, dists, color=c, linestyle=ls, linewidth=lw, label=name)
        if name == "adaz_balanced":
            for s, d in zip(steps, dists):
                tag = end_by_step[s][1]
                if tag == "m1_denoise2":
                    ax.scatter([s], [d], color="#b91c1c", marker="*", s=160, zorder=6, label="M1 Exact Z Jump" if s == min(k for k in steps if end_by_step[k][1] == "m1_denoise2") else None)
                elif tag == "skip":
                    ax.scatter([s], [d], color="#10b981", marker="^", s=65, zorder=6, label="M3 Skip + Taylor" if s == min(k for k in steps if end_by_step[k][1] == "skip") else None)

    ax.set_xlabel("Denoising Step Index $i$")
    ax.set_ylabel(r"Latent Shift from Standard $\|x_i - x_i^{\mathrm{std}}\|_2$")
    ax.set_title("3. Cumulative Semantic Shift Along Denoising Steps", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2, loc="upper left")

    fig.suptitle(f"Real {model_label} Latent Zigzag Trajectory Comparison — \"{prompt}\"", fontsize=12.2, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved 2D Zigzag trajectory plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/sdxl_base.yaml")
    parser.add_argument(
        "--prompt",
        type=str,
        default="three red apples and two green pears arranged on a white plate",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="outputs/bench_sdxl_debug20/figures/zigzag_2d_trajectory_counting_01.png")
    args = parser.parse_args()

    set_deterministic_seed(args.seed)
    cfg = load_yaml(args.config)
    adapter = create_adapter(cfg, use_mock=False, device="cuda")
    trajs = capture_trajectories(adapter, args.prompt, cfg, seed=args.seed)
    model_label = cfg["model"]["model_id"].split("/")[-1]
    plot_zigzag_trajectories(trajs, args.prompt, model_label, Path(args.out))


if __name__ == "__main__":
    main()
