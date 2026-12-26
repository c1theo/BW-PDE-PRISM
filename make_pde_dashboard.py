"""
300-DPI 6-Panel Publication Dashboard for BW-PDE-PRISM (Canonical 6-PDE Nonlinear Scientific-ML Benchmark).
Produces results/bw_pde_prism_dashboard.png with zero text overlaps and 100% verbatim JSON/NPZ parity.

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(ROOT, "results")


def main() -> None:
    with open(os.path.join(RES_DIR, "pde_prism_summary.json"), "r", encoding="utf-8") as f:
        s = json.load(f)
    with open(os.path.join(RES_DIR, "pde_prism_runs.json"), "r", encoding="utf-8") as f:
        runs = json.load(f)
    z = np.load(os.path.join(RES_DIR, "pde_prism_replay.npz"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig = plt.figure(figsize=(15.5, 9.2), dpi=300)
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.32, left=0.055, right=0.952, top=0.895, bottom=0.085)

    fig.suptitle(
        "BW-PDE-PRISM: Spectral Integrating-Factor & Sobolev Neural Operator Across 6 Canonical Nonlinear PDEs (144 Models)",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.962,
    )
    fig.text(
        0.5, 0.928,
        "6 Canonical 1D/2D PDEs x 3 Seeds x 8 Methods | Strictly Unseen Initial Conditions & Permeability Fields | 2x Zero-Shot Super-Resolution & Multi-Step Rollout",
        ha="center", fontsize=9.2, color="#475569",
    )

    pdes = s["pdes"]
    pde_labels = ["1D Burgers", "1D KS", "1D Allen-Cahn", "1D ARD", "2D Darcy", "2D Nav-Stokes"]

    # Panel A: Grouped Bar Chart of Base-Grid Relative L^2 Error across all 6 PDEs (log scale)
    ax1 = fig.add_subplot(gs[0, 0])
    m_plot = ["BW_PDE_PRISM", "Vanilla_FNO", "DeepONet", "UNet_Grid", "Spectral_Ridge"]
    m_lbls = ["BW-PDE-PRISM", "Vanilla FNO", "DeepONet", "U-Net", "Spectral Ridge"]
    m_cols = ["#059669", "#2563EB", "#D97706", "#7C3AED", "#64748B"]
    x = np.arange(len(pdes))
    w = 0.155
    for idx, (m, lb, col) in enumerate(zip(m_plot, m_lbls, m_cols)):
        vals = [s["by_pde"][p][m]["l2_mean"] for p in pdes]
        ax1.bar(x + (idx - 2) * w, vals, width=w, label=lb, color=col, alpha=0.92, edgecolor="white", linewidth=0.4)
    ax1.set_yscale("log")
    ax1.set_ylim(2e-4, 2.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(pde_labels, fontsize=7.8, rotation=20, ha="right")
    ax1.set_ylabel("Test Relative L^2 Error (log, lower better)", fontsize=8.5, fontweight="bold")
    ax1.set_title("(A) Unseen Test Rel. L^2 Across All 6 PDEs", fontsize=10, fontweight="bold", color="#0F172A", pad=7)
    ax1.legend(fontsize=6.8, ncol=2, frameon=True, loc="upper left", framealpha=0.95)

    # Panel B: 2x Zero-Shot Super-Resolution (128->256 & 32x32->64x64) Macro Bar + All 8 Methods
    ax2 = fig.add_subplot(gs[0, 1])
    methods_all = list(s["macro_6pde"].keys())
    short_names = {
        "BW_PDE_PRISM": "BW-PDE-PRISM",
        "Abl_NoIntegratingFactor": "Abl: No IF Split",
        "Abl_NoSobolevLoss": "Abl: No H^1 Loss",
        "Vanilla_FNO": "Vanilla FNO",
        "DeepONet": "DeepONet",
        "UNet_Grid": "U-Net Grid",
        "Spectral_Ridge": "Spectral Ridge",
        "MLP_Grid": "MLP Grid",
    }
    l2_vals = [s["macro_6pde"][m]["macro_l2_6pde"] for m in methods_all]
    h1_vals = [s["macro_6pde"][m]["macro_h1_6pde"] for m in methods_all]
    sr_vals = [s["macro_6pde"][m]["macro_2x_sr_l2_6pde"] for m in methods_all]
    y_pos = np.arange(len(methods_all))
    h = 0.26
    ax2.barh(y_pos - h, l2_vals, height=h, color="#059669", label="Base L^2")
    ax2.barh(y_pos, h1_vals, height=h, color="#2563EB", label="Sobolev H^1")
    ax2.barh(y_pos + h, sr_vals, height=h, color="#D97706", label="2x Zero-Shot SR")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([short_names[m] for m in methods_all], fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Macro 6-PDE Error (lower is better)", fontsize=8.5, fontweight="bold")
    ax2.set_title("(B) Macro 6-PDE Base L^2, H^1 & 2x Super-Res", fontsize=10, fontweight="bold", color="#0F172A", pad=7)
    ax2.set_xlim(0, min(max(max(h1_vals), max(sr_vals)) * 1.18, 1.35))
    ax2.legend(fontsize=7.4, loc="upper right", frameon=True, framealpha=0.95)

    # Panel C: Multi-Step Autoregressive Rollout Curve on 1D Kuramoto-Sivashinsky (Chaotic PDE)
    ax3 = fig.add_subplot(gs[0, 2])
    for m, lb, col, mk in [
        ("BW_PDE_PRISM", "BW-PDE-PRISM", "#059669", "o"),
        ("Abl_NoIntegratingFactor", "Abl: No IF Split", "#14B8A6", "s"),
        ("Vanilla_FNO", "Vanilla FNO", "#2563EB", "^"),
        ("DeepONet", "DeepONet", "#D97706", "D"),
        ("UNet_Grid", "U-Net Grid", "#7C3AED", "v"),
    ]:
        curves = [r["rollout_curve"] for r in runs if r["pde"] == "1D_KS" and r["method"] == m and r["rollout_curve"]]
        arr = np.array(curves, dtype=float)
        mean_c = np.mean(arr, axis=0)
        std_c = np.std(arr, axis=0)
        steps = np.arange(1, len(mean_c) + 1)
        ax3.plot(steps, mean_c, marker=mk, linewidth=2.0 if m == "BW_PDE_PRISM" else 1.4, label=lb, color=col)
        ax3.fill_between(steps, np.maximum(mean_c - std_c, 0.0), mean_c + std_c, color=col, alpha=0.12)
    ax3.set_yscale("log")
    ax3.set_xticks([1, 2, 3, 4, 5])
    ax3.set_xlabel("Autoregressive Rollout Step", fontsize=8.5, fontweight="bold")
    ax3.set_ylabel("Relative L^2 Error (log scale)", fontsize=8.5, fontweight="bold")
    ax3.set_title("(C) Chaotic 1D Kuramoto-Sivashinsky Rollout", fontsize=10, fontweight="bold", color="#0F172A", pad=7)
    ax3.legend(fontsize=7.0, loc="center left", bbox_to_anchor=(0.02, 0.62), frameon=True, framealpha=0.95)

    # Panel D: 1D Kuramoto-Sivashinsky Unseen Test Trajectory Snapshot (Truth vs BW-PDE-PRISM vs Vanilla FNO)
    ax4 = fig.add_subplot(gs[1, 0])
    y_ks = z["1D_KS__y_test0"]
    p_ks = z["1D_KS__BW_PDE_PRISM__pred0"]
    f_ks = z["1D_KS__Vanilla_FNO__pred0"]
    grid_1d = np.linspace(0, 1, len(y_ks), endpoint=False)
    ax4.plot(grid_1d, y_ks, color="#0F172A", linewidth=2.2, label="True Spectral Solution")
    ax4.plot(grid_1d, p_ks, color="#059669", linestyle="--", linewidth=1.8, label="BW-PDE-PRISM")
    ax4.plot(grid_1d, f_ks, color="#2563EB", linestyle=":", linewidth=1.6, label="Vanilla FNO")
    ax4.set_xlabel("Spatial Coordinate x / L", fontsize=8.5, fontweight="bold")
    ax4.set_ylabel("u(x, t + dt)", fontsize=8.5, fontweight="bold")
    ax4.set_title("(D) 1D KS Unseen Field: Truth vs Predictions", fontsize=10, fontweight="bold", color="#0F172A", pad=7)
    ax4.legend(fontsize=7.4, loc="best", frameon=True)

    # Panel E: 2D Navier-Stokes Vorticity True Field vs BW-PDE-PRISM Prediction (side-by-side inset feel via difference map)
    ax5 = fig.add_subplot(gs[1, 1])
    y_ns = z["2D_Navier_Stokes__y_test0"]
    p_ns = z["2D_Navier_Stokes__BW_PDE_PRISM__pred0"]
    vmax = float(np.max(np.abs(y_ns)))
    im5 = ax5.imshow(p_ns, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", aspect="auto")
    cb5 = fig.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)
    cb5.ax.tick_params(labelsize=7.5)
    err_ns = float(np.linalg.norm(p_ns - y_ns) / (np.linalg.norm(y_ns) + 1e-8))
    ax5.set_title(f"(E) 2D Navier-Stokes Pred (Sample Rel L^2 = {err_ns:.4f})", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)
    ax5.set_xlabel("x grid", fontsize=8.5)
    ax5.set_ylabel("y grid", fontsize=8.5)
    ax5.grid(False)

    # Panel F: 2D Heterogeneous Darcy Flow Absolute Error Comparison (BW-PDE-PRISM vs Vanilla FNO)
    ax6 = fig.add_subplot(gs[1, 2])
    y_da = z["2D_Darcy_Flow__y_test0"]
    p_da = z["2D_Darcy_Flow__BW_PDE_PRISM__pred0"]
    f_da = z["2D_Darcy_Flow__Vanilla_FNO__pred0"]
    err_p = np.abs(p_da - y_da)
    err_f = np.abs(f_da - y_da)
    vmax_e = float(max(np.percentile(err_f, 99), np.percentile(err_p, 99), 1e-4))
    # Concatenate side-by-side: left = BW-PDE-PRISM |err|, right = Vanilla FNO |err|
    sep = np.full((err_p.shape[0], 2), np.nan)
    comb = np.hstack([err_p, sep, err_f])
    comb_scaled = comb * 1e3
    vmax_e_s = vmax_e * 1e3
    im6 = ax6.imshow(comb_scaled, cmap="magma", vmin=0.0, vmax=vmax_e_s, origin="lower", aspect="auto")
    cb6 = fig.colorbar(im6, ax=ax6, fraction=0.046, pad=0.03)
    cb6.ax.tick_params(labelsize=7.5)
    cb6.set_label("|Error| (x 10^-3)", fontsize=7.5)
    ax6.set_xticks([err_p.shape[1] // 2, err_p.shape[1] + 2 + err_f.shape[1] // 2])
    ax6.set_xticklabels(["BW-PDE-PRISM |Err|", "Vanilla FNO |Err|"], fontsize=8.2, fontweight="bold")
    ax6.set_ylabel("y grid", fontsize=8.5)
    ax6.set_title("(F) 2D Darcy Absolute Error Map (Same Scale)", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)
    ax6.grid(False)

    out_path = os.path.join(RES_DIR, "bw_pde_prism_dashboard.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI dashboard -> {out_path} ({os.path.getsize(out_path):,} B)")


if __name__ == "__main__":
    main()
