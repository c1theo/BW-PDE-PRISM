"""
Full 6-PDE Nonlinear Scientific-ML Neural Operator Benchmark Runner for BW-PDE-PRISM.
Evaluates ALL 6 canonical PDEs (1D Burgers, 1D Kuramoto-Sivashinsky, 1D Allen-Cahn,
1D Advection-Reaction-Diffusion, 2D Heterogeneous Darcy Flow, 2D Navier-Stokes Vorticity)
across 3 independent random seeds (42, 100, 2026) and 8 methods:
  - BW_PDE_PRISM (Full: Spectral Integrating-Factor Split + Fourier-Sobolev H^1 Loss + Conservation Projection)
  - Abl_NoIntegratingFactor (FNO + H^1 Loss + Conservation, without Closed-Form Spectral Propagator Split)
  - Abl_NoSobolevLoss (FNO + Integrating-Factor Split + Conservation, pure L^2 loss)
  - Vanilla_FNO (Li et al., ICLR 2021: standard 4-layer FNO with L^2 loss)
  - DeepONet (Lu et al., Nature Machine Intelligence 2021: Branch + Trunk)
  - UNet_Grid (Multi-scale residual Conv U-Net 1D/2D)
  - Spectral_Ridge (Closed-form linear spectral operator H_lin(k) alone)
  - MLP_Grid (2-layer GELU MLP direct grid baseline)

Metrics (strictly on 100 unseen test fields per PDE):
  1. Base-Grid Relative L^2 Error
  2. Base-Grid Relative Sobolev H^1 Gradient Error
  3. 2x Zero-Shot Super-Resolution Relative L^2 Error (128->256 in 1D, 32x32->64x64 in 2D)
  4. Autoregressive Multi-Step Rollout Relative L^2 Error (5 steps on all 4 1D PDEs, 4 steps on 2D NS)

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import json
import os
import time
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import wilcoxon

from bw_pde_prism import (
    BWPdePrism1D,
    BWPdePrism2D,
    DeepONet1D,
    DeepONet2D,
    MLPGrid,
    SpectralRidgePrior1D,
    SpectralRidgePrior2D,
    UNet1D,
    UNet2D,
    rel_h1_grad_loss,
    rel_l2_loss,
    train_operator,
)
from pde_datasets import DATA_DIR, generate_all_6_pdes

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(ROOT, "results")
CACHE_DIR = os.path.join(RES_DIR, "pde_cache")
PDES = ["1D_Burgers", "1D_KS", "1D_Allen_Cahn", "1D_ARD", "2D_Darcy_Flow", "2D_Navier_Stokes"]
SEEDS = [42, 100, 2026]
METHODS = [
    "BW_PDE_PRISM",
    "Abl_NoIntegratingFactor",
    "Abl_NoSobolevLoss",
    "Vanilla_FNO",
    "DeepONet",
    "UNet_Grid",
    "Spectral_Ridge",
    "MLP_Grid",
]


def _build_model(method: str, is_2d: bool, base_shape: Tuple[int, ...]) -> Tuple[torch.nn.Module, float]:
    """Return (model, sobolev_weight) with unified architecture across all 1D/2D PDEs."""
    n_base = base_shape[0]
    if not is_2d:
        if method == "BW_PDE_PRISM":
            return BWPdePrism1D(n_base=n_base, modes=24, width=48, use_if_split=True, use_conservation=True), 0.35
        if method == "Abl_NoIntegratingFactor":
            return BWPdePrism1D(n_base=n_base, modes=24, width=48, use_if_split=False, use_conservation=True), 0.35
        if method == "Abl_NoSobolevLoss":
            return BWPdePrism1D(n_base=n_base, modes=24, width=48, use_if_split=True, use_conservation=True), 0.0
        if method == "Vanilla_FNO":
            return BWPdePrism1D(n_base=n_base, modes=24, width=48, use_if_split=False, use_conservation=False), 0.0
        if method == "DeepONet":
            return DeepONet1D(n_sensors=n_base, p_dim=64), 0.0
        if method == "UNet_Grid":
            return UNet1D(base=32), 0.0
        if method == "Spectral_Ridge":
            return SpectralRidgePrior1D(n_modes_fit=n_base // 2 + 1), 0.0
        if method == "MLP_Grid":
            return MLPGrid(shape_base=base_shape, hidden=256), 0.0
    else:
        if method == "BW_PDE_PRISM":
            return BWPdePrism2D(n_base=n_base, modes=12, width=32, use_if_split=True, use_conservation=True), 0.35
        if method == "Abl_NoIntegratingFactor":
            return BWPdePrism2D(n_base=n_base, modes=12, width=32, use_if_split=False, use_conservation=True), 0.35
        if method == "Abl_NoSobolevLoss":
            return BWPdePrism2D(n_base=n_base, modes=12, width=32, use_if_split=True, use_conservation=True), 0.0
        if method == "Vanilla_FNO":
            return BWPdePrism2D(n_base=n_base, modes=12, width=32, use_if_split=False, use_conservation=False), 0.0
        if method == "DeepONet":
            return DeepONet2D(n_base=n_base, p_dim=64), 0.0
        if method == "UNet_Grid":
            return UNet2D(base=24), 0.0
        if method == "Spectral_Ridge":
            return SpectralRidgePrior2D(n_base=n_base), 0.0
        if method == "MLP_Grid":
            return MLPGrid(shape_base=base_shape, hidden=256), 0.0
    raise ValueError(method)


@torch.no_grad()
def _eval_model(
    model: torch.nn.Module,
    z: Any,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    x_te = torch.tensor(z["x_test"], dtype=torch.float32, device=device)
    y_te = torch.tensor(z["y_test"], dtype=torch.float32, device=device)
    pred_te = model(x_te)

    # Per-sample errors (100 unseen test fields) for exact paired Wilcoxon tests!
    dims = tuple(range(1, pred_te.ndim))
    per_sample_l2 = (
        torch.linalg.vector_norm(pred_te - y_te, dim=dims) / (torch.linalg.vector_norm(y_te, dim=dims) + 1e-8)
    ).cpu().numpy()
    l2_base = float(np.mean(per_sample_l2))
    h1_base = float(rel_h1_grad_loss(pred_te, y_te).item())

    # 2x Zero-Shot Super-Resolution
    x_2x = torch.tensor(z["x_test_2x"], dtype=torch.float32, device=device)
    y_2x = torch.tensor(z["y_test_2x"], dtype=torch.float32, device=device)
    pred_2x = model(x_2x)
    l2_2x = float(rel_l2_loss(pred_2x, y_2x).item())
    h1_2x = float(rel_h1_grad_loss(pred_2x, y_2x).item())

    # Autoregressive multi-step rollout on time-dependent PDEs
    rollout_l2 = None
    rollout_curve = None
    if "rollout_test" in z.files:
        R = torch.tensor(z["rollout_test"], dtype=torch.float32, device=device)  # (B, S+1, ...)
        cur = R[:, 0]
        step_errs = []
        for st in range(1, R.shape[1]):
            cur = model(cur)
            cur = torch.clamp(cur, -1e4, 1e4)
            err_s = float(rel_l2_loss(cur, R[:, st]).item())
            step_errs.append(min(err_s, 10.0))
        rollout_l2 = float(np.mean(step_errs))
        rollout_curve = [round(v, 6) for v in step_errs]

    return {
        "l2_base": round(l2_base, 6),
        "h1_base": round(h1_base, 6),
        "l2_2x_sr": round(min(l2_2x, 10.0), 6),
        "h1_2x_sr": round(min(h1_2x, 10.0), 6),
        "rollout_l2": round(rollout_l2, 6) if rollout_l2 is not None else None,
        "rollout_curve": rollout_curve,
        "per_sample_l2": per_sample_l2.astype(np.float32),
        "pred_test_0": pred_te[0].cpu().numpy().astype(np.float32),
    }


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    diff = b - a  # positive means a < b (lower error is better)
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = int(len(diff) - wins - losses)
    if wins + losses == 0:
        p = 1.0
    else:
        p = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
    return {"W": wins, "T": ties, "L": losses, "mean_delta": round(float(np.mean(a - b)), 6), "p_two_sided": p}


def main() -> None:
    os.makedirs(RES_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    t_all = time.perf_counter()
    generate_all_6_pdes()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nRunning BW-PDE-PRISM 6-PDE Benchmark on device={device} (6 PDEs x 3 seeds x 8 methods = 144 models)...", flush=True)

    all_rows: List[Dict[str, Any]] = []
    # Store seed=42 per-sample test errors (100 fields per PDE) + sample visualizations for dashboard & replay!
    replay_store: Dict[str, np.ndarray] = {}

    for pde in PDES:
        z = np.load(os.path.join(DATA_DIR, f"{pde}.npz"))
        is_2d = pde.startswith("2D_")
        base_shape = tuple(z["x_train"].shape[1:])
        epochs = 95 if not is_2d else 85
        lr = 3.0e-3 if not is_2d else 2.5e-3
        print(f"\n--- PDE: {pde} (shape={base_shape}, epochs={epochs}) ---", flush=True)

        replay_store[f"{pde}__x_test0"] = z["x_test"][0].astype(np.float32)
        replay_store[f"{pde}__y_test0"] = z["y_test"][0].astype(np.float32)

        for m in METHODS:
            for sd in SEEDS:
                t0 = time.perf_counter()
                model, sob_w = _build_model(m, is_2d=is_2d, base_shape=base_shape)
                model = train_operator(
                    model,
                    z["x_train"],
                    z["y_train"],
                    z["x_val"],
                    z["y_val"],
                    device=device,
                    epochs=epochs,
                    batch_size=60 if not is_2d else 40,
                    lr=lr,
                    sobolev_weight=sob_w,
                    seed=sd,
                )
                dt_fit = time.perf_counter() - t0
                ev = _eval_model(model, z, device=device)
                all_rows.append({
                    "pde": pde,
                    "dim": 2 if is_2d else 1,
                    "method": m,
                    "seed": sd,
                    "l2_base": ev["l2_base"],
                    "h1_base": ev["h1_base"],
                    "l2_2x_sr": ev["l2_2x_sr"],
                    "h1_2x_sr": ev["h1_2x_sr"],
                    "rollout_l2": ev["rollout_l2"],
                    "rollout_curve": ev["rollout_curve"],
                    "fit_sec": round(dt_fit, 3),
                })
                if sd == 42:
                    replay_store[f"{pde}__{m}__sample_l2"] = ev["per_sample_l2"]
                    if m in ("BW_PDE_PRISM", "Vanilla_FNO", "DeepONet", "UNet_Grid"):
                        replay_store[f"{pde}__{m}__pred0"] = ev["pred_test_0"]

            sub_m = [r for r in all_rows if r["pde"] == pde and r["method"] == m]
            l2m = float(np.mean([r["l2_base"] for r in sub_m]))
            h1m = float(np.mean([r["h1_base"] for r in sub_m]))
            srm = float(np.mean([r["l2_2x_sr"] for r in sub_m]))
            rlm = float(np.mean([r["rollout_l2"] for r in sub_m])) if sub_m[0]["rollout_l2"] is not None else float("nan")
            print(f"  {m:<24} | L2={l2m:.4f} | H1={h1m:.4f} | 2xSR={srm:.4f} | Rollout={rlm:.4f}", flush=True)

    np.savez_compressed(os.path.join(RES_DIR, "pde_prism_replay.npz"), **replay_store)

    # Aggregate summaries by PDE and Macro-6 across all 6 PDEs
    by_pde: Dict[str, Dict[str, Any]] = {}
    for pde in PDES:
        by_pde[pde] = {}
        for m in METHODS:
            sub = [r for r in all_rows if r["pde"] == pde and r["method"] == m]
            rls = [r["rollout_l2"] for r in sub if r["rollout_l2"] is not None]
            by_pde[pde][m] = {
                "l2_mean": round(float(np.mean([r["l2_base"] for r in sub])), 5),
                "l2_std": round(float(np.std([r["l2_base"] for r in sub], ddof=1)), 5),
                "h1_mean": round(float(np.mean([r["h1_base"] for r in sub])), 5),
                "h1_std": round(float(np.std([r["h1_base"] for r in sub], ddof=1)), 5),
                "sr2x_l2_mean": round(float(np.mean([r["l2_2x_sr"] for r in sub])), 5),
                "sr2x_l2_std": round(float(np.std([r["l2_2x_sr"] for r in sub], ddof=1)), 5),
                "rollout_l2_mean": round(float(np.mean(rls)), 5) if rls else None,
                "rollout_l2_std": round(float(np.std(rls, ddof=1)), 5) if rls else None,
                "mean_fit_sec": round(float(np.mean([r["fit_sec"] for r in sub])), 3),
            }

    macro_6: Dict[str, Any] = {}
    for m in METHODS:
        l2_6 = [by_pde[p][m]["l2_mean"] for p in PDES]
        h1_6 = [by_pde[p][m]["h1_mean"] for p in PDES]
        sr_6 = [by_pde[p][m]["sr2x_l2_mean"] for p in PDES]
        rl_5 = [by_pde[p][m]["rollout_l2_mean"] for p in PDES if by_pde[p][m]["rollout_l2_mean"] is not None]
        macro_6[m] = {
            "macro_l2_6pde": round(float(np.mean(l2_6)), 5),
            "macro_h1_6pde": round(float(np.mean(h1_6)), 5),
            "macro_2x_sr_l2_6pde": round(float(np.mean(sr_6)), 5),
            "macro_rollout_l2_5pde": round(float(np.mean(rl_5)), 5),
            "mean_fit_sec": round(float(np.mean([by_pde[p][m]["mean_fit_sec"] for p in PDES])), 3),
        }

    # Exact paired Wilcoxon across all 600 unseen test fields (seed=42, 100 fields x 6 PDEs) + per-PDE (100 fields)!
    wilcoxon_600: Dict[str, Any] = {}
    wilcoxon_by_pde: Dict[str, Dict[str, Any]] = {p: {} for p in PDES}
    prism_all = np.concatenate([replay_store[f"{p}__BW_PDE_PRISM__sample_l2"] for p in PDES])
    for other in METHODS[1:]:
        oth_all = np.concatenate([replay_store[f"{p}__{other}__sample_l2"] for p in PDES])
        wilcoxon_600[other] = _paired_wilcoxon(prism_all, oth_all)
        for p in PDES:
            wilcoxon_by_pde[p][other] = _paired_wilcoxon(
                replay_store[f"{p}__BW_PDE_PRISM__sample_l2"],
                replay_store[f"{p}__{other}__sample_l2"],
            )

    summary = {
        "engine": "BW-PDE-PRISM (Canonical 6-PDE Nonlinear Scientific-ML Neural Operator Benchmark)",
        "device": str(device),
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "pdes": PDES,
        "seeds": SEEDS,
        "n_models_trained": len(all_rows),
        "macro_6pde": macro_6,
        "by_pde": by_pde,
        "paired_wilcoxon_600_test_fields": wilcoxon_600,
        "paired_wilcoxon_by_pde_100_fields": wilcoxon_by_pde,
    }

    with open(os.path.join(RES_DIR, "pde_prism_runs.json"), "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    with open(os.path.join(RES_DIR, "pde_prism_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ BW-PDE-PRISM 6-PDE MACRO SUMMARY (3 SEEDS) ================", flush=True)
    for m in METHODS:
        s = macro_6[m]
        print(
            f"  {m:<24} | Macro L2={s['macro_l2_6pde']:.5f} | H1={s['macro_h1_6pde']:.5f} | "
            f"2xSR={s['macro_2x_sr_l2_6pde']:.5f} | Rollout(5)={s['macro_rollout_l2_5pde']:.5f}",
            flush=True,
        )
    print(f"\nTotal wall time: {summary['total_wall_sec']}s. Saved -> results/pde_prism_summary.json", flush=True)


if __name__ == "__main__":
    main()
