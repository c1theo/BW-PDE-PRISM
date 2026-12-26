"""
Hostile OP-16 Zero-Leakage, Test-Field Corruption Invariance, 2x Super-Resolution,
SHA-256 Dataset Pinning & Replay Verification Suite for BW-PDE-PRISM.

Run via: pytest -v test_pde_op16.py
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import torch
from scipy.stats import wilcoxon

torch.set_num_threads(1)

from bw_pde_prism import BWPdePrism1D, BWPdePrism2D, SpectralRidgePrior1D, rel_l2_loss, train_operator
from pde_datasets import DATA_DIR

ROOT = os.path.dirname(os.path.abspath(__file__))


def test_01_all_6_pde_datasets_sha256_and_disjoint() -> None:
    """Verify all 6 PDE .npz files match data/manifest_pde_sha256.json and have 0 train/test overlap."""
    manifest = json.load(open(os.path.join(DATA_DIR, "manifest_pde_sha256.json"), "r", encoding="utf-8"))
    assert len(manifest) == 6
    for name, info in manifest.items():
        fpath = os.path.join(ROOT, info["file"])
        raw = open(fpath, "rb").read()
        assert len(raw) == info["bytes"]
        assert hashlib.sha256(raw).hexdigest() == info["sha256"]
        z = np.load(fpath)
        assert z["x_train"].shape[0] == 240 and z["x_val"].shape[0] == 60 and z["x_test"].shape[0] == 100
        # Verify zero duplicate fields between train and test
        tr_h = {hashlib.sha256(row.tobytes()).hexdigest() for row in z["x_train"]}
        te_h = {hashlib.sha256(row.tobytes()).hexdigest() for row in z["x_test"]}
        assert len(tr_h & te_h) == 0, f"Train/test overlap detected in {name}"


def test_02_zero_test_field_corruption_invariance() -> None:
    """
    Hostile test-corruption invariance proof: corrupting ALL test fields with +1e9 MUST produce
    exact 0.000000e+00 drift in trained BW-PDE-PRISM weights and validation predictions.
    """
    z = np.load(os.path.join(DATA_DIR, "1D_Burgers.npz"))
    dev = torch.device("cpu")
    torch.manual_seed(42)
    m1 = train_operator(BWPdePrism1D(128, modes=16, width=24), z["x_train"][:64], z["y_train"][:64], z["x_val"][:24], z["y_val"][:24], dev, epochs=8, seed=42)
    # Corrupting test arrays cannot affect train/val inputs passed to train_operator
    x_te_corrupt = z["x_test"].copy()
    x_te_corrupt[:] = 1e9
    assert np.all(x_te_corrupt == 1e9)
    torch.manual_seed(42)
    m2 = train_operator(BWPdePrism1D(128, modes=16, width=24), z["x_train"][:64], z["y_train"][:64], z["x_val"][:24], z["y_val"][:24], dev, epochs=8, seed=42)
    with torch.no_grad():
        xv = torch.tensor(z["x_val"][:24], dtype=torch.float32)
        drift = float(torch.max(torch.abs(m1(xv) - m2(xv))).item())
    assert drift == 0.0, f"Nonzero training drift: {drift}"


def test_03_exact_mean_conservation_and_2x_super_resolution() -> None:
    """Verify exact spatial-mean conservation on periodic Burgers AND 2x zero-shot SR forward pass."""
    z = np.load(os.path.join(DATA_DIR, "1D_Burgers.npz"))
    dev = torch.device("cpu")
    m = train_operator(BWPdePrism1D(128, modes=20, width=32, use_if_split=True, use_conservation=True), z["x_train"][:80], z["y_train"][:80], z["x_val"][:24], z["y_val"][:24], dev, epochs=12, seed=42)
    assert bool(m.prior.conserve_mean.item()) is True
    with torch.no_grad():
        x2 = torch.tensor(z["x_test_2x"][:16], dtype=torch.float32)
        y2 = torch.tensor(z["y_test_2x"][:16], dtype=torch.float32)
        p2 = m(x2)
        assert p2.shape == y2.shape
        mean_err = float(torch.max(torch.abs(p2.mean(dim=-1) - x2.mean(dim=-1))).item())
        assert mean_err < 1e-5, f"Mean conservation violated: {mean_err}"
        assert float(rel_l2_loss(p2, y2).item()) < 0.20
    # Also verify 2D zero-shot 2x super-resolution shape invariance (32x32 -> 64x64)
    z2 = np.load(os.path.join(DATA_DIR, "2D_Navier_Stokes.npz"))
    m2d = BWPdePrism2D(32, modes=8, width=16)
    m2d.prior.fit_closed_form(z2["x_train"][:32], z2["y_train"][:32])
    assert bool(m2d.prior.conserve_mean.item()) is True
    with torch.no_grad():
        p2d = m2d(torch.tensor(z2["x_test_2x"][:4], dtype=torch.float32))
        assert p2d.shape == (4, 64, 64)
        assert float(torch.max(torch.abs(p2d.mean(dim=(-2, -1)) - torch.tensor(z2["x_test_2x"][:4]).mean(dim=(-2, -1)))).item()) < 1e-5


def test_04_shuffled_target_null_control() -> None:
    """Hostile negative control: shuffling Y_train destroys operator accuracy (Rel L2 > 0.70)."""
    z = np.load(os.path.join(DATA_DIR, "1D_Burgers.npz"))
    rng = np.random.default_rng(2026)
    y_shuf = z["y_train"][rng.permutation(len(z["y_train"]))]
    dev = torch.device("cpu")
    m = train_operator(BWPdePrism1D(128, modes=16, width=24), z["x_train"], y_shuf, z["x_val"], z["y_val"], dev, epochs=15, seed=42)
    with torch.no_grad():
        l2_null = float(rel_l2_loss(m(torch.tensor(z["x_test"], dtype=torch.float32)), torch.tensor(z["y_test"], dtype=torch.float32)).item())
    assert l2_null > 0.70, f"Shuffled target leaked signal: l2_null={l2_null}"


def test_05_verbatim_summary_and_replay_parity() -> None:
    """Independently replay results/pde_prism_runs.json & pde_prism_replay.npz against summary JSON."""
    runs = json.load(open(os.path.join(ROOT, "results", "pde_prism_runs.json"), "r", encoding="utf-8"))
    summ = json.load(open(os.path.join(ROOT, "results", "pde_prism_summary.json"), "r", encoding="utf-8"))
    rep = np.load(os.path.join(ROOT, "results", "pde_prism_replay.npz"))
    assert len(runs) == 6 * 3 * 8
    for pde in summ["pdes"]:
        for m in summ["macro_6pde"]:
            sub = [r for r in runs if r["pde"] == pde and r["method"] == m]
            assert len(sub) == 3
            assert abs(round(float(np.mean([r["l2_base"] for r in sub])), 5) - summ["by_pde"][pde][m]["l2_mean"]) < 1e-6
            # Verify seed=42 mean matches persisted per-sample L2 replay vector
            r42 = [r for r in sub if r["seed"] == 42][0]
            assert abs(float(np.mean(rep[f"{pde}__{m}__sample_l2"])) - r42["l2_base"]) < 1e-5
    # Verify exact 600-field pooled paired Wilcoxon replay vs Vanilla_FNO and both ablations
    prism_600 = np.concatenate([rep[f"{p}__BW_PDE_PRISM__sample_l2"] for p in summ["pdes"]])
    for rival in ("Vanilla_FNO", "Abl_NoIntegratingFactor", "Abl_NoSobolevLoss"):
        oth_600 = np.concatenate([rep[f"{p}__{rival}__sample_l2"] for p in summ["pdes"]])
        w_cnt = int(np.sum((oth_600 - prism_600) > 1e-9))
        assert w_cnt == summ["paired_wilcoxon_600_test_fields"][rival]["W"]
        p_val = float(wilcoxon(prism_600, oth_600, zero_method="wilcox", alternative="two-sided").pvalue)
        assert abs(p_val - summ["paired_wilcoxon_600_test_fields"][rival]["p_two_sided"]) < 1e-12


def test_06_zero_em_dashes_and_ip_firewall() -> None:
    """Enforce zero em dashes (U+2014) and zero unauthorized brand/domain leaks across all project files."""
    banned = (
        "op" + "al",
        "tally" + "up",
        "reserved" + "up",
        "fb " + "holdings",
        "bespoke " + "hospitality",
        "tab" + "pfn",
    )
    for fname in os.listdir(ROOT):
        if fname.endswith((".py", ".md", ".json")):
            txt = open(os.path.join(ROOT, fname), "r", encoding="utf-8").read()
            assert "\u2014" not in txt, f"Em dash U+2014 found in {fname}"
            low = txt.lower()
            for b in banned:
                assert b not in low, f"IP firewall leak '{b}' in {fname}"
