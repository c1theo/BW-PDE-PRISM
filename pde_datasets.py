"""
Canonical 6-PDE Nonlinear Scientific-ML Neural Operator Benchmark Generator.
Deterministically generates SHA-256-pinned unseen-field train/val/test datasets + 2x
zero-shot super-resolution test grids across 6 canonical 1D and 2D PDEs:
  1. 1D Burgers (ETDRK4 pseudo-spectral, shock formation, 5-step rollout)
  2. 1D Kuramoto-Sivashinsky (ETDRK4, stiff 4th-order spatiotemporal chaos, 5-step rollout)
  3. 1D Allen-Cahn (ETDRK4, bistable phase-separation interfaces, 5-step rollout)
  4. 1D Advection-Reaction-Diffusion / Fisher-KPP (ETDRK4, traveling front, 5-step rollout)
  5. 2D Heterogeneous Darcy Flow (exact sparse FVM elliptic solver, 32x32 base & 64x64 2x SR)
  6. 2D Incompressible Navier-Stokes Vorticity (2/3-dealiased pseudo-spectral, 32x32 & 64x64 2x SR, 4-step rollout)

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable, Dict, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")


def _etdrk4_step_1d(
    u0: np.ndarray,
    L: np.ndarray,
    nonlin_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    dt: float,
    n_steps: int,
    k: np.ndarray,
) -> np.ndarray:
    """
    Kassam-Trefethen (2005) contour-integral ETDRK4 pseudo-spectral integrator for batch (B, N).
    Exact for stiff linear operators L(k), 4th-order accurate for nonlinearities.
    """
    E = np.exp(dt * L)
    E2 = np.exp(0.5 * dt * L)
    M = 16
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = dt * L[:, None] + r[None, :]
    Q = dt * np.real(np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=1))
    f1 = dt * np.real(np.mean((-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR ** 2)) / (LR ** 3), axis=1))
    f2 = dt * np.real(np.mean((2.0 + LR + np.exp(LR) * (-2.0 + LR)) / (LR ** 3), axis=1))
    f3 = dt * np.real(np.mean((-4.0 - 3.0 * LR - LR ** 2 + np.exp(LR) * (4.0 - LR)) / (LR ** 3), axis=1))

    # 2/3 dealiasing mask
    N = u0.shape[-1]
    dealias = np.abs(np.fft.rfftfreq(N, d=1.0 / N)) <= (N / 3.0)

    v = np.fft.rfft(u0, axis=-1)
    for _ in range(n_steps):
        Nv = nonlin_fn(v, k) * dealias
        a = E2 * v + Q * Nv
        Na = nonlin_fn(a, k) * dealias
        b = E2 * v + Q * Na
        Nb = nonlin_fn(b, k) * dealias
        c = E2 * a + Q * (2.0 * Nb - Nv)
        Nc = nonlin_fn(c, k) * dealias
        v = E * v + f1 * Nv + 2.0 * f2 * (Na + Nb) + f3 * Nc
    return np.fft.irfft(v, n=N, axis=-1)


def _sample_grf_1d(rng: np.random.Generator, n_samples: int, N: int, L_dom: float, amp: float = 1.0, alpha: float = 2.0) -> np.ndarray:
    """Smooth periodic 1D Gaussian Random Field initial conditions on [0, L_dom)."""
    freqs = np.fft.rfftfreq(N, d=L_dom / N)
    n_f = len(freqs)
    scale = np.zeros(n_f, dtype=np.float64)
    scale[1:] = (1.0 + (2.0 * np.pi * freqs[1:] * (L_dom / (2.0 * np.pi))) ** 2) ** (-alpha / 2.0)
    re = rng.normal(0.0, 1.0, size=(n_samples, n_f))
    im = rng.normal(0.0, 1.0, size=(n_samples, n_f))
    im[:, 0] = 0.0
    if N % 2 == 0:
        im[:, -1] = 0.0
    spec = (re + 1j * im) * scale[None, :] * N
    u = np.fft.irfft(spec, n=N, axis=-1)
    u = u / (np.std(u, axis=-1, keepdims=True) + 1e-8) * amp
    return u


def _gen_1d_pde(
    name: str,
    rng: np.random.Generator,
    n_total: int = 400,
    N_hi: int = 256,
    N_lo: int = 128,
    n_rollout: int = 5,
) -> Dict[str, np.ndarray]:
    if name == "1D_Burgers":
        L_dom = 2.0 * np.pi
        k = 2.0 * np.pi * np.fft.rfftfreq(N_hi, d=L_dom / N_hi)
        L_op = -0.025 * (k ** 2)
        u0_hi = _sample_grf_1d(rng, n_total, N_hi, L_dom, amp=1.0, alpha=2.2)
        dt, sub = 0.002, 80  # step = 0.16s, 5 steps = 0.80s
        def nl(v: np.ndarray, kk: np.ndarray) -> np.ndarray:
            u = np.fft.irfft(v, n=N_hi, axis=-1)
            return -0.5j * kk * np.fft.rfft(u * u, axis=-1)
    elif name == "1D_KS":
        L_dom = 16.0 * np.pi
        k = 2.0 * np.pi * np.fft.rfftfreq(N_hi, d=L_dom / N_hi)
        L_op = (k ** 2) - (k ** 4)
        u0_hi = _sample_grf_1d(rng, n_total, N_hi, L_dom, amp=0.8, alpha=2.0)
        # Brief burn-in onto KS chaotic manifold before t=0
        dt, sub = 0.005, 80  # step = 0.40s
        def nl(v: np.ndarray, kk: np.ndarray) -> np.ndarray:
            u = np.fft.irfft(v, n=N_hi, axis=-1)
            return -0.5j * kk * np.fft.rfft(u * u, axis=-1)
        u0_hi = _etdrk4_step_1d(u0_hi, L_op, nl, dt=0.005, n_steps=200, k=k)
    elif name == "1D_Allen_Cahn":
        L_dom = 2.0 * np.pi
        k = 2.0 * np.pi * np.fft.rfftfreq(N_hi, d=L_dom / N_hi)
        L_op = -0.015 * (k ** 2) + 1.0
        u0_hi = _sample_grf_1d(rng, n_total, N_hi, L_dom, amp=0.65, alpha=2.0)
        dt, sub = 0.002, 75  # step = 0.15s
        def nl(v: np.ndarray, kk: np.ndarray) -> np.ndarray:
            u = np.fft.irfft(v, n=N_hi, axis=-1)
            return -np.fft.rfft(u ** 3, axis=-1)
    elif name == "1D_ARD":
        L_dom = 2.0 * np.pi
        k = 2.0 * np.pi * np.fft.rfftfreq(N_hi, d=L_dom / N_hi)
        L_op = -1j * 0.75 * k - 0.025 * (k ** 2) + 0.65
        raw = _sample_grf_1d(rng, n_total, N_hi, L_dom, amp=0.5, alpha=2.2)
        u0_hi = 0.5 + 0.35 * np.tanh(raw)  # strictly in (0.15, 0.85) for Fisher-KPP
        dt, sub = 0.002, 75  # step = 0.15s
        def nl(v: np.ndarray, kk: np.ndarray) -> np.ndarray:
            u = np.fft.irfft(v, n=N_hi, axis=-1)
            return -0.65 * np.fft.rfft(u * u, axis=-1)
    else:
        raise ValueError(name)

    traj_hi = np.zeros((n_total, n_rollout + 1, N_hi), dtype=np.float32)
    cur = u0_hi.copy()
    traj_hi[:, 0] = cur.astype(np.float32)
    for step in range(1, n_rollout + 1):
        cur = _etdrk4_step_1d(cur, L_op, nl, dt=dt, n_steps=sub, k=k)
        traj_hi[:, step] = cur.astype(np.float32)

    # Exact stride-2 subsampling for base resolution (N_lo = 128), keeping N_hi = 256 for 2x zero-shot SR!
    traj_lo = traj_hi[:, :, ::2].copy()
    return {
        "x_train": traj_lo[:240, 0],
        "y_train": traj_lo[:240, 1],
        "x_val": traj_lo[240:300, 0],
        "y_val": traj_lo[240:300, 1],
        "x_test": traj_lo[300:, 0],
        "y_test": traj_lo[300:, 1],
        "rollout_test": traj_lo[300:],        # (100, 6, 128)
        "x_test_2x": traj_hi[300:, 0],        # (100, 256)
        "y_test_2x": traj_hi[300:, 1],        # (100, 256)
    }


def _solve_darcy_2d(a_field: np.ndarray) -> np.ndarray:
    """Exact sparse finite-volume elliptic solver for -div(a grad u) = 1, u=0 on d[0,1]^2."""
    N = a_field.shape[0]
    h = 1.0 / (N + 1)
    inv_h2 = 1.0 / (h * h)
    # Interior grid indices 0..N-1 x 0..N-1
    rows, cols, vals = [], [], []
    for i in range(N):
        for j in range(N):
            idx = i * N + j
            aij = float(a_field[i, j])
            diag = 0.0
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < N and 0 <= nj < N:
                    a_face = 2.0 * aij * float(a_field[ni, nj]) / (aij + float(a_field[ni, nj]) + 1e-12)
                    rows.append(idx)
                    cols.append(ni * N + nj)
                    vals.append(-a_face * inv_h2)
                    diag += a_face * inv_h2
                else:
                    # Dirichlet boundary u = 0
                    diag += aij * inv_h2
            rows.append(idx)
            cols.append(idx)
            vals.append(diag)
    A = coo_matrix((vals, (rows, cols)), shape=(N * N, N * N)).tocsc()
    rhs = np.ones(N * N, dtype=np.float64)
    u = spsolve(A, rhs).reshape(N, N)
    return u


def _gen_2d_darcy(rng: np.random.Generator, n_total: int = 400, N_hi: int = 64) -> Dict[str, np.ndarray]:
    """2D Heterogeneous Darcy Flow on 64x64 (2x SR) & 32x32 (base) with smooth log-normal permeability."""
    kx = np.fft.fftfreq(N_hi, d=1.0 / N_hi)
    ky = np.fft.rfftfreq(N_hi, d=1.0 / N_hi)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    scale = (9.0 + (2.0 * np.pi) ** 2 * (KX ** 2 + KY ** 2)) ** (-1.5)
    scale[0, 0] = 0.0

    A_hi = np.zeros((n_total, N_hi, N_hi), dtype=np.float32)
    U_hi = np.zeros((n_total, N_hi, N_hi), dtype=np.float32)
    for m in range(n_total):
        re = rng.normal(0.0, 1.0, size=scale.shape)
        im = rng.normal(0.0, 1.0, size=scale.shape)
        g = np.fft.irfft2((re + 1j * im) * scale * (N_hi * N_hi), s=(N_hi, N_hi))
        g = g / (np.std(g) + 1e-8)
        a = np.exp(0.75 * np.tanh(g))  # smooth heterogeneous contrast ~4.5x
        u = _solve_darcy_2d(a)
        A_hi[m] = a.astype(np.float32)
        U_hi[m] = u.astype(np.float32)

    A_lo = A_hi[:, ::2, ::2].copy()
    U_lo = U_hi[:, ::2, ::2].copy()
    return {
        "x_train": A_lo[:240],
        "y_train": U_lo[:240],
        "x_val": A_lo[240:300],
        "y_val": U_lo[240:300],
        "x_test": A_lo[300:],
        "y_test": U_lo[300:],
        "x_test_2x": A_hi[300:],
        "y_test_2x": U_hi[300:],
    }


def _gen_2d_navier_stokes(rng: np.random.Generator, n_total: int = 400, N_hi: int = 64, n_rollout: int = 4) -> Dict[str, np.ndarray]:
    """2D Incompressible Navier-Stokes Vorticity (2/3-dealiased Crank-Nicolson pseudo-spectral)."""
    nu = 2e-3
    dt = 0.01
    steps_per_frame = 25  # 0.25s per operator step
    kx = np.fft.fftfreq(N_hi, d=1.0 / (2.0 * np.pi * N_hi))
    ky = np.fft.rfftfreq(N_hi, d=1.0 / (2.0 * np.pi * N_hi))
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    inv_K2 = np.where(K2 > 0, 1.0 / np.maximum(K2, 1e-12), 0.0)
    dealias = (np.abs(KX) <= (N_hi / 3.0)) & (np.abs(KY) <= (N_hi / 3.0))

    grid = np.linspace(0.0, 2.0 * np.pi, N_hi, endpoint=False)
    XX, YY = np.meshgrid(grid, grid, indexing="ij")
    f_hat = np.fft.rfft2(0.1 * (np.sin(XX + YY) + np.cos(XX + YY)))

    # Initial Gaussian random vorticity fields
    scale = (4.0 + K2) ** (-1.4)
    scale[0, 0] = 0.0
    re = rng.normal(0.0, 1.0, size=(n_total, *scale.shape))
    im = rng.normal(0.0, 1.0, size=(n_total, *scale.shape))
    w0 = np.fft.irfft2((re + 1j * im) * scale[None, :, :] * (N_hi * N_hi), s=(N_hi, N_hi))
    w0 = w0 / (np.std(w0, axis=(1, 2), keepdims=True) + 1e-8)

    w_hat = np.fft.rfft2(w0)
    c_num = 1.0 - 0.5 * dt * nu * K2
    c_den = 1.0 + 0.5 * dt * nu * K2

    def advance(wh: np.ndarray, n_st: int) -> np.ndarray:
        for _ in range(n_st):
            psi_h = wh * inv_K2
            ux = np.fft.irfft2(1j * KY * psi_h, s=(N_hi, N_hi))
            uy = np.fft.irfft2(-1j * KX * psi_h, s=(N_hi, N_hi))
            wx = np.fft.irfft2(1j * KX * wh, s=(N_hi, N_hi))
            wy = np.fft.irfft2(1j * KY * wh, s=(N_hi, N_hi))
            adv_h = np.fft.rfft2(ux * wx + uy * wy) * dealias
            wh = (c_num * wh + dt * (-adv_h + f_hat)) / c_den
        return wh

    # Burn-in 0.5s onto turbulent vorticity manifold
    w_hat = advance(w_hat, 50)
    traj_hi = np.zeros((n_total, n_rollout + 1, N_hi, N_hi), dtype=np.float32)
    traj_hi[:, 0] = np.fft.irfft2(w_hat, s=(N_hi, N_hi)).astype(np.float32)
    for st in range(1, n_rollout + 1):
        w_hat = advance(w_hat, steps_per_frame)
        traj_hi[:, st] = np.fft.irfft2(w_hat, s=(N_hi, N_hi)).astype(np.float32)

    traj_lo = traj_hi[:, :, ::2, ::2].copy()
    return {
        "x_train": traj_lo[:240, 0],
        "y_train": traj_lo[:240, 1],
        "x_val": traj_lo[240:300, 0],
        "y_val": traj_lo[240:300, 1],
        "x_test": traj_lo[300:, 0],
        "y_test": traj_lo[300:, 1],
        "rollout_test": traj_lo[300:],       # (100, 5, 32, 32)
        "x_test_2x": traj_hi[300:, 0],       # (100, 64, 64)
        "y_test_2x": traj_hi[300:, 1],       # (100, 64, 64)
    }


def generate_all_6_pdes() -> Dict[str, Any]:
    os.makedirs(DATA_DIR, exist_ok=True)
    manifest: Dict[str, Any] = {}
    specs = [
        ("1D_Burgers", 101),
        ("1D_KS", 102),
        ("1D_Allen_Cahn", 103),
        ("1D_ARD", 104),
        ("2D_Darcy_Flow", 105),
        ("2D_Navier_Stokes", 106),
    ]
    for name, seed in specs:
        out_path = os.path.join(DATA_DIR, f"{name}.npz")
        if not os.path.exists(out_path):
            rng = np.random.default_rng(seed)
            print(f"Generating {name}...", flush=True)
            if name.startswith("1D_"):
                pack = _gen_1d_pde(name, rng)
            elif name == "2D_Darcy_Flow":
                pack = _gen_2d_darcy(rng)
            else:
                pack = _gen_2d_navier_stokes(rng)
            np.savez_compressed(out_path, **pack)
        raw = open(out_path, "rb").read()
        z = np.load(out_path)
        manifest[name] = {
            "file": f"data/{name}.npz",
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "x_train_shape": list(z["x_train"].shape),
            "x_val_shape": list(z["x_val"].shape),
            "x_test_shape": list(z["x_test"].shape),
            "x_test_2x_shape": list(z["x_test_2x"].shape),
            "has_rollout": "rollout_test" in z.files,
        }
        print(f"  [OK] {name:<18} | {len(raw):,} B | train={manifest[name]['x_train_shape']} | 2x_SR={manifest[name]['x_test_2x_shape']}", flush=True)

    mpath = os.path.join(DATA_DIR, "manifest_pde_sha256.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    generate_all_6_pdes()
