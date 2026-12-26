# BW-PDE-PRISM: Von Neumann Contractive Spectral Integrating-Factor & Fourier-Sobolev Neural Operator Across 6 Canonical Nonlinear PDEs

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Author](https://img.shields.io/badge/Author-BespokeWorks%20AI%20Ltd-059669.svg)](https://bespokeworks.ai)

**Author:** Theo Coleman (BespokeWorks AI Ltd, [https://bespokeworks.ai](https://bespokeworks.ai), Birmingham, UK)  
**Preprint:** [BW_PDE_PRISM_PREPRINT.pdf](BW_PDE_PRISM_PREPRINT.pdf) (CC-BY-4.0)  
**Full Report:** [PDE_PRISM_REPORT.md](PDE_PRISM_REPORT.md)

![BW-PDE-PRISM 6-Panel Dashboard](results/bw_pde_prism_dashboard.png)

## Key Verified Results (`6` Canonical PDEs x `3` Seeds x `8` Methods = `144` Models, `600` Unseen Test Fields)

`BW-PDE-PRISM` unites a **Von Neumann Contractive Spectral Integrating-Factor Propagator Split** (`|H_lin(k)| <= 1.0`, forward-FFT resolution-invariant), a **Multi-Scale Fourier-Sobolev `H^1` Spectral Loss** (`Rel L^2 + 0.35 Rel H^1`), and **Training-Gated Exact Conservation Projection** under a single unified 1D/2D architecture (zero per-PDE tuning).

| Method | Macro `L^2` (6 PDEs) | Macro `H^1` (6 PDEs) | Macro `2x` Zero-Shot SR | Macro Rollout (5 PDEs) | 600-Field Wilcoxon (`W-T-L`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`BW_PDE_PRISM`** | **`0.00522`** | **`0.01603`** | **`0.00905`** | **`0.01480`** | Baseline (`#1` on `4/4` macro metrics) |
| `Abl_NoSobolevLoss` | `0.00625` | `0.02281` | `0.00966` | `0.01589` | `519W-0T-81L` (`p <= 8.58e-70`) |
| `Vanilla_FNO` | `0.00932` | `0.03008` | `0.01257` | `0.04450` | `566W-0T-34L` (`p < 1e-80`) |
| `Abl_NoIntegratingFactor` | `0.01030` | `0.02193` | `0.01323` | `0.04298` | `557W-0T-43L` (`p < 1e-80`) |
| `UNet_Grid` | `0.02082` | `0.08260` | `0.09662` | `0.03687` | `594W-0T-6L` (`p < 1e-90`) |
| `MLP_Grid` | `0.07815` | `0.50388` | `0.07921` | `0.15138` | `598W-0T-2L` (`p < 1e-90`) |
| `DeepONet` | `0.19276` | `0.55517` | `0.19412` | `0.26080` | `600W-0T-0L` (`p < 1e-90`) |
| `Spectral_Ridge` | `0.19630` | `0.50932` | `0.19631` | `0.25043` | `600W-0T-0L` (`p < 1e-90`) |

## Reproduce & Verify

```bash
pip install numpy scipy torch matplotlib pytest
python pde_datasets.py       # Generates SHA-256 pinned 6-PDE datasets
python run_pde_prism.py      # Reproduces all 144 models across 3 seeds
python make_pde_dashboard.py # Rebuilds 300-DPI 6-panel dashboard
pytest -v test_pde_op16.py   # Runs 6/6 zero-leakage, conservation, 2x SR & replay tests
```
