# Data-Driven Governing-Equation Discovery (SINDy)
*Sparse regression that recovers the Lorenz system's equations from noisy trajectory data.*
**Domain:** Scientific Machine Learning / System Identification  |  **Stack:** Python, SINDy (sparse regression), SciPy, NumPy

---

## Overview

SINDy (Sparse Identification of Nonlinear Dynamics) discovers the governing differential equations of the chaotic Lorenz system directly from noisy trajectory data, recovering the exact coefficients through sparse regression over a polynomial library.

## Approach

A Lorenz trajectory is generated and corrupted with noise; derivatives are estimated numerically. Sequential thresholded least squares selects the few active library terms per equation, yielding an interpretable model that is then simulated forward and compared to the truth.

## Results

From noisy data SINDy recovers the Lorenz equations almost exactly, e.g. dx/dt approximately '-9.99 x + 9.99 y' against the true -10x + 10y, and the identified model reproduces the attractor.

### Key numbers to reproduce

| Metric | Value |
|---|---|
| Coefficient recovery error | 9.993 |
| Library terms | 10 |
| Samples | 5000 |
| Random seed | 0 |

## Figures & Schematics

![SINDy equation-discovery pipeline.](02_Figures/schem01_sindy.png)

*SINDy equation-discovery pipeline.*

![The Lorenz attractor reconstructed from data.](02_Figures/fig01_attractor.png)

*The Lorenz attractor reconstructed from data.*

![Discovered sparse coefficient matrix.](02_Figures/fig02_coeffs.png)

*Discovered sparse coefficient matrix.*

![Forward simulation of the identified model vs the truth.](02_Figures/fig03_simulation.png)

*Forward simulation of the identified model vs the truth.*

![Phase projections](02_Figures/fig04_phase_projections.png)

*Phase projections*

![Active terms](02_Figures/fig05_active_terms.png)

*Active terms*


## How to reproduce

Requirements: Python 3.10+, `numpy scipy scikit-learn matplotlib autograd imageio` (all CPU-only). The shared helper `mlkit.py` is bundled in `01_Code/`.

```bash
cd 01_Code
python train.py
```
The random seed is fixed, so re-running reproduces the same numbers as the table below.

Typical runtime: ~20 s on CPU.

## License

MIT. See `LICENSE`.

## Files

```
01_Code/
  mlkit.py
  train.py
02_Figures/
  fig01_attractor.png
  fig02_coeffs.png
  fig03_simulation.png
  fig04_phase_projections.png
  fig05_active_terms.png
  schem01_sindy.png
03_Results/
  metrics.json
```

---
*Part of a 25-project Machine Learning portfolio (scientific ML, neural operators, PINNs, and applied ML). Reproducible, fixed-seed, CPU-only.*
