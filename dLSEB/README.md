# dLSEB — Differentiable Land Surface Energy Balance Model

**Author:** Shuaichen He

## Overview

dLSEB is a JAX-based differentiable land surface energy balance model. It computes turbulent fluxes with Monin–Obukhov similarity theory, solves soil heat transfer with a Crank–Nicolson scheme, and closes the surface energy balance by Newton root-finding (`optimistix`). The model is differentiable end to end, so physical parameters — and optionally the initial soil-temperature state — can be optimized by gradient descent under a hard energy-balance constraint.

## Structure

```
dLSEB/
├── config.py              # Shared configuration: constants, layer geometry, optimizer groups, training settings
├── data_loader.py         # Forcing & observation CSVs → JAX arrays (defaults to Ejin)
├── main.py                # Standalone single-site run: spin-up → optimization → T0 assimilation → save
└── model/
    ├── __init__.py
    ├── turbulence.py      # Monin–Obukhov turbulent transport
    ├── energy_balance.py  # Radiation budget, soil diffusion, energy-balance solver, spin-up, time scan
    └── loss_update.py     # Loss, physical bounds, Adam groups, NaN-safe updates, T0 assimilation
```

## Modules

**`config.py`** — physical constants, soil layer geometry, three Adam optimizer groups (α/σ/z₀ₘ, k, log C), T₀ assimilation flags, and training hyperparameters. All modules import their settings from here.

**`data_loader.py`** — reads meteorological forcing, soil temperature/moisture profiles, and eddy-covariance fluxes from CSV files and assembles them into JAX arrays for training and simulation.

**`model/turbulence.py`** — Monin–Obukhov similarity theory: Paulson (1970) stability correction functions, the heat-roughness parameterization following Zeng et al. (1998), convective gustiness correction, and the coupled (u\*, θᵥ\*) fixed-point iteration via `optimistix.fixed_point`, yielding sensible heat flux H.

**`model/energy_balance.py`** — net radiation, ground heat flux (Fourier's law), Crank–Nicolson multi-layer soil heat diffusion solved with `lineax`'s tridiagonal solver, surface temperature from `optimistix.root_find` (Newton + implicit adjoint), soil spin-up, and `lax.scan` time stepping.

**`model/loss_update.py`** — multi-variable RMSE loss (soil temperature at 4 depths, R_su, R_lu, H, G at 6 cm), physically bounded parameters, three independent Adam optimizer groups, NaN-safe gradient updates, and gradient-based T₀ assimilation.

## Relationship to the experiment scripts

`main.py` runs the complete single-site pipeline and is intended for quick debugging and validation. The scripts under `Experiments/` do **not** depend on `main.py`: they call the dLSEB functions directly (`spin_up_soil_T`, `scan_training_periods`, `loss`, `safe_update`, …) and assemble their own training loops for flexible batch control.

## Dependencies

JAX / jax.numpy, [optax](https://github.com/google-deepmind/optax) (Adam), [lineax](https://github.com/patrick-kidger/lineax) (tridiagonal solve), [optimistix](https://github.com/patrick-kidger/optimistix) (root-finding, fixed point, implicit adjoint), equinox, pandas, numpy, matplotlib. See `pyproject.toml`.

## License

For academic research use.
