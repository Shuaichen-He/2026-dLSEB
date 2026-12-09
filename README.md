# dLSEB — Differentiable Land Surface Energy Balance Model

Code, data pipeline, and experiments for the manuscript *"Differentiable parameter optimization for a land surface energy balance model"*.

dLSEB is a land surface energy balance model implemented in JAX in which the governing equations — radiative transfer, Monin–Obukhov turbulent transport, and soil heat diffusion — are solved inside the computational graph and remain exactly satisfied at every time step. Physical parameters and machine-learned components can therefore be optimized together by gradient descent under a hard energy-balance constraint.

## Repository layout

| Path | Content |
|------|---------|
| [`dLSEB/`](dLSEB/README.md) | The model package: turbulence, soil heat transfer, energy-balance solver, loss and optimizers |
| [`data/`](data/README.md) | Three-step observational pipeline: valid-period search → best-period selection → component-wise parameter estimation |
| `Experiments/1.idealized_experiment/` | Idealized soil thermal diffusivity retrieval — direct scalar vs. MLP (paper §2.1, §4.1) |
| `Experiments/2.parameter_optimization/` | EST / RSL / RHS / RHT / OPT and the z₀ₕ reparameterizations OPT-c / NN-c at three sites (paper §3.3, §4.2–4.3) |
| `Experiments/3.discussion/` | Discussion experiments: σ upper bound (§5.3), standardized loss, fixed-parameter z₀ₕ substitution (§5.4) |
| `paper/` | Manuscript sources and figure scripts (not required to run the experiments) |

## Sites and data

Observations come from three desert stations of the HiWATER network in the Heihe River Basin, China — Huazhaizi (100.32°E, 38.77°N), Ejin (100.99°E, 42.11°N), and Shenshawo (100.49°E, 37.46°N) — and are available from the National Tibetan Plateau Data Center (http://data.tpdc.ac.cn).

## Environment

Python ≥ 3.12 with JAX 0.10.0, optax, lineax, optimistix, equinox, pandas, numpy, matplotlib (see `pyproject.toml`).

```bash
# with uv
uv sync
# or with pip
pip install -e .
```

## Quick start

```bash
# 1. Idealized experiment (direct vs. MLP diffusivity retrieval)
python Experiments/1.idealized_experiment/a.direct_lmd.py
python Experiments/1.idealized_experiment/b.nn_lmd.py

# 2. Parameter optimization at the three sites (EST baseline → OPT)
python Experiments/2.parameter_optimization/0.EST/run_estimation.py --all
python "Experiments/2.parameter_optimization/1.run_experiments.py" --all

# 3. Figures and summary tables
python Experiments/2.parameter_optimization/2.batch_visualization.py
python Experiments/2.parameter_optimization/3.summary.py --all
```

See the README in each directory for the full command-line options and the discussion experiments.

## License

Distributed under the MIT License. See `LICENSE` for details.
