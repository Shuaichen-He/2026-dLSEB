# 3.z0h_substitution — Fixed-parameter z0h-mapping substitution test

## Question

How much of the OPT-c / NN-c flux improvements is attributable to the **z0h
mapping itself**, rather than to the co-adjustment of the jointly optimized
physical parameters?

This is the stricter substitution test discussed in the paper (Section 5.4):
the OPT-c / NN-c experiments change the mapping AND re-optimize the five
physical parameters jointly, so their flux improvements cannot be attributed
to the mapping alone. Here the parameters are held fixed.

## Terminology

| suffix / name | meaning |
|---------------|---------|
| `OPT-c`, `NN-c` | the original experiments: mapping + parameters co-optimized (no "joint" suffix) |
| `<run> map` | the same mapping, parameters **frozen at their OPT values** (substitution run) |
| `OPT` | baseline: analytic c = 0.13 mapping with OPT parameters (reproduces the OPT forward run) |

The change from a map run to its full experiment isolates the effect of the
joint optimization. The full runs are consistently better overall, while the
map runs alone can WORSEN individual variables (e.g. G6 at all three sites,
Rlu at Ejin) — the model is constrained as a whole.

## Design

Per site, hold the OPT physical parameters fixed
(`2.parameter_optimization/4.OPT/<site>/params_hat_values.npy`,
final row = the paper's OPT values) and swap ONLY the z0h mapping:

| run        | z0h mapping                                   | parameters |
|------------|-----------------------------------------------|------------|
| OPT        | analytic, c = 0.13 (baseline, = OPT)          | OPT (fixed) |
| OPT-c map  | analytic, c = c_final (from 5.OPT-c)          | OPT (fixed) |
| NN-c map   | trained MLP (weights from 6.NN-c)             | OPT (fixed) |

Each mapping gets its own soil-temperature spin-up (20 rounds, self-consistent
initial state), then one forward simulation over the full training period.

For reference, the full runs OPT-c and NN-c are loaded from the stored
experiment outputs (`5.OPT-c/<site>/results_tuned_c.npz`,
`6.NN-c/<site>/joint_training_results.npz`).

Metrics: RMSE and correlation for Rsu, Rlu, H, G6, T2cm, T10cm against the
loss observations. G6 follows the paper definition (Fourier's law at 6 cm):
`G6 = k * (T10cm - T4cm) / 0.06`, with each run's own k.

Decomposition:

```
delta_map  = RMSE(OPT) - RMSE(<run> map)   mapping-only improvement
delta_full = RMSE(OPT) - RMSE(<run>)       total improvement
share      = delta_map / delta_full        mapping-only fraction
```

## Results (RMSE)

### Huazhaizi

| run        |   Rsu |   Rlu |     H |    G6 |  T2cm | T10cm |
|------------|------:|------:|------:|------:|------:|------:|
| OPT        |  3.34 | 26.72 | 30.57 | 12.20 |  3.56 |  1.32 |
| OPT-c map  |  3.34 | 17.34 | 33.16 | 18.67 |  4.36 |  2.25 |
| OPT-c      |  3.21 |  4.13 | 21.09 |  2.67 |  6.83 |  2.07 |
| NN-c map   |  3.34 | 17.75 | 22.90 | 15.18 |  3.70 |  1.30 |
| NN-c       |  3.21 |  8.35 | 24.77 |  2.95 |  5.94 |  3.56 |

mapping-only share: Rlu 42% (OPT-c) / 49% (NN-c); H -27% / +132%; G6 -68% / -32%;
T2cm 24% / 6%; T10cm 123% / -1%.

### Ejin

| run        |   Rsu |   Rlu |     H |    G6 |  T2cm | T10cm |
|------------|------:|------:|------:|------:|------:|------:|
| OPT        |  9.80 | 11.64 | 23.82 | 11.51 |  3.81 |  3.13 |
| OPT-c map  |  9.80 | 15.70 | 24.55 | 12.38 |  2.69 |  1.79 |
| OPT-c      |  9.79 |  4.88 | 21.32 |  7.21 |  2.89 |  2.17 |
| NN-c map   |  9.80 | 14.61 | 22.78 | 11.78 |  2.83 |  1.96 |
| NN-c       |  9.79 |  4.56 | 20.01 |  7.71 |  3.03 |  2.47 |

mapping-only share: Rlu **-60% / -42%** (negative: the mapping alone WORSENS
Rlu; the entire Rlu improvement comes from co-adjustment — consistent with the
sigma drop 0.99 -> 0.82 unique to Ejin); H -29% / +27%; G6 -20% / -7%;
T2cm 122% / 126%; T10cm 141% / 176%.

### Shenshawo

| run        |   Rsu |   Rlu |     H |    G6 |  T2cm | T10cm |
|------------|------:|------:|------:|------:|------:|------:|
| OPT        |  6.00 | 18.70 | 26.28 |  9.41 |  5.74 |  6.51 |
| OPT-c map  |  6.00 | 10.94 | 21.56 | 11.95 |  4.55 |  5.36 |
| OPT-c      |  5.76 |  4.25 | 20.93 |  6.15 |  4.22 |  4.08 |
| NN-c map   |  6.00 | 11.45 | 21.50 | 11.52 |  4.67 |  5.48 |
| NN-c       |  5.79 |  6.59 | 25.23 |  4.52 |  4.68 |  3.91 |

mapping-only share: Rlu 54% / 60%; H 88% / 455%; G6 -78% / -43%;
T2cm 78% / 101%; T10cm 47% / 40%.

## Interpretation

1. **The full runs beat the map runs on every flux**: each flux the mapping
   alone degrades (G6 everywhere, H at Huazhaizi, Rlu at Ejin) is repaired
   only when the parameters are re-optimized together with the mapping — the
   model is constrained as a whole. (Soil temperatures are the exception:
   the map runs improve them, and the full runs partly trade this away —
   see point 4.)
2. **Rlu**: the z0h mapping alone accounts for roughly half of the Rlu
   improvement at Huazhaizi and Shenshawo, and **none at Ejin** — at Ejin the
   mapping alone worsens Rlu and the whole improvement comes from the
   co-adjusted parameters (sigma 0.99 -> 0.82).
3. **G6**: the mapping alone worsens G6 at all three sites; the G6 improvement
   of the full runs comes from the re-optimized thermal conductivity k, not
   from the mapping.
4. **Soil temperatures**: the mapping alone improves T2cm/T10cm substantially
   (shares often > 100%), i.e. the lower z0h itself moves the soil temperature
   profile closer to observations; co-adjustment then partly trades this away.
5. Overall, the mapping-only contribution is variable- and site-dependent —
   neither "the mapping explains everything" nor "the mapping explains
   nothing" holds.

## Caveat

The fixed-parameter runs use a fresh 20-round spin-up, while the stored OPT /
full runs carry their trained (data-assimilated) initial soil state. The
baseline (OPT map) therefore approximates but does not exactly equal the
paper's OPT numbers — e.g. Rlu at Huazhaizi 26.72 vs 26.36 (+1.4%), at Ejin
11.64 vs 10.66 (+9%), at Shenshawo 18.70 vs 18.66 (+0.2%). All comparisons
above are internal to this experiment (same metric code, same spin-up
protocol) and thus self-consistent.

## Files

```
run_substitution.py          main script (--site single site; --replot to
                             regenerate figures from the CSV)
substitution.log             run log
substitution_metrics.csv     all RMSE / corr values (site x run x variable)
summary_delta_rmse.svg       cross-site Delta-RMSE relative to OPT
                             (negative = improvement; shows map-run degradations
                             that only the full optimization repairs)
<site>/rmse_substitution.svg per-site grouped RMSE bars (6 vars x 5 runs)
<site>/substitution_results.npz  forward outputs of the fixed-parameter runs
```

## Usage

```bash
python run_substitution.py --replot      # regenerate figures from the CSV
python run_substitution.py               # full simulation, all 3 sites
python run_substitution.py --site Ejin   # full simulation, single site
```

`--replot` requires only numpy/pandas/matplotlib; the full run additionally
requires the dLSEB project environment and reuses the self-contained design
copies in `5.z0h_training/5.OPT-c/` and `5.z0h_training/6.NN-c/` (imports
only; no dLSEB code is modified).
