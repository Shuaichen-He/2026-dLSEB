# Loss standardisation experiment (`loss_add_std`)

## Goal

Test whether dividing every RMSE term of the OPT experiment's loss function by
the standard deviation of the corresponding observation balances the different
units of soil temperature and energy-flux variables, and whether this improves
the fit to soil temperature.

The setup is identical to the baseline OPT experiment in
`../../2.parameter_optimization/4.OPT` (same data, initial
parameters, optimisers, learning rates, spin-up, T0 data assimilation and early
stopping). Only the loss function is changed.

## Loss definition

For each site, the baseline OPT loss is

```
L = RMSE(T) + RMSE(Rsu) + RMSE(Rlu) + RMSE(H) + RMSE(G6)
```

where `T` pools the four observed depths (2, 4, 10, 20 cm) and `G6` is the
6 cm ground heat flux derived from the modelled temperature gradient. The
standardised loss used here is

```
L_std = RMSE(T)/std(T_obs) + RMSE(Rsu)/std(Rsu_obs)
      + RMSE(Rlu)/std(Rlu_obs) + RMSE(H)/std(H_obs)
      + RMSE(G6)/std(G6_obs)
```

Each denominator uses the same observation window as its RMSE:
`T_obs = Train_T[1:, :4]`, `G6_obs = G[0:]`, and the full observed series for
the radiation and turbulent-flux terms. A floor of `1e-8` avoids division by a
constant series. The implementation is in `1.run_std_all.py`, function
`make_loss_fn`.

## How to run

From this directory:

```bash
python "1.run_std_all.py"                 # all three sites
python "1.run_std_all.py" --site Ejin     # one site
python "1.run_std_all.py" --epochs 20     # short smoke test

python "2.compare_std_all.py"             # visualise and compare with OPT
python "2.compare_std_all.py" --site Ejin # compare one site
```

`2.compare_std_all.py` imports the plotting helpers of
`../../2.parameter_optimization/2.batch_visualization.py` so that the
figure layout, fonts, colours, date axis and SVG/PDF outputs are identical to
the original experiment. The baseline OPT results must already exist.

## Outputs

- `OPT_std/{site}/`: `params_hat_values.npy`, `T_loss_values.npy`,
  `EB_result.npy`, `T_result.npy`, `OPT.log`, `metrics_OPT.npy`, and
  `losses.*`, `model_output.*` (same figures as the baseline).
- `compare/{site}/compare_model_output.*`: six-panel time series with
  Obs (black circles), EST (blue), OPT (red) and OPT-std (green).
- `compare/rmse_compare.*`, `corr_compare.*`: grouped bars for the six
  standard variables, OPT vs OPT-std, one bar per site.
- `compare/T_depth_rmse.*`: RMSE at 2, 4, 10 and 20 cm.
- `compare/comparison.log`: full RMSE/correlation table and mean soil
  temperature changes.
- `summary_std.log`: optimisation summary; `viz_run.log`: visualisation log.

## Results (three-site mean)

| Soil temperature RMSE | OPT | OPT-std | Change |
|---|---:|---:|---:|
| T2cm  | 4.546 K | 4.255 K | -6.4% |
| T4cm  | 4.625 K | 4.519 K | -2.3% |
| T10cm | 4.101 K | 2.567 K | -37.4% |
| T20cm | 3.186 K | 2.114 K | -33.6% |

Per site, the largest temperature gains occur at Huazhaizi (T10cm 3.36 -> 2.13 K,
T20cm 1.21 -> 0.87 K) and Shenshawo (T10cm 5.21 -> 2.92 K, T20cm 5.06 -> 2.23 K,
T20cm correlation -0.028 -> 0.975). At Ejin, the shallow layers get slightly
worse (T2cm 4.06 -> 4.50 K, T4cm 4.14 -> 5.36 K) even though T10cm improves
(3.74 -> 2.65 K).

The improvement is not free: sensible-heat RMSE increases at all three sites
(+4.5, +30.5 and +3.3 W m^-2 for Huazhaizi, Ejin and Shenshawo), and Ejin's
outgoing longwave RMSE rises from 10.7 to 35.9 W m^-2. Standardisation therefore
does rebalance the loss towards soil temperature, especially the deeper layers,
but a single global set of observation-std weights does not improve every
variable at every site.

## Caveat

The standardised loss occasionally produced non-finite gradients after an
overshooting step. `1.run_std_all.py` rejects such steps and restores the best
state (see the `unstable` check in the optimisation loop); the baseline OPT run
never needed this guard. The resulting optimised `z0m` also drifts to constraint
extremes (the lower bound 1e-6 m at Ejin, and about 0.8-0.95 m at the other two
sites where no upper constraint is applied), so the comparison should be read
as a diagnostic of the weighting rather than as a fully like-for-like parameter
estimate.
