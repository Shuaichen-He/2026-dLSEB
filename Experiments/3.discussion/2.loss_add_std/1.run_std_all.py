"""
Std-normalised OPT experiment (loss_add_std)
============================================
Same setup as 2.parameter_optimization/4.OPT, except each RMSE term of
the loss is divided by the standard deviation of its observation:

    L = RMSE(T)/std(T) + RMSE(Rsu)/std(Rsu) + RMSE(Rlu)/std(Rlu)
      + RMSE(H)/std(H) + RMSE(G6)/std(G6)

All denominators use the same observation window as the corresponding RMSE.
The optimisation settings (parameters, optimisers, spin-up, T0 assimilation,
early stopping, epochs) are identical to the OPT baseline so the comparison
isolates only the loss normalisation.

Usage
-----
    python "1.run_std_all.py"                     # 3 sites
    python "1.run_std_all.py" --site Huazhaizi    # one site
    python "1.run_std_all.py" --epochs 20         # quick smoke test
"""

import os
import sys
import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import lax

from contextlib import contextmanager


@contextmanager
def Tee(filepath):
    """Duplicate stdout to a log file."""
    original = sys.stdout
    with open(filepath, "w", encoding="utf-8") as f:
        class _Tee:
            def write(self, data):
                original.write(data)
                f.write(data)

            def flush(self):
                original.flush()
                f.flush()

        sys.stdout = _Tee()
        try:
            yield
        finally:
            sys.stdout = original


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
DLSEB_DIR = os.path.join(REPO_ROOT, "dLSEB")
sys.path.insert(0, REPO_ROOT)
sys.path.insert(1, DLSEB_DIR)

if "EQX_ON_ERROR" not in os.environ:
    os.environ["EQX_ON_ERROR"] = "nan"

NUM_EPOCHS = 500
SPIN_UP_DAYS = 20
BASE_LR_ASZ = 1e-2
BASE_LR_K = 1e-1
BASE_LR_C = 1e-1
GRAD_SCALE = [1.0, 1.0, 1.0, 1.0, 1.0]
DO_DA_T0 = True
T0_LR = 1

DATA_BASE = os.path.join(REPO_ROOT, "data", "2.data_selection")
PARAMS_DIR = os.path.join(REPO_ROOT, "data", "3.estimate_parameters")
OUT_DIR = os.path.join(SCRIPT_DIR, "OPT_std")
SITES = ["Huazhaizi", "Ejin", "Shenshawo"]
SITE_Z_ATM = {s: 4.5 for s in SITES}

from dLSEB.model.energy_balance import spin_up_soil_T, scan_training_periods
from dLSEB.model.loss_update import rmse, apply_constraints


def load_site_data(site_name):
    """Identical to the OPT baseline data loader."""
    import pandas as pd

    site_dir = os.path.join(DATA_BASE, site_name)
    data = pd.read_csv(os.path.join(site_dir, "meteo_var.csv"))
    soil_data = pd.read_csv(os.path.join(site_dir, "soil.csv"))
    flux = pd.read_csv(os.path.join(site_dir, "ec_var.csv"))
    air_constant = pd.read_csv(os.path.join(site_dir, "air_constants.csv"))

    rho = air_constant["rho"].astype(float).values
    Rsd = jnp.where(data["DR"].astype(float).values > 0,
                    data["DR"].astype(float).values, 0.0)
    Rld = data["DLR_Cor"].astype(float).values
    T_atm = data["Ta_5m"].astype(float).values + 273.15
    u = flux["Wnd"].astype(float).values
    P = data["Press"].astype(float).values
    q_atm = flux["H2O"].astype(float).values / 1000.0
    meteo_input = jnp.array([Rsd, Rld, T_atm, q_atm, u, rho, P])

    Rsu = jnp.where(data["UR"].astype(float).values > 0,
                    data["UR"].astype(float).values, 0.0)
    Rlu = data["ULR_Cor"].astype(float).values
    Hs = flux["Hs"].astype(float).values
    G = -1 * jnp.array([
        soil_data["Gs_1"].astype(float).values,
        soil_data["Gs_2"].astype(float).values,
        soil_data["Gs_3"].astype(float).values,
    ]).mean(axis=0)
    T_sfc = jnp.array(soil_data["Ts_0cm"].astype(float).values).T + 273.15
    Train_T = (jnp.array([
        soil_data["Ts_2cm"].astype(float).values,
        soil_data["Ts_4cm"].astype(float).values,
        soil_data["Ts_10cm"].astype(float).values,
        soil_data["Ts_20cm"].astype(float).values,
    ]).T + 273.15)

    return {
        "meteo_input": meteo_input, "Train_T": Train_T, "Rsu": Rsu,
        "Rlu": Rlu, "Hs": Hs, "G": G, "T_sfc": T_sfc,
    }


def load_initial_params(site_name):
    params_dict = np.load(os.path.join(PARAMS_DIR, f"{site_name}.npy"),
                          allow_pickle=True).item()
    return (float(params_dict["alpha"]), float(params_dict["sigma"]),
            float(params_dict["z0m"]), float(params_dict["k"]),
            float(params_dict["C"]))


def safe_std(x):
    """Observation std, floored to avoid division by a (near-)constant series."""
    s = jnp.std(x)
    return jnp.where(s > 1e-8, s, 1.0)


def make_loss_fn():
    """OPT loss with every RMSE term normalised by its observation std."""

    def loss_fn(params, meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G, T_sfc):
        alpha, sigma, z0m, k, C = params
        Rsu_hat, Rlu_hat, H_hat, G_hat, T_sfc_hat, T_hat = scan_training_periods(
            alpha, sigma, z0m, k, C, meteo_input, spin_up_T0
        )

        # Windows match the baseline RMSE windows exactly.
        T_obs = Train_T[1:, :4]
        G_obs = G[0:]
        total = (
            rmse(T_hat[1:, :4], T_obs) / safe_std(T_obs)
            + rmse(Rsu_hat, Rsu) / safe_std(Rsu)
            + rmse(Rlu_hat, Rlu) / safe_std(Rlu)
            + rmse(H_hat, Hs) / safe_std(Hs)
            + rmse(k * (T_hat[0:, 2] - T_hat[0:, 1]) / 0.06, G_obs)
              / safe_std(G_obs)
        )
        return total

    return loss_fn


def make_optimizers():
    return (
        optax.adam(learning_rate=BASE_LR_ASZ),
        optax.adam(learning_rate=BASE_LR_K),
        optax.adam(learning_rate=BASE_LR_C),
        optax.adam(learning_rate=T0_LR),
    )


def make_update_fn(loss_fn, grad_scale=None):
    if grad_scale is None:
        grad_scale = jnp.array([1.0] * 5)
    else:
        grad_scale = jnp.array(grad_scale, dtype=jnp.float32)
    opt_asz, opt_k, opt_C, _ = make_optimizers()

    @jax.jit
    def _update(params, opt_state_asz, opt_state_k, opt_state_C,
                meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G, T_sfc):
        loss_val, grads = jax.value_and_grad(loss_fn)(
            params, meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G, T_sfc
        )
        grad_ok = ~jnp.any(jnp.logical_or(jnp.isnan(grads), jnp.isinf(grads)))

        def do_update(_):
            updates_asz, s_asz = opt_asz.update(
                grads[0:3] * grad_scale[0:3], opt_state_asz, params[0:3])
            updates_k, s_k = opt_k.update(
                grads[3:4] * grad_scale[3:4], opt_state_k, params[3:4])
            updates_C, s_C = opt_C.update(
                grads[4:5] * grad_scale[4:5], opt_state_C, params[4:5])
            new_params = jnp.concatenate([
                optax.apply_updates(params[0:3], updates_asz),
                optax.apply_updates(params[3:4], updates_k),
                optax.apply_updates(params[4:5], updates_C),
            ])
            return (apply_constraints(new_params), s_asz, s_k, s_C)

        def skip_update(_):
            return params, opt_state_asz, opt_state_k, opt_state_C

        p, s_asz, s_k, s_C = lax.cond(grad_ok, do_update, skip_update, None)
        return (p, s_asz, s_k, s_C, jnp.where(grad_ok, loss_val, jnp.nan),
                grad_ok)

    return _update


def make_t0_update_fn(loss_fn):
    _, _, _, t0_optimizer = make_optimizers()

    @jax.jit
    def _t0_update(params, spin_up_T0, meteo_input, Train_T, Rsu, Rlu, Hs, G,
                   T_sfc, T0_opt_state):
        T0_loss, T0_grads = jax.value_and_grad(loss_fn, argnums=3)(
            params, meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G, T_sfc
        )
        grad_ok = ~jnp.any(jnp.logical_or(jnp.isnan(T0_grads),
                                          jnp.isinf(T0_grads)))

        def do_update(_):
            updates, state = t0_optimizer.update(
                T0_grads, T0_opt_state, spin_up_T0)
            return optax.apply_updates(spin_up_T0, updates), state

        def skip_update(_):
            return spin_up_T0, T0_opt_state

        return lax.cond(grad_ok, do_update, skip_update, None)

    return _t0_update


def run_experiment(site_name):
    site_out_dir = os.path.join(OUT_DIR, site_name)
    os.makedirs(site_out_dir, exist_ok=True)
    with Tee(os.path.join(site_out_dir, "OPT.log")):
        return _run_experiment_impl(site_name, site_out_dir)


def _run_experiment_impl(site_name, site_out_dir):
    print(f"\n{'=' * 60}")
    print(f"  Experiment: OPT (std-normalised)  |  Site: {site_name}")
    print(f"{'=' * 60}")

    import dLSEB.config as dlseb_config
    z_atm = SITE_Z_ATM[site_name]
    if dlseb_config.Z_ATM != z_atm:
        dlseb_config.Z_ATM = z_atm
        jax.clear_caches()
        print(f"  [Config] Z_ATM set to {z_atm} m (JAX cache cleared)")

    alpha0, sigma0, z0m0, k0, C0 = load_initial_params(site_name)
    params = jnp.array([alpha0, sigma0, z0m0, k0, jnp.log(C0)])
    data = load_site_data(site_name)
    meteo_input, Train_T = data["meteo_input"], data["Train_T"]
    Rsu, Rlu, Hs, G, T_sfc = (data["Rsu"], data["Rlu"], data["Hs"],
                              data["G"], data["T_sfc"])

    stds = {
        "T": float(jnp.std(Train_T[1:, :4])),
        "Rsu": float(jnp.std(Rsu)), "Rlu": float(jnp.std(Rlu)),
        "H": float(jnp.std(Hs)), "G6": float(jnp.std(G[0:])),
    }
    print("  Observation std used as denominators:")
    print("    " + "  ".join(f"{k}={v:.4f}" for k, v in stds.items()))

    loss_fn = make_loss_fn()
    update_fn = make_update_fn(loss_fn, GRAD_SCALE)
    t0_update_fn = make_t0_update_fn(loss_fn)
    opt_asz, opt_k, opt_C, t0_opt = make_optimizers()
    opt_state_asz = opt_asz.init(params[0:3])
    opt_state_k = opt_k.init(params[3:4])
    opt_state_C = opt_C.init(params[4:5])

    print(f"  Spin-up ({SPIN_UP_DAYS} iterations) ...")
    spin_up_T0 = spin_up_soil_T(
        alpha0, sigma0, z0m0, k0, jnp.log(C0), meteo_input, Train_T, SPIN_UP_DAYS)
    T0_opt_state = t0_opt.init(spin_up_T0)

    def snapshot():
        return {
            "params": params, "opt_state_asz": opt_state_asz,
            "opt_state_k": opt_state_k, "opt_state_C": opt_state_C,
            "spin_up_T0": spin_up_T0, "T0_opt_state": T0_opt_state,
        }

    best_state = snapshot()

    print(f"  Optimizing ({NUM_EPOCHS} epochs) ...")
    T_loss_values, params_hat_values = [], []
    best_loss, stale_epochs, prev_loss_2d, flat_epochs = float("inf"), 0, None, 0
    for epoch in range(NUM_EPOCHS):
        params, opt_state_asz, opt_state_k, opt_state_C, T_loss, grad_ok = (
            update_fn(params, opt_state_asz, opt_state_k, opt_state_C,
                      meteo_input, Train_T, spin_up_T0,
                      Rsu, Rlu, Hs, G, T_sfc))

        loss_bad = bool(jnp.logical_or(jnp.isnan(T_loss), jnp.isinf(T_loss)))
        if loss_bad:
            T_loss = loss_fn(params, meteo_input, Train_T, spin_up_T0,
                             Rsu, Rlu, Hs, G, T_sfc)
            loss_bad = bool(jnp.logical_or(jnp.isnan(T_loss), jnp.isinf(T_loss)))

        if DO_DA_T0 and epoch % 10 == 0:
            spin_up_T0, T0_opt_state = t0_update_fn(
                params, spin_up_T0, meteo_input, Train_T, Rsu, Rlu, Hs, G,
                T_sfc, T0_opt_state)

        loss_f = float(T_loss)
        # The normalised loss can produce an occasional overshooting step that
        # makes the forward model non-finite. Reject it and keep the best state.
        unstable = (loss_bad or not bool(grad_ok)
                    or (np.isfinite(best_loss)
                        and loss_f > 1.2 * best_loss + 0.05))
        if unstable:
            print(f"\n  [Early Stop] Unstable step at epoch {epoch + 1} "
                  f"(loss={loss_f:.6f}, best={best_loss:.6f}), "
                  f"restoring best state.")
            params = best_state["params"]
            spin_up_T0 = best_state["spin_up_T0"]
            break

        params_hat_values.append(params)
        T_loss_values.append(loss_f)

        if loss_f < best_loss:
            best_loss, stale_epochs = loss_f, 0
            best_state = snapshot()
        elif abs(loss_f - best_loss) < 1e-6:
            stale_epochs += 1
        else:
            stale_epochs = 0

        loss_2d = round(loss_f, 2)
        flat_epochs = (flat_epochs + 1
                       if prev_loss_2d is not None and loss_2d == prev_loss_2d
                       else 0)
        prev_loss_2d = loss_2d

        if stale_epochs >= 30 or flat_epochs >= 30:
            print(f"\n  [Early Stop] plateau at epoch {epoch + 1} "
                  f"(best_loss={best_loss:.6f})")
            break

        if epoch % 10 == 0 or epoch == NUM_EPOCHS - 1:
            print(f"    Epoch {epoch:>3d}/{NUM_EPOCHS}  loss={loss_f:.6f}  "
                  f"α={float(params[0]):.4f}  σ={float(params[1]):.4f}  "
                  f"z₀ₘ={float(params[2]):.2e}  k={float(params[3]):.4f}  "
                  f"C={float(jnp.exp(params[4])):.2e}  "
                  f"T0={float(spin_up_T0[0]):.2f}")

    jnp.save(os.path.join(site_out_dir, "params_hat_values.npy"),
             jnp.array(params_hat_values))
    jnp.save(os.path.join(site_out_dir, "T_loss_values.npy"),
             jnp.array(T_loss_values))

    alpha_hat, sigma_hat, z0m_hat, k_hat, C_hat = params
    r_s, r_l, H, G_out, T_surface, T_result = scan_training_periods(
        alpha_hat, sigma_hat, z0m_hat, k_hat, C_hat, meteo_input, spin_up_T0)
    jnp.save(os.path.join(site_out_dir, "EB_result.npy"),
             jnp.array([r_s, r_l, H, G_out]))
    jnp.save(os.path.join(site_out_dir, "T_result.npy"), jnp.array(T_result))

    print(f"  [✓] Results saved →  {site_out_dir}/")
    print(f"      Final loss: {T_loss_values[-1]:.6f}")
    return {
        "site": site_name,
        "final_loss": T_loss_values[-1],
        "final_params": [float(v) for v in params],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="OPT experiment with observation-std-normalised loss.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--site", type=str, help=f"Single site: {', '.join(SITES)}")
    group.add_argument("--all", action="store_true", help="Run all 3 sites")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--no-da", action="store_true")
    args = parser.parse_args()

    NUM_EPOCHS = args.epochs
    DO_DA_T0 = not args.no_da
    sites = ([args.site] if args.site else SITES)
    if any(s not in SITES for s in sites):
        print(f"Error: unknown site. Choose from {SITES}")
        sys.exit(1)

    t_start = time.time()
    results = [run_experiment(site) for site in sites]

    with Tee(os.path.join(SCRIPT_DIR, "summary_std.log")):
        print(f"\n{'=' * 60}\n  OPT-STD EXPERIMENTS COMPLETE")
        print(f"  Total time: {time.time() - t_start:.1f} s")
        print(f"{'=' * 60}")
        print(f"\n  {'Site':<15s} {'Final Loss':>12s}  "
              f"{'α':>8s} {'σ':>8s} {'z₀ₘ':>10s} {'k':>8s} {'C':>12s}")
        for r in results:
            p = r["final_params"]
            print(f"  {r['site']:<15s} {r['final_loss']:>12.6f}  "
                  f"{p[0]:>8.4f} {p[1]:>8.4f} {p[2]:>10.2e} "
                  f"{p[3]:>8.4f} {np.exp(p[4]):>12.2e}")
