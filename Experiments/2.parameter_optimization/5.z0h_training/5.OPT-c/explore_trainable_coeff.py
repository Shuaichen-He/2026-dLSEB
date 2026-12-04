"""
Experiment: Trainable Coefficient c in Original zh (Joint Training)
==================================================================
This experiment turns the hard-coded coefficient 0.13 in the original zh
formula into a **trainable physical parameter c** (the negative sign is kept):

    z0h = z0m · exp( -c · (u_* · z0m / ν)^0.45 ),   ν = 1.5e-5 m²/s,  c > 0

It follows the same joint-training framework as `2.OPT train 3 site`, but
**does NOT use an NN to replace zh**. Instead, c is trained end-to-end together
with [alpha, sigma, z0m, k, logC] (LSM + observation loss). c starts from 0.13
and is optimized by gradient descent.

Each site is run twice for comparison:
  (A) OPT-c  : train [alpha, sigma, z0m, k, logC, c], c trainable
  (B) Original-c (OPT): train [alpha, sigma, z0m, k, logC], c fixed = 0.13 (baseline)

We compare (A) and (B) on every observed variable (Rsu, Rlu, H, G, T_sfc), and
plot the zh-formula curves (c=0.13 vs c_tuned) to show the trained coefficient.

All code is self-contained (dLSEB turbulence/energy-balance functions are copied
with c threaded through); no files outside this folder are modified.

Usage:
    python explore_trainable_coeff.py                  # all 3 sites
    python explore_trainable_coeff.py --site Ejin      # Ejin only
    python explore_trainable_coeff.py --epochs 80      # custom number of epochs
"""

import os
import sys
import time
import math
import argparse
import pandas as pd

# ============================================================
# Path Setup — make the dLSEB modules importable
# ============================================================
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_SCRIPT_DIR))))
_DLSEB_DIR = os.path.join(_PROJECT_ROOT, "dLSEB")
sys.path.insert(0, _DLSEB_DIR)
sys.path.insert(0, _PROJECT_ROOT)

if "EQX_ON_ERROR" not in os.environ:
    os.environ["EQX_ON_ERROR"] = "nan"

# ============================================================
# Imports
# ============================================================
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
from jax import lax
import optax
import numpy as np
import lineax as lx
import optimistix as optx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
import matplotlib.colors as mcolors

from config import (
    SPIN_UP_DAYS, DT, SOIL_CENTER, DZ, DCZ, SIGMA0,
    Z_ATM as _cfg_Z_ATM,
)
from config import D, KAM, G as GRAV, CP, LAM_V

# dLSEB turbulence helper functions (no zh calls; used only for the LSM solve)
from model.turbulence import (
    psi_m, psi_h,
    T_2_theta, theta_2_theta_v, delta_theta_v, init_wind,
    U_star, Theta_star, Theta_v_star,
    dlg_m, dlg_h, Va_convective,
    Rib_for_first_guess, zeta_for_first_guess,
    L_from_state, L_renew,
)

NU = 1.5e-5  # kinematic viscosity of air [m²/s]

rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "font.size": 15,
    "axes.linewidth": 1.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.top": True,
    "ytick.right": True,
    "legend.frameon": False,
    "legend.fontsize": 12,
    "savefig.dpi": 300,
})

OUT_DIR = _SCRIPT_DIR
os.makedirs(OUT_DIR, exist_ok=True)
DATA_BASE = os.path.join(_PROJECT_ROOT, "data", "2.data_selection")
PARAMS_DIR = os.path.join(_PROJECT_ROOT, "data", "3.estimate_parameters")
SITES = ["Huazhaizi", "Ejin", "Shenshawo"]

# ============================================================
# Hyper-parameters
# ============================================================
NUM_EPOCHS = 150
Z_ATM = 4.5  # reference height [m]

LR_ASZ = 1e-2   # [alpha, sigma, z0m]
LR_K   = 1e-1   # [k]
LR_C   = 1e-1   # [logC]
LR_C_COEFF = 1e-2  # [c]  — used for OPT-c; set to 0 for Original-c (OPT)

DO_DA_T0 = True
T0_LR = 1.0

C_INIT_FLOOR = 1e4
C_COEFF_MIN, C_COEFF_MAX = 1e-3, 3.0  # physical constraint on c (c > 0)

COLOR_OBS = "black"      # Obs: black circles
COLOR_ORIG = "#FF4B4B"   # OPT (c=0.13) — red
COLOR_TUNE = "#E6B800"   # OPT-c (trained) — yellow

# Curve colors (matching the contour figures: OPT / OPT-c / NN-c vs EST)
COLOR_EST = "#3256B3"     # EST (initial estimated params) — blue
COLOR_OPT = "#FF4B4B"     # OPT (c=0.13) — red
COLOR_Z0HOPT = "#E6B800"  # OPT-c (trained c) — yellow
COLOR_NN = "#2CA02C"      # NN-c (NN replacement) — green


# ============================================================
# Section 1: Trainable-coefficient zh (+ LSM solve, c threaded through)
# ============================================================
def zh_c(z0m, u_star, c):
    """Original zh shape, coefficient 0.13 replaced by trainable c (sign kept)."""
    return z0m * jnp.exp(-c * (u_star * z0m / NU) ** 0.45)


def _init_state_c(c, z0m, theta_atm, theta_sfc, q_atm, q_sfc, Va):
    theta_v_atm = theta_2_theta_v(theta_atm, q_atm)
    theta_v_sfc = theta_2_theta_v(theta_sfc, q_sfc)
    Rib = Rib_for_first_guess(theta_v_atm, theta_v_sfc, Va)
    zeta0 = zeta_for_first_guess(z0m, Rib)
    L0 = lax.cond(
        jnp.abs(zeta0) > 1e-8,
        lambda _: jnp.clip((Z_ATM - D) / zeta0, -1e4, 1e4),
        lambda _: 1e4, None,
    )
    u_star0 = U_star(z0m, Va, L0)
    z0h0 = zh_c(z0m, u_star0, c)               # ← zh replaced by zh_c(c)
    theta_star0 = Theta_star(z0h0, theta_atm, theta_sfc, L0)
    q_star0 = Theta_star(z0h0, q_atm, q_sfc, L0)
    theta_v_star0 = Theta_v_star(theta_star0, theta_atm, theta_sfc, q_atm, q_star0)
    return u_star0, theta_v_star0


def _make_fp_map_c(c, z0m, theta_atm, theta_sfc, q_atm, q_sfc, u):
    theta_v_atm = theta_2_theta_v(theta_atm, q_atm)
    theta_v_sfc = theta_2_theta_v(theta_sfc, q_sfc)

    def fp_map(state, args):
        u_star, theta_v_star = state
        L = L_from_state(u_star, theta_v_star, theta_v_atm, theta_v_sfc)
        z0h = zh_c(z0m, u_star, c)             # ← zh replaced by zh_c(c)
        Va = Va_convective(u, L, theta_v_star, theta_v_atm)
        u_star_new = U_star(z0m, Va, L)
        theta_star_new = Theta_star(z0h, theta_atm, theta_sfc, L)
        q_star_new = Theta_star(z0h, q_atm, q_sfc, L)
        theta_vstar_new = Theta_v_star(theta_star_new, theta_atm, theta_sfc, q_atm, q_star_new)
        return (u_star_new, theta_vstar_new)

    return fp_map


@jax.jit
def solve_mo_coupled_c(c, z0m, T_atm, T_sfc, q_atm, q_sfc, u, rho, P):
    """Modified solve_mo_coupled - zh uses trainable c."""
    theta_atm = T_2_theta(T_atm, P)
    theta_sfc = T_2_theta(T_sfc, P)
    theta_v_atm = theta_2_theta_v(theta_atm, q_atm)
    theta_v_sfc = theta_2_theta_v(theta_sfc, q_sfc)

    d_theta_v = delta_theta_v(theta_atm, theta_sfc, q_atm, q_sfc)
    Va = init_wind(u, d_theta_v)

    u_star0, theta_vstar0 = _init_state_c(c, z0m, theta_atm, theta_sfc, q_atm, q_sfc, Va)
    state0 = (u_star0, theta_vstar0)

    fp_map = _make_fp_map_c(c, z0m, theta_atm, theta_sfc, q_atm, q_sfc, u)

    solver = optx.FixedPointIteration(rtol=1e-2, atol=1e-4)
    sol = optx.fixed_point(
        fp_map, solver, state0, args=None, max_steps=10,
        adjoint=optx.ImplicitAdjoint(linear_solver=lx.AutoLinearSolver(well_posed=False)),
        throw=False,
    )

    u_star, theta_v_star = sol.value
    L = L_from_state(u_star, theta_v_star, theta_v_atm, theta_v_sfc)
    z0h = zh_c(z0m, u_star, c)

    theta_star = Theta_star(z0h, theta_atm, theta_sfc, L)
    q_star = Theta_star(z0h, q_atm, q_sfc, L)

    rah = (theta_atm - theta_sfc) / (u_star * theta_star)
    raw = (q_atm - q_sfc) / (u_star * q_star)

    H_valid = -rho * CP * (theta_atm - theta_sfc) / rah
    H = jnp.where(jnp.isnan(rah) | (rah == 0.0), 0.0, H_valid)
    LE_valid = -rho * LAM_V * (q_atm - q_sfc) / raw
    LE = jnp.where(jnp.isnan(raw) | (raw == 0.0), 0.0, LE_valid)

    return L, u_star, theta_v_star, q_star, H, LE


# ============================================================
# Section 2: Energy balance (c threaded through)
# ============================================================
def Net_Rad(alpha, sigma, Rsd, Rld, T_sfc):
    Rsd = lax.cond(Rsd >= 0, lambda: Rsd, lambda: 0.0)
    Rsu = alpha * Rsd
    Rlu = (1 - sigma) * Rld + sigma * SIGMA0 * T_sfc ** 4
    Rn = Rsu - Rsd + (Rlu - Rld)
    return Rn, Rsu, Rlu


def G_sfc(k, T_sfc, T_z1):
    return -k * (T_sfc - T_z1) / SOIL_CENTER[0]


def Soil_Crank_Nicolson_diff(k, C, T0, G_sfc_):
    A = jnp.exp(C) / DT
    B = jnp.append(0, k / (2 * DZ[1:] * DCZ))
    D_ = jnp.append(k / (2 * DZ[:-1] * DCZ), 0)
    diag_mid = A + B + D_
    diag_up = -D_
    diag_low = -B
    tri_b = jnp.diag(A - B - D_) + jnp.diag(D_[:-1], 1) + jnp.diag(B[1:], -1)
    b = tri_b @ T0 - jnp.append(G_sfc_ / DZ[0], jnp.zeros((len(T0) - 1)))
    operator = lx.TridiagonalLinearOperator(diag_mid, diag_low[1:], diag_up[:-1])
    solution = lx.linear_solve(operator, b, solver=lx.Tridiagonal())
    return solution.value


def _eb_residual_c(c, alpha, sigma, z0m, k, Rsd, Rld, T_atm, q_atm, u, rho, P, T_z1, T_sfc):
    q_sfc = 0.0
    _, _, _, _, H, _ = solve_mo_coupled_c(c, z0m, T_atm, T_sfc, q_atm, q_sfc, u, rho, P)
    net_rad, _, _ = Net_Rad(alpha, sigma, Rsd, Rld, T_sfc)
    F_sfc = -net_rad - H + G_sfc(k, T_sfc, T_z1)
    return F_sfc


@jax.jit
def solving_EB_surface_T_c(c, alpha, sigma, z0m, k, Rsd, Rld, T_atm, q_atm, u, rho, P, T_z1):
    args = (c, alpha, sigma, z0m, k, Rsd, Rld, T_atm, q_atm, u, rho, P, T_z1)

    def residual(T_sfc, args_):
        return _eb_residual_c(*args_, T_sfc)

    solver = optx.Newton(rtol=1e-3, atol=1e-6)
    sol = optx.root_find(residual, solver, y0=T_z1, args=args, max_steps=30,
                         adjoint=optx.ImplicitAdjoint(linear_solver=lx.AutoLinearSolver(well_posed=False)),
                         throw=False)
    return sol.value


def EB_bound_G_count_T_soil_c(carry, meteo_input):
    c, alpha, sigma, z0m, k, C, T_0 = carry
    Rsd, Rld, T_atm, q_atm, u, rho, P = meteo_input
    q_sfc = 0.0

    T_sfc = solving_EB_surface_T_c(c, alpha, sigma, z0m, k, Rsd, Rld, T_atm, q_atm, u, rho, P, T_0[0])
    _, Rsu, Rlu = Net_Rad(alpha, sigma, Rsd, Rld, T_sfc)
    _, _, _, _, H, _ = solve_mo_coupled_c(c, z0m, T_atm, T_sfc, q_atm, q_sfc, u, rho, P)
    G = G_sfc(k, T_sfc, T_0[0])
    new_T0 = Soil_Crank_Nicolson_diff(k, C, T_0, G)
    return (c, alpha, sigma, z0m, k, C, new_T0), (Rsu, Rlu, H, G, T_sfc, new_T0)


def scan_training_periods_c(c, alpha, sigma, z0m, k, C, meteo_input, spin_up_T0):
    init = (c, alpha, sigma, z0m, k, C, spin_up_T0)
    xs = meteo_input.T
    _, EB_out = lax.scan(EB_bound_G_count_T_soil_c, init, xs)
    return EB_out


def spin_up_soil_T_c(c, alpha, sigma, z0m, k, C, meteo_input, Train_T, spin_up_iter):
    spin_up_T0 = jnp.hstack([Train_T[0, :], jnp.full(6, 300.0)])
    for _ in range(spin_up_iter):
        _, _, _, _, _, T0 = scan_training_periods_c(c, alpha, sigma, z0m, k, C, meteo_input, spin_up_T0)
        spin_up_T0 = T0[-1]
    return spin_up_T0


# ============================================================
# Section 3: Loss
# ============================================================
def rmse(y_pre, y_label):
    return jnp.sqrt(jnp.mean(jnp.power(y_pre - y_label, 2.0)))


def loss_fn(params6, meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G, T_sfc):
    """
    OPT-experiment loss: T(4 layers) + Rsu + Rlu + H + G@6cm.
    params6: [alpha, sigma, z0m, k, logC, c]
    """
    alpha, sigma, z0m, k, C, c = params6
    Rsu_hat, Rlu_hat, H_hat, G_hat, T_sfc_hat, T_hat = scan_training_periods_c(
        c, alpha, sigma, z0m, k, C, meteo_input, spin_up_T0
    )
    return (
        rmse(T_hat[1:, :4], Train_T[1:, :4])
        + rmse(Rsu_hat, Rsu)
        + rmse(Rlu_hat, Rlu)
        + rmse(H_hat, Hs)
        + rmse(k * (T_hat[0:, 2] - T_hat[0:, 1]) / 0.06, G[0:])
    )


# ============================================================
# Section 4: Physical parameter constraints (incl. c)
# ============================================================
@jax.jit
def apply_constraints_physical6(physical):
    alpha = jnp.clip(physical[0], 0.01, 0.999)
    sigma = jnp.clip(physical[1], 0.01, 0.999)
    z0m = jnp.maximum(physical[2], 1e-6)
    k = jnp.maximum(physical[3], 1e-2)
    C = jnp.maximum(physical[4], jnp.log(C_INIT_FLOOR))
    c = jnp.clip(physical[5], C_COEFF_MIN, C_COEFF_MAX)
    return jnp.array([alpha, sigma, z0m, k, C, c])


# ============================================================
# Section 5: Training steps (4 optimizer groups: asz, k, C, c)
# ============================================================
optimizer_asz = optax.adam(learning_rate=LR_ASZ)
optimizer_k = optax.adam(learning_rate=LR_K)
optimizer_C = optax.adam(learning_rate=LR_C)
optimizer_c = optax.adam(learning_rate=LR_C_COEFF)


def init_opt_states(p6):
    return (
        optimizer_asz.init(p6[0:3]),
        optimizer_k.init(p6[3:4]),
        optimizer_C.init(p6[4:5]),
        optimizer_c.init(p6[5:6]),
    )


@jax.jit
def train_step(p6, opt_s_asz, opt_s_k, opt_s_C, opt_s_c, lr_c,
               meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G, T_sfc):
    loss_val, grads = jax.value_and_grad(loss_fn)(
        p6, meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G, T_sfc
    )
    grad_ok = ~jnp.any(jnp.logical_or(jnp.isnan(grads), jnp.isinf(grads)))

    def do_update(_):
        p_asz = p6[0:3]
        p_k = p6[3:4]
        p_C = p6[4:5]
        p_c = p6[5:6]
        g_asz = grads[0:3]
        g_k = grads[3:4]
        g_C = grads[4:5]
        g_c = grads[5:6]

        u_asz, ns_asz = optimizer_asz.update(g_asz, opt_s_asz, p_asz)
        u_k, ns_k = optimizer_k.update(g_k, opt_s_k, p_k)
        u_C, ns_C = optimizer_C.update(g_C, opt_s_C, p_C)
        # The optimizer for c is rebuilt with lr_c on each call, avoiding jit caching of the closure-captured global optimizer
        c_optim = optax.adam(learning_rate=lr_c)
        u_c, ns_c = c_optim.update(g_c, opt_s_c, p_c)

        new_p_asz = optax.apply_updates(p_asz, u_asz)
        new_p_k = optax.apply_updates(p_k, u_k)
        new_p_C = optax.apply_updates(p_C, u_C)
        new_p_c = optax.apply_updates(p_c, u_c)

        new_physical = apply_constraints_physical6(
            jnp.concatenate([new_p_asz, new_p_k, new_p_C, new_p_c])
        )
        return new_physical, ns_asz, ns_k, ns_C, ns_c

    def skip_update(_):
        return p6, opt_s_asz, opt_s_k, opt_s_C, opt_s_c

    new_p6, ns_asz, ns_k, ns_C, ns_c = lax.cond(grad_ok, do_update, skip_update, None)
    return new_p6, ns_asz, ns_k, ns_C, ns_c, jnp.where(grad_ok, loss_val, jnp.nan)


@jax.jit
def t0_da_step(p6, spin_up_T0, meteo_input, Train_T, Rsu, Rlu, Hs, G, T_sfc, t0_opt_state):
    t0_loss, t0_grads = jax.value_and_grad(loss_fn, argnums=3)(
        p6, meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G, T_sfc
    )
    grad_ok = ~jnp.any(jnp.logical_or(jnp.isnan(t0_grads), jnp.isinf(t0_grads)))

    def do_update(_):
        updates, new_opt_state = t0_optimizer.update(t0_grads, t0_opt_state, spin_up_T0)
        new_T0 = optax.apply_updates(spin_up_T0, updates)
        return new_T0, new_opt_state

    def skip_update(_):
        return spin_up_T0, t0_opt_state

    return lax.cond(grad_ok, do_update, skip_update, None)


t0_optimizer = optax.adam(learning_rate=T0_LR)


# ============================================================
# Section 6: Data loading
# ============================================================
def load_site_data(site_name):
    site_dir = os.path.join(DATA_BASE, site_name)
    data = pd.read_csv(os.path.join(site_dir, "meteo_var.csv"))
    soil_data = pd.read_csv(os.path.join(site_dir, "soil.csv"))
    flux = pd.read_csv(os.path.join(site_dir, "ec_var.csv"))
    air_constant = pd.read_csv(os.path.join(site_dir, "air_constants.csv"))

    rho = air_constant["rho"].astype(float).values
    Rsd = jnp.where(data["DR"].astype(float).values > 0, data["DR"].astype(float).values, 0.0)
    Rld = data["DLR_Cor"].astype(float).values
    T_atm = data["Ta_5m"].astype(float).values + 273.15
    u = flux["Wnd"].astype(float).values
    P = data["Press"].astype(float).values
    q_atm = flux["H2O"].astype(float).values / 1000.0
    meteo_input = jnp.array([Rsd, Rld, T_atm, q_atm, u, rho, P])

    Rsu = jnp.where(data["UR"].astype(float).values > 0, data["UR"].astype(float).values, 0.0)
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
        "meteo_input": meteo_input, "Train_T": Train_T,
        "Rsu": Rsu, "Rlu": Rlu, "Hs": Hs, "G": G, "T_sfc": T_sfc,
    }


def load_initial_params(site_name):
    npy_path = os.path.join(PARAMS_DIR, f"{site_name}.npy")
    params_dict = np.load(npy_path, allow_pickle=True).item()
    return (
        float(params_dict["alpha"]), float(params_dict["sigma"]),
        float(params_dict["z0m"]), float(params_dict["k"]),
        float(params_dict["C"]),
    )


# ============================================================
# Section 7: Single-site training (train_c controls whether c is trained)
# ============================================================
def train_one_config(site_name, train_c=True):
    """End-to-end joint training. train_c=True trains c; otherwise c is fixed at 0.13."""
    site_out_dir = os.path.join(OUT_DIR, site_name)
    os.makedirs(site_out_dir, exist_ok=True)

    alpha_i, sigma_i, z0m_i, k_i, C_i = load_initial_params(site_name)
    c_i = 0.13  # initial coefficient (optimized from here for OPT-c; kept fixed for OPT)

    cfg_tag = "OPT-c" if train_c else "OPT"
    print("=" * 65)
    print(f"  Site: {site_name}  [{cfg_tag}]")
    print(f"  α={alpha_i:.4f}, σ={sigma_i:.4f}, z₀ₘ={z0m_i:.2e}, k={k_i:.4f}, C={C_i:.2e}")
    # Load data
    print("=" * 65)

    physical_init = jnp.array([alpha_i, sigma_i, z0m_i, k_i, jnp.log(C_i), c_i])

    # Load data
    data = load_site_data(site_name)
    meteo_input = data["meteo_input"]
    Train_T = data["Train_T"]
    Rsu, Rlu, Hs = data["Rsu"], data["Rlu"], data["Hs"]
    G_obs, T_sfc_obs = data["G"], data["T_sfc"]
    n_steps = meteo_input.shape[1]
    print(f"  Time steps: {n_steps}")

    # Spin-up
    print(f"\n[Spin-up] ({SPIN_UP_DAYS} rounds)...")
    t0 = time.time()
    spin_up_T0 = spin_up_soil_T_c(
        c_i, alpha_i, sigma_i, z0m_i, k_i, jnp.log(C_i),
        meteo_input, Train_T, SPIN_UP_DAYS
    )
    print(f"  Spin-up done ({time.time() - t0:.1f}s), T0[:4] = {np.array(spin_up_T0[:4])}")

    # Optimizers (the lr for c is rebuilt inside train_step as lr_c)
    opt_s_asz, opt_s_k, opt_s_C, opt_s_c = init_opt_states(physical_init)
    t0_opt_state = t0_optimizer.init(spin_up_T0)

    print(f"\n[Training] ({NUM_EPOCHS} epochs)...")
    loss_history = []
    params_history = []
    last_good = {"p6": physical_init, "opt_s_asz": opt_s_asz, "opt_s_k": opt_s_k,
                 "opt_s_C": opt_s_C, "opt_s_c": opt_s_c,
                 "spin_up_T0": spin_up_T0, "t0_opt_state": t0_opt_state}

    best_loss = float("inf")
    stale_epochs = 0
    t_train_start = time.time()

    p6 = physical_init
    for epoch in range(NUM_EPOCHS):
        p6, opt_s_asz, opt_s_k, opt_s_C, opt_s_c, T_loss = train_step(
            p6, opt_s_asz, opt_s_k, opt_s_C, opt_s_c,
            (LR_C_COEFF if train_c else 0.0),
            meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G_obs, T_sfc_obs,
        )

        loss_bad = jnp.logical_or(jnp.isnan(T_loss), jnp.isinf(T_loss))
        if loss_bad:
            T_loss = loss_fn(p6, meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G_obs, T_sfc_obs)
            loss_bad = jnp.logical_or(jnp.isnan(T_loss), jnp.isinf(T_loss))
            if loss_bad:
                print(f"\n  [Early Stop] Loss NaN/Inf at epoch {epoch+1}")
                p6 = last_good["p6"]; opt_s_asz = last_good["opt_s_asz"]
                opt_s_k = last_good["opt_s_k"]; opt_s_C = last_good["opt_s_C"]
                opt_s_c = last_good["opt_s_c"]; spin_up_T0 = last_good["spin_up_T0"]
                t0_opt_state = last_good["t0_opt_state"]
                break

        if DO_DA_T0 and epoch % 10 == 0:
            spin_up_T0, t0_opt_state = t0_da_step(
                p6, spin_up_T0, meteo_input, Train_T, Rsu, Rlu, Hs, G_obs, T_sfc_obs, t0_opt_state
            )

        loss_f = float(T_loss)
        loss_history.append(loss_f)
        params_history.append(p6)
        last_good = {"p6": p6, "opt_s_asz": opt_s_asz, "opt_s_k": opt_s_k,
                     "opt_s_C": opt_s_C, "opt_s_c": opt_s_c,
                     "spin_up_T0": spin_up_T0, "t0_opt_state": t0_opt_state}

        if loss_f < best_loss:
            best_loss = loss_f
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= 50:
            print(f"\n  [Early Stop] plateau ({best_loss:.6f}) @ epoch {epoch+1}")
            break

        if epoch % 10 == 0 or epoch == NUM_EPOCHS - 1:
            dt = time.time() - t_train_start
            print(f"  Epoch {epoch:>3d}/{NUM_EPOCHS} | loss={loss_f:.6f} | "
                  f"α={float(p6[0]):.4f} σ={float(p6[1]):.4f} z₀ₘ={float(p6[2]):.2e} "
                  f"k={float(p6[3]):.4f} C={float(jnp.exp(p6[4])):.2e} c={float(p6[5]):.4f} | {dt:.1f}s")

    train_time = time.time() - t_train_start
    n_actual = len(loss_history)
    print(f"\n  Training done ({n_actual} epochs, {train_time:.1f}s)")

    # Final simulation
    alpha_f, sigma_f, z0m_f, k_f, C_f, c_f = [float(x) for x in p6]
    results = scan_training_periods_c(
        c_f, alpha_f, sigma_f, z0m_f, k_f, C_f, meteo_input, spin_up_T0
    )
    print(f"  Final c = {c_f:.4f}  (initial 0.13)")
    print(f"  Final z₀ₘ = {z0m_f:.4e}, α={alpha_f:.4f}, σ={sigma_f:.4f}, k={k_f:.4f}, C={C_f:.2e}")

    # Save
    tag = "tuned_c" if train_c else "original_c"
    np.savez(
        os.path.join(site_out_dir, f"results_{tag}.npz"),
        loss_history=np.array(loss_history),
        params_final=np.array(p6),
        Rsu=np.array(results[0]), Rlu=np.array(results[1]),
        H=np.array(results[2]), G=np.array(results[3]),
        T_sfc=np.array(results[4]), T_soil=np.array(results[5]),
        c_final=c_f, train_c=train_c,
    )

    return {
        "tag": tag, "results": results, "params_final": p6, "c_final": c_f,
        "loss_history": loss_history,
    }


# ============================================================
# Section 8: Visualization — z0h vs u_* line plots (EST / OPT / OPT-c)
# ============================================================
def nn_zh(nn_params, z0m, u_star):
    """Neural-network zh (log space, same as experiment 2): input [ln(z0m), u_*] → exp → z0h."""
    x_raw = jnp.array([jnp.log(jnp.maximum(z0m, 1e-12)), u_star])
    h = jnp.tanh(x_raw @ nn_params["W1"] + nn_params["b1"])
    h = jnp.tanh(h @ nn_params["W2"] + nn_params["b2"])
    log_z0h = (h @ nn_params["W3"] + nn_params["b3"]).squeeze()
    log_z0h = jnp.clip(log_z0h, -50.0, 10.0)
    return jnp.exp(log_z0h)


def load_nn_params(site_name):
    """Load the joint-trained NN weights from experiment 2 (for z0h comparison curves)."""
    npy2 = os.path.join(_PROJECT_ROOT, "Experiments", "2.parameter_optimization", "5.z0h_training",
                        "6.NN-c", site_name, "joint_training_results.npz")
    d2 = np.load(npy2)
    return {
        "W1": jnp.array(d2["nn_W1"]), "b1": jnp.array(d2["nn_b1"]),
        "W2": jnp.array(d2["nn_W2"]), "b2": jnp.array(d2["nn_b2"]),
        "W3": jnp.array(d2["nn_W3"]), "b3": jnp.array(d2["nn_b3"]),
    }


def compute_zh_curves(site_name, res_tuned):
    """Compute the 4 zh(u_*) curves for a site (reused by single/combined plots).

    Returns a dict: ustar_grid, usr (range), z0m_init/final, c_tuned,
               zh_est / zh_opt / zh_z0hopt / zh_nn
    """
    # Reuse the cached model u_* ranges from experiment 3 (avoids re-running the MO solve)
    npy3 = os.path.join(_PROJECT_ROOT, "Experiments", "2.parameter_optimization", "5.z0h_training",
                        "npy_cache", f"{site_name}_curves.npz")
    d3 = np.load(npy3)
    ur = np.array(d3["ustar_range"])  # [min, max, median, p5, p95]
    usr = {"min": float(ur[0]), "max": float(ur[1]),
           "median": float(ur[2]), "p5": float(ur[3]), "p95": float(ur[4])}

    # The zh formula is continuous in u*, so each curve should have values over the whole training input range.
    # Take the globally widest u* training range across the 3 sites (p5-p95 plus margins) and build a unified u* grid,
    # so every curve covers its own training range and all sites share identical x-coordinates (unified axes).
    lo_g, hi_g = 1e9, 1e-9
    for s in SITES:
        d3s = np.load(os.path.join(_PROJECT_ROOT, "Experiments", "2.parameter_optimization", "5.z0h_training",
                        "npy_cache", f"{s}_curves.npz"))
        urs = np.array(d3s["ustar_range"])
        lo_g = min(lo_g, float(min(urs[3], urs[0])))
        hi_g = max(hi_g, float(max(urs[4], urs[1])))
    lo = max(lo_g * 0.25, 1e-4)
    hi = hi_g * 4.0
    ustar_grid = np.logspace(np.log10(lo), np.log10(hi), 220)

    # Params: optimized z0m and trained c come from the 4th-experiment results; initial z0m from estimated params
    p = np.array(res_tuned["params_final"])
    z0m_final = float(p[2])
    c_tuned = float(res_tuned["c_final"])
    _, _, z0m_init, _, _ = load_initial_params(site_name)

    # Three analytic curves (zh_c: z0m*exp(-c*(u*z0m/NU)^0.45))
    zh_est = np.array([float(zh_c(z0m_init, float(us), 0.13)) for us in ustar_grid])
    zh_opt = np.array([float(zh_c(z0m_final, float(us), 0.13)) for us in ustar_grid])
    zh_z0hopt = np.array([float(zh_c(z0m_final, float(us), c_tuned)) for us in ustar_grid])

    # NN-c: NN mapping from the joint training (test zoh/2 design), using the
    # optimized z0m; drawn as the green line.
    nn_params = load_nn_params(site_name)
    zh_nn = np.array([float(nn_zh(nn_params, z0m_final, float(us))) for us in ustar_grid])

    return {
        "site": site_name, "ustar_grid": ustar_grid, "usr": usr,
        "z0m_init": z0m_init, "z0m_final": z0m_final, "c_tuned": c_tuned,
        "zh_est": zh_est, "zh_opt": zh_opt, "zh_z0hopt": zh_z0hopt, "zh_nn": zh_nn,
    }


def _plot_zh_ustar_axes(ax, crv, xlim=None, ylim=None):
    """Draw the single-site z0h(u_*) curves (EST / OPT / OPT-c / NN-c) on ax.

    Black-and-white styling: solid EST, dashed OPT, dash-dot OPT-c, dotted NN-c;
    the training range is outlined with thin lines. When xlim/ylim are given, all
    three sites share the same axes for direct comparison.
    """
    ug = crv["ustar_grid"]; usr = crv["usr"]
    ax.loglog(ug, crv["zh_est"], "-", color="black", linewidth=2.0, label="EST")
    ax.loglog(ug, crv["zh_opt"], "--", color="black", linewidth=2.0, label="OPT")
    ax.loglog(ug, crv["zh_z0hopt"], "-.", color="black", linewidth=2.0, label="OPT-c")
    ax.loglog(ug, crv["zh_nn"], ":", color="black", linewidth=2.0, label="NN-c")
    # Training range: thin outline (no fill), consistent with the contour figures
    ax.axvline(usr["p5"], color="black", linestyle="--", linewidth=1.3, alpha=0.8,
               label="u* training range (p5–p95)")
    ax.axvline(usr["p95"], color="black", linestyle="--", linewidth=1.3, alpha=0.8)
    ax.axvline(usr["median"], color="black", linestyle="-", linewidth=0.8, alpha=0.55)
    if xlim is not None:
        ax.set_xlim(xlim)
    else:
        ax.set_xlim(ug.min(), ug.max())
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.set_xlabel(r"$u_*$ [m s$^{-1}$]")
    ax.set_ylabel(r"$z_{0h}$ [m]")
    ax.set_title(f"{crv['site']}\n"
                 rf"$z_{{0m}}^{{init}}$={crv['z0m_init']:.2e}, "
                 rf"$z_{{0m}}^{{opt}}$={crv['z0m_final']:.2e}, "
                 rf"c={crv['c_tuned']:.3f}", fontsize=14)
    ax.grid(True, which="both", alpha=0.3)


def _plot_zh_ustar_axes_color(ax, crv, xlim, ylim, mode):
    """Colored z0h(u_*) curves (consistent with the contour figures).

    mode="opt": top row (OPT experiment), draw EST (z0m_init, c=0.13) +
                OPT (z0m_final, c=0.13);
    mode="imp": bottom row (improved config), draw OPT + OPT-c (trained c) +
                NN-c, compared directly against OPT.
    The training range is outlined with thin black lines (u* p5–p95 + median),
    matching the contour figures. All subplots share the same xlim/ylim so the
    three sites can be compared directly.
    """
    ug = crv["ustar_grid"]; usr = crv["usr"]
    if mode == "opt":
        ax.loglog(ug, crv["zh_est"], "-", color=COLOR_EST, linewidth=2.0, label="EST")
        ax.loglog(ug, crv["zh_opt"], "--", color=COLOR_OPT, linewidth=2.0, label="OPT")
    else:
        ax.loglog(ug, crv["zh_opt"], "--", color=COLOR_OPT, linewidth=2.0, label="OPT")
        ax.loglog(ug, crv["zh_z0hopt"], "-", color=COLOR_Z0HOPT, linewidth=2.0, label="OPT-c")
        ax.loglog(ug, crv["zh_nn"], "-", color=COLOR_NN, linewidth=2.0, label="NN-c")
    # Training range (unified with the contour figures' _overlay_training_range):
    # a light band for u* p5–p95 + dashed boundary (--) + median thin solid (-),
    # explicitly marking the u* training range.
    ax.axvspan(usr["p5"], usr["p95"], color="gray", alpha=0.15, zorder=1)
    ax.axvline(usr["p5"], color="black", linestyle="--", linewidth=1.3, alpha=0.8, zorder=5)
    ax.axvline(usr["p95"], color="black", linestyle="--", linewidth=1.3, alpha=0.8, zorder=5)
    ax.axvline(usr["median"], color="black", linestyle="-", linewidth=0.8, alpha=0.55, zorder=6)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_xlabel(r"$u_*$ [m s$^{-1}$]")
    ax.set_ylabel(r"$z_{0h}$ [m]")
    tag = "OPT (c=0.13)" if mode == "opt" else "OPT-c & NN-c"
    ax.set_title(f"{crv['site']}  ·  {tag}\n"
                 rf"$z_{{0m}}^{{init}}$={crv['z0m_init']:.2e}, "
                 rf"$z_{{0m}}^{{opt}}$={crv['z0m_final']:.2e}, "
                 rf"c={crv['c_tuned']:.3f}", fontsize=12)
    ax.grid(True, which="both", alpha=0.3)


def plot_zh_ustar_combined(site_results, out_dir=None):
    """z0h(u_*) relationship figure: 2×3 = 3 sites × (top OPT / bottom improved),
    colored. Top row: OPT experiment (c=0.13, EST vs OPT); bottom row: the two
    improved configs (OPT-c and NN-c) compared against OPT. All subplots share the
    same u* and z0h axes (unified coordinates); the legend sits at the top so it
    does not obscure the curves.
    """
    if out_dir is None:
        out_dir = OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    curves = [compute_zh_curves(s, site_results[s]) for s in SITES]
    # Global unified range: u* takes the union of site grids and the min of each site's p5 (so the training range left edge is not clipped)
    ug_all = np.concatenate([c["ustar_grid"] for c in curves])
    all_p5 = np.array([c["usr"]["p5"] for c in curves])
    xlim = (min(ug_all.min(), all_p5.min()), ug_all.max())
    all_zh = np.concatenate([c["zh_est"] for c in curves]
                             + [c["zh_opt"] for c in curves]
                             + [c["zh_z0hopt"] for c in curves]
                             + [c["zh_nn"] for c in curves])
    ylim = (all_zh.min() * 0.8, all_zh.max() * 1.25)
    fig, axes = plt.subplots(2, 3, figsize=(20, 11), dpi=300)
    for j, crv in enumerate(curves):
        _plot_zh_ustar_axes_color(axes[0, j], crv, xlim, ylim, "opt")
        _plot_zh_ustar_axes_color(axes[1, j], crv, xlim, ylim, "imp")
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$u_*$ [m s$^{-1}$]")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$z_{0h}$ [m]")
    # The global legend sits at the top of the figure (bbox outside) and does not obscure any panel
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=COLOR_EST, lw=2.2, label="EST"),
        Line2D([0], [0], color=COLOR_OPT, lw=2.2, linestyle="--", label="OPT (c=0.13)"),
        Line2D([0], [0], color=COLOR_Z0HOPT, lw=2.2, label="OPT-c (tuned c)"),
        Line2D([0], [0], color=COLOR_NN, lw=2.2, label="NN-c"),
        Line2D([0], [0], color="black", lw=1.3, linestyle="--",
               label="training range (u* p5–p95)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=5, fontsize=12, frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "zh_ustar_combined.svg"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [✓] zh_ustar_combined.svg saved (2×3: top OPT, bottom OPT-c/NN; colored, unified axes)")


def plot_zh_ustar_single(site_name, res_tuned, out_dir=None):
    """Single-site z0h(u_*) relationship figure (for --site single-site runs)."""
    if out_dir is None:
        out_dir = os.path.join(OUT_DIR, site_name)
    os.makedirs(out_dir, exist_ok=True)
    crv = compute_zh_curves(site_name, res_tuned)
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=300)
    _plot_zh_ustar_axes(ax, crv)
    ax.legend(loc="upper right", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"zh_ustar_{site_name}.svg"), dpi=300)
    plt.close()
    print(f"  [✓] zh_ustar_{site_name}.svg saved")


# ============================================================
# Section 9: Main workflow
# ============================================================
def compute_zh_z0m_curves(site_name, res_tuned):
    """Compute the 4 zh(z0m) curves for a site (u_* fixed at the model median).

    Complementary to compute_zh_curves: the x-axis is z0m with u_* fixed at the
    model's actual median, showing the z0h response to z0m.
    """
    # Reuse the cached model u_* ranges from experiment 3 (median used as the fixed u_*)
    npy3 = os.path.join(_PROJECT_ROOT, "Experiments", "2.parameter_optimization", "5.z0h_training",
                        "npy_cache", f"{site_name}_curves.npz")
    d3 = np.load(npy3)
    ur = np.array(d3["ustar_range"])  # [min, max, median, p5, p95]
    u_star_fixed = float(ur[2])  # median

    p = np.array(res_tuned["params_final"])
    z0m_final = float(p[2])
    c_tuned = float(res_tuned["c_final"])
    _, _, z0m_init, _, _ = load_initial_params(site_name)

    # z0m grid: covers init/final with margins (log space)
    z0m_lo = max(min(z0m_init, z0m_final) * 0.1, 1e-5)
    z0m_hi = min(max(z0m_init, z0m_final) * 10.0, 1.0)
    z0m_grid = np.logspace(np.log10(z0m_lo), np.log10(z0m_hi), 120)

    # At fixed u_*, the EST and OPT curves (c=0.13) coincide
    zh_est = np.array([float(zh_c(z0m, u_star_fixed, 0.13)) for z0m in z0m_grid])
    zh_opt = np.array([float(zh_c(z0m, u_star_fixed, 0.13)) for z0m in z0m_grid])
    zh_z0hopt = np.array([float(zh_c(z0m, u_star_fixed, c_tuned)) for z0m in z0m_grid])

    nn_params = load_nn_params(site_name)
    zh_nn = np.array([float(nn_zh(nn_params, z0m, u_star_fixed)) for z0m in z0m_grid])

    return {
        "site": site_name, "z0m_grid": z0m_grid, "u_star_fixed": u_star_fixed,
        "z0m_init": z0m_init, "z0m_final": z0m_final, "c_tuned": c_tuned,
        "zh_est": zh_est, "zh_opt": zh_opt, "zh_z0hopt": zh_z0hopt, "zh_nn": zh_nn,
    }


def _plot_zh_z0m_axes(ax, crv, xlim=None, ylim=None):
    """Draw the single-site z0h(z0m) curves (EST/OPT/OPT-c/NN-z0h) on the given ax.

    Black-and-white styling: solid EST, dashed OPT, dash-dot OPT-c, dotted NN-z0h;
    when xlim/ylim are given, the three sites share the same axes for direct comparison.
    """
    zg = crv["z0m_grid"]
    ax.loglog(zg, crv["zh_est"], "-", color="black", linewidth=2.0, label="EST")
    ax.loglog(zg, crv["zh_opt"], "--", color="black", linewidth=2.0, label="OPT")
    ax.loglog(zg, crv["zh_z0hopt"], "-.", color="black", linewidth=2.0, label="OPT-c")
    ax.loglog(zg, crv["zh_nn"], ":", color="black", linewidth=2.0, label="NN-z0h")
    # Reference vertical lines: z0m training range (EST→init, others→final), thin outline
    ax.axvline(crv["z0m_init"], color="black", linestyle=":", linewidth=1.3, alpha=0.8,
               label="z0m training range (init→final)")
    ax.axvline(crv["z0m_final"], color="black", linestyle="-.", linewidth=1.3, alpha=0.8)
    if xlim is not None:
        ax.set_xlim(xlim)
    else:
        ax.set_xlim(zg.min(), zg.max())
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.set_xlabel(r"$z_{0m}$ [m]")
    ax.set_ylabel(r"$z_{0h}$ [m]")
    ax.set_title(f"{crv['site']}\n"
                 rf"$u_*$={crv['u_star_fixed']:.3f}, "
                 rf"c={crv['c_tuned']:.3f}", fontsize=14)
    ax.grid(True, which="both", alpha=0.3)


def _plot_zh_z0m_axes_color(ax, crv, xlim, ylim, mode):
    """Colored z0h(z0m) curves (matching the contour figures).

    mode="opt": top row (OPT experiment), draw EST (z0m_init, c=0.13) + OPT (z0m_final, c=0.13);
    mode="imp": bottom row (improved config), draw OPT + OPT-c (trained c) + NN-c, compared directly against OPT.
    The training range is outlined with thin black lines (z0m init→final), matching the contour figures.
    All subplots share the same xlim/ylim so the three sites can be compared directly.
    """
    zg = crv["z0m_grid"]
    if mode == "opt":
        ax.loglog(zg, crv["zh_est"], "-", color=COLOR_EST, linewidth=2.0, label="EST")
        ax.loglog(zg, crv["zh_opt"], "--", color=COLOR_OPT, linewidth=2.0, label="OPT")
    else:
        ax.loglog(zg, crv["zh_opt"], "--", color=COLOR_OPT, linewidth=2.0, label="OPT")
        ax.loglog(zg, crv["zh_z0hopt"], "-", color=COLOR_Z0HOPT, linewidth=2.0, label="OPT-c")
        ax.loglog(zg, crv["zh_nn"], "-", color=COLOR_NN, linewidth=2.0, label="NN-c")
    # Training range (unified with the contour figures' _overlay_training_range):
    # light band for z0m init→final + dotted (:) boundary lines, both boundaries in the same style, explicitly marking the z0m training range
    ax.axvspan(crv["z0m_init"], crv["z0m_final"], color="gray", alpha=0.15, zorder=1)
    ax.axvline(crv["z0m_init"], color="black", linestyle=":", linewidth=1.3, alpha=0.8, zorder=5)
    ax.axvline(crv["z0m_final"], color="black", linestyle=":", linewidth=1.3, alpha=0.8, zorder=5)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_xlabel(r"$z_{0m}$ [m]")
    ax.set_ylabel(r"$z_{0h}$ [m]")
    tag = "OPT (c=0.13)" if mode == "opt" else "OPT-c & NN-c"
    ax.set_title(f"{crv['site']}  ·  {tag}\n"
                 rf"$u_*$={crv['u_star_fixed']:.3f}, "
                 rf"c={crv['c_tuned']:.3f}", fontsize=12)
    ax.grid(True, which="both", alpha=0.3)


def plot_zh_z0m_combined(site_results, out_dir=None):
    """z0h(z0m) relationship figure: 2×3 = 3 sites × (top OPT / bottom improved), colored.

    Top row: OPT experiment (c=0.13, EST vs OPT); bottom row: the two improved configs
    (OPT-c and NN-c) vs OPT; subplots share the same z0m/z0h axes; legend on top.
    """
    if out_dir is None:
        out_dir = OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    curves = [compute_zh_z0m_curves(s, site_results[s]) for s in SITES]
    zg_all = np.concatenate([c["z0m_grid"] for c in curves])
    xlim = (zg_all.min(), zg_all.max())
    all_zh = np.concatenate([c["zh_est"] for c in curves]
                             + [c["zh_opt"] for c in curves]
                             + [c["zh_z0hopt"] for c in curves]
                             + [c["zh_nn"] for c in curves])
    ylim = (all_zh.min() * 0.8, all_zh.max() * 1.25)
    fig, axes = plt.subplots(2, 3, figsize=(20, 11), dpi=300)
    for j, crv in enumerate(curves):
        _plot_zh_z0m_axes_color(axes[0, j], crv, xlim, ylim, "opt")
        _plot_zh_z0m_axes_color(axes[1, j], crv, xlim, ylim, "imp")
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$z_{0m}$ [m]")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$z_{0h}$ [m]")
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=COLOR_EST, lw=2.2, label="EST"),
        Line2D([0], [0], color=COLOR_OPT, lw=2.2, linestyle="--", label="OPT (c=0.13)"),
        Line2D([0], [0], color=COLOR_Z0HOPT, lw=2.2, label="OPT-c (tuned c)"),
        Line2D([0], [0], color=COLOR_NN, lw=2.2, label="NN-c"),
        Line2D([0], [0], color="black", lw=1.3, linestyle=":",
               label="training range (z0m init→final)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=5, fontsize=12, frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "zh_z0m_combined.svg"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [✓] zh_z0m_combined.svg saved (2×3: top OPT, bottom OPT-c/NN; colored, unified axes)")


def plot_zh_response_combined(site_results, out_dir=None):
    """2 rows × 3 cols: top row z0h(u_*), bottom row z0h(z0m), three sites side by side (stacked).

    Black-and-white; the top row shares unified u*/z0h axes and the bottom row unified
    z0m/z0h axes across the three sites for direct comparison; training range outlined.
    """
    if out_dir is None:
        out_dir = OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    ustar_curves = [compute_zh_curves(s, site_results[s]) for s in SITES]
    z0m_curves = [compute_zh_z0m_curves(s, site_results[s]) for s in SITES]

    # Global range for the top row
    ug_all = np.concatenate([c["ustar_grid"] for c in ustar_curves])
    us_xlim = (ug_all.min(), ug_all.max())
    us_zh = np.concatenate([c["zh_est"] for c in ustar_curves]
                             + [c["zh_opt"] for c in ustar_curves]
                             + [c["zh_z0hopt"] for c in ustar_curves]
                             + [c["zh_nn"] for c in ustar_curves])
    us_ylim = (us_zh.min() * 0.8, us_zh.max() * 1.25)

    # Global range for the bottom row
    zg_all = np.concatenate([c["z0m_grid"] for c in z0m_curves])
    z0m_xlim = (zg_all.min(), zg_all.max())
    z0m_zh = np.concatenate([c["zh_est"] for c in z0m_curves]
                             + [c["zh_opt"] for c in z0m_curves]
                             + [c["zh_z0hopt"] for c in z0m_curves]
                             + [c["zh_nn"] for c in z0m_curves])
    z0m_ylim = (z0m_zh.min() * 0.8, z0m_zh.max() * 1.25)

    fig, axes = plt.subplots(2, 3, figsize=(20, 10.5), dpi=300)
    for j, crv in enumerate(ustar_curves):
        _plot_zh_ustar_axes(axes[0, j], crv, xlim=us_xlim, ylim=us_ylim)
    for j, crv in enumerate(z0m_curves):
        _plot_zh_z0m_axes(axes[1, j], crv, xlim=z0m_xlim, ylim=z0m_ylim)
    axes[0, 0].legend(loc="upper right", fontsize=11)
    axes[1, 0].legend(loc="upper right", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "zh_response_combined.svg"), dpi=300)
    plt.close()
    print(f"  [✓] zh_response_combined.svg saved (top: z0h-u*, bottom: z0h-z0m; black-and-white, unified axes)")


# ============================================================
# Section 10: Visualization — 2D z0h contour maps over (u_*, z0m) (original vs trained c) + training range
# ============================================================
def _zh_grid(ustar_grid, z0m_grid, c):
    """Return the 2D zh array, shape=(len(z0m_grid), len(ustar_grid))."""
    U, Z = np.meshgrid(ustar_grid, z0m_grid)
    return Z * np.exp(-c * (U * Z / NU) ** 0.45)


def _zh_grid_nn(nn_params, ustar_grid, z0m_grid):
    """2D array of NN-c over the (u_*, z0m) grid, shape=(len(z0m_grid), len(ustar_grid))."""
    U, Z = np.meshgrid(ustar_grid, z0m_grid)
    f = jax.vmap(lambda z, u: nn_zh(nn_params, z, u))
    out = f(Z.ravel(), U.ravel())
    return np.array(out).reshape(Z.shape)


def _global_contour_grid(nu=220, nz=220):
    """(u_*, z0m) grid shared by all sites / all contour maps: takes the widest range
    across sites and configs (init/orig/tuned/NN) so coordinates are fully consistent for direct comparison."""
    us_low, us_high = [], []
    zvals = []
    for s in SITES:
        npy3 = os.path.join(_PROJECT_ROOT, "Experiments", "2.parameter_optimization", "5.z0h_training",
                        "npy_cache", f"{s}_curves.npz")
        ur = np.array(np.load(npy3)["ustar_range"])
        us_min, us_max = float(ur[0]), float(ur[1])
        us_low.append(max(us_min * 0.5, 1e-3))
        us_high.append(us_max * 2.0)

        _, _, z0m_init, _, _ = load_initial_params(s)
        ro = np.load(os.path.join(OUT_DIR, s, "results_original_c.npz"))
        z0m_orig = float(ro["params_final"][2])
        rt = np.load(os.path.join(OUT_DIR, s, "results_tuned_c.npz"))
        z0m_tuned = float(rt["params_final"][2])
        nn_pf = np.load(os.path.join(_PROJECT_ROOT, "Experiments", "2.parameter_optimization", "5.z0h_training",
                        "6.NN-c", s, "joint_training_results.npz"))
        z0m_nn = float(nn_pf["physical_final"][2])
        zvals += [z0m_init, z0m_orig, z0m_tuned, z0m_nn]

    g_us_min, g_us_max = min(us_low), max(us_high)
    g_zlo = max(min(zvals) / 5.0, 1e-5)
    g_zhi = min(max(zvals) * 5.0, 1.0)
    ug = np.logspace(np.log10(g_us_min), np.log10(g_us_max), nu)
    zg = np.logspace(np.log10(g_zlo), np.log10(g_zhi), nz)
    return ug, zg


def _overlay_training_range(ax, us_p5, us_p95, z0m_lo, z0m_hi, us_med, z0m_final):
    """Overlay the training range on the contour map (black-and-white, thin outlines only,
       no fill / no hatching): two vertical dashed lines at u* p5/p95 + two horizontal
       dotted lines at z0m init/final bounding the range; thin solid median-u* line + a central star marking the training center."""
    ax.axvline(us_p5, color="black", linestyle="--", linewidth=1.3, alpha=0.8, zorder=5,
               label="u* training range (p5–p95)")
    ax.axvline(us_p95, color="black", linestyle="--", linewidth=1.3, alpha=0.8, zorder=5)
    ax.axhline(z0m_lo, color="black", linestyle=":", linewidth=1.3, alpha=0.8, zorder=5,
               label="z0m training range (init→final)")
    ax.axhline(z0m_hi, color="black", linestyle=":", linewidth=1.3, alpha=0.8, zorder=5)
    ax.axvline(us_med, color="black", linestyle="-", linewidth=0.8, alpha=0.55, zorder=6)
    ax.plot(us_med, z0m_final, "k*", markersize=12, markeredgecolor="white",
            zorder=7, label="central training point")


def plot_zh_contour_combined(site_results, out_dir=None):
    """2×3 contour maps: top row original zh (c=0.13), bottom row tuned c; training range overlaid per site.

    The color scale is shared between the rows of each site for direct comparison of c=0.13 vs the trained c.
    """
    if out_dir is None:
        out_dir = OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(20, 11), dpi=300,
                             constrained_layout=True)

    # All sites share the same (u_*, z0m) grid (widest range); coordinates fully unified
    ug, zg = _global_contour_grid()

    for j, s in enumerate(SITES):
        res_t = site_results[s]
        # Model u_* range (from the experiment-3 cache: [min,max,median,p5,p95])
        npy3 = os.path.join(_PROJECT_ROOT, "Experiments", "2.parameter_optimization", "5.z0h_training",
                        "npy_cache", f"{s}_curves.npz")
        ur = np.array(np.load(npy3)["ustar_range"])
        us_min, us_max, us_med, us_p5, us_p95 = [float(x) for x in ur]

        # Params: trained z0m and c from the experiment-4 results; initial z0m from estimated params
        p = np.array(res_t["params_final"])
        c_tuned = float(res_t["c_final"]); z0m_tuned = float(p[2])
        ro = np.load(os.path.join(OUT_DIR, s, "results_original_c.npz"))
        z0m_orig = float(ro["params_final"][2])
        _, _, z0m_init, _, _ = load_initial_params(s)

        zh_orig = _zh_grid(ug, zg, 0.13)
        zh_tuned = _zh_grid(ug, zg, c_tuned)
        vmin = min(zh_orig.min(), zh_tuned.min())
        vmax = max(zh_orig.max(), zh_tuned.max())
        levels = np.logspace(np.log10(vmin), np.log10(vmax), 26)
        norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)

        # Top row: original zh (c=0.13)
        ax0 = axes[0, j]
        cf0 = ax0.contourf(ug, zg, zh_orig, levels=levels, norm=norm,
                           cmap="gray", extend="both")
        _overlay_training_range(ax0, us_p5, us_p95, z0m_init, z0m_orig, us_med, z0m_orig)
        ax0.set_xscale("log"); ax0.set_yscale("log")
        ax0.set_xlim(ug.min(), ug.max()); ax0.set_ylim(zg.min(), zg.max())
        ax0.set_title(f"{s}\nOriginal zh (c=0.13), $z_{{0m}}^{{opt}}$={z0m_orig:.2e}",
                      fontsize=14)

        # Bottom row: tuned c
        ax1 = axes[1, j]
        cf1 = ax1.contourf(ug, zg, zh_tuned, levels=levels, norm=norm,
                           cmap="gray", extend="both")
        _overlay_training_range(ax1, us_p5, us_p95, z0m_init, z0m_tuned, us_med, z0m_tuned)
        ax1.set_xscale("log"); ax1.set_yscale("log")
        ax1.set_xlim(ug.min(), ug.max()); ax1.set_ylim(zg.min(), zg.max())
        ax1.set_title(f"{s}\nTuned c={c_tuned:.3f}, $z_{{0m}}^{{opt}}$={z0m_tuned:.2e}",
                      fontsize=14)

    for ax in axes[-1, :]:
        ax.set_xlabel(r"$u_*$ [m s$^{-1}$]")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$z_{0m}$ [m]")
    # Shared colorbar (uses the last axis's mappable, globally shared), explicit ticks
    cbar = fig.colorbar(cf1, ax=axes.ravel().tolist(), shrink=0.96, pad=0.02)
    cbar.set_label(r"$z_{0h}$ [m]", fontsize=13)
    # Major ticks: one per decade; minor ticks: every 0.2 dex (log10)
    from matplotlib.ticker import LogLocator
    cbar.ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=15))
    cbar.ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1,
                                                numticks=15))
    cbar.ax.tick_params(which="major", labelsize=11, length=6)
    cbar.ax.tick_params(which="minor", length=3)
    axes[0, 0].legend(loc="lower left", fontsize=9, framealpha=0.85)
    plt.savefig(os.path.join(out_dir, "zh_contour_combined.svg"), dpi=300)
    plt.close()
    print(f"  [✓] zh_contour_combined.svg saved (top: c=0.13, bottom: tuned c; with training range)")


def plot_zh_contour_OPT_NN_combined(site_results, out_dir=None):
    """2×3 contour maps (black-and-white): top row OPT (Original-c, c=0.13, no zh change / no NN),
    bottom row NN-c (from experiment 2, NN replacing zh). Color scale shared across all 6 panels; includes training range.

    The NN row uses each site's own optimized z0m (from experiment 2's physical_final);
    the training-range band spans z0m_init to that z0m_nn.
    """
    if out_dir is None:
        out_dir = OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    # All sites share the same (u_*, z0m) grid (widest range); coordinates fully unified
    ug, zg = _global_contour_grid()

    cached = []
    for s in SITES:
        npy3 = os.path.join(_PROJECT_ROOT, "Experiments", "2.parameter_optimization", "5.z0h_training",
                        "npy_cache", f"{s}_curves.npz")
        ur = np.array(np.load(npy3)["ustar_range"])
        us_min, us_max, us_med, us_p5, us_p95 = [float(x) for x in ur]
        ro = np.load(os.path.join(OUT_DIR, s, "results_original_c.npz"))
        z0m_orig = float(ro["params_final"][2])
        nn_pf = np.load(os.path.join(_PROJECT_ROOT, "Experiments", "2.parameter_optimization", "5.z0h_training",
                        "6.NN-c", s, "joint_training_results.npz"))
        z0m_nn = float(nn_pf["physical_final"][2])
        nn_params = load_nn_params(s)
        _, _, z0m_init, _, _ = load_initial_params(s)

        zh_opt = _zh_grid(ug, zg, 0.13)
        zh_nn = _zh_grid_nn(nn_params, ug, zg)
        cached.append(dict(s=s, zh_opt=zh_opt, zh_nn=zh_nn,
                           us_p5=us_p5, us_p95=us_p95, us_med=us_med,
                           z0m_init=z0m_init, z0m_orig=z0m_orig, z0m_nn=z0m_nn))

    gmin = min(min(c["zh_opt"].min(), c["zh_nn"].min()) for c in cached)
    gmax = max(max(c["zh_opt"].max(), c["zh_nn"].max()) for c in cached)
    levels = np.logspace(np.log10(gmin), np.log10(gmax), 26)
    norm = mcolors.LogNorm(vmin=gmin, vmax=gmax)

    fig, axes = plt.subplots(2, 3, figsize=(20, 11), dpi=300,
                             constrained_layout=True)
    for j, c in enumerate(cached):
        # Top row: OPT (c=0.13)
        ax0 = axes[0, j]
        cf0 = ax0.contourf(ug, zg, c["zh_opt"], levels=levels, norm=norm,
                           cmap="gray", extend="both")
        _overlay_training_range(ax0, c["us_p5"], c["us_p95"], c["z0m_init"],
                                c["z0m_orig"], c["us_med"], c["z0m_orig"])
        ax0.set_xscale("log"); ax0.set_yscale("log")
        ax0.set_xlim(ug.min(), ug.max()); ax0.set_ylim(zg.min(), zg.max())
        ax0.set_title(f"{c['s']}\nOriginal zh (c=0.13), "
                      rf"$z_{{0m}}^{{opt}}$={c['z0m_orig']:.2e}", fontsize=14)
        # Bottom row: NN-c
        ax1 = axes[1, j]
        cf1 = ax1.contourf(ug, zg, c["zh_nn"], levels=levels, norm=norm,
                           cmap="gray", extend="both")
        _overlay_training_range(ax1, c["us_p5"], c["us_p95"], c["z0m_init"],
                                c["z0m_nn"], c["us_med"], c["z0m_nn"])
        ax1.set_xscale("log"); ax1.set_yscale("log")
        ax1.set_xlim(ug.min(), ug.max()); ax1.set_ylim(zg.min(), zg.max())
        ax1.set_title(f"{c['s']}\nNN-c (from folder 2), "
                      rf"$z_{{0m}}^{{opt}}$={c['z0m_nn']:.2e}", fontsize=14)

    for ax in axes[-1, :]:
        ax.set_xlabel(r"$u_*$ [m s$^{-1}$]")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$z_{0m}$ [m]")

    cbar = fig.colorbar(cf1, ax=axes.ravel().tolist(), shrink=0.96, pad=0.02)
    cbar.set_label(r"$z_{0h}$ [m]", fontsize=13)
    from matplotlib.ticker import LogLocator
    cbar.ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=15))
    cbar.ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1,
                                                numticks=15))
    cbar.ax.tick_params(which="major", labelsize=11, length=6)
    cbar.ax.tick_params(which="minor", length=3)
    axes[0, 0].legend(loc="lower left", fontsize=9, framealpha=0.85)
    plt.savefig(os.path.join(out_dir, "zh_contour_OPT_NN_combined.svg"), dpi=300)
    plt.close()
    print(f"  [✓] zh_contour_OPT_NN_combined.svg saved (top: OPT c=0.13, bottom: NN-c; black-and-white, with training range)")


def plot_loss_combined(out_dir=None):
    """Training-loss figure for the 3 sites (1×3): per site, loss vs epoch for Original-c
    (c=0.13, OPT) and OPT-c (trained c) on a log y-axis.

    Data are read directly from each site's results_original_c.npz / results_tuned_c.npz
    loss_history, no retraining needed. Titles annotate both configs' final loss and the relative reduction.
    """
    if out_dir is None:
        out_dir = OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.2), dpi=300)
    for j, s in enumerate(SITES):
        ro = np.load(os.path.join(OUT_DIR, s, "results_original_c.npz"))
        rt = np.load(os.path.join(OUT_DIR, s, "results_tuned_c.npz"))
        # NN-c loss comes from the NN-c folder's joint-training results (same loss definition)
        rn = np.load(os.path.join(_PROJECT_ROOT, "Experiments", "2.parameter_optimization", "5.z0h_training",
                        "6.NN-c", s, "joint_training_results.npz"))
        loss_o = np.asarray(ro["loss_history"], dtype=float); loss_o = loss_o[~np.isnan(loss_o)]
        loss_t = np.asarray(rt["loss_history"], dtype=float); loss_t = loss_t[~np.isnan(loss_t)]
        loss_n = np.asarray(rn["loss_history"], dtype=float); loss_n = loss_n[~np.isnan(loss_n)]
        ax = axes[j]
        ax.semilogy(loss_o, "-", color=COLOR_OPT, linewidth=2.0, label="OPT (c=0.13)")
        ax.semilogy(loss_t, "--", color=COLOR_Z0HOPT, linewidth=2.0, label="OPT-c (tuned c)")
        ax.semilogy(loss_n, ":", color=COLOR_NN, linewidth=2.0, label="NN-c")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (log)")
        vo = float(loss_o[-1]) if len(loss_o) else float("nan")
        vt = float(loss_t[-1]) if len(loss_t) else float("nan")
        vn = float(loss_n[-1]) if len(loss_n) else float("nan")
        ax.set_title(f"{s}\nOPT={vo:.2f}, OPT-c={vt:.2f}, NN={vn:.2f}", fontsize=12)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss_combined.svg"), dpi=300)
    plt.close()
    print(f"  [✓] loss_combined.svg saved (3 sites: OPT / OPT-c / NN loss)")


def plot_loss_single(site_name, out_dir=None):
    """Single-site training-loss figure (for --site single-site runs)."""
    if out_dir is None:
        out_dir = os.path.join(OUT_DIR, site_name)
    os.makedirs(out_dir, exist_ok=True)
    ro = np.load(os.path.join(OUT_DIR, site_name, "results_original_c.npz"))
    rt = np.load(os.path.join(OUT_DIR, site_name, "results_tuned_c.npz"))
    rn = np.load(os.path.join(_PROJECT_ROOT, "Experiments", "2.parameter_optimization", "5.z0h_training",
                        "6.NN-c", site_name, "joint_training_results.npz"))
    loss_o = np.asarray(ro["loss_history"], dtype=float); loss_o = loss_o[~np.isnan(loss_o)]
    loss_t = np.asarray(rt["loss_history"], dtype=float); loss_t = loss_t[~np.isnan(loss_t)]
    loss_n = np.asarray(rn["loss_history"], dtype=float); loss_n = loss_n[~np.isnan(loss_n)]
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=300)
    ax.semilogy(loss_o, "-", color=COLOR_OPT, linewidth=2.0, label="OPT (c=0.13)")
    ax.semilogy(loss_t, "--", color=COLOR_Z0HOPT, linewidth=2.0, label="OPT-c (tuned c)")
    ax.semilogy(loss_n, ":", color=COLOR_NN, linewidth=2.0, label="NN-c")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (log)")
    ax.set_title(f"{site_name} training loss")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"loss_{site_name}.svg"), dpi=300)
    plt.close()
    print(f"  [✓] loss_{site_name}.svg saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Trainable coefficient c in original zh (joint training, no NN)"
    )
    parser.add_argument("--site", type=str, choices=SITES,
                        help=f"Single site: {', '.join(SITES)}. Default: all 3.")
    parser.add_argument("--epochs", type=int, default=None, help=f"Epochs (default {NUM_EPOCHS})")
    parser.add_argument("--no-da", action="store_true", help="Disable T0 data assimilation")
    args = parser.parse_args()
    if args.epochs is not None:
        NUM_EPOCHS = args.epochs
    if args.no_da:
        DO_DA_T0 = False

    sites = [args.site] if args.site else SITES
    tuned_results = {}
    for site in sites:
        data = load_site_data(site)
        res_orig = train_one_config(site, train_c=False)
        res_tuned = train_one_config(site, train_c=True)
        tuned_results[site] = res_tuned
        print(f"  >>> c_tuned = {res_tuned['c_final']:.4f}  (original 0.13)")

    # Visualization: single site → single figure; all 3 sites → combined u*/z0m figures + stacked layout
    if len(sites) == 1:
        s = sites[0]
        print(f"\n[Visualization] {s}: z0h(u_*) response (EST / OPT / OPT-c / NN-z0h)")
        plot_zh_ustar_single(s, tuned_results[s])
        print(f"\n[Visualization] {s}: training loss curves (OPT vs OPT-c)")
        plot_loss_single(s, out_dir=os.path.join(OUT_DIR, s))
    else:
        print(f"\n[Visualization] combined 3-site z0h(u_*) figure (2×3: top OPT, bottom OPT-c/NN)")
        plot_zh_ustar_combined(tuned_results, out_dir=OUT_DIR)
        print(f"\n[Visualization] combined 3-site z0h(z0m) figure (2×3: top OPT, bottom OPT-c/NN)")
        plot_zh_z0m_combined(tuned_results, out_dir=OUT_DIR)
        print(f"\n[Visualization] z0h(u_*, z0m) contour maps: original c=0.13 vs trained c, with training range")
        plot_zh_contour_combined(tuned_results, out_dir=OUT_DIR)
        print(f"\n[Visualization] z0h(u_*, z0m) contour maps: OPT only (c=0.13, no zh change / no NN) + NN-c bottom row")
        plot_zh_contour_OPT_NN_combined(tuned_results, out_dir=OUT_DIR)
        print(f"\n[Visualization] 3-site training loss curves (OPT vs OPT-c)")
        plot_loss_combined(out_dir=OUT_DIR)
        # Remove stale per-site zh_ustar svgs to avoid duplication with the combined figure
        for s in sites:
            stale = os.path.join(OUT_DIR, s, f"zh_ustar_{s}.svg")
            if os.path.exists(stale):
                os.remove(stale)
    print(f"\n{'='*60}\n  All sites done! Results saved to {OUT_DIR}/<site>/\n{'='*60}")
