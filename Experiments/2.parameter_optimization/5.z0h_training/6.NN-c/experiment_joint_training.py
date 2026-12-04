"""
Experiment: Joint Training of NN-c and dLSEB Physical Parameters — 3 Sites
=============================================================================
Same as `2. train parameter/`, but extended to 3 sites (Huazhaizi, Ejin, Shenshawo).
Each site is trained independently under OPT observation conditions; results are saved in per-site subdirectories.

Initial physical parameters for each site are loaded from `data/3.estimate_parameters/{site}.npy`.

All output files are saved in the current experiment directory; no code outside this folder is modified.

Usage:
    python experiment_joint_training.py                  # all 3 sites
    python experiment_joint_training.py --site Ejin      # Ejin only
    python experiment_joint_training.py --site Huazhaizi # Huazhaizi only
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

# Native dLSEB modules — helper functions and configuration
from config import (
    ALPHA, SIGMA, Z0M, K, C as C_INIT, C as C_VAL,
    SPIN_UP_DAYS, DT, SOIL_CENTER, DZ, DCZ, SIGMA0,
    Z_ATM as _cfg_Z_ATM,
)
from data_loader import load_all_data

# Import turbulence helper functions that need no modification (they do not call zh)
from model.turbulence import (
    psi_m, psi_h,
    T_2_theta, theta_2_theta_v, delta_theta_v, init_wind,
    U_star, Theta_star, Theta_v_star,
    dlg_m, dlg_h, Va_convective,
    Rib_for_first_guess, zeta_for_first_guess,
    L_from_state, L_renew,
)
from config import D, KAM, G as GRAV, CP, LAM_V

# ============================================================
# Output directory & site configuration
# ============================================================
OUT_DIR = _SCRIPT_DIR
os.makedirs(OUT_DIR, exist_ok=True)
print("Experiment directory:", OUT_DIR)

DATA_BASE = os.path.join(_PROJECT_ROOT, "data", "2.data_selection")
PARAMS_DIR = os.path.join(_PROJECT_ROOT, "data", "3.estimate_parameters")
SITES = ["Huazhaizi", "Ejin", "Shenshawo"]

# ============================================================
# Experiment hyper-parameters
# ============================================================
NUM_EPOCHS = 150
Z_ATM = 4.5  # reference height [m]

# Neural-network architecture
NN_HIDDEN_DIM = 8  # hidden-layer dimension (2→H→H→1); a smaller network improves training stability

# Learning rates for the physical-parameter optimizers (same as the original dLSEB)
LR_ASZ = 1e-2   # [alpha, sigma, z0m]
LR_K   = 1e-1   # [k]
LR_C   = 1e-1   # [logC]

# Learning rate for the NN-parameter optimizer
LR_NN  = 1e-3

# T0 data assimilation
DO_DA_T0 = True
T0_LR    = 1.0

# ============================================================
# Section 1: Neural-network zh function definition
# ============================================================
# Architecture: 2 → 8 → 8 → 1 (log space)
# Input: [ln(z0m), u_star] (no normalization, fed in directly)
# Output: ln(z0h) → exp() → z0h


def init_nn_params(key, input_dim=2, hidden_dim=None, output_dim=1):
    if hidden_dim is None:
        hidden_dim = NN_HIDDEN_DIM
    """He-initialize a 3-layer MLP (returns a PyTree dict)."""
    k1, k2, k3 = jr.split(key, 3)
    return {
        "W1": jr.normal(k1, (input_dim, hidden_dim)) * math.sqrt(2.0 / input_dim),
        "b1": jnp.zeros(hidden_dim),
        "W2": jr.normal(k2, (hidden_dim, hidden_dim)) * math.sqrt(2.0 / hidden_dim),
        "b2": jnp.zeros(hidden_dim),
        "W3": jr.normal(k3, (hidden_dim, output_dim)) * math.sqrt(2.0 / hidden_dim),
        "b3": jnp.zeros(output_dim),
    }


def nn_zh(nn_params, z0m, u_star):
    """
    Neural-network version of the zh function (log space).
    Input [ln(z0m), u_star] is fed directly into the MLP without normalization.
    nn_params: PyTree dict {W1, b1, W2, b2, W3, b3}
    Returns: z0h [m] (scalar or array)
    """
    x_raw = jnp.array([jnp.log(jnp.maximum(z0m, 1e-12)), u_star])
    h = jnp.tanh(x_raw @ nn_params["W1"] + nn_params["b1"])
    h = jnp.tanh(h @ nn_params["W2"] + nn_params["b2"])
    log_z0h = (h @ nn_params["W3"] + nn_params["b3"]).squeeze()
    # Clip log_z0h to a reasonable range to prevent numerical overflow
    log_z0h = jnp.clip(log_z0h, -50.0, 10.0)
    return jnp.exp(log_z0h)


def nn_params_to_vector(nn_params):
    """Flatten the NN-parameter PyTree into a 1D vector; returns (vector, treedef)."""
    leaves, treedef = jtu.tree_flatten(nn_params)
    return jnp.concatenate([x.ravel() for x in leaves]), treedef


def vector_to_nn_params(vec, treedef):
    """Restore the NN-parameter PyTree from a 1D vector."""
    # Need to know each leaf's shape
    # treedef does not store shapes, so we recover them from the init structure
    # Reconstruct using the template parameters
    leaves = []
    offset = 0
    for leaf in jtu.tree_leaves(nn_params_template):
        size = leaf.size
        leaves.append(vec[offset:offset + size].reshape(leaf.shape))
        offset += size
    return jtu.tree_unflatten(treedef, leaves)


# Template used for shape recovery
_nn_params_template_key = jr.PRNGKey(0)
nn_params_template = init_nn_params(_nn_params_template_key)


def pack_all_params(physical_params, nn_params):
    """Pack: [alpha, sigma, z0m, k, logC] + flattened(nn_params)."""
    nn_vec, _ = nn_params_to_vector(nn_params)
    return jnp.concatenate([physical_params, nn_vec])


def unpack_all_params(all_params):
    """Unpack: returns (physical_params_5, nn_params_PyTree)."""
    physical = all_params[:5]
    nn_vec = all_params[5:]
    return physical, vector_to_nn_params(nn_vec, jtu.tree_structure(nn_params_template))


# ============================================================
# Section 2: Modified turbulence functions (nn_params threaded through)
# ============================================================
# Copied from dLSEB/model/turbulence.py, with every zh() call replaced by nn_zh(nn_params, ...)


def _init_state_nn(nn_params, z0m, theta_atm, theta_sfc, q_atm, q_sfc, Va):
    """Same as _init_state, but uses nn_zh instead of zh."""
    theta_v_atm = theta_2_theta_v(theta_atm, q_atm)
    theta_v_sfc = theta_2_theta_v(theta_sfc, q_sfc)

    Rib = Rib_for_first_guess(theta_v_atm, theta_v_sfc, Va)
    zeta0 = zeta_for_first_guess(z0m, Rib)
    L0 = lax.cond(
        jnp.abs(zeta0) > 1e-8,
        lambda _: jnp.clip((Z_ATM - D) / zeta0, -1e4, 1e4),
        lambda _: 1e4,
        None,
    )
    u_star0 = U_star(z0m, Va, L0)
    z0h0 = nn_zh(nn_params, z0m, u_star0)   # ← zh replaced by nn_zh
    theta_star0 = Theta_star(z0h0, theta_atm, theta_sfc, L0)
    q_star0 = Theta_star(z0h0, q_atm, q_sfc, L0)
    theta_v_star0 = Theta_v_star(theta_star0, theta_atm, theta_sfc, q_atm, q_star0)
    return u_star0, theta_v_star0


def _make_fp_map_nn(nn_params, z0m, theta_atm, theta_sfc, q_atm, q_sfc, u):
    """Same as _make_fp_map; the closure captures nn_params and uses nn_zh."""
    theta_v_atm = theta_2_theta_v(theta_atm, q_atm)
    theta_v_sfc = theta_2_theta_v(theta_sfc, q_sfc)

    def fp_map(state, args):
        u_star, theta_v_star = state
        L = L_from_state(u_star, theta_v_star, theta_v_atm, theta_v_sfc)
        z0h = nn_zh(nn_params, z0m, u_star)       # ← zh replaced by nn_zh
        Va = Va_convective(u, L, theta_v_star, theta_v_atm)
        u_star_new = U_star(z0m, Va, L)
        theta_star_new = Theta_star(z0h, theta_atm, theta_sfc, L)
        q_star_new = Theta_star(z0h, q_atm, q_sfc, L)
        theta_vstar_new = Theta_v_star(theta_star_new, theta_atm, theta_sfc, q_atm, q_star_new)
        return (u_star_new, theta_vstar_new)

    return fp_map


@jax.jit
def solve_mo_coupled_nn(nn_params, z0m, T_atm, T_sfc, q_atm, q_sfc, u, rho, P):
    """
    Modified solve_mo_coupled — all zh() calls replaced by nn_zh(nn_params, ...).
    """
    theta_atm = T_2_theta(T_atm, P)
    theta_sfc = T_2_theta(T_sfc, P)
    theta_v_atm = theta_2_theta_v(theta_atm, q_atm)
    theta_v_sfc = theta_2_theta_v(theta_sfc, q_sfc)

    d_theta_v = delta_theta_v(theta_atm, theta_sfc, q_atm, q_sfc)
    Va = init_wind(u, d_theta_v)

    u_star0, theta_vstar0 = _init_state_nn(
        nn_params, z0m, theta_atm, theta_sfc, q_atm, q_sfc, Va
    )
    state0 = (u_star0, theta_vstar0)

    fp_map = _make_fp_map_nn(nn_params, z0m, theta_atm, theta_sfc, q_atm, q_sfc, u)

    solver = optx.FixedPointIteration(rtol=1e-2, atol=1e-4)
    sol = optx.fixed_point(
        fp_map, solver, state0, args=None, max_steps=10,
        adjoint=optx.ImplicitAdjoint(
            linear_solver=lx.AutoLinearSolver(well_posed=False)
        ),
        throw=False,
    )

    u_star, theta_v_star = sol.value
    L = L_from_state(u_star, theta_v_star, theta_v_atm, theta_v_sfc)
    z0h = nn_zh(nn_params, z0m, u_star)    # ← zh replaced by nn_zh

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
# Section 3: Modified energy_balance functions (nn_params threaded through)
# ============================================================
# Copied from dLSEB/model/energy_balance.py
# All solve_mo_coupled calls replaced by solve_mo_coupled_nn


def Net_Rad(alpha, sigma, Rsd, Rld, T_sfc):
    """Net radiation (unmodified)."""
    Rsd = lax.cond(Rsd >= 0, lambda: Rsd, lambda: 0.0)
    Rsu = alpha * Rsd
    Rlu = (1 - sigma) * Rld + sigma * SIGMA0 * T_sfc ** 4
    Rn = Rsu - Rsd + (Rlu - Rld)
    return Rn, Rsu, Rlu


def G_sfc(k, T_sfc, T_z1):
    """Surface ground heat flux (unmodified)."""
    return -k * (T_sfc - T_z1) / SOIL_CENTER[0]


def Soil_Crank_Nicolson_diff(k, C, T0, G_sfc):
    """Crank-Nicolson soil heat conduction (unmodified)."""
    A = jnp.exp(C) / DT
    B = jnp.append(0, k / (2 * DZ[1:] * DCZ))
    D = jnp.append(k / (2 * DZ[:-1] * DCZ), 0)
    diag_mid = A + B + D
    diag_up = -D
    diag_low = -B
    tri_b = jnp.diag(A - B - D) + jnp.diag(D[:-1], 1) + jnp.diag(B[1:], -1)
    b = tri_b @ T0 - jnp.append(G_sfc / DZ[0], jnp.zeros((len(T0) - 1)))
    operator = lx.TridiagonalLinearOperator(diag_mid, diag_low[1:], diag_up[:-1])
    solution = lx.linear_solve(operator, b, solver=lx.Tridiagonal())
    return solution.value


def _eb_residual_nn(nn_params, T_sfc, args):
    """
    Modified _eb_residual — uses solve_mo_coupled_nn.
    nn_params is passed as the first extra argument.
    """
    alpha, sigma, z0m, k, Rsd, Rld, T_atm, q_atm, u, rho, P, T_z1 = args
    q_sfc = 0.0
    _, _, _, _, H, _ = solve_mo_coupled_nn(
        nn_params, z0m, T_atm, T_sfc, q_atm, q_sfc, u, rho, P
    )
    net_rad, _, _ = Net_Rad(alpha, sigma, Rsd, Rld, T_sfc)
    F_sfc = -net_rad - H + G_sfc(k, T_sfc, T_z1)
    return F_sfc


@jax.jit
def solving_EB_surface_T_nn(nn_params, alpha, sigma, z0m, k,
                             Rsd, Rld, T_atm, q_atm, u, rho, P, T_z1):
    """Modified solving_EB_surface_T — uses _eb_residual_nn."""
    args = (alpha, sigma, z0m, k, Rsd, Rld, T_atm, q_atm, u, rho, P, T_z1)

    # Build an nn-adaptive residual function (closure captures nn_params)
    def residual(T_sfc, args_):
        return _eb_residual_nn(nn_params, T_sfc, args_)

    solver = optx.Newton(rtol=1e-3, atol=1e-6)
    sol = optx.root_find(
        residual, solver, y0=T_z1, args=args, max_steps=30,
        adjoint=optx.ImplicitAdjoint(
            linear_solver=lx.AutoLinearSolver(well_posed=False)
        ),
        throw=False,
    )
    return sol.value


def EB_bound_G_count_T_soil_nn(carry, meteo_input):
    """
    Modified single-step energy balance — carry includes nn_params.
    carry: (nn_params, alpha, sigma, z0m, k, C, T_0)
    """
    nn_params, alpha, sigma, z0m, k, C, T_0 = carry
    Rsd, Rld, T_atm, q_atm, u, rho, P = meteo_input
    q_sfc = 0.0

    T_sfc = solving_EB_surface_T_nn(
        nn_params, alpha, sigma, z0m, k,
        Rsd, Rld, T_atm, q_atm, u, rho, P, T_0[0]
    )

    _, Rsu, Rlu = Net_Rad(alpha, sigma, Rsd, Rld, T_sfc)
    _, _, _, _, H, _ = solve_mo_coupled_nn(
        nn_params, z0m, T_atm, T_sfc, q_atm, q_sfc, u, rho, P
    )
    G = G_sfc(k, T_sfc, T_0[0])
    new_T0 = Soil_Crank_Nicolson_diff(k, C, T_0, G)

    return (nn_params, alpha, sigma, z0m, k, C, new_T0), (Rsu, Rlu, H, G, T_sfc, new_T0)


def scan_training_periods_nn(nn_params, alpha, sigma, z0m, k, C, meteo_input, spin_up_T0):
    """
    Modified scan_training_periods — carry includes nn_params.
    """
    init = (nn_params, alpha, sigma, z0m, k, C, spin_up_T0)
    xs = meteo_input.T
    _, EB_out = lax.scan(EB_bound_G_count_T_soil_nn, init, xs)
    return EB_out


def spin_up_soil_T_nn(nn_params, alpha, sigma, z0m, k, C, meteo_input, Train_T, spin_up_iter):
    """
    Modified spin_up_soil_T — uses scan_training_periods_nn.
    """
    spin_up_T0 = jnp.hstack([Train_T[0, :], jnp.full(6, 300.0)])
    for _ in range(spin_up_iter):
        _, _, _, _, _, T0 = scan_training_periods_nn(
            nn_params, alpha, sigma, z0m, k, C, meteo_input, spin_up_T0
        )
        spin_up_T0 = T0[-1]
    return spin_up_T0


# ============================================================
# Section 4: Loss function (OPT observations)
# ============================================================
# Consistent with 2.parameter_optimization/4.OPT:
#   T(4 layers) + Rsu + Rlu + H + G@6cm


def rmse(y_pre, y_label):
    return jnp.sqrt(jnp.mean(jnp.power(y_pre - y_label, 2.0)))


def loss_fn(all_params, meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G, T_sfc):
    """
    OPT-experiment loss: T(4 layers) + Rsu + Rlu + H + G@6cm.

    all_params: [alpha, sigma, z0m, k, logC, *nn_params_flat]
    """
    physical, nn_params = unpack_all_params(all_params)
    alpha, sigma, z0m, k, C = physical

    Rsu_hat, Rlu_hat, H_hat, G_hat, T_sfc_hat, T_hat = scan_training_periods_nn(
        nn_params, alpha, sigma, z0m, k, C, meteo_input, spin_up_T0
    )

    return (
        rmse(T_hat[1:, :4], Train_T[1:, :4])
        + rmse(Rsu_hat, Rsu)
        + rmse(Rlu_hat, Rlu)
        + rmse(H_hat, Hs)
        + rmse(k * (T_hat[0:, 2] - T_hat[0:, 1]) / 0.06, G[0:])
    )


# ============================================================
# Section 5: Pretrain the NN to match the original zh function (log space)
# ============================================================
# Before joint training, fit the NN to the original zh to avoid dLSEB divergence from unreasonable initial weights


def pretrain_nn_zh(key, n_samples=10000, n_epochs=3000, batch_size=512, lr=1e-3):
    """Pretrain the NN in log space to approximate the original zh function (inputs are not normalized)."""
    from model.turbulence import zh as orig_zh

    k1, k2, k3 = jr.split(key, 3)
    nn_params = init_nn_params(k1, input_dim=2)

    # Generate training data: (z0m, u_star) → ln(z0h)
    ln_z0m = jr.uniform(k2, (n_samples,), minval=jnp.log(1e-5), maxval=jnp.log(1e-1))
    z0m = jnp.exp(ln_z0m)
    u_star = jr.uniform(k3, (n_samples,), minval=0.01, maxval=2.0)
    z0h_true = jax.vmap(orig_zh)(z0m, u_star)
    ln_y = jnp.log(jnp.clip(z0h_true, 1e-50, 1e10))

    # No normalization; use [ln(z0m), u_star] directly as the input
    X_raw = jnp.stack([ln_z0m, u_star], axis=-1)

    schedule = optax.exponential_decay(init_value=lr, transition_steps=1000, decay_rate=0.9)
    optimizer = optax.adam(schedule)
    opt_state = optimizer.init(nn_params)

    def _mlp_forward(params, x_raw):
        h = jnp.tanh(x_raw @ params["W1"] + params["b1"])
        h = jnp.tanh(h @ params["W2"] + params["b2"])
        return (h @ params["W3"] + params["b3"]).squeeze()

    @jax.jit
    def _step(params, opt_state, batch_X, batch_y):
        def _loss(p):
            pred = jax.vmap(lambda x: _mlp_forward(p, x))(batch_X)
            return jnp.mean((pred - batch_y) ** 2)
        loss_val, grads = jax.value_and_grad(_loss)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss_val

    key_batch = jr.PRNGKey(0)
    n = X_raw.shape[0]
    for epoch in range(n_epochs):
        key_batch, subkey = jr.split(key_batch)
        idx = jr.choice(subkey, n, (batch_size,), replace=True)
        nn_params, opt_state, loss_val = _step(nn_params, opt_state, X_raw[idx], ln_y[idx])
        if (epoch + 1) % 1000 == 0:
            print(f"  Pretrain epoch {epoch+1}/{n_epochs}: loss={float(loss_val):.4e}")

    # Evaluate the pretraining accuracy
    ln_pred = jax.vmap(lambda x: _mlp_forward(nn_params, x))(X_raw)
    ss_res = float(jnp.sum((ln_y - ln_pred) ** 2))
    ss_tot = float(jnp.sum((ln_y - jnp.mean(ln_y)) ** 2))
    r2_log = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    print(f"  Pretrain done: R²_log = {r2_log:.6f}")

    return nn_params


# ============================================================
# Section 6: Physical-parameter constraints (NN parameters are unconstrained)
# ============================================================

@jax.jit
def apply_constraints_physical(physical):
    """Apply constraints to the physical parameters (NN parameters untouched)."""
    alpha = jnp.clip(physical[0], 0.01, 0.999)
    sigma = jnp.clip(physical[1], 0.01, 0.999)
    z0m = jnp.maximum(physical[2], 1e-6)
    k = jnp.maximum(physical[3], 1e-2)
    C = jnp.maximum(physical[4], jnp.log(1e4))
    return jnp.array([alpha, sigma, z0m, k, C])


# ============================================================
# Section 6: Training steps (multiple optimizers)
# ============================================================
# 4 independent Adam optimizers:
#   - asz: [alpha, sigma, z0m]   @ lr=LR_ASZ
#   - k:   [k]                   @ lr=LR_K
#   - C:   [logC]                @ lr=LR_C
#   - nn:  [nn_params_flat]      @ lr=LR_NN

optimizer_asz = optax.adam(learning_rate=LR_ASZ)
optimizer_k   = optax.adam(learning_rate=LR_K)
optimizer_C   = optax.adam(learning_rate=LR_C)
optimizer_nn  = optax.adam(learning_rate=LR_NN)
t0_optimizer  = optax.adam(learning_rate=T0_LR)


def init_opt_states(all_params):
    """Initialize the 4 optimizer states + the T0 optimizer state (T0 passed separately)."""
    physical = all_params[:5]
    nn_vec = all_params[5:]
    return (
        optimizer_asz.init(physical[0:3]),
        optimizer_k.init(physical[3:4]),
        optimizer_C.init(physical[4:5]),
        optimizer_nn.init(nn_vec),
    )


@jax.jit
def train_step(all_params, opt_s_asz, opt_s_k, opt_s_C, opt_s_nn,
               meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G, T_sfc):
    """
    Single Adam update step — 4 independent optimizers.
    """
    loss_val, grads = jax.value_and_grad(loss_fn)(
        all_params, meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G, T_sfc
    )

    grad_ok = ~jnp.any(jnp.logical_or(jnp.isnan(grads), jnp.isinf(grads)))

    def do_update(_):
        # Split params and grads
        p_asz = all_params[0:3]
        p_k   = all_params[3:4]
        p_C   = all_params[4:5]
        p_nn  = all_params[5:]

        g_asz = grads[0:3]
        g_k   = grads[3:4]
        g_C   = grads[4:5]
        g_nn  = grads[5:]

        # Update each group
        u_asz, ns_asz = optimizer_asz.update(g_asz, opt_s_asz, p_asz)
        u_k,   ns_k   = optimizer_k.update(g_k, opt_s_k, p_k)
        u_C,   ns_C   = optimizer_C.update(g_C, opt_s_C, p_C)
        u_nn,  ns_nn  = optimizer_nn.update(g_nn, opt_s_nn, p_nn)

        new_p_asz = optax.apply_updates(p_asz, u_asz)
        new_p_k   = optax.apply_updates(p_k, u_k)
        new_p_C   = optax.apply_updates(p_C, u_C)
        new_p_nn  = optax.apply_updates(p_nn, u_nn)

        # Apply physical constraints only to physical params
        new_physical = apply_constraints_physical(
            jnp.concatenate([new_p_asz, new_p_k, new_p_C])
        )
        new_all = jnp.concatenate([new_physical, new_p_nn])
        return new_all, ns_asz, ns_k, ns_C, ns_nn

    def skip_update(_):
        return all_params, opt_s_asz, opt_s_k, opt_s_C, opt_s_nn

    new_all, ns_asz, ns_k, ns_C, ns_nn = lax.cond(
        grad_ok, do_update, skip_update, None
    )
    return new_all, ns_asz, ns_k, ns_C, ns_nn, jnp.where(grad_ok, loss_val, jnp.nan)


@jax.jit
def t0_da_step(all_params, spin_up_T0, meteo_input, Train_T,
               Rsu, Rlu, Hs, G, T_sfc, t0_opt_state):
    """T0 data assimilation — take the gradient of loss_fn w.r.t. spin_up_T0."""
    t0_loss, t0_grads = jax.value_and_grad(loss_fn, argnums=3)(
        all_params, meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G, T_sfc
    )
    grad_ok = ~jnp.any(jnp.logical_or(jnp.isnan(t0_grads), jnp.isinf(t0_grads)))

    def do_update(_):
        updates, new_opt_state = t0_optimizer.update(t0_grads, t0_opt_state, spin_up_T0)
        new_T0 = optax.apply_updates(spin_up_T0, updates)
        return new_T0, new_opt_state

    def skip_update(_):
        return spin_up_T0, t0_opt_state

    return lax.cond(grad_ok, do_update, skip_update, None)


# ============================================================
# Section 7: Main experiment workflow
# ============================================================

# ============================================================
# Site-aware Data Loader & Parameter Loader
# ============================================================

def load_site_data(site_name):
    """Load meteorological, soil, and EC data for a given site (mirrors 1.run_experiments.py)."""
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
    """Load pre-estimated parameters for a site (mirrors 1.run_experiments.py)."""
    npy_path = os.path.join(PARAMS_DIR, f"{site_name}.npy")
    params_dict = np.load(npy_path, allow_pickle=True).item()
    return (
        float(params_dict["alpha"]), float(params_dict["sigma"]),
        float(params_dict["z0m"]), float(params_dict["k"]),
        float(params_dict["C"]),
    )


# ============================================================
# Section 7: Main experiment workflow (per-site training)
# ============================================================

def train_one_site(site_name):
    """Run joint NN-c + dLSEB training for a single site."""
    site_out_dir = os.path.join(OUT_DIR, site_name)
    os.makedirs(site_out_dir, exist_ok=True)

    alpha_i, sigma_i, z0m_i, k_i, C_i = load_initial_params(site_name)

    print("=" * 65)
    print(f"  Site: {site_name}")
    print(f"  NN architecture: 2→{NN_HIDDEN_DIM}→{NN_HIDDEN_DIM}→1  |  Epochs: {NUM_EPOCHS}")
    print(f"  α={alpha_i:.4f}, σ={sigma_i:.4f}, z₀ₘ={z0m_i:.2e}, k={k_i:.4f}, C={C_i:.2e}")
    print("=" * 65)

    # ----------------------------------------------------------
    # Step 1: Initialize parameters
    # ----------------------------------------------------------
    physical_init = jnp.array([alpha_i, sigma_i, z0m_i, k_i, jnp.log(C_i)])

    print("\n[Step 1b] Pretraining the NN to approximate the original zh function...")
    nn_params_init = pretrain_nn_zh(jr.PRNGKey(42), n_samples=10000, n_epochs=3000, lr=1e-3)
    nn_vec_init, _ = nn_params_to_vector(nn_params_init)
    n_nn_params = nn_vec_init.shape[0]

    all_params = pack_all_params(physical_init, nn_params_init)
    print(f"  NN params: {n_nn_params}  |  total params: {all_params.shape[0]}")

    global nn_params_template
    nn_params_template = nn_params_init

    # ----------------------------------------------------------
    # Step 2: Load data
    # ----------------------------------------------------------
    print(f"\n[Step 2] Loading {site_name} site observations...")
    data = load_site_data(site_name)
    meteo_input = data["meteo_input"]
    Train_T = data["Train_T"]
    Rsu, Rlu, Hs = data["Rsu"], data["Rlu"], data["Hs"]
    G_obs, T_sfc_obs = data["G"], data["T_sfc"]
    n_steps = meteo_input.shape[1]
    print(f"  Time steps: {n_steps}")

    # ----------------------------------------------------------
    # Step 3: Spin-up
    # ----------------------------------------------------------
    print(f"\n[Step 3] Spin-up ({SPIN_UP_DAYS} rounds)...")
    t0 = time.time()
    spin_up_T0 = spin_up_soil_T_nn(
        nn_params_init, alpha_i, sigma_i, z0m_i, k_i, jnp.log(C_i),
        meteo_input, Train_T, SPIN_UP_DAYS
    )
    print(f"  Spin-up done ({time.time() - t0:.1f}s), T0[:4] = {np.array(spin_up_T0[:4])}")

    # ----------------------------------------------------------
    # Step 4: Initialize optimizers
    # ----------------------------------------------------------
    print("\n[Step 4] Initializing optimizers...")
    opt_s_asz, opt_s_k, opt_s_C, opt_s_nn = init_opt_states(all_params)
    t0_opt_state = t0_optimizer.init(spin_up_T0)

    # ----------------------------------------------------------
    # Step 5: Training loop
    # ----------------------------------------------------------
    print(f"\n[Step 5] Starting joint training ({NUM_EPOCHS} epochs)...")
    loss_history = []
    params_history = []

    last_good = {
        "all_params": all_params,
        "opt_s_asz": opt_s_asz, "opt_s_k": opt_s_k,
        "opt_s_C": opt_s_C, "opt_s_nn": opt_s_nn,
        "spin_up_T0": spin_up_T0, "t0_opt_state": t0_opt_state,
    }

    best_loss = float("inf")
    stale_epochs = 0
    t_train_start = time.time()

    for epoch in range(NUM_EPOCHS):
        all_params, opt_s_asz, opt_s_k, opt_s_C, opt_s_nn, T_loss = train_step(
            all_params, opt_s_asz, opt_s_k, opt_s_C, opt_s_nn,
            meteo_input, Train_T, spin_up_T0, Rsu, Rlu, Hs, G_obs, T_sfc_obs,
        )

        # NaN/Inf detection — restore the last good state
        loss_bad = jnp.logical_or(jnp.isnan(T_loss), jnp.isinf(T_loss))
        if loss_bad:
            T_loss = loss_fn(
                all_params, meteo_input, Train_T, spin_up_T0,
                Rsu, Rlu, Hs, G_obs, T_sfc_obs
            )
            loss_bad = jnp.logical_or(jnp.isnan(T_loss), jnp.isinf(T_loss))
            if loss_bad:
                print(f"\n  [Early Stop] Loss NaN/Inf at epoch {epoch+1}, restoring the last valid state.")
                all_params = last_good["all_params"]
                opt_s_asz = last_good["opt_s_asz"]
                opt_s_k = last_good["opt_s_k"]
                opt_s_C = last_good["opt_s_C"]
                opt_s_nn = last_good["opt_s_nn"]
                spin_up_T0 = last_good["spin_up_T0"]
                t0_opt_state = last_good["t0_opt_state"]
                break

        # T0 data assimilation (every 10 epochs)
        if DO_DA_T0 and epoch % 10 == 0:
            spin_up_T0, t0_opt_state = t0_da_step(
                all_params, spin_up_T0, meteo_input, Train_T,
                Rsu, Rlu, Hs, G_obs, T_sfc_obs, t0_opt_state
            )

        # Record & save last-good
        loss_f = float(T_loss)
        loss_history.append(loss_f)
        params_history.append(all_params)
        last_good = {
            "all_params": all_params,
            "opt_s_asz": opt_s_asz, "opt_s_k": opt_s_k,
            "opt_s_C": opt_s_C, "opt_s_nn": opt_s_nn,
            "spin_up_T0": spin_up_T0, "t0_opt_state": t0_opt_state,
        }

        # Early stop: loss plateau
        if loss_f < best_loss:
            best_loss = loss_f
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= 50:
            print(f"\n  [Early Stop] Loss plateau ({best_loss:.6f}) for 50 epochs at epoch {epoch+1}")
            break

        if epoch % 10 == 0 or epoch == NUM_EPOCHS - 1:
            phys = all_params[:5]
            dt = time.time() - t_train_start
            print(f"  Epoch {epoch:>3d}/{NUM_EPOCHS} | loss={loss_f:.6f} | "
                  f"α={float(phys[0]):.4f} σ={float(phys[1]):.4f} z₀ₘ={float(phys[2]):.2e} "
                  f"k={float(phys[3]):.4f} C={float(jnp.exp(phys[4])):.2e} | "
                  f"{dt:.1f}s")

    train_time = time.time() - t_train_start
    n_actual_epochs = len(loss_history)
    print(f"\n  Training done ({n_actual_epochs} epochs, {train_time:.1f}s)")

    # ----------------------------------------------------------
    # Step 6: Final simulation & comparison
    # ----------------------------------------------------------
    print("\n[Step 6] Final simulation and comparison...")

    # 6a. Run the simulation with the final NN-c parameters
    physical_final, nn_params_final = unpack_all_params(all_params)
    alpha_nn, sigma_nn, z0m_nn, k_nn, C_nn = physical_final
    results_nn = scan_training_periods_nn(
        nn_params_final, alpha_nn, sigma_nn, z0m_nn, k_nn, C_nn,
        meteo_input, spin_up_T0
    )

    # 6b. Run the simulation with the original zh (baseline comparison)
    from model.energy_balance import scan_training_periods as scan_orig
    results_orig = scan_orig(
        alpha_nn, sigma_nn, z0m_nn, k_nn, C_nn,
        meteo_input, spin_up_T0
    )

    # 6c. Quantitative comparison
    print("\n  Comparison (NN-c vs OPT, same physical parameters):")
    print(f"  {'Variable':<10} {'RMSE':>12} {'MAE':>12}")
    print(f"  {'-'*10} {'-'*12} {'-'*12}")

    vars_to_compare = {
        "Rsu": (results_nn[0], results_orig[0]),
        "Rlu": (results_nn[1], results_orig[1]),
        "H":   (results_nn[2], results_orig[2]),
        "G":   (results_nn[3], results_orig[3]),
        "T_sfc": (results_nn[4], results_orig[4]),
    }

    comparison = {}
    for var_name, (nn_arr, orig_arr) in vars_to_compare.items():
        diff = np.array(nn_arr) - np.array(orig_arr)
        mask = ~np.isnan(diff)
        rmse_val = np.sqrt(np.mean(diff[mask] ** 2))
        mae_val = np.mean(np.abs(diff[mask]))
        comparison[var_name] = {"rmse": rmse_val, "mae": mae_val}
        print(f"  {var_name:<10} {rmse_val:>12.4f} {mae_val:>12.4f}")

    # 6d. Print the final parameters
    print(f"\n  Final physical parameters:")
    print(f"    α     = {float(alpha_nn):.6f}  (initial: {alpha_i:.4f})")
    print(f"    σ     = {float(sigma_nn):.6f}  (initial: {sigma_i:.4f})")
    print(f"    z₀ₘ   = {float(z0m_nn):.6e}  (initial: {z0m_i:.2e})")
    print(f"    k     = {float(k_nn):.6f}  (initial: {k_i:.4f})")
    print(f"    C     = {float(jnp.exp(C_nn)):.2e}  (initial: {C_i:.2e})")

    # ----------------------------------------------------------
    # Step 7: Visualization
    # ----------------------------------------------------------
    print("\n[Step 7] Generating comparison figures...")
    _plot_results(
        loss_history, results_nn, results_orig, comparison,
        physical_final, nn_params_final, out_dir=site_out_dir
    )

    # ----------------------------------------------------------
    # Step 8: Save results
    # ----------------------------------------------------------
    print("\n[Step 8] Saving numerical results...")
    params_arr = np.array(jnp.stack(params_history)) if params_history else np.array([])
    np.savez(
        os.path.join(site_out_dir, "joint_training_results.npz"),
        loss_history=np.array(loss_history),
        params_history=params_arr,
        all_params_final=np.array(all_params),
        physical_final=np.array(physical_final),
        **{f"nn_{k}": np.array(v) for k, v in nn_params_final.items()},
        spin_up_T0=np.array(spin_up_T0),
        Rsu_nn=np.array(results_nn[0]),
        Rlu_nn=np.array(results_nn[1]),
        H_nn=np.array(results_nn[2]),
        G_nn=np.array(results_nn[3]),
        T_sfc_nn=np.array(results_nn[4]),
        T_soil_nn=np.array(results_nn[5]),
        Alpha_init=alpha_i, Sigma_init=sigma_i, Z0M_init=z0m_i,
        K_init=k_i, C_init=C_i,
    )

    jnp.save(os.path.join(site_out_dir, "params_hat_values.npy"), params_arr)
    jnp.save(os.path.join(site_out_dir, "T_loss_values.npy"), np.array(loss_history))
    jnp.save(os.path.join(site_out_dir, "EB_result.npy"),
             jnp.array([results_nn[0], results_nn[1], results_nn[2], results_nn[3]]))
    jnp.save(os.path.join(site_out_dir, "T_result.npy"), jnp.array(results_nn[5]))
    print(f"  Results saved to {site_out_dir}/")

    return {
        "loss_history": loss_history, "physical_final": physical_final,
        "nn_params_final": nn_params_final,
    }


# ============================================================
# Section 8: Visualization functions
# ============================================================

def _plot_results(loss_history, results_nn, results_orig, comparison,
                  physical_final, nn_params_final, out_dir=None):
    """Generate a 6-panel comparison figure."""
    if out_dir is None:
        out_dir = OUT_DIR
    time_arr = np.arange(len(results_nn[2]))
    Rsu_nn, Rlu_nn, H_nn, G_nn, T_sfc_nn = (
        np.array(results_nn[i]) for i in range(5)
    )
    Rsu_orig, Rlu_orig, H_orig, G_orig, T_sfc_orig = (
        np.array(results_orig[i]) for i in range(5)
    )

    # zh function comparison curves
    from model.turbulence import zh as orig_zh
    z0m_test = jnp.logspace(-5, -1, 200)
    u_star_test = jnp.array([0.1, 0.5, 1.0])

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # (a) Training loss
    ax = axes[0, 0]
    if len(loss_history) > 0:
        ax.plot(loss_history, alpha=0.5, linewidth=0.3, color="gray")
        if len(loss_history) > 150:
            w = max(len(loss_history) // 50, 1)
            smoothed = np.convolve(loss_history, np.ones(w)/w, mode="valid")
            ax.plot(np.arange(w-1, len(loss_history)), smoothed, "b-", linewidth=1.5)
        ax.set_title(f"(a) Training Loss\nFinal={loss_history[-1]:.6f}")
        ax.set_yscale("log")
    else:
        ax.text(0.5, 0.5, "No training data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(a) Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)

    # (b) zh function comparison
    ax = axes[0, 1]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for i, us in enumerate(u_star_test):
        zh_orig_vals = jax.vmap(lambda z: orig_zh(z, us))(z0m_test)
        zh_nn_vals = jax.vmap(lambda z: nn_zh(nn_params_final, z, us))(z0m_test)
        ax.loglog(np.array(z0m_test), np.array(zh_orig_vals), "-",
                  color=colors[i], linewidth=1.5, label=f"orig (u*={us:.1f})")
        ax.loglog(np.array(z0m_test), np.array(zh_nn_vals), "--",
                  color=colors[i], linewidth=1.5, label=f"NN  (u*={us:.1f})")
    ax.set_xlabel("z0m [m]")
    ax.set_ylabel("z0h [m]")
    ax.set_title("(b) zh Function: Original vs Trained NN")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(True, alpha=0.3)

    # (c) H time series
    ax = axes[0, 2]
    ax.plot(time_arr, H_orig, "b-", alpha=0.7, linewidth=0.6, label="Original zh")
    ax.plot(time_arr, H_nn, "r--", alpha=0.7, linewidth=0.6, label="NN zh")
    ax.set_xlabel("Time step (30-min)")
    ax.set_ylabel("H [W/m²]")
    ax.set_title("(c) Sensible Heat Flux H")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (d) H scatter comparison
    ax = axes[1, 0]
    mask = ~(np.isnan(H_orig) | np.isnan(H_nn))
    ax.scatter(H_orig[mask], H_nn[mask], s=2, alpha=0.4, c="steelblue", edgecolors="none")
    vmin = min(H_orig[mask].min(), H_nn[mask].min())
    vmax = max(H_orig[mask].max(), H_nn[mask].max())
    ax.plot([vmin, vmax], [vmin, vmax], "k--", linewidth=0.8)
    ax.set_xlabel("H (Original zh) [W/m²]")
    ax.set_ylabel("H (NN zh) [W/m²]")
    h_rmse = comparison["H"]["rmse"]
    ax.set_title(f"(d) H Scatter: Original vs NN\nRMSE={h_rmse:.2f} W/m²")
    ax.grid(True, alpha=0.3)

    # (e) T_sfc time series
    ax = axes[1, 1]
    ax.plot(time_arr, T_sfc_orig, "b-", alpha=0.7, linewidth=0.6, label="Original zh")
    ax.plot(time_arr, T_sfc_nn, "r--", alpha=0.7, linewidth=0.6, label="NN zh")
    ax.set_xlabel("Time step (30-min)")
    ax.set_ylabel("T_sfc [K]")
    ax.set_title("(e) Surface Temperature T_sfc")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (f) RMSE per variable
    ax = axes[1, 2]
    var_names = list(comparison.keys())
    rmse_vals = [comparison[v]["rmse"] for v in var_names]
    colors_bar = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    bars = ax.bar(var_names, rmse_vals, color=colors_bar)
    ax.set_ylabel("RMSE")
    ax.set_title("(f) RMSE: NN-c vs OPT")
    ax.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, rmse_vals):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "joint_training_comparison.svg"),
                format="svg", dpi=150)
    plt.close()
    print(f"  Figure saved to {out_dir}/joint_training_comparison.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NN-c + dLSEB Joint Training — 3 Sites (OPT observations)"
    )
    parser.add_argument("--site", type=str, choices=SITES,
                        help=f"Single site: {', '.join(SITES)}. Default: all 3.")
    parser.add_argument("--epochs", type=int, default=None,
                        help=f"Training epochs (default: {NUM_EPOCHS})")
    parser.add_argument("--no-da", action="store_true",
                        help="Disable T0 data assimilation")
    args = parser.parse_args()

    if args.epochs is not None:
        NUM_EPOCHS = args.epochs  # noqa: overwrite module-level
    if args.no_da:
        DO_DA_T0 = False  # noqa: overwrite module-level

    sites = [args.site] if args.site else SITES

    t_total_start = time.time()
    for i, site in enumerate(sites):
        print(f"\n{'~'*60}")
        print(f"  [{i+1}/{len(sites)}]  {site}")
        print(f"{'~'*60}")
        train_one_site(site)

    print(f"\n{'='*60}")
    print(f"  All sites training done.  ({time.time() - t_total_start:.0f}s)")
    print(f"{'='*60}")
