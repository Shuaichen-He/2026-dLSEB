"""
Batch Visualization for Joint Training Experiment — 3 Sites
=============================================================
Style follows Experiments/2.parameter_optimization/2.batch_visualization.py.

For each site, generates:
  1. losses.svg  — loss & parameter evolution
  2. model_output.svg — Obs vs EST vs OPT vs NN-c
  3. zh_contour.svg — contourf comparison
  4. metrics.npy — RMSE & correlation

Usage:
    python batch_visualization.py                  # all 3 sites
    python batch_visualization.py --site Ejin      # single site
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ── Path Setup ────────────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_SCRIPT_DIR)))  # .../paper-2026-lsm-diff-energy
_DLSEB_DIR = os.path.join(_PROJECT_ROOT, "dLSEB")
sys.path.insert(0, _DLSEB_DIR)
sys.path.insert(0, _PROJECT_ROOT)

if "EQX_ON_ERROR" not in os.environ:
    os.environ["EQX_ON_ERROR"] = "nan"

import jax.numpy as jnp
from config import SPIN_UP_DAYS
from model.energy_balance import scan_training_periods, spin_up_soil_T

# ── Directories ───────────────────────────────────────────────────────────────
OUT_DIR = _SCRIPT_DIR
DATA_BASE = os.path.join(_PROJECT_ROOT, "data", "2.data_selection")
PARAMS_DIR = os.path.join(_PROJECT_ROOT, "data", "3.estimate_parameters")
SITES = ["Huazhaizi", "Ejin", "Shenshawo"]

# ── Matplotlib defaults (matching batch_visualization) ────────────────────────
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
    "legend.title_fontsize": 20,
    "savefig.dpi": 300,
})


# =============================================================================
# Data Loaders
# =============================================================================
def load_joint_results(site_name):
    """Load the joint training results from npz for a given site.
    In z0h_training the NN-c results live under 6.NN-c/<site>/."""
    path = os.path.join(OUT_DIR, "6.NN-c", site_name, "joint_training_results.npz")
    d = np.load(path, allow_pickle=True)
    return {
        "loss_history": d["loss_history"],
        "params_history": d["params_history"],
        "physical_final": d["physical_final"],
        "spin_up_T0": d["spin_up_T0"],
        "Rsu_nn": d["Rsu_nn"], "Rlu_nn": d["Rlu_nn"],
        "H_nn": d["H_nn"], "G_nn": d["G_nn"],
        "T_sfc_nn": d["T_sfc_nn"], "T_soil_nn": d["T_soil_nn"],
        "Alpha_init": float(d["Alpha_init"]), "Sigma_init": float(d["Sigma_init"]),
        "Z0M_init": float(d["Z0M_init"]), "K_init": float(d["K_init"]),
        "C_init": float(d["C_init"]),
        "nn_W1": d["nn_W1"], "nn_b1": d["nn_b1"],
        "nn_W2": d["nn_W2"], "nn_b2": d["nn_b2"],
        "nn_W3": d["nn_W3"], "nn_b3": d["nn_b3"],
    }


def load_obs_data(site_name):
    """Load observations for a given site."""
    import pandas as pd
    site_dir = os.path.join(DATA_BASE, site_name)
    data = pd.read_csv(os.path.join(site_dir, "meteo_var.csv"))
    flux = pd.read_csv(os.path.join(site_dir, "ec_var.csv"))
    soil_data = pd.read_csv(os.path.join(site_dir, "soil.csv"))

    Rsu = np.where(data["UR"].astype(float).values > 0,
                   data["UR"].astype(float).values, 0.0)
    Rlu = data["ULR_Cor"].astype(float).values
    Hs = flux["Hs"].astype(float).values
    G6 = -1 * np.array([
        soil_data["Gs_1"].astype(float).values,
        soil_data["Gs_2"].astype(float).values,
        soil_data["Gs_3"].astype(float).values,
    ]).mean(axis=0)

    Train_T = (
        np.array([
            soil_data["Ts_2cm"].astype(float).values,
            soil_data["Ts_4cm"].astype(float).values,
            soil_data["Ts_10cm"].astype(float).values,
            soil_data["Ts_20cm"].astype(float).values,
        ]).T + 273.15
    )
    T_sfc = soil_data["Ts_0cm"].astype(float).values + 273.15

    return {
        "Rsu": Rsu, "Rlu": Rlu, "Hs": Hs, "G6": G6,
        "Train_T": Train_T, "T_sfc": T_sfc,
    }


def run_orig_zh_simulation(physical_params, meteo_input, Train_T, spin_up_T0):
    """Run dLSEB forward simulation with the original zh function."""
    alpha, sigma, z0m, k, logC = physical_params
    Rsu, Rlu, H, G, T_sfc, T_soil = scan_training_periods(
        float(alpha), float(sigma), float(z0m), float(k), float(logC),
        meteo_input, spin_up_T0,
    )
    return {
        "Rsu": np.array(Rsu), "Rlu": np.array(Rlu),
        "H": np.array(H), "G": np.array(G),
        "T_sfc": np.array(T_sfc), "T_soil": np.array(T_soil),
    }


# =============================================================================
# Metrics
# =============================================================================
def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


def compute_metrics(obs, pred_dict, prefix=""):
    """Compute RMSE & correlation for all variables."""
    metrics = {}
    vars_ = [
        ("Rsu", "Rsu", "Rsu"), ("Rlu", "Rlu", "Rlu"),
        ("Hs", "H", "H"), ("G6", "G6", "G6"),
        ("Train_T", "T2cm", "T2cm"), ("Train_T", "T10cm", "T10cm"),
    ]
    for obs_key, pred_key, label in vars_:
        if obs_key == "Train_T":
            o = obs[obs_key][:, 0] if label == "T2cm" else obs[obs_key][:, 2]
        else:
            o = obs[obs_key]
        p = pred_dict[pred_key]
        metrics[f"RMSE_{prefix}{label}"] = rmse(o, p)
        metrics[f"Corr_{prefix}{label}"] = corr(o, p)
    return metrics


# =============================================================================
# Figure 1: Loss & Parameter Evolution
# =============================================================================
def plot_loss_evolution(results, out_dir=None):
    if out_dir is None:
        out_dir = OUT_DIR
    """6-panel figure: loss + 5 physical parameters across epochs."""
    plt.style.use("seaborn-v0_8-white")
    rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial"],
        "font.size": 15, "axes.linewidth": 1.5,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 6, "ytick.major.size": 6,
        "xtick.top": True, "ytick.right": True,
        "legend.frameon": False, "savefig.dpi": 300,
    })

    loss_history = results["loss_history"]
    params_history = results["params_history"]  # (n_epochs, 110)
    alpha_hat = params_history[:, 0]
    sigma_hat = params_history[:, 1]
    z0m_hat = params_history[:, 2]
    k_hat = params_history[:, 3]
    C_hat = np.exp(params_history[:, 4])

    n_epochs = len(loss_history)
    x = np.arange(n_epochs)

    # Initial values (dashed reference lines)
    init_vals = [
        results["Alpha_init"], results["Sigma_init"],
        results["Z0M_init"], results["K_init"], results["C_init"],
    ]
    param_names = ["α_init", "σ_init", "z₀ₘ_init", "k_init", "C_init"]

    data_list = [loss_history, alpha_hat, sigma_hat, z0m_hat, k_hat, C_hat]
    labels = [
        "NN-c Loss",
        r"$\hat{\alpha}$",
        r"$\hat{\sigma}$",
        r"$\hat{z}_{0m}$ (m)",
        r"$\hat{k}$ (W m$^{-1}$ K$^{-1}$)",
        r"$\hat{C}$ (J m$^{-3}$ K$^{-1}$)",
    ]
    nums = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    sci_flags = [False, False, False, True, False, True]

    fig, axes = plt.subplots(3, 2, figsize=(10, 8), dpi=300)
    axes = axes.flatten()

    for i, (data, label, num, sci) in enumerate(
        zip(data_list, labels, nums, sci_flags)
    ):
        ax = axes[i]
        ax.plot(x, data, color="black", linewidth=2)
        # Dashed initial value line (skip loss)
        if i >= 1:
            ax.axhline(y=init_vals[i - 1], color="gray", linestyle="--",
                       linewidth=1, alpha=0.6)
        if sci:
            ax.ticklabel_format(
                style="sci", axis="y", scilimits=(-1, 0), useMathText=True
            )
            ax.yaxis.get_offset_text().set_fontsize(15)
            ax.yaxis.get_offset_text().set_position((-0.15, 0.8))
        ax.set_ylabel(label)
        ax.set_title(num, fontsize=20, pad=10, loc="left")
        ax.set_xlim(0, n_epochs - 1)

    plt.tight_layout()

    svg_dir = out_dir
    os.makedirs(svg_dir, exist_ok=True)

    plt.savefig(os.path.join(svg_dir, "losses.svg"), format="svg", dpi=300)
    print(f"  [✓] losses.svg saved")
    plt.close(fig)


# =============================================================================
# Figure 2: Model Output Time-Series
# =============================================================================
def plot_model_output(obs, nn_data, orig_data, est_data, k_nn, k_orig, k_est, out_dir=None):
    if out_dir is None:
        out_dir = OUT_DIR
    """6-panel time-series: Obs vs EST vs OPT vs NN-c."""
    plt.style.use("seaborn-v0_8-white")
    rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial"],
        "font.size": 15, "axes.linewidth": 1.5,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 8, "ytick.major.size": 8,
        "xtick.top": True, "ytick.right": True,
        "legend.frameon": False, "legend.fontsize": 12,
        "savefig.dpi": 300,
    })

    # G6 at 6cm: k * ΔT / 0.06
    G6_nn   = k_nn  * (nn_data["T_soil"][:, 2]   - nn_data["T_soil"][:, 1])   / 0.06
    G6_orig = k_orig * (orig_data["T_soil"][:, 2] - orig_data["T_soil"][:, 1]) / 0.06
    G6_est  = k_est  * (est_data["T_soil"][:, 2]  - est_data["T_soil"][:, 1])  / 0.06

    color_gray = "dimgray"
    color_est  = "#3256B3AF"  # blue for EST
    color_orig = "#FF4B4BAF"  # red for OPT
    color_nn   = "#7D9D6EAF"  # green for NN-c

    n_points = len(obs["Rsu"])
    x = np.arange(n_points)

    subplot_info = [
        {"obs": obs["Rsu"], "nn": nn_data["Rsu"], "orig": orig_data["Rsu"],
         "est": est_data["Rsu"],
         "title": r"(a) R$_{su}$", "ylabel": r"W m$^{-2}$"},
        {"obs": obs["Rlu"], "nn": nn_data["Rlu"], "orig": orig_data["Rlu"],
         "est": est_data["Rlu"],
         "title": r"(b) R$_{lu}$", "ylabel": r"W m$^{-2}$"},
        {"obs": obs["Hs"], "nn": nn_data["H"], "orig": orig_data["H"],
         "est": est_data["H"],
         "title": r"(c) H", "ylabel": r"W m$^{-2}$"},
        {"obs": obs["G6"], "nn": G6_nn, "orig": G6_orig, "est": G6_est,
         "title": r"(d) G$_{6cm}$", "ylabel": r"W m$^{-2}$"},
        {"obs": obs["Train_T"][:, 0], "nn": nn_data["T_soil"][:, 0],
         "orig": orig_data["T_soil"][:, 0], "est": est_data["T_soil"][:, 0],
         "title": r"(e) $T_{2cm}$", "ylabel": "K"},
        {"obs": obs["Train_T"][:, 2], "nn": nn_data["T_soil"][:, 2],
         "orig": orig_data["T_soil"][:, 2], "est": est_data["T_soil"][:, 2],
         "title": r"(f) $T_{10cm}$", "ylabel": "K"},
    ]

    fig, axes = plt.subplots(3, 2, figsize=(14, 9), dpi=300)
    fig.subplots_adjust(hspace=0.4, wspace=0.4, bottom=0.08)

    for idx, info in enumerate(subplot_info):
        i, j = idx // 2, idx % 2
        ax = axes[i, j]

        ax.plot(x, info["obs"],
                color=color_gray, marker="o", markerfacecolor="none",
                linestyle="None", markersize=3, label="Obs")
        ax.plot(x, info["est"], color=color_est, linewidth=2,
                label="EST")
        ax.plot(x, info["orig"], color=color_orig, linewidth=2,
                label="OPT")
        ax.plot(x, info["nn"], color=color_nn, linewidth=2,
                label="NN-c")

        ax.set_ylabel(info["ylabel"])
        ax.set_title(info["title"], fontsize=20, loc="left", pad=8)

        # Set x-ticks every ~48 points (daily, 48 = 24h × 2)
        n_days = n_points // 48
        tick_positions = np.arange(0, n_days) * 48 + 24
        ax.set_xticks(tick_positions)
        if i == 2:
            ax.set_xticklabels([str(d + 1) for d in range(n_days)],
                               fontsize=10, rotation=30, ha="right")
            ax.set_xlabel("Day")
        else:
            ax.set_xticklabels([""] * n_days)

        ax.relim()
        ax.autoscale_view()
        ax.margins(y=0.12)

    axes[2, 1].legend(loc="lower right", ncol=4, frameon=False)
    plt.tight_layout(pad=1.0, rect=[0, 0, 1, 1])

    svg_dir = out_dir
    os.makedirs(svg_dir, exist_ok=True)

    plt.savefig(os.path.join(svg_dir, "model_output.svg"), format="svg", dpi=300)
    print(f"  [✓] model_output.svg saved")
    plt.close(fig)


# =============================================================================
# Figure 3: zh Contourf — Original vs NN over (z0m, u_star) domain
# =============================================================================
def plot_zh_contourf(results, orig_zh_fn, out_dir=None):
    if out_dir is None:
        out_dir = OUT_DIR
    """2-panel contourf: OPT vs NN-c in (z0m, u_star) space."""
    plt.style.use("seaborn-v0_8-white")
    rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial"],
        "font.size": 14, "axes.linewidth": 1.5,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 6, "ytick.major.size": 6,
        "xtick.top": True, "ytick.right": True,
        "savefig.dpi": 300,
    })

    # Reconstruct NN params from npz
    nn_params = {
        "W1": results["nn_W1"], "b1": results["nn_b1"],
        "W2": results["nn_W2"], "b2": results["nn_b2"],
        "W3": results["nn_W3"], "b3": results["nn_b3"],
    }

    # Import nn_zh from experiment (same folder)
    from experiment_joint_training import nn_zh

    # Domain
    n_z0m, n_us = 100, 100
    z0m_grid = np.logspace(-5, -1, n_z0m)
    u_star_grid = np.linspace(0.01, 2.0, n_us)
    ZZ, UU = np.meshgrid(z0m_grid, u_star_grid)

    # Compute z0h for both
    Z0h_orig = np.zeros_like(ZZ)
    Z0h_nn = np.zeros_like(ZZ)
    for i in range(n_us):
        for j in range(n_z0m):
            Z0h_orig[i, j] = float(orig_zh_fn(ZZ[i, j], UU[i, j]))
            Z0h_nn[i, j] = float(nn_zh(nn_params, ZZ[i, j], UU[i, j]))

    # Common levels (log-spaced for better visualization)
    levels = np.logspace(np.log10(max(Z0h_orig.min(), 1e-6)),
                         np.log10(min(Z0h_orig.max(), 1e-1)), 20)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300)

    titles = [
        r"(a) Original zh  $z_{0h} = z_{0m}\,e^{-0.13\,(u_* z_{0m}/\nu)^{0.45}}$",
        "(b) NN-c  (joint-trained)",
    ]
    data_list = [Z0h_orig, Z0h_nn]

    for ax, data, title in zip(axes, data_list, titles):
        cf = ax.contourf(ZZ, UU, data, levels=levels, cmap="viridis",
                         locator=plt.LogLocator(), extend="both")
        ax.set_xscale("log")
        ax.set_xlabel(r"$z_{0m}$ [m]")
        ax.set_ylabel(r"$u_*$ [m s$^{-1}$]")
        ax.set_title(title, fontsize=13, pad=10)
        # Add a few contour lines for reference
        ax.contour(ZZ, UU, data, levels=levels[::4], colors="white",
                   linewidths=0.3, alpha=0.5)

    # Shared colorbar
    cbar = fig.colorbar(cf, ax=axes, orientation="vertical", pad=0.02,
                        fraction=0.05, aspect=40)
    cbar.set_label(r"$z_{0h}$ [m]")

    fig.tight_layout(pad=0.5)

    svg_dir = out_dir
    os.makedirs(svg_dir, exist_ok=True)

    plt.savefig(os.path.join(svg_dir, "zh_contour.svg"), format="svg", dpi=300)
    print(f"  [✓] zh_contour.svg saved")
    plt.close(fig)


# =============================================================================
# Print Metrics Table
# =============================================================================
def print_metrics_table(metrics, title, prefix):
    """Pretty-print a metrics dictionary."""
    print(f"\n  {title}")
    print(f"  {'Variable':<8s} {'RMSE':>12s}  {'Corr':>8s}")
    print(f"  {'-'*8} {'-'*12}  {'-'*8}")
    for var in ["Rsu", "Rlu", "H", "G6", "T2cm", "T10cm"]:
        rmse_key = f"RMSE_{prefix}{var}"
        corr_key = f"Corr_{prefix}{var}"
        rmse_val = metrics.get(rmse_key, float("nan"))
        corr_val = metrics.get(corr_key, float("nan"))
        print(f"  {var:<8s} {rmse_val:>12.3f}  {corr_val:>8.4f}")


# =============================================================================
# Main
# =============================================================================
def load_site_dlseb_data(site_name):
    """Load dLSEB-format data for simulating with original zh."""
    import pandas as pd
    site_dir = os.path.join(DATA_BASE, site_name)
    data = pd.read_csv(os.path.join(site_dir, "meteo_var.csv"))
    flux = pd.read_csv(os.path.join(site_dir, "ec_var.csv"))
    soil_data = pd.read_csv(os.path.join(site_dir, "soil.csv"))
    air_constant = pd.read_csv(os.path.join(site_dir, "air_constants.csv"))
    rho = air_constant["rho"].astype(float).values
    Rsd = np.where(data["DR"].astype(float).values > 0, data["DR"].astype(float).values, 0.0)
    meteo_input = jnp.array([Rsd, data["DLR_Cor"].astype(float).values,
                              data["Ta_5m"].astype(float).values + 273.15,
                              flux["H2O"].astype(float).values / 1000.0,
                              flux["Wnd"].astype(float).values, rho,
                              data["Press"].astype(float).values])
    Train_T = (jnp.array([soil_data["Ts_2cm"].astype(float).values,
                           soil_data["Ts_4cm"].astype(float).values,
                           soil_data["Ts_10cm"].astype(float).values,
                           soil_data["Ts_20cm"].astype(float).values]).T + 273.15)
    return meteo_input, Train_T


def visualize_one_site(site_name):
    """Run all visualizations for a single site."""
    site_out_dir = os.path.join(OUT_DIR, site_name)
    print(f"\n{'=' * 60}")
    print(f"  Site: {site_name}")
    print(f"{'=' * 60}")

    print("\n[1] Loading experiment results...")
    results = load_joint_results(site_name)
    print(f"  Loss: {results['loss_history'][-1]:.6f} ({len(results['loss_history'])} epochs)")

    obs = load_obs_data(site_name)
    meteo_input, Train_T = load_site_dlseb_data(site_name)

    phys = results["physical_final"]
    alpha_f, sigma_f, z0m_f, k_f, logC_f = [float(x) for x in phys]

    print("[2] Running Original-zh (OPT) & EST simulations...")
    t0_orig = spin_up_soil_T(alpha_f, sigma_f, z0m_f, k_f, logC_f, meteo_input, Train_T, SPIN_UP_DAYS)
    orig_outputs = run_orig_zh_simulation(phys, meteo_input, Train_T, t0_orig)

    ai, si, zi, ki, ci = results["Alpha_init"], results["Sigma_init"], results["Z0M_init"], results["K_init"], results["C_init"]
    phys_est = jnp.array([ai, si, zi, ki, jnp.log(ci)])
    t0_est = spin_up_soil_T(ai, si, zi, ki, jnp.log(ci), meteo_input, Train_T, SPIN_UP_DAYS)
    est_outputs = run_orig_zh_simulation(phys_est, meteo_input, Train_T, t0_est)

    print("[3] Figure 1: Loss & parameter evolution...")
    plot_loss_evolution(results, out_dir=site_out_dir)

    print("[4] Figure 2: Model-output time series...")
    nn_data = {"Rsu": results["Rsu_nn"], "Rlu": results["Rlu_nn"], "H": results["H_nn"],
               "G": results["G_nn"], "T_sfc": results["T_sfc_nn"], "T_soil": results["T_soil_nn"]}
    plot_model_output(obs, nn_data, orig_outputs, est_outputs, k_f, k_f, ki, out_dir=site_out_dir)

    print("[5] Computing metrics...")
    G6_nn = k_f * (results["T_soil_nn"][:, 2] - results["T_soil_nn"][:, 1]) / 0.06
    G6_orig = k_f * (orig_outputs["T_soil"][:, 2] - orig_outputs["T_soil"][:, 1]) / 0.06
    G6_est = ki * (est_outputs["T_soil"][:, 2] - est_outputs["T_soil"][:, 1]) / 0.06
    nn_metrics = compute_metrics(obs, {"Rsu": results["Rsu_nn"], "Rlu": results["Rlu_nn"], "H": results["H_nn"],
                                        "G6": G6_nn, "T2cm": results["T_soil_nn"][:, 0],
                                        "T10cm": results["T_soil_nn"][:, 2]}, prefix="NN_")
    orig_metrics = compute_metrics(obs, {"Rsu": orig_outputs["Rsu"], "Rlu": orig_outputs["Rlu"],
                                          "H": orig_outputs["H"], "G6": G6_orig,
                                          "T2cm": orig_outputs["T_soil"][:, 0],
                                          "T10cm": orig_outputs["T_soil"][:, 2]}, prefix="Orig_")
    est_metrics = compute_metrics(obs, {"Rsu": est_outputs["Rsu"], "Rlu": est_outputs["Rlu"],
                                         "H": est_outputs["H"], "G6": G6_est,
                                         "T2cm": est_outputs["T_soil"][:, 0],
                                         "T10cm": est_outputs["T_soil"][:, 2]}, prefix="EST_")
    print_metrics_table(nn_metrics, "NN-c", "NN_")
    print_metrics_table(orig_metrics, "OPT", "Orig_")
    print_metrics_table(est_metrics, "EST", "EST_")
    np.save(os.path.join(site_out_dir, "metrics.npy"), {**nn_metrics, **orig_metrics, **est_metrics})

    print("[5b] Figure 3: zh contourf...")
    from model.turbulence import zh as orig_zh_fn
    plot_zh_contourf(results, orig_zh_fn, out_dir=site_out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch visualization for NN-c joint training — 3 sites")
    parser.add_argument("--site", type=str, choices=SITES, help=f"Single site: {', '.join(SITES)}")
    args = parser.parse_args()
    sites = [args.site] if args.site else SITES
    for site in sites:
        visualize_one_site(site)
    print(f"\n{'='*60}\n  All site visualizations done.\n{'='*60}")
