"""
Model-Output Comparison Figure (5-way) — z0h_training self-contained copy
=========================================================================
This is the SAME 5-way model-output figure used by `test zoh/4. trainable zh
coeff/plot_model_output.py`, kept here so `z0h_training` does not depend on the
`test zoh` folder after it is deleted.

The figure layout and styling are identical to `test zoh/4`:
    6 panels : (a) Rsu  (b) Rlu  (c) H  (d) G6cm  (e) T2cm  (f) T10cm
    x-axis   : Date (MM-DD, one tick per 48-step day, from final_periods.log)
    G6cm     : k * (T10cm - T4cm) / 0.06   (T_soil indices 1=T4cm, 2=T10cm)

The 5 curves (legend order, COLORS UNCHANGED):
    Obs     : black circles (observation)
    EST     : blue   (initial estimated params + c=0.13, dLSEB forward)
    OPT     : red    (original zh, coefficient fixed at 0.13)
    OPT-c   : yellow (5.OPT-c: trained coefficient c, original zh form)
    NN-c    : green  (6.NN-c: NN replacing zh)

EST and OPT are produced by the standard dLSEB forward simulation (reusing the
helpers in the local batch_visualization.py). OPT-c and NN-c are read from the
LOCAL experiment results (5.OPT-c / 6.NN-c), not from `test zoh`.

Usage:
    python 7_plot_model_output.py            # all 3 sites
    python 7_plot_model_output.py --site Ejin # single site
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from matplotlib import rcParams

# ============================================================
# Path Setup (self-contained: depends only on dLSEB + data, NOT test zoh)
# ============================================================
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_SCRIPT_DIR)))
_DLSEB_DIR = os.path.join(_PROJECT_ROOT, "dLSEB")
sys.path.insert(0, _DLSEB_DIR)
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, _SCRIPT_DIR)  # local batch_visualization.py (dLSEB helpers)

if "EQX_ON_ERROR" not in os.environ:
    os.environ["EQX_ON_ERROR"] = "nan"

import jax.numpy as jnp
from config import SPIN_UP_DAYS

# Reuse the dLSEB forward-simulation helpers (no test_zoh dependency).
from batch_visualization import (
    load_joint_results, load_obs_data, load_site_dlseb_data,
    run_orig_zh_simulation, SITES,
)
from model.energy_balance import spin_up_soil_T

# Local experiment result locations (produced by running the experiments).
_LOC5 = os.path.join(_SCRIPT_DIR, "5.OPT-c")
_LOC6 = os.path.join(_SCRIPT_DIR, "6.NN-c")
OUT_DIR = _SCRIPT_DIR
SITES = SITES

# Colors: EST & NN-c keep the current dusty-blue / sage-green; OPT & OPT-c revert
# to the original (test zoh/4) red & yellow but softened to the same brightness /
# saturation as the current blue-green (consistent transparency & luminance).
colors = {
    "dusty_blue":   (0.42, 0.62, 0.81),   # #6B9ED1  EST    (blue, slightly brighter)
    "sage_green":   (0.40, 0.64, 0.54),   # #66A38A  NN-c   (green, slightly brighter)
    "muted_red":    (0.80, 0.42, 0.42),   # #CC6B6B  OPT    (red, slightly brighter)
    "muted_yellow": (0.90, 0.75, 0.40),   # #E6BF66  OPT-c  (yellow, slightly brighter)
}
color_gray = "dimgray"
color_est  = colors["dusty_blue"]    # EST
color_orig = colors["muted_red"]     # OPT
color_nn   = colors["sage_green"]    # NN-c
color_tune = colors["muted_yellow"]  # OPT-c

rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "font.size": 15,
    "axes.linewidth": 1.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 8,
    "ytick.major.size": 8,
    "xtick.top": True,
    "ytick.right": True,
    "legend.frameon": False,
    "legend.fontsize": 11,
    "savefig.dpi": 300,
})


# ============================================================
# Local experiment results (OPT-c / NN-c) loaders
# ============================================================
def load_opt_c(site_name):
    """OPT-c (5.OPT-c) simulation loaded from local results."""
    path = os.path.join(_LOC5, site_name, "results_tuned_c.npz")
    d = np.load(path)
    return {
        "Rsu": np.array(d["Rsu"]),
        "Rlu": np.array(d["Rlu"]),
        "H": np.array(d["H"]),
        "T_soil": np.array(d["T_soil"]),
        "params_final": np.array(d["params_final"]),
        "c_final": float(d["c_final"]),
    }


def load_site_date_range(site_name):
    """Parse final_periods.log for a site's date range (matches the standard
    model-output figure in 2.parameter_optimization).

    Returns
    -------
    xtick_labels : list of str  — "MM-DD" labels, one per day
    xlabel : str               — e.g. "Date (2024)"
    """
    log_path = os.path.join(_PROJECT_ROOT, "data", "2.data_selection",
                            "final_periods.log")
    try:
        with open(log_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5 and parts[0] == site_name:
                    start_date = datetime.strptime(parts[2], "%Y-%m-%d")
                    end_date = datetime.strptime(parts[3], "%Y-%m-%d")
                    n_days = (end_date - start_date).days + 1
                    dates = [start_date + timedelta(days=i) for i in range(n_days)]
                    xtick_labels = [d.strftime("%m-%d") for d in dates]
                    xlabel = f"Date ({start_date.year})"
                    return xtick_labels, xlabel
    except FileNotFoundError:
        pass
    # fallback
    return [str(i) for i in range(1, 11)], "Date"


# ============================================================
# Figure: 5-way model output time-series (format identical to test zoh/4)
# ============================================================
def plot_model_output_5way(obs, nn_data, orig_data, est_data, tuned_data,
                           k_nn, k_orig, k_est, k_tune, c_tuned,
                           site_name, out_dir=None):
    if out_dir is None:
        out_dir = OUT_DIR

    # Date axis labels (MM-DD) + xlabel "Date (year)", per final_periods.log
    date_labels, date_xlabel = load_site_date_range(site_name)

    # G6cm = k * (T10cm - T4cm) / 0.06  (T_soil indices: 1=T4cm, 2=T10cm)
    G6_nn   = k_nn   * (nn_data["T_soil"][:, 2]   - nn_data["T_soil"][:, 1])   / 0.06
    G6_orig = k_orig * (orig_data["T_soil"][:, 2] - orig_data["T_soil"][:, 1]) / 0.06
    G6_est  = k_est  * (est_data["T_soil"][:, 2]  - est_data["T_soil"][:, 1])  / 0.06
    G6_tune = k_tune * (tuned_data["T_soil"][:, 2] - tuned_data["T_soil"][:, 1]) / 0.06

    subplot_info = [
        {"obs": obs["Rsu"], "nn": nn_data["Rsu"], "orig": orig_data["Rsu"],
         "est": est_data["Rsu"], "tune": tuned_data["Rsu"],
         "title": r"(a) R$_{su}$", "ylabel": r"W m$^{-2}$"},
        {"obs": obs["Rlu"], "nn": nn_data["Rlu"], "orig": orig_data["Rlu"],
         "est": est_data["Rlu"], "tune": tuned_data["Rlu"],
         "title": r"(b) R$_{lu}$", "ylabel": r"W m$^{-2}$"},
        {"obs": obs["Hs"], "nn": nn_data["H"], "orig": orig_data["H"],
         "est": est_data["H"], "tune": tuned_data["H"],
         "title": r"(c) H", "ylabel": r"W m$^{-2}$"},
        {"obs": obs["G6"], "nn": G6_nn, "orig": G6_orig, "est": G6_est, "tune": G6_tune,
         "title": r"(d) G$_{6cm}$", "ylabel": r"W m$^{-2}$"},
        {"obs": obs["Train_T"][:, 0], "nn": nn_data["T_soil"][:, 0],
         "orig": orig_data["T_soil"][:, 0], "est": est_data["T_soil"][:, 0],
         "tune": tuned_data["T_soil"][:, 0],
         "title": r"(e) $T_{2cm}$", "ylabel": "K"},
        {"obs": obs["Train_T"][:, 2], "nn": nn_data["T_soil"][:, 2],
         "orig": orig_data["T_soil"][:, 2], "est": est_data["T_soil"][:, 2],
         "tune": tuned_data["T_soil"][:, 2],
         "title": r"(f) $T_{10cm}$", "ylabel": "K"},
    ]

    n_points = len(obs["Rsu"])
    x = np.arange(n_points)

    fig, axes = plt.subplots(3, 2, figsize=(15, 9), dpi=300)
    fig.subplots_adjust(hspace=0.4, wspace=0.4, bottom=0.08)

    for idx, info in enumerate(subplot_info):
        i, j = idx // 2, idx % 2
        ax = axes[i, j]

        # Legend order: Obs, EST, OPT, OPT-c, NN-c  (colors unchanged)
        ax.plot(x, info["obs"],
                color="black", marker="o", markerfacecolor="none",
                linestyle="None", markersize=5, markeredgewidth=1.1, alpha=0.65, label="Obs")
        ax.plot(x, info["est"], color=color_est, linewidth=2.0, alpha=0.72, label="EST")
        ax.plot(x, info["orig"], color=color_orig, linewidth=2.0, alpha=0.72, label="OPT")
        ax.plot(x, info["tune"], color=color_tune, linewidth=2.4, alpha=0.8, label="OPT-c")
        ax.plot(x, info["nn"], color=color_nn, linewidth=2.0, alpha=0.72, label="NN-c")

        ax.set_ylabel(info["ylabel"])
        ax.set_title(info["title"], fontsize=18, loc="left", pad=8)  # subplot title (required)
        ax.grid(False)  # no grid

        n_days = n_points // 48
        tick_positions = np.arange(0, n_days) * 48 + 24
        ax.set_xticks(tick_positions)
        if i == 2:
            ax.set_xticklabels(date_labels[:n_days],
                               fontsize=10, rotation=30, ha="right")
            ax.set_xlabel(date_xlabel)
        else:
            ax.set_xticklabels([""] * n_days)

        ax.relim(); ax.autoscale_view(); ax.margins(y=0.12)

    # Legend in panel (f): Obs, EST, OPT, OPT-c, NN-c (5 columns)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    ymin, ymax = axes[2, 1].get_ylim()
    axes[2, 1].set_ylim(ymin - 0.18 * (ymax - ymin), ymax)
    axes[2, 1].legend(handles, labels, loc="lower center", ncol=5,
                      frameon=False, fontsize=9)
    plt.tight_layout(pad=1.0)

    plt.savefig(os.path.join(out_dir, f"model_output_{site_name}.svg"), dpi=300)
    plt.close()
    print(f"  [OK] model_output_{site_name}.svg saved (OPT-c c={c_tuned:.3f})")


# ============================================================
# Main
# ============================================================
def visualize_one_site(site_name):
    print(f"\n{'=' * 60}\n  Site: {site_name}\n{'=' * 60}")
    site_out_dir = OUT_DIR  # figures go to the z0h_training root

    # 1) nn-c (6.NN-c) results + physical params
    results = load_joint_results(site_name)
    obs = load_obs_data(site_name)
    meteo_input, Train_T = load_site_dlseb_data(site_name)

    phys = results["physical_final"]
    alpha_f, sigma_f, z0m_f, k_f, logC_f = [float(x) for x in phys]
    ai, si, zi, ki, ci = (results["Alpha_init"], results["Sigma_init"],
                          results["Z0M_init"], results["K_init"], results["C_init"])

    # 2) EST & OPT (original zh, c=0.13) simulations via dLSEB standard forward
    t0_orig = spin_up_soil_T(alpha_f, sigma_f, z0m_f, k_f, logC_f,
                             meteo_input, Train_T, SPIN_UP_DAYS)
    orig_outputs = run_orig_zh_simulation(phys, meteo_input, Train_T, t0_orig)

    phys_est = jnp.array([ai, si, zi, ki, jnp.log(ci)])
    t0_est = spin_up_soil_T(ai, si, zi, ki, jnp.log(ci),
                            meteo_input, Train_T, SPIN_UP_DAYS)
    est_outputs = run_orig_zh_simulation(phys_est, meteo_input, Train_T, t0_est)

    nn_data = {"Rsu": results["Rsu_nn"], "Rlu": results["Rlu_nn"], "H": results["H_nn"],
               "T_soil": results["T_soil_nn"]}

    # 3) OPT-c (5.OPT-c / Tuned-c) results (local npz)
    tuned = load_opt_c(site_name)
    tuned_data = {"Rsu": tuned["Rsu"], "Rlu": tuned["Rlu"], "H": tuned["H"],
                  "T_soil": tuned["T_soil"]}
    k_tune = float(tuned["params_final"][3])

    # 4) Plot (with site-specific filename)
    plot_model_output_5way(
        obs, nn_data, orig_outputs, est_outputs, tuned_data,
        k_nn=k_f, k_orig=k_f, k_est=ki, k_tune=k_tune,
        c_tuned=tuned["c_final"], site_name=site_name, out_dir=site_out_dir,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="5-way model output figure (Obs/EST/OPT/OPT-c/NN-c)")
    parser.add_argument("--site", type=str, choices=SITES, help=f"Single site: {', '.join(SITES)}")
    args = parser.parse_args()
    sites = [args.site] if args.site else SITES
    for site in sites:
        visualize_one_site(site)
    print(f"\n{'=' * 60}\n  Done!  model_output_<site>.svg saved to z0h_training/\n{'=' * 60}")
