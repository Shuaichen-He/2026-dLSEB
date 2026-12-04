"""
z0h_training — Summary visualization for the z0h (roughness length for heat) tests
====================================================================================

This folder collects the z0h experiments into one summary and links them back to
the prior `test zoh` experiments:

    * 5.OPT-c  -> reuses the `test zoh/4. trainable zh coeff` design:
                  make the coefficient `c` in the original zh formula a trainable
                  physical parameter and optimize it end-to-end with the other
                  physical parameters (no NN).
    * 6.NN-c   -> reuses the `test zoh/2.OPT train 3 site` design:
                  replace zh with a neural network (2->8->8->1 MLP) and train the
                  mapping jointly with the physical parameters.

Both designs are now shipped as self-contained copies inside this folder, so the
experiments can be re-run and the summary can be rebuilt WITHOUT any file from
`test zoh/`.

The summary below reads the LOCAL results produced by those two experiments
(`z0h_training/5.OPT-c/` and `z0h_training/6.NN-c/`) and produces the figures:

    (a) model_output_<site>.svg (3 sites, one file each): model outputs, generated
        by the dedicated script `7_plot_model_output.py`. It follows EXACTLY the
        `test zoh/4` model-output style — 5 curves Obs / EST / OPT / OPT-c / NN-c,
        6 panels (a) Rsu (b) Rlu (c) H (d) G6cm (e) T2cm (f) T10cm, Day x-axis.
    (b) zh_contour_summary.svg : 3x3 zh(u*, z0m) filled contours
                                  rows (top->bottom) = OPT / OPT-c / NN-c,
                                  cols = the 3 sites; global shared color scale.
    (c) zh_ustar_summary.svg   : 1x3 z0h(u*) curves for the 3 sites, colored
                                  EST / OPT / OPT-c / NN-c, with training-range band.

This script (8_plot_summary.py) only builds (b) and (c). Figure (a) is built by
`7_plot_model_output.py` (it needs the standard dLSEB forward simulation for EST/OPT).
No dLSEB code is modified.

Usage:
    python 8_plot_summary.py            # build all three figures
    python 8_plot_summary.py --only a   # only the model-output figure, etc.
                            (choices: a, b, c, or combinations like "a c")
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
import matplotlib.colors as mcolors

# ============================================================
# Path setup
# ============================================================
_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS)))          # project root
_DATA_SEL = os.path.join(_ROOT, "data", "2.data_selection")
_PARAMS = os.path.join(_ROOT, "data", "3.estimate_parameters")

# Local experiment result locations (self-contained; no dependency on test_zoh).
# These are produced by running 5.OPT-c/run_opt_c.py and 6.NN-c/run_nn_c.py.
_LOC5 = os.path.join(_THIS, "5.OPT-c")                    # OPT + opt-c
_LOC6 = os.path.join(_THIS, "6.NN-c")                     # nn-c
_NPY3 = os.path.join(_THIS, "npy_cache")                  # cached u* ranges

OUT_DIR = _THIS
SITES = ["Huazhaizi", "Ejin", "Shenshawo"]
NU = 1.5e-5  # kinematic viscosity [m^2/s]

# Colors (consistent with `test zoh/4` and its model-output figure)
colors = {
    "dusty_blue":   (0.42, 0.62, 0.81),   # #6B9ED1  EST    (blue, slightly brighter)
    "sage_green":   (0.40, 0.64, 0.54),   # #66A38A  NN-c   (green, slightly brighter)
    "muted_red":    (0.80, 0.42, 0.42),   # #CC6B6B  OPT    (red, slightly brighter)
    "muted_yellow": (0.90, 0.75, 0.40),   # #E6BF66  OPT-c  (yellow, slightly brighter)
}
COLOR_EST = colors["dusty_blue"]    # EST (initial estimated params)  — dusty blue (current)
COLOR_OPT = colors["muted_red"]     # OPT (c=0.13)                     — softened red
COLOR_OPTC = colors["muted_yellow"]  # OPT-c                           — softened yellow
COLOR_NN = colors["sage_green"]    # NN-c                            — sage green (current)
COLOR_OBS = "black"                # observations

rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "font.size": 16,
    "axes.linewidth": 1.5,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "axes.titlepad": 6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "xtick.top": True,
    "ytick.right": True,
    "legend.frameon": False,
    "legend.fontsize": 12,
    "savefig.dpi": 300,
})


# ============================================================
# zh formulas (numpy, self-contained)
# ============================================================
def zh_c(z0m, u_star, c):
    """Original zh shape with coefficient c (negative sign kept):
       z0h = z0m * exp(-c * (u_* * z0m / nu)^0.45)."""
    z0m = np.asarray(z0m, dtype=float)
    u_star = np.asarray(u_star, dtype=float)
    return z0m * np.exp(-c * (u_star * z0m / NU) ** 0.45)


def nn_zh(nn_params, z0m, u_star):
    """Neural-network zh (log space): inputs [ln(z0m), u_*] -> exp -> z0h."""
    x = np.array([np.log(np.maximum(z0m, 1e-12)), u_star], dtype=float)
    h = np.tanh(x @ nn_params["W1"] + nn_params["b1"])
    h = np.tanh(h @ nn_params["W2"] + nn_params["b2"])
    log_z0h = (h @ nn_params["W3"] + nn_params["b3"]).squeeze()
    log_z0h = np.clip(log_z0h, -50.0, 10.0)
    return np.exp(log_z0h)


def load_nn_params(src_dir):
    """src_dir is the SITE directory that already contains joint_training_results.npz."""
    d = np.load(os.path.join(src_dir, "joint_training_results.npz"))
    return {
        "W1": np.array(d["nn_W1"]), "b1": np.array(d["nn_b1"]),
        "W2": np.array(d["nn_W2"]), "b2": np.array(d["nn_b2"]),
        "W3": np.array(d["nn_W3"]), "b3": np.array(d["nn_b3"]),
    }


# ============================================================
# Data loaders (no dLSEB import — pure pandas/numpy)
# ============================================================
def load_initial_params(site):
    d = np.load(os.path.join(_PARAMS, f"{site}.npy"), allow_pickle=True).item()
    return (float(d["alpha"]), float(d["sigma"]), float(d["z0m"]),
            float(d["k"]), float(d["C"]))


def load_obs(site):
    sb = os.path.join(_DATA_SEL, site)
    data = pd.read_csv(os.path.join(sb, "meteo_var.csv"))
    soil = pd.read_csv(os.path.join(sb, "soil.csv"))
    flux = pd.read_csv(os.path.join(sb, "ec_var.csv"))
    Rsu = np.where(data["DR"].astype(float).values > 0,
                   data["UR"].astype(float).values, 0.0)
    Rlu = data["ULR_Cor"].astype(float).values
    H = flux["Hs"].astype(float).values
    G = -1.0 * np.array([soil["Gs_1"].astype(float).values,
                         soil["Gs_2"].astype(float).values,
                         soil["Gs_3"].astype(float).values]).mean(axis=0)
    T_sfc = np.array(soil["Ts_0cm"].astype(float).values) + 273.15
    T2cm = np.array(soil["Ts_2cm"].astype(float).values) + 273.15
    T10cm = np.array(soil["Ts_10cm"].astype(float).values) + 273.15
    return {"Rsu": np.asarray(Rsu, float),
            "Rlu": np.asarray(Rlu, float),
            "H": np.asarray(H, float),
            "G": np.asarray(G, float),
            "T_sfc": np.asarray(T_sfc, float),
            "T2cm": np.asarray(T2cm, float),
            "T10cm": np.asarray(T10cm, float)}


def _first_existing(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"None of these exist: {paths}")


def load_results(site):
    """Load OPT, OPT-c and NN-c simulated outputs plus the parameters needed
    for the zh relationships.
    Reads from the LOCAL experiment folders (5.OPT-c / 6.NN-c) produced by
    running run_opt_c.py and run_nn_c.py. No dependency on `test zoh`."""
    opt_p = os.path.join(_LOC5, site, "results_original_c.npz")
    tune_p = os.path.join(_LOC5, site, "results_tuned_c.npz")
    nn_p = os.path.join(_LOC6, site, "joint_training_results.npz")
    for p in (opt_p, tune_p, nn_p):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Missing result file: {p}\n"
                f"Run `5.OPT-c/run_opt_c.py` and `6.NN-c/run_nn_c.py` first.")
    print(f"  [{site}] reading:")
    print(f"    OPT    <- {opt_p}")
    print(f"    opt-c  <- {tune_p}")
    print(f"    nn-c   <- {nn_p}")

    ro = np.load(opt_p)
    rt = np.load(tune_p)
    rn = np.load(nn_p)

    opt = {"Rsu": np.array(ro["Rsu"]), "Rlu": np.array(ro["Rlu"]),
           "H": np.array(ro["H"]), "G": np.array(ro["G"]),
           "T_sfc": np.array(ro["T_sfc"]),
           "T_soil": np.array(ro["T_soil"]),
           "T2cm": np.array(ro["T_soil"])[:, 0],
           "T10cm": np.array(ro["T_soil"])[:, 2],
           "z0m": float(ro["params_final"][2])}
    optc = {"Rsu": np.array(rt["Rsu"]), "Rlu": np.array(rt["Rlu"]),
            "H": np.array(rt["H"]), "G": np.array(rt["G"]),
            "T_sfc": np.array(rt["T_sfc"]),
            "T_soil": np.array(rt["T_soil"]),
            "T2cm": np.array(rt["T_soil"])[:, 0],
            "T10cm": np.array(rt["T_soil"])[:, 2],
            "z0m": float(rt["params_final"][2]),
            "c": float(rt["c_final"])}
    nnc = {"Rsu": np.array(rn["Rsu_nn"]), "Rlu": np.array(rn["Rlu_nn"]),
           "H": np.array(rn["H_nn"]), "G": np.array(rn["G_nn"]),
           "T_sfc": np.array(rn["T_sfc_nn"]),
           "T_soil": np.array(rn["T_soil_nn"]),
           "T2cm": np.array(rn["T_soil_nn"])[:, 0],
           "T10cm": np.array(rn["T_soil_nn"])[:, 2],
           "z0m": float(rn["physical_final"][2])}
    _, _, z0m_init, _, _ = load_initial_params(site)
    return {"opt": opt, "optc": optc, "nnc": nnc, "z0m_init": z0m_init}


def ustar_range(site):
    """Return [min, max, median, p5, p95] of the model u* for a site
    (cached from `test zoh/3`)."""
    d = np.load(os.path.join(_NPY3, f"{site}_curves.npz"))
    ur = np.array(d["ustar_range"], dtype=float)
    return {"min": float(ur[0]), "max": float(ur[1]),
            "median": float(ur[2]), "p5": float(ur[3]), "p95": float(ur[4])}


# ============================================================
# Figure (a): 3 sites' model outputs (Obs / EST / OPT / OPT-c / NN-c)
# ------------------------------------------------------------
# NOTE: Figure (a) follows EXACTLY the `test zoh/4` model-output style
# (5-way: Obs/EST/OPT/OPT-c/NN-c, 6 panels a-f, Day x-axis, G6cm).
# It is generated by `7_plot_model_output.py` (run separately), NOT here,
# to keep this summary script focused on the zh-relationship figures (b,c).
# ============================================================


# ============================================================
# Shared (u*, z0m) grid for the contour + curve figures
# ============================================================
def global_contour_grid(all_data):
    """One (u*, z0m) grid shared by all sites / all configs, built from the
    widest ranges across sites (u* from cache, z0m from init + 3 configs)."""
    us_low, us_high, zvals = [], [], []
    for s in SITES:
        ur = ustar_range(s)
        # Floor low enough to keep every site's p5 (left dashed training-range
        # line) inside the plotted domain; 1e-4 covers the smallest site p5.
        us_low.append(max(ur["min"] * 0.5, 1e-4))
        us_high.append(ur["max"] * 2.0)
        d = all_data[s]
        zvals += [d["z0m_init"], d["opt"]["z0m"], d["optc"]["z0m"], d["nnc"]["z0m"]]
    g_us_min, g_us_max = min(us_low), max(us_high)
    g_zlo = max(min(zvals) / 5.0, 1e-5)
    g_zhi = min(max(zvals) * 5.0, 1.0)
    ug = np.logspace(np.log10(g_us_min), np.log10(g_us_max), 220)
    zg = np.logspace(np.log10(g_zlo), np.log10(g_zhi), 220)
    return ug, zg


def global_ustar_grid():
    """One u* grid shared by all sites for the z0h(u*) curves."""
    lo_g, hi_g = 1e9, 1e-9
    for s in SITES:
        ur = ustar_range(s)
        lo_g = min(lo_g, ur["p5"], ur["min"])
        hi_g = max(hi_g, ur["p95"], ur["max"])
    lo = max(lo_g * 0.25, 1e-4)
    hi = hi_g * 4.0
    return np.logspace(np.log10(lo), np.log10(hi), 220)


# ============================================================
# Training-range overlay (thin-line box, shared standard)
# ============================================================
def overlay_training_range(ax, us_p5, us_p95, z0m_lo, z0m_hi, us_med, z0m_final):
    ax.axvline(us_p5, color="black", linestyle="--", linewidth=1.3, alpha=0.8,
               zorder=5, label="u* training range")
    ax.axvline(us_p95, color="black", linestyle="--", linewidth=1.3, alpha=0.8,
               zorder=5)
    ax.axhline(z0m_lo, color="black", linestyle=":", linewidth=1.3, alpha=0.8,
               zorder=5, label="z0m: initial / optimized")
    ax.axhline(z0m_hi, color="black", linestyle=":", linewidth=1.3, alpha=0.8,
               zorder=5)
    ax.axvline(us_med, color="black", linestyle="-", linewidth=0.9, alpha=0.7,
               zorder=6, label="median $u_*$")
    ax.plot(us_med, z0m_final, "k*", markersize=12, markeredgecolor="white",
            zorder=7, label="operating point")


# ============================================================
# Figure (b): 3x3 zh(u*, z0m) filled contours
# ============================================================
def plot_contour_summary(all_data, out_dir=None):
    if out_dir is None:
        out_dir = OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    ug, zg = global_contour_grid(all_data)
    U, Z = np.meshgrid(ug, zg)

    # pre-compute all 9 panels
    panels = {}  # (row, site) -> zh 2D array
    for i, site in enumerate(SITES):
        d = all_data[site]
        # row 0: OPT (c=0.13)
        panels[(0, site)] = zh_c(Z, U, 0.13)
        # row 1: OPT-c
        panels[(1, site)] = zh_c(Z, U, d["optc"]["c"])
        # row 2: nn-c (NN)
        nn_p = load_nn_params(os.path.join(_LOC6, site))
        panels[(2, site)] = _zh_grid_nn(nn_p, ug, zg)

    gmin = min(panels[k].min() for k in panels)
    gmax = max(panels[k].max() for k in panels)
    # Floor the minimum for visualization: NN-c can produce numerically tiny
    # values outside the training range, which would otherwise collapse the
    # global color scale and hide structure in the other panels.
    gmin = max(gmin, 1e-12)
    levels = np.logspace(np.log10(gmin), np.log10(gmax), 26)
    norm = mcolors.LogNorm(vmin=gmin, vmax=gmax)

    # Subfigure letters (a)..(i) live in each panel TITLE (left-aligned).
    panel_letters = [chr(ord("a") + k) for k in range(9)]
    method_names = ["OPT", "OPT-c", "NN-c"]
    # Smaller panels; ONE shared axis-label set (supxlabel / supylabel).
    fig, axes = plt.subplots(3, 3, figsize=(15, 11.5), dpi=300,
                             constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.04, h_pad=0.10,
                                    wspace=0.05, hspace=0.08)
    for j, site in enumerate(SITES):
        ur = ustar_range(site)
        d = all_data[site]
        row_z0m = [d["opt"]["z0m"], d["optc"]["z0m"], d["nnc"]["z0m"]]
        for row in range(3):
            ax = axes[row, j]
            zh = panels[(row, site)]
            cf = ax.contourf(U, Z, zh, levels=levels, norm=norm,
                             cmap="gray", extend="both")
            overlay_training_range(ax, ur["p5"], ur["p95"],
                                    d["z0m_init"], row_z0m[row],
                                    ur["median"], row_z0m[row])
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlim(ug.min(), ug.max()); ax.set_ylim(zg.min(), zg.max())
            # Panel title = subfigure letter + experiment + parameter values (one line).
            letter = panel_letters[row * 3 + j]
            method = method_names[row]
            if row == 2:
                line1 = f"({letter})  {method} {site}"
                line2 = f"$z_{{0m}}$={row_z0m[row]:.2e}"
            else:
                cval = 0.13 if row == 0 else d["optc"]["c"]
                line1 = f"({letter})  {method} {site}"
                line2 = f"c={cval:.3f},  $z_{{0m}}$={row_z0m[row]:.2e}"
            # Two-line title: line 1 left-aligned (upper row),
            # line 2 right-aligned (lower row).
            ax.text(0.0, 1.115, line1, transform=ax.transAxes, ha="left",
                    va="bottom", fontsize=18)
            ax.text(1.0, 1.020, line2, transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=18)

    # ONE shared axis label for the whole grid (u* horizontal, z0m vertical;
    # the contour VALUES are z0h — labelled on the colorbar below).
    fig.supxlabel(r"$u_*$ [m s$^{-1}$]", fontsize=18)
    fig.supylabel(r"$z_{0m}$ [m]", fontsize=18)

    # Shared colorbar: thin and short (~70% length).
    cbar = fig.colorbar(cf, ax=axes.ravel().tolist(), shrink=0.70,
                        aspect=30, pad=0.02)
    cbar.set_label(r"$z_{0h}$ [m]", fontsize=16)
    from matplotlib.ticker import LogLocator
    cbar.ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=15))
    cbar.ax.yaxis.set_minor_locator(LogLocator(base=10.0,
                                                subs=np.arange(2, 10) * 0.1,
                                                numticks=15))
    cbar.ax.tick_params(which="major", labelsize=14, length=6)
    cbar.ax.tick_params(which="minor", length=3)

    # single legend (training-range elements) in the top-left panel
    axes[0, 0].legend(loc="lower left", fontsize=13, framealpha=0.9)
    fig.savefig(os.path.join(out_dir, "zh_contour_summary.svg"), dpi=300)
    plt.close()
    print(f"  [OK] zh_contour_summary.svg saved (3x3: rows OPT/opt-c/nn-c, "
          f"cols sites; global color scale)")


def _zh_grid_nn(nn_params, ug, zg):
    U, Z = np.meshgrid(ug, zg)
    f = np.vectorize(lambda z, u: nn_zh(nn_params, z, u))
    out = f(Z.ravel(), U.ravel())
    return np.array(out).reshape(Z.shape)


# ============================================================
# Figure (c): 1x3 z0h(u*) curves (est / opt / opt-c / nn-c)
# ============================================================
def plot_ustar_summary(all_data, out_dir=None):
    if out_dir is None:
        out_dir = OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    ug = global_ustar_grid()

    curves = {}
    for site in SITES:
        d = all_data[site]
        z0m_i = d["z0m_init"]
        zh_est = zh_c(z0m_i, ug, 0.13)
        zh_opt = zh_c(d["opt"]["z0m"], ug, 0.13)
        zh_optc = zh_c(d["optc"]["z0m"], ug, d["optc"]["c"])
        nn_p = load_nn_params(os.path.join(_LOC6, site))
        zh_nnc = np.array([nn_zh(nn_p, d["nnc"]["z0m"], u) for u in ug])
        curves[site] = {"est": zh_est, "opt": zh_opt, "optc": zh_optc, "nnc": zh_nnc}

    # shared axes
    all_zh = np.concatenate([curves[s][k]
                             for s in SITES for k in ("est", "opt", "optc", "nnc")])
    xlim = (ug.min(), ug.max())
    ylim = (all_zh.min() * 0.8, all_zh.max() * 1.25)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), dpi=300,
                             constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.04, h_pad=0.10,
                                    wspace=0.12, hspace=0.08)
    panel_letters = ["a", "b", "c"]
    for j, site in enumerate(SITES):
        ax = axes[j]
        crv = curves[site]
        ur = ustar_range(site)
        ax.loglog(ug, crv["est"], "-", color=COLOR_EST, linewidth=2.4, alpha=0.8, label="EST")
        ax.loglog(ug, crv["opt"], "--", color=COLOR_OPT, linewidth=2.4, alpha=0.8, label="OPT")
        ax.loglog(ug, crv["optc"], "-", color=COLOR_OPTC, linewidth=2.4, alpha=0.85,
                  label="OPT-c")
        ax.loglog(ug, crv["nnc"], "-", color=COLOR_NN, linewidth=2.4, alpha=0.8, label="NN-c")
        # training range
        ax.axvspan(ur["p5"], ur["p95"], color="gray", alpha=0.15, zorder=1)
        ax.axvline(ur["p5"], color="black", linestyle="--", linewidth=1.3, alpha=0.8,
                   zorder=5, label="u* training range")
        ax.axvline(ur["p95"], color="black", linestyle="--", linewidth=1.3, alpha=0.8,
                   zorder=5)
        ax.axvline(ur["median"], color="black", linestyle="-", linewidth=0.8,
                   alpha=0.55, zorder=6)
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        # (a)/(b)/(c) in the title (left-aligned), parentheses back
        ax.set_title(f"({panel_letters[j]}) {site}", loc="left", fontsize=18)
        if j == 0:
            # single legend in panel (a), lower-left
            ax.legend(loc="lower left", fontsize=13, framealpha=0.9)

    # ONE shared axis label for the whole row (u* horizontal, z0h vertical).
    fig.supxlabel(r"$u_*$ [m s$^{-1}$]", fontsize=18)
    fig.supylabel(r"$z_{0h}$ [m]", fontsize=18)

    fig.savefig(os.path.join(out_dir, "zh_ustar_summary.svg"), dpi=300,
                bbox_inches="tight")
    plt.close()
    print(f"  [OK] zh_ustar_summary.svg saved (1x3: EST/OPT/OPT-c/NN-c colors)")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="z0h_training summary figures")
    parser.add_argument("--only", type=str, default="b c",
                        help="Which figures to build: any of 'a b c'. "
                             "Note: 'a' (model outputs) is generated by the "
                             "separate script 7_plot_model_output.py; 'b' and 'c' "
                             "are the zh-relationship figures (default: 'b c').")
    args = parser.parse_args()
    wanted = set(args.only.lower().split())

    print("=" * 60)
    print("  z0h_training summary")
    print("=" * 60)

    if "a" in wanted:
        # Figure (a) reuses the exact `test zoh/4` model-output style
        # (Obs/EST/OPT/OPT-c/NN-c, 6 panels, Day x-axis). Delegated to the
        # dedicated script so this summary stays focused on zh relationships.
        print("\n[Figure a] model outputs -> running 7_plot_model_output.py ...")
        import subprocess
        script = os.path.join(_THIS, "7_plot_model_output.py")
        subprocess.run([sys.executable, script], check=True)

    if "b" in wanted or "c" in wanted:
        all_data = {}
        for site in SITES:
            all_data[site] = {"obs": load_obs(site), **load_results(site)}
        if "b" in wanted:
            print("\n[Figure b] zh(u*, z0m) contour 3x3 ...")
            plot_contour_summary(all_data)
        if "c" in wanted:
            print("\n[Figure c] z0h(u*) curves 1x3 ...")
            plot_ustar_summary(all_data)

    print(f"\n{'=' * 60}\n  Done. Figures saved to {OUT_DIR}/\n{'=' * 60}")


if __name__ == "__main__":
    main()
