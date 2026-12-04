"""
Visualisation & comparison: OPT baseline vs OPT with std-normalised loss
========================================================================
Reuses the exact plotting helpers of
2.parameter_optimization/2.batch_visualization.py so the figures
(layout, fonts, colours, date axis, formats) match the original experiment.

Outputs
-------
OPT_std/{site}/losses.svg          same 6-panel loss figure
OPT_std/{site}/model_output.svg    same 6-panel EB time series
OPT_std/{site}/metrics_OPT.npy                   same RMSE/Corr metrics
compare/{site}/compare_model_output.svg    6-panel Obs/EST/OPT/OPT-std
compare/rmse_compare.svg           RMSE bars, OPT vs OPT-std
compare/corr_compare.svg           Corr bars, OPT vs OPT-std
compare/T_depth_rmse.svg           RMSE at 2/4/10/20 cm
compare/comparison.log                           full metric table + deltas

Usage: python "2.compare_std_all.py" [--site Huazhaizi]
"""

import os
import sys
import argparse
import importlib.util

import numpy as np
from matplotlib import rcParams
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.normpath(os.path.join(
    SCRIPT_DIR, "..", "..", "2.parameter_optimization"))
BASELINE_DIR = os.path.join(BASE_DIR, "4.OPT")
STD_DIR = os.path.join(SCRIPT_DIR, "OPT_std")
COMPARE_DIR = os.path.join(SCRIPT_DIR, "compare")

# Import the baseline visualisation module by path (its name starts with a digit).
_spec = importlib.util.spec_from_file_location(
    "baseline_viz", os.path.join(BASE_DIR, "2.batch_visualization.py"))
viz = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(viz)

SITES = viz.SITES
VARS = ["Rsu", "Rlu", "H", "G6", "T2cm", "T10cm"]
T_DEPTHS = ["T2cm", "T4cm", "T10cm", "T20cm"]
LOG_VARS = ["Rsu", "Rlu", "H", "G6"] + T_DEPTHS
METHODS = ["OPT", "OPT-std"]
SITE_COLORS = ["#1A1A1A", "#7A7A7A", "#CCCCCC"]
COLOR_BASE = "#FF4B4BAF"   # original OPT red
COLOR_STD = "#009E73"      # new std-normalised OPT green
COLOR_EST = "#3256B3AF"    # original EST blue

RMSE_YLABELS = [
    r"RMSE($R_{su}$, $\hat{R}_{su}$) (W m$^{-2}$)",
    r"RMSE($R_{lu}$, $\hat{R}_{lu}$) (W m$^{-2}$)",
    r"RMSE($H$, $\hat{H}$) (W m$^{-2}$)",
    r"RMSE($G_{6cm}$, $\hat{G}_{6cm}$) (W m$^{-2}$)",
    r"RMSE($T_{2cm}$, $\hat{T}_{2cm}$) (K)",
    r"RMSE($T_{10cm}$, $\hat{T}_{10cm}$) (K)",
]
VAR_TITLES = [
    r"$R_{su}$", r"$R_{lu}$", r"$H$", r"$G_{6cm}$", r"$T_{2cm}$", r"$T_{10cm}$",
]
YUNITS = [r"W m$^{-2}$"] * 4 + [r"K"] * 2


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def load_results(root, site):
    d = os.path.join(root, site)
    params = np.load(os.path.join(d, "params_hat_values.npy"))
    return {
        "params_hat": params,
        "T_loss": np.load(os.path.join(d, "T_loss_values.npy")),
        "EB_result": np.load(os.path.join(d, "EB_result.npy")),
        "T_result": np.load(os.path.join(d, "T_result.npy")),
    }


def pred_dict(obs, data, k):
    r_s, r_l, h, _ = data["EB_result"]
    T = data["T_result"]
    G6 = k * (T[:, 2] - T[:, 1]) / 0.06
    return {
        "Rsu": np.asarray(r_s), "Rlu": np.asarray(r_l), "H": np.asarray(h),
        "G6": G6, "T2cm": T[:, 0], "T10cm": T[:, 2],
    }


def metrics_for(obs, data, k, prefix):
    """Six standard variables + four soil depths, RMSE and correlation."""
    p = pred_dict(obs, data, k)
    m = viz.compute_metrics(obs, p, prefix=prefix)
    T = data["T_result"]
    for i, name in enumerate(T_DEPTHS):
        o = obs["Train_T"][:, i]
        m[f"RMSE_{prefix}{name}"] = viz.rmse(o, T[:, i])
        m[f"Corr_{prefix}{name}"] = viz.corr(o, T[:, i])
    return m


# ---------------------------------------------------------------------------
# Figure: same 6-panel time series, four curves
# ---------------------------------------------------------------------------
def plot_compare_series(out_dir, obs, est, base, std, k_est, k_base, k_std,
                        site):
    rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial"],
        "font.size": 15, "axes.linewidth": 1.5,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 8, "ytick.major.size": 8,
        "xtick.top": True, "ytick.right": True,
        "legend.frameon": False, "legend.fontsize": 11, "savefig.dpi": 300,
    })
    xtick_labels, xlabel = viz.load_site_date_range(site)

    T_base, T_std, T_est = base["T_result"], std["T_result"], est["T_result"]
    series = [
        (obs["Rsu"], np.asarray(base["EB_result"][0]),
         np.asarray(std["EB_result"][0]), np.asarray(est["EB_result"][0])),
        (obs["Rlu"], np.asarray(base["EB_result"][1]),
         np.asarray(std["EB_result"][1]), np.asarray(est["EB_result"][1])),
        (obs["Hs"], np.asarray(base["EB_result"][2]),
         np.asarray(std["EB_result"][2]), np.asarray(est["EB_result"][2])),
        (obs["G6"], k_base * (T_base[:, 2] - T_base[:, 1]) / 0.06,
         k_std * (T_std[:, 2] - T_std[:, 1]) / 0.06,
         k_est * (T_est[:, 2] - T_est[:, 1]) / 0.06),
        (obs["Train_T"][:, 0], T_base[:, 0], T_std[:, 0], T_est[:, 0]),
        (obs["Train_T"][:, 2], T_base[:, 2], T_std[:, 2], T_est[:, 2]),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(14, 9), dpi=300)
    fig.subplots_adjust(hspace=0.4, wspace=0.4, bottom=0.08)
    for i, ax in enumerate(axes.flat):
        o, b, s, e = series[i]
        ax.plot(o, color="dimgray", marker="o", markerfacecolor="none",
                linestyle="None", markersize=5, label="Obs")
        ax.plot(e, color=COLOR_EST, linewidth=2, label="EST")
        ax.plot(b, color=COLOR_BASE, linewidth=2, label="OPT")
        ax.plot(s, color=COLOR_STD, linewidth=2, label="OPT-std")
        ax.set_title(f"({'abcdef'[i]}) {VAR_TITLES[i]}", fontsize=20,
                     loc="left", pad=8)
        ax.set_ylabel(YUNITS[i])
        ax.set_xticks(np.arange(1, 11) * 24 * 2 - 24)
        labels = xtick_labels if i >= 4 else [""] * 10
        ax.set_xticklabels(labels, fontsize=10, rotation=30, ha="right")
        ax.relim()
        ax.autoscale_view()
        ax.margins(y=0.12)
        if i >= 4:
            ax.set_xlabel(xlabel)

    axes[2, 1].legend(loc="lower right", ncol=4, frameon=False)
    plt.tight_layout(pad=1.0, rect=[0, 0, 1, 1])

    svg_dir = out_dir
    os.makedirs(svg_dir, exist_ok=True)
    plt.savefig(os.path.join(svg_dir, "compare_model_output.svg"),
                format="svg", dpi=300)
    plt.close(fig)
    print(f"    [✓] {site}: compare_model_output.svg saved")


# ---------------------------------------------------------------------------
# Figure: grouped bars (3 sites per method), same style as 3.summary.py
# ---------------------------------------------------------------------------
def plot_grouped_bars(data, ylabels, titles, stem, n_panels=6, sites=None):
    plt.style.use("seaborn-v0_8-white")
    rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial"],
        "font.size": 18, "axes.linewidth": 2.0,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 7, "ytick.major.size": 7,
        "xtick.top": True, "ytick.right": True,
        "legend.frameon": False, "legend.fontsize": 16, "savefig.dpi": 300,
    })
    sites = sites if sites is not None else SITES
    colors = [SITE_COLORS[SITES.index(s)] for s in sites]
    nrows = 3 if n_panels == 6 else 2
    fig, axes = plt.subplots(nrows, 2, figsize=(16, 14 if n_panels == 6 else 9),
                             dpi=300)
    axes = axes.flatten()
    bar_width, x = 0.18, np.arange(len(METHODS))
    offsets = np.linspace(-bar_width, bar_width, len(sites))

    for vi in range(n_panels):
        ax = axes[vi]
        for si, site in enumerate(sites):
            vals = [data[site][m][vi] for m in METHODS]
            ax.bar(x + offsets[si], vals, bar_width, color=colors[si],
                   edgecolor="black", alpha=0.85, linewidth=1.2,
                   label=site if vi == 0 else "")
        ax.set_title(titles[vi], fontsize=20, loc="left", pad=8)
        ax.set_ylabel(ylabels[vi], fontsize=17)
        ax.set_xticks(x)
        ax.set_xticklabels(METHODS, fontsize=18)
        ax.tick_params(axis="both", labelsize=17)

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="upper left", ncol=1, frameon=False,
                   fontsize=15)
    for j in range(n_panels, len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout(pad=1.5, rect=[0, 0, 1, 1])

    svg_dir = COMPARE_DIR
    os.makedirs(svg_dir, exist_ok=True)
    plt.savefig(os.path.join(svg_dir, f"{stem}.svg"), format="svg", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print(f"  [✓] {stem}.svg saved")


# ---------------------------------------------------------------------------
# Log table
# ---------------------------------------------------------------------------
def write_comparison_log(all_metrics):
    lines = ["OPT baseline vs OPT with observation-std-normalised loss",
             "=" * 120,
             "RMSE and correlation: EST / OPT / OPT-std against observations.",
             "Δ = OPT-std − OPT (for RMSE, negative means smaller error)."]
    for site in SITES:
        lines.append(f"\nSite: {site}\n" + "-" * 120)
        hdr = f"  {'Method':<9s} |" + "".join(
            f"{v:>11s}" for v in LOG_VARS)
        lines.append(hdr)
        for method in METHODS:
            m = all_metrics[site][method]
            cells = []
            for v in LOG_VARS:
                key = "RMSE_" + v
                cells.append(f"{m[key]:>11.3f}")
            lines.append(f"  {method:<9s} |" + "".join(cells))
        m_base, m_std = all_metrics[site]["OPT"], all_metrics[site]["OPT-std"]
        lines.append("  RMSE Δ    |" + "".join(
            f"{m_std[f'RMSE_{v}'] - m_base[f'RMSE_{v}']:>+11.3f}"
            for v in LOG_VARS))
        lines.append("  Corr OPT  |" + "".join(
            f"{m_base[f'Corr_{v}']:>11.3f}" for v in LOG_VARS))
        lines.append("  Corr std  |" + "".join(
            f"{m_std[f'Corr_{v}']:>11.3f}" for v in LOG_VARS))

    lines.append("\nMean over 3 sites (soil temperature RMSE, K)")
    lines.append("-" * 120)
    for v in T_DEPTHS:
        b = np.mean([all_metrics[s]["OPT"][f"RMSE_{v}"] for s in SITES])
        std = np.mean([all_metrics[s]["OPT-std"][f"RMSE_{v}"] for s in SITES])
        lines.append(f"  {v:<9s}  OPT={b:.3f}  OPT-std={std:.3f}  "
                     f"Δ={std - b:+.3f}  ({100 * (std - b) / b:+.1f}%)")

    path = os.path.join(COMPARE_DIR, "comparison.log")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n  [✓] comparison.log saved → {path}")
    print("\n".join(lines[-7:]))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", type=str, choices=SITES,
                        help="Only compare one site")
    args = parser.parse_args()
    sites = [args.site] if args.site else SITES

    rmse_data, corr_data, depth_rmse = {}, {}, {}
    all_metrics = {}

    for site in sites:
        print(f"\n[{site}]")
        obs = viz.load_obs_data(site)
        est = viz.load_est_data(site)
        k_est = viz.load_est_k(site)
        base = load_results(BASELINE_DIR, site)
        std = load_results(STD_DIR, site)
        k_base = float(base["params_hat"][-1, 3])
        k_std = float(std["params_hat"][-1, 3])

        # Same figures as the original OPT experiment, for the new run.
        viz.plot_loss_multi(os.path.join(STD_DIR, site), "OPT-std", site,
                            std["T_loss"], std["params_hat"])
        viz.plot_energy_balance(os.path.join(STD_DIR, site), obs, std, est,
                                k_std, k_est, site_name=site)
        viz.save_metrics(obs, std, est, k_std, k_est,
                         os.path.join(STD_DIR, site), "OPT")

        plot_compare_series(os.path.join(COMPARE_DIR, site), obs, est, base,
                            std, k_est, k_base, k_std, site)

        all_metrics[site] = {
            "OPT": metrics_for(obs, base, k_base, ""),
            "OPT-std": metrics_for(obs, std, k_std, ""),
        }
        rmse_data[site] = {
            m: [all_metrics[site][m][f"RMSE_{v}"] for v in VARS]
            for m in METHODS
        }
        corr_data[site] = {
            m: [all_metrics[site][m][f"Corr_{v}"] for v in VARS]
            for m in METHODS
        }
        depth_rmse[site] = {
            m: [all_metrics[site][m][f"RMSE_{v}"] for v in T_DEPTHS]
            for m in METHODS
        }

    corr_titles = [rf"Cor(${{{v}}}$, $\hat{{{v}}}$)" for v in VARS]
    plot_grouped_bars(rmse_data, RMSE_YLABELS, VAR_TITLES, "rmse_compare",
                      sites=sites)
    plot_grouped_bars(corr_data, corr_titles, VAR_TITLES, "corr_compare",
                      sites=sites)
    depth_titles = [rf"({c}) $T_{{{d}}}$" for c, d in zip(
        "abcd", ["2cm", "4cm", "10cm", "20cm"])]
    depth_labels = [rf"RMSE($T_{{{d}}}$, $\hat{{T}}_{{{d}}}$) (K)"
                    for d in ["2cm", "4cm", "10cm", "20cm"]]
    plot_grouped_bars(depth_rmse, depth_labels, depth_titles, "T_depth_rmse",
                      n_panels=4, sites=sites)

    if len(sites) == len(SITES):
        write_comparison_log(all_metrics)
    else:
        print(f"\n[!] Single-site run: aggregate log skipped (needs all 3 sites).")


if __name__ == "__main__":
    main()
