"""
3.z0h_substitution — Fixed-parameter z0h-mapping substitution test
===================================================================

Question
--------
How much of the OPT-c / NN-c flux improvements is attributable to the z0h
mapping itself, rather than to the co-adjustment of the jointly optimized
physical parameters?

Design (per site)
-----------------
Hold the OPT physical parameters FIXED (alpha, sigma, z0m, k, logC taken from
the paper's OPT run, `2.parameter_optimization/4.OPT/<site>/`) and
swap ONLY the z0h mapping:

    OPT      map : analytic Chirwood-Zilitinkevich, c = 0.13
                   -> baseline; reproduces the OPT forward run
    OPT-c    map : same analytic family, c = c_final (trained in 5.OPT-c)
    NN-c     map : trained MLP (weights from 6.NN-c)

Each mapping gets its own soil-temperature spin-up (self-consistent initial
state), then one forward simulation over the full training period.

For reference, the full experiments OPT-c and NN-c (mapping + parameters
co-optimized) are loaded from the stored experiment outputs:
    5.OPT-c/<site>/results_tuned_c.npz        (OPT-c)
    6.NN-c/<site>/joint_training_results.npz  (NN-c)

Terminology
-----------
    <run>      : the original (co-optimized) experiments OPT-c / NN-c
    <run> map  : same mapping, parameters frozen at OPT (substitution run)

The change from a map run to its full experiment isolates the effect of the
joint optimization. The full runs are consistently better overall, while the
map runs alone can WORSEN individual variables (e.g. G6) — the model is
constrained as a whole.

Metrics: RMSE and correlation for Rsu, Rlu, H, G6, T2cm, T10cm against the
observations used by the loss. Comparing
    delta_map  = RMSE(OPT) - RMSE(map run)
    delta_full = RMSE(OPT) - RMSE(full run)
gives the mapping-only share of each improvement (delta_map / delta_full).

Outputs (per site, files directly in the site folder)
-----------------------------------------------------
    <site>/substitution_results.npz   forward outputs of the three fixed-param runs
    <site>/rmse_substitution.svg      grouped RMSE bars: 6 vars x 5 runs
    substitution_metrics.csv          all RMSE / corr values
    summary_delta_rmse.svg            cross-site Delta-RMSE relative to OPT
    substitution.log                  run log

Usage
-----
    python run_substitution.py                # all 3 sites (full simulation)
    python run_substitution.py --site Ejin    # single site
    python run_substitution.py --replot       # regenerate figures from the
                                              # existing substitution_metrics.csv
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

# ------------------------------------------------------------------
# Path setup: reuse the self-contained design copies in 5.OPT-c / 6.NN-c
# (heavy imports are deferred to load_modules(); --replot does not need them)
# ------------------------------------------------------------------
_THIS = os.path.dirname(os.path.abspath(__file__))
_EXPS = os.path.dirname(os.path.dirname(_THIS))                    # Experiments/
_POE = os.path.join(_EXPS, "2.parameter_optimization")
OPT_DIR = os.path.join(_POE, "4.OPT")
OPTC_DIR = os.path.join(_POE, "5.z0h_training", "5.OPT-c")
NNC_DIR = os.path.join(_POE, "5.z0h_training", "6.NN-c")

SITES = ["Huazhaizi", "Ejin", "Shenshawo"]
VARS = ["Rsu", "Rlu", "H", "G6", "T2cm", "T10cm"]
RUNS = ["OPT", "OPT-c map", "OPT-c", "NN-c map", "NN-c"]
RUN_COLORS = {
    "OPT":       "#4d4d4d",
    "OPT-c map": "#E6BF66",
    "OPT-c":     "#c99a2e",
    "NN-c map":  "#66A38A",
    "NN-c":      "#3d7a5c",
}
LABELS = ["Rsu", "Rlu", "H", "G$_{6cm}$", "T$_{2cm}$", "T$_{10cm}$"]

rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial"],
    "font.size": 18, "axes.linewidth": 2.0,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 7, "ytick.major.size": 7,
    "xtick.top": True, "ytick.right": True,
    "legend.frameon": False, "legend.fontsize": 16, "savefig.dpi": 300,
})


def load_modules():
    """Import the self-contained design copies (imports JAX etc.)."""
    sys.path.insert(0, os.path.join(_POE, "5.z0h_training", "5.OPT-c"))
    sys.path.insert(0, os.path.join(_POE, "5.z0h_training", "6.NN-c"))
    import explore_trainable_coeff as OC          # noqa: E402
    import experiment_joint_training as NJ        # noqa: E402
    return OC, NJ


# ------------------------------------------------------------------
# Metrics (NaN-masked, same variables as the paper's Tables 3-5)
# ------------------------------------------------------------------
def rmse(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def corr(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    return float(np.corrcoef(a[m], b[m])[0, 1])


def metrics_from_run(out, obs, k):
    """out: tuple (Rsu, Rlu, H, G_sfc, T_sfc, T_soil) from a scan call.
    G6 follows the paper definition: Fourier's law at 6 cm,
    G6 = k * (T10cm - T4cm) / 0.06 (T_soil columns: 2/4/10/20 cm)."""
    Rsu, Rlu, H, G_sfc, T_sfc, T_soil = (np.asarray(x) for x in out)
    G6 = k * (T_soil[:, 2] - T_soil[:, 1]) / 0.06
    pred = {"Rsu": Rsu, "Rlu": Rlu, "H": H, "G6": G6,
            "T2cm": T_soil[:, 0], "T10cm": T_soil[:, 2]}
    return {v: {"RMSE": rmse(obs[v], pred[v]), "Corr": corr(obs[v], pred[v])}
            for v in VARS}


def metrics_from_npz_arrays(arrays, obs, k):
    """Full-run reference: G6 also from Fourier's law with that run's own k."""
    Rsu, Rlu, H, G_sfc, T_sfc, T_soil = (np.asarray(x) for x in arrays)
    G6 = k * (T_soil[:, 2] - T_soil[:, 1]) / 0.06
    pred = {"Rsu": Rsu, "Rlu": Rlu, "H": H, "G6": G6,
            "T2cm": T_soil[:, 0], "T10cm": T_soil[:, 2]}
    return {v: {"RMSE": rmse(obs[v], pred[v]), "Corr": corr(obs[v], pred[v])}
            for v in VARS}


# ------------------------------------------------------------------
# Main per-site routine
# ------------------------------------------------------------------
def run_site(site, OC, NJ):
    site_dir = os.path.join(_THIS, site)
    os.makedirs(site_dir, exist_ok=True)
    SPIN_UP = int(OC.SPIN_UP_DAYS)

    # ---- fixed OPT physical parameters (paper's OPT run) ----
    p = np.load(os.path.join(OPT_DIR, site, "params_hat_values.npy"))
    alpha, sigma, z0m, k, logC = (float(x) for x in p[-1])
    print(f"\n{'=' * 66}\n  Site: {site}")
    print(f"  OPT params (fixed): alpha={alpha:.4f} sigma={sigma:.4f} "
          f"z0m={z0m:.3e} k={k:.4f} C={np.exp(logC):.3e}")

    # ---- mappings ----
    c_tuned = float(np.load(os.path.join(OPTC_DIR, site, "results_tuned_c.npz"))["c_final"])
    rn = np.load(os.path.join(NNC_DIR, site, "joint_training_results.npz"))
    nn_params = {key[3:]: np.array(rn[key]) for key in
                 ("nn_W1", "nn_W2", "nn_W3", "nn_b1", "nn_b2", "nn_b3")}
    print(f"  mappings: OPT c=0.13 | OPT-c c={c_tuned:.4f} | NN-c MLP")

    # ---- observations ----
    data = OC.load_site_data(site)
    meteo, Train_T = data["meteo_input"], data["Train_T"]
    obs = {"Rsu": np.asarray(data["Rsu"]), "Rlu": np.asarray(data["Rlu"]),
           "H": np.asarray(data["Hs"]), "G6": np.asarray(data["G"]),
           "T2cm": np.asarray(Train_T)[:, 0], "T10cm": np.asarray(Train_T)[:, 2]}

    results = {}

    # ---- run 1: OPT map (c = 0.13), baseline ----
    print(f"  [1/3] OPT map (c=0.13): spin-up ({SPIN_UP}) + forward ...")
    T0 = OC.spin_up_soil_T_c(0.13, alpha, sigma, z0m, k, logC,
                             meteo, Train_T, SPIN_UP)
    out = OC.scan_training_periods_c(0.13, alpha, sigma, z0m, k, logC,
                                     meteo, T0)
    results["OPT"] = metrics_from_run(out, obs, k)

    # ---- run 2: OPT-c map (c = c_final), same params ----
    print(f"  [2/3] OPT-c map (c={c_tuned:.3f}): spin-up + forward ...")
    T0c = OC.spin_up_soil_T_c(c_tuned, alpha, sigma, z0m, k, logC,
                              meteo, Train_T, SPIN_UP)
    outc = OC.scan_training_periods_c(c_tuned, alpha, sigma, z0m, k, logC,
                                      meteo, T0c)
    results["OPT-c map"] = metrics_from_run(outc, obs, k)

    # ---- run 3: NN-c map, same params ----
    print(f"  [3/3] NN-c map: spin-up + forward ...")
    T0n = NJ.spin_up_soil_T_nn(nn_params, alpha, sigma, z0m, k, logC,
                               meteo, Train_T, SPIN_UP)
    outn = NJ.scan_training_periods_nn(nn_params, alpha, sigma, z0m, k, logC,
                                       meteo, T0n)
    results["NN-c map"] = metrics_from_run(outn, obs, k)

    # ---- full experiments (from stored outputs; each uses its own
    # optimized k for the Fourier-law G6) ----
    rt = np.load(os.path.join(OPTC_DIR, site, "results_tuned_c.npz"))
    k_optc = float(rt["params_final"][3])
    results["OPT-c"] = metrics_from_npz_arrays(
        [rt["Rsu"], rt["Rlu"], rt["H"], rt["G"], rt["T_sfc"], rt["T_soil"]],
        obs, k_optc)
    k_nnc = float(rn["physical_final"][3])
    results["NN-c"] = metrics_from_npz_arrays(
        [rn["Rsu_nn"], rn["Rlu_nn"], rn["H_nn"], rn["G_nn"],
         rn["T_sfc_nn"], rn["T_soil_nn"]], obs, k_nnc)

    # ---- report ----
    print(f"\n  {'Run':<12}" + "".join(f"{v:>10}" for v in VARS) + "   (RMSE)")
    for r in RUNS:
        print(f"  {r:<12}" + "".join(f"{results[r][v]['RMSE']:>10.2f}" for v in VARS))
    print(f"\n  mapping-only share of improvement, (OPT - map)/(OPT - full):")
    for tag in ("OPT-c", "NN-c"):
        shares = []
        for v in VARS:
            dj = results["OPT"][v]["RMSE"] - results[tag][v]["RMSE"]
            ds = results["OPT"][v]["RMSE"] - results[f"{tag} map"][v]["RMSE"]
            shares.append(f"{ds / dj * 100:6.0f}%" if abs(dj) > 1e-9 else "   n/a")
        print(f"  {tag:<12}" + "".join(f"{s:>10}" for s in shares))

    # ---- save npz (arrays saved individually; heterogeneous shapes) ----
    out_names = ["Rsu", "Rlu", "H", "G_sfc", "T_sfc", "T_soil"]
    save = {f"params_opt": np.array([alpha, sigma, z0m, k, logC]),
            "c_final": np.array(c_tuned),
            "spin_up_T0_opt": np.asarray(T0),
            "spin_up_T0_optc": np.asarray(T0c),
            "spin_up_T0_nnc": np.asarray(T0n)}
    for name, o_opt, o_c, o_n in zip(out_names, out, outc, outn):
        save[f"out_opt_{name}"] = np.asarray(o_opt)
        save[f"out_optc_map_{name}"] = np.asarray(o_c)
        save[f"out_nnc_map_{name}"] = np.asarray(o_n)
    np.savez(os.path.join(site_dir, "substitution_results.npz"), **save)
    return results


# ------------------------------------------------------------------
# Plotting (discussion style: seaborn-v0_8-white, large fonts)
# ------------------------------------------------------------------
def plot_site_bars(site, results):
    x = np.arange(len(VARS))
    w = 0.15
    fig, ax = plt.subplots(figsize=(14, 6.5))
    for i, r in enumerate(RUNS):
        vals = [results[r][v]["RMSE"] for v in VARS]
        ax.bar(x + (i - 2) * w, vals, w, label=r,
               color=RUN_COLORS[r],
               edgecolor="white" if "map" in r else "black",
               linewidth=0.8, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_ylabel("RMSE")
    ax.set_title(site, loc="left", fontsize=20)
    ax.legend(ncol=3, fontsize=15)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    out = os.path.join(_THIS, site, "rmse_substitution.svg")
    fig.savefig(out, format="svg", dpi=300)
    plt.close(fig)
    print(f"  [✓] {out}")


def plot_summary(all_results):
    """Delta-RMSE relative to the OPT baseline: bars below zero = improvement,
    above zero = degradation. Shows at a glance that the full experiments
    (OPT-c / NN-c) improve on OPT while the map runs alone can worsen
    individual variables (model is constrained as a whole)."""
    runs_show = ["OPT-c map", "OPT-c", "NN-c map", "NN-c"]
    x = np.arange(len(VARS))
    w = 0.19
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.8))
    for j, site in enumerate(SITES):
        ax = axes[j]
        res = all_results[site]
        for i, r in enumerate(runs_show):
            vals = [res[r][v]["RMSE"] - res["OPT"][v]["RMSE"] for v in VARS]
            ax.bar(x + (i - 1.5) * w, vals, w, label=r,
                   color=RUN_COLORS[r],
                   edgecolor="white" if "map" in r else "black",
                   linewidth=0.8, zorder=3)
        ax.axhline(0.0, color="black", linewidth=1.6, zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS)
        ax.set_title(f"({chr(97 + j)}) {site}", loc="left", fontsize=18)
        ax.grid(True, alpha=0.3, axis="y")
        if j == 0:
            ax.set_ylabel(r"$\Delta$RMSE relative to OPT")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", fontsize=15,
               bbox_to_anchor=(0.5, 0.0),
               title="map: parameters frozen at OPT", title_fontsize=13)
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    out = os.path.join(_THIS, "summary_delta_rmse.svg")
    fig.savefig(out, format="svg", dpi=300)
    plt.close(fig)
    print(f"[✓] {out}")


def save_csv(all_results):
    rows = []
    for site in SITES:
        for r in RUNS:
            for v in VARS:
                rows.append({"site": site, "run": r, "var": v,
                             "RMSE": all_results[site][r][v]["RMSE"],
                             "Corr": all_results[site][r][v]["Corr"]})
    df = pd.DataFrame(rows)
    out = os.path.join(_THIS, "substitution_metrics.csv")
    df.to_csv(out, index=False, float_format="%.4f")
    print(f"[✓] {out}")


def load_csv():
    df = pd.read_csv(os.path.join(_THIS, "substitution_metrics.csv"))
    all_results = {}
    for site in SITES:
        all_results[site] = {}
        for r in RUNS:
            all_results[site][r] = {}
            for v in VARS:
                row = df[(df.site == site) & (df.run == r) & (df["var"] == v)]
                if len(row) != 1:
                    raise ValueError(f"CSV missing row: {site} / {r} / {v}")
                all_results[site][r][v] = {"RMSE": float(row.RMSE.iloc[0]),
                                           "Corr": float(row.Corr.iloc[0])}
    return all_results


def main():
    parser = argparse.ArgumentParser(description="z0h fixed-parameter substitution")
    parser.add_argument("--site", type=str, default=None, choices=SITES)
    parser.add_argument("--replot", action="store_true",
                        help="regenerate figures from substitution_metrics.csv "
                             "without re-running the simulations")
    a = parser.parse_args()

    log_path = os.path.join(_THIS, "substitution.log")
    sys.stdout = _Tee(sys.stdout, log_path)

    if a.replot:
        all_results = load_csv()
        for site in SITES:
            plot_site_bars(site, all_results[site])
        plot_summary(all_results)
        return

    sites = [a.site] if a.site else SITES
    OC, NJ = load_modules()
    all_results = {}
    for site in sites:
        all_results[site] = run_site(site, OC, NJ)
        plot_site_bars(site, all_results[site])
    if len(all_results) == len(SITES):
        plot_summary(all_results)
    save_csv(all_results)


class _Tee:
    def __init__(self, stream, path):
        self.stream = stream
        self.f = open(path, "a")
    def write(self, msg):
        self.stream.write(msg)
        self.f.write(msg)
        self.f.flush()
    def flush(self):
        self.stream.flush()
        self.f.flush()


if __name__ == "__main__":
    main()
