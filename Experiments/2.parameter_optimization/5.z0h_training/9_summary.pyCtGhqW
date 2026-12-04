"""
Summary log (EST / OPT / OPT-c / NN-c) — z0h_training
=======================================================
Write `summary.log` summarizing, for each site, the physical parameters and the
training Loss of the four model configurations:

    EST   : initial estimated params (data/3.estimate_parameters), original zh (c=0.13)
    OPT   : original zh, coefficient fixed at c = 0.13  (5.OPT-c, results_original_c.npz)
    OPT-c : original zh, trained coefficient c           (5.OPT-c, results_tuned_c.npz)
    NN-c  : NN replacing the zh function                  (6.NN-c, joint_training_results.npz)

The Loss is the SAME objective used by the OPT experiments
(2.parameter_optimization):
    Loss = RMSE(T_4layer) + RMSE(Rsu) + RMSE(Rlu) + RMSE(H) + RMSE(k*(T10-T4)/0.06 vs G)

For OPT / OPT-c / NN-c the final Loss is read directly from the saved
`loss_history` in each experiment's npz file.  For EST no Loss was saved
(since EST is just the initial estimate), so it is recomputed here by running
the standard dLSEB forward simulation (original zh, c=0.13) and evaluating the
objective above against the observations.

Usage:
    python summary.py                # all 3 sites -> summary.log
    python summary.py --site Ejin    # single site
"""

import os
import sys
import argparse
import numpy as np

# ---- path setup (self-contained, dLSEB + data only) -----------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_SCRIPT_DIR)))
_DLSEB_DIR = os.path.join(_PROJECT_ROOT, "dLSEB")
sys.path.insert(0, _DLSEB_DIR)
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, _SCRIPT_DIR)

if "EQX_ON_ERROR" not in os.environ:
    os.environ["EQX_ON_ERROR"] = "nan"

import jax.numpy as jnp
from config import SPIN_UP_DAYS
from batch_visualization import (
    load_obs_data, load_site_dlseb_data, run_orig_zh_simulation, SITES,
)
from model.energy_balance import spin_up_soil_T

_LOC5 = os.path.join(_SCRIPT_DIR, "5.OPT-c")
_LOC6 = os.path.join(_SCRIPT_DIR, "6.NN-c")
_PARAMS = os.path.join(_PROJECT_ROOT, "data", "3.estimate_parameters")
OUT_DIR = _SCRIPT_DIR


# ============================================================
# Loss (matches the OPT-experiment objective)
# ============================================================
def rmse(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def compute_loss(est_out, obs, k):
    """Replicate the experiment objective for an EST (original-zh) forward run.

    est_out : dict from run_orig_zh_simulation (Rsu, Rlu, H, T_soil[4 layers])
    obs     : dict from load_obs_data (Rsu, Rlu, Hs, G6, Train_T)
    k       : thermal diffusivity coefficient of EST
    """
    Train_T = np.asarray(obs["Train_T"], dtype=float)
    T_hat = np.asarray(est_out["T_soil"], dtype=float)   # (N, 4 layers)
    G_hat = k * (T_hat[:, 2] - T_hat[:, 1]) / 0.06       # G @ 6 cm
    loss_T = rmse(T_hat[1:, :4], Train_T[1:, :4])
    loss_Rsu = rmse(est_out["Rsu"], obs["Rsu"])
    loss_Rlu = rmse(est_out["Rlu"], obs["Rlu"])
    loss_H = rmse(est_out["H"], obs["Hs"])
    loss_G = rmse(G_hat, obs["G6"])
    return {
        "total": loss_T + loss_Rsu + loss_Rlu + loss_H + loss_G,
        "T": loss_T, "Rsu": loss_Rsu, "Rlu": loss_Rlu, "H": loss_H, "G": loss_G,
    }


def load_params_final(path):
    d = np.load(path)
    return np.array(d["params_final"], dtype=float)


def load_nn_physical(path):
    d = np.load(path)
    return np.array(d["physical_final"], dtype=float)


def load_loss_final(path, key="loss_history"):
    d = np.load(path)
    v = np.asarray(d[key], dtype=float)
    v = v[~np.isnan(v)]
    return float(v[-1])


def load_est_init(site):
    d = np.load(os.path.join(_PARAMS, f"{site}.npy"), allow_pickle=True).item()
    return (float(d["alpha"]), float(d["sigma"]), float(d["z0m"]),
            float(d["k"]), float(d["C"]))


def est_loss_for_site(site):
    """Run EST forward simulation and return (params5, loss_dict)."""
    obs = load_obs_data(site)
    meteo_input, Train_T = load_site_dlseb_data(site)
    ai, si, zi, ki, ci = load_est_init(site)
    phys_est = jnp.array([ai, si, zi, ki, jnp.log(ci)])
    t0_est = spin_up_soil_T(ai, si, zi, ki, jnp.log(ci),
                            meteo_input, Train_T, SPIN_UP_DAYS)
    est_out = run_orig_zh_simulation(phys_est, meteo_input, Train_T, t0_est)
    loss = compute_loss(est_out, obs, ki)
    return (ai, si, zi, ki, ci), loss


def fmt(x, w=10):
    return f"{x:>{w}.4f}"


def write_summary(sites, out_path):
    lines = []
    lines.append("=" * 96)
    lines.append("  z0h_training — Summary of physical parameters and training Loss")
    lines.append("  Objective (same as OPT experiments):")
    lines.append("    Loss = RMSE(T_4layer) + RMSE(Rsu) + RMSE(Rlu) + RMSE(H)")
    lines.append("           + RMSE(k*(T10cm - T4cm)/0.06  vs  G@6cm)")
    lines.append("=" * 96)
    lines.append("")
    lines.append(f"  {'Site':<11}{'Config':<8}{'alpha':>10}{'sigma':>10}"
                 f"{'z0m':>10}{'k':>10}{'C':>13}{'c':>9}{'Loss':>11}")
    lines.append("  " + "-" * 92)

    for site in sites:
        # EST (computed)
        (ai, si, zi, ki, ci), est_loss = est_loss_for_site(site)
        # OPT
        po = load_params_final(os.path.join(_LOC5, site, "results_original_c.npz"))
        opt_loss = load_loss_final(os.path.join(_LOC5, site, "results_original_c.npz"))
        # OPT-c
        pt = load_params_final(os.path.join(_LOC5, site, "results_tuned_c.npz"))
        c_t = float(np.load(os.path.join(_LOC5, site, "results_tuned_c.npz"))["c_final"])
        optc_loss = load_loss_final(os.path.join(_LOC5, site, "results_tuned_c.npz"))
        # NN-c
        pn = load_nn_physical(os.path.join(_LOC6, site, "joint_training_results.npz"))
        nn_loss = load_loss_final(os.path.join(_LOC6, site, "joint_training_results.npz"))

        rows = [
            ("EST",   ai, si, zi, ki, ci, 0.13,    est_loss["total"]),
            ("OPT",   po[0], po[1], po[2], po[3], po[4], po[5], opt_loss),
            ("OPT-c", pt[0], pt[1], pt[2], pt[3], pt[4], c_t,  optc_loss),
            ("NN-c",  pn[0], pn[1], pn[2], pn[3], pn[4], float("nan"), nn_loss),
        ]
        for cfg, a, s, z, k, C, c, L in rows:
            cstr = f"{c:>9.4f}" if not np.isnan(c) else f"{'—':>9}"
            lines.append(f"  {site:<11}{cfg:<8}{fmt(a)}{fmt(s)}{fmt(z)}"
                         f"{fmt(k)}{fmt(C,13)}{cstr}{L:>11.4f}")
        lines.append("")

    # Loss breakdown for EST (the only one recomputed)
    lines.append("  EST Loss breakdown (recomputed via dLSEB forward, original zh c=0.13):")
    lines.append("  " + "-" * 92)
    lines.append(f"  {'Site':<11}{'RMSE_T':>10}{'RMSE_Rsu':>11}{'RMSE_Rlu':>11}"
                 f"{'RMSE_H':>10}{'RMSE_G':>10}{'Total':>11}")
    for site in sites:
        (_, _, _, _, _), est_loss = est_loss_for_site(site)
        lines.append(f"  {site:<11}{fmt(est_loss['T'])}{fmt(est_loss['Rsu'],11)}"
                     f"{fmt(est_loss['Rlu'],11)}{fmt(est_loss['H'])}"
                     f"{fmt(est_loss['G'])}{est_loss['total']:>11.4f}")
    lines.append("")
    lines.append("  Note: EST uses the initial estimated parameters (data/3.estimate_parameters)")
    lines.append("        with the original zh formula (c = 0.13). Its Loss is computed here,")
    lines.append("        while OPT / OPT-c / NN-c Loss values are read from each experiment's")
    lines.append("        saved loss_history (final epoch). C is the emissivity-related constant.")
    lines.append("")

    text = "\n".join(lines)
    with open(out_path, "w") as f:
        f.write(text)
    print(text)
    return text


def main():
    ap = argparse.ArgumentParser(description="Write summary.log for z0h_training.")
    ap.add_argument("--site", default=None, help="single site (default: all)")
    args = ap.parse_args()
    sites = [args.site] if args.site else SITES
    out_path = os.path.join(OUT_DIR, "summary.log")
    write_summary(sites, out_path)
    print(f"\nSummary written to: {out_path}")


if __name__ == "__main__":
    main()
