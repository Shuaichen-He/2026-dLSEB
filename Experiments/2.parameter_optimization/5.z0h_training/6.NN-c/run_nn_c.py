"""
6.NN-c — Replace zh with a neural network (joint training)
=============================================================

Self-contained experiment: this folder ships its OWN copy of the design
(`experiment_joint_training.py`, copied from `test zoh/2`). It does NOT depend on
any file under `test zoh/` — only on dLSEB (project model code) and the data
under `data/`.

Instead of the analytical zh formula, a small MLP (2 -> 8 -> 8 -> 1, in log space)
replaces zh:
    inputs  : [ln(z0m), u_*]
    output  : ln(z0h)  ->  exp  ->  z0h
The NN weights are trained jointly with the physical parameters
[alpha, sigma, z0m, k, logC] to minimize the same OPT-observation loss.

Running this script (re)generates, per site:
    joint_training_results.npz   (H_nn, T_sfc_nn, physical_final, nn_W1..b3, ...)

The summary figure (plot_summary.py) then reads these local results.

Usage:
    python run_nn_c.py            # all 3 sites
    python run_nn_c.py --site Ejin
"""

import os
import sys
import argparse

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS)                    # import the LOCAL design copy
import experiment_joint_training as src       # noqa: E402

src.OUT_DIR = _THIS                          # redirect all outputs into this folder
os.makedirs(_THIS, exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="6.NN-c: NN replaces zh")
    parser.add_argument("--site", type=str, default=None,
                        choices=src.SITES, help="Single site; default: all 3.")
    parser.add_argument("--epochs", type=int, default=None,
                        help=f"Epochs (default {src.NUM_EPOCHS}).")
    parser.add_argument("--no-da", action="store_true", help="Disable T0 DA.")
    a = parser.parse_args()
    if a.epochs is not None:
        src.NUM_EPOCHS = a.epochs
    if a.no_da:
        src.DO_DA_T0 = False

    sites = [a.site] if a.site else src.SITES
    for site in sites:
        src.train_one_site(site)
    print(f"\nAll sites done. Results saved to {_THIS}/<site>/")
