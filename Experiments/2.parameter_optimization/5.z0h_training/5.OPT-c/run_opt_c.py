"""
5.OPT-c — Trainable coefficient c in the original zh (joint training)
====================================================================

Self-contained experiment: this folder ships its OWN copy of the design
(`explore_trainable_coeff.py`, copied from `test zoh/4`). It does NOT depend on
any file under `test zoh/` — only on dLSEB (project model code) and the data
under `data/`.

The original zh formula is
    z0h = z0m * exp(-c * (u_* * z0m / nu)^0.45),   nu = 1.5e-5 m^2/s,  c > 0
Here the hardcoded c = 0.13 is turned into a 6th trainable physical parameter,
optimized end-to-end together with [alpha, sigma, z0m, k, logC] (no NN).

Each site is trained twice:
    * OPT    (Original-c) : c fixed at 0.13  -> <site>/results_original_c.npz
    * opt-c  (Tuned-c)    : c trainable      -> <site>/results_tuned_c.npz

Running this script (re)generates those two .npz files locally into this folder.
The summary figure (plot_summary.py) then reads these local results.

Usage:
    python run_opt_c.py            # all 3 sites
    python run_opt_c.py --site Ejin
"""

import os
import sys
import argparse

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS)                    # import the LOCAL design copy
import explore_trainable_coeff as src        # noqa: E402

src.OUT_DIR = _THIS                          # redirect all outputs into this folder
os.makedirs(_THIS, exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="5.OPT-c: trainable c in zh")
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
        src.train_one_config(site, train_c=False)   # OPT (c=0.13)
        src.train_one_config(site, train_c=True)    # opt-c (tuned c)
    print(f"\nAll sites done. Results saved to {_THIS}/<site>/")
