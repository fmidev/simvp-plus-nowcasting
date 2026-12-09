"""Plot histograms of prediction probabilities accompanying the reliability
diagrams.

Configuration files
-------------------
- config/figures/verification/plot_pred_prob_histograms.yaml

Input
-----
- Verification results produced by running calculate_probabilistic_metrics.py

Output
------
- Plotted prediction probability histograms (Figure 15 in the manuscript).
"""

import os
import pickle

from matplotlib import pyplot as plt
import numpy as np
import yaml

config = yaml.safe_load(open("plot_pred_prob_histograms.yaml", "r"))

fn = os.path.join(config["verification_path"], "results_reldiag.dat")
verif_results = pickle.load(open(fn, "rb"))

for nowcast_method in config["nowcast_methods"]:
    for lead_time in config["lead_times"]:
        for precip_thr in config["precip_thresholds"]:
            res = verif_results[nowcast_method][lead_time][precip_thr]

            plt.figure()

            bw = res["bin_edges"][1] - res["bin_edges"][0]
            plt.bar(
                res["bin_edges"][:-1],
                res["sample_size"] / np.sum(res["sample_size"]),
                width=bw,
                align="edge",
                color="gray",
            )

            plt.xlim(0, 1)
            plt.ylim(config["axis_y_limits"][0], config["axis_y_limits"][1])

            plt.yscale("log")

            # plt.xlabel("Forecast probability")
            # plt.ylabel("Relative frequency")

            fn = os.path.join(
                config["output_path"],
                f"pred_prob_histograms_{nowcast_method}_{lead_time:02d}_{precip_thr}.png",
            )
            plt.savefig(fn, dpi=300, bbox_inches="tight")
            plt.close()
