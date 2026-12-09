"""Plot rank histograms and fractions of observations outside nowcast ensembles.

Configuration files
-------------------
- config/figures/verification/plot_rank_histograms.yaml

Input
-----
- Verification results produced by running calculate_probabilistic_metrics.py

Output
------
- Plotted rank histograms and fractions of observations outside the ensembles
  (Figure 16 in the manuscript).
"""

from collections import defaultdict
import os
import pickle

from matplotlib import pyplot as plt
import numpy as np
import yaml

from pysteps.verification import ensscores

config = yaml.safe_load(open("plot_rank_histograms.yaml", "r"))

fn = os.path.join(config["data_path"], "results_rankhist.dat")
results = pickle.load(open(fn, "rb"))

frac_outside_ensemble = defaultdict(list)

# Plot rank histograms
for nowcast_method in sorted(results.keys()):
    leadtimes = sorted(results[nowcast_method].keys())

    for leadtime in leadtimes:
        r = results[nowcast_method][leadtime]

        rh = ensscores.rankhist_compute(r)
        x = np.linspace(0, 1, r["num_ens_members"] + 1)

        plt.figure()

        plt.bar(
            x, rh, width=1.0 / len(x), align="edge", color="gray", edgecolor="black"
        )

        mean = np.mean(rh)
        plt.plot([x[0], x[-1]], [mean, mean], "k--", lw=1)

        plt.xticks(x[::3] + (x[1] - x[0]), np.arange(1, len(x) + 1)[::3])
        plt.xlim(0, 1 + 1.0 / len(x))
        plt.ylim(0, np.max(rh) * 1.25)

        plt.xlabel("Rank", fontsize=14)
        plt.ylabel("Relative frequency", fontsize=14)

        plt.grid(True, axis="y", ls=":")

        fn = os.path.join(
            config["output_path"],
            f"rankhist_{nowcast_method}_{leadtime:02d}.pdf",
        )
        plt.savefig(fn, bbox_inches="tight")
        plt.close()

        frac_outside_ensemble[nowcast_method].append(rh[0] + rh[-1])

# Plot fractions outside ensembles
plt.figure()

for nowcast_method in sorted(frac_outside_ensemble.keys()):
    plt.plot(
        leadtimes,
        frac_outside_ensemble[nowcast_method],
        "-",
        lw=3,
        label=config["method_labels"][nowcast_method],
    )

plt.legend(fontsize=14)
plt.grid()
plt.xticks(leadtimes)

plt.xlabel("Lead time (minutes)", fontsize=14)
plt.ylabel("Fraction outside", fontsize=14)

fn = os.path.join(
    config["output_path"],
    "rankhist_frac_outside_ensemble.pdf",
)
plt.savefig(fn, bbox_inches="tight")
plt.close()
