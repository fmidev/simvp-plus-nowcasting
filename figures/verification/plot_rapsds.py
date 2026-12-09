"""Plot RAPSD curves.

Configuration files
-------------------
- config/figures/verification/plot_rapds_diagrams.yaml

Input
-----
- Verification results produced by running calculate_rapsds.py

Output
------
- Plotted RAPSD curves (figures 19 and A7 in the manuscript).
"""

from collections import defaultdict
import os
import pickle

from matplotlib import pyplot as plt
import numpy as np

import yaml

# from matplotlib import rc
# rc("text", usetex=True)

config = yaml.safe_load(open("plot_rapsds.yaml", "r"))

analysis_types = config["analysis_types"]

fn = os.path.join(config["analysis_path"], "results_rapsd.dat")
analysis = pickle.load(open(fn, "rb"))

freq = analysis["freq"]

if config["normalize_rapsds"]:
    normalize_rapsd = lambda x: x / np.sum(x[1:])
else:
    normalize_rapsd = lambda x: x

obs_mean_rapsd = np.nanmean(
    np.stack([normalize_rapsd(x) for x in analysis["observed"][0]]), axis=0
)

useful_scales = defaultdict(list)
# leadtimes = sorted(set(analysis.keys()).difference({"freq"}))
# TODO: don't hard-code this
leadtimes = np.arange(15, 195, 15)

text_bbox = {"boxstyle": "round", "facecolor": "white", "alpha": 0.75}

for leadtime in leadtimes:
    fig = plt.figure()
    ax = fig.gca()

    method_index = 0

    for (
        nowcast_method
    ) in analysis_types:  # sorted(set(analysis[leadtime].keys()).difference({"obs"})):
        if (
            not nowcast_method in analysis_types
            or not nowcast_method in config["method_labels"].keys()
            or not nowcast_method in analysis.keys()
        ):
            continue

        nowcast_mean_rapsd = np.nanmean(
            np.stack([normalize_rapsd(x) for x in analysis[nowcast_method][leadtime]]),
            axis=0,
        )
        plt.plot(
            np.log10(freq),
            np.log10(nowcast_mean_rapsd),
            label=config["method_labels"][nowcast_method],
            color=config["curve_colors"][method_index],
            lw=1.5,
        )

        text_bbox["facecolor"] = config["curve_colors"][method_index]
        plt.text(
            np.log10(0.62),
            np.log10(nowcast_mean_rapsd[-1]) + config["text_y_pos_adj"][method_index],
            f"{nowcast_mean_rapsd[-1]:.4f}",
            fontsize=10,
            bbox=text_bbox,
        )

        variance_ratios = nowcast_mean_rapsd / obs_mean_rapsd
        if np.any(variance_ratios < 0.5):
            first_idx_below_half = np.min(np.where(variance_ratios < 0.5)[0])
            if leadtime > 0:
                useful_scales[nowcast_method].append(1 / freq[first_idx_below_half])

        method_index += 1

    plt.plot(
        np.log10(freq),
        np.log10(obs_mean_rapsd),
        label="Observed",
        color=config["curve_colors"][method_index],
        lw=1.5,
    )

    text_bbox["facecolor"] = config["curve_colors"][method_index]
    plt.text(
        np.log10(0.62),
        np.log10(obs_mean_rapsd[-1]) + config["text_y_pos_adj"][method_index],
        f"{obs_mean_rapsd[-1]:.4f}",
        fontsize=10,
        bbox=text_bbox,
    )

    # plt.legend(fontsize=12)

    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(
        [handles[i] for i in config["legend_order"]],
        [labels[i] for i in config["legend_order"]],
        fontsize=12,
    )
    ax.grid(True)

    wavelength_ticks = np.array([500, 250, 100, 50, 25, 10, 5, 2])
    freq_ticks = 1 / wavelength_ticks
    ax.set_xticks(np.log10(freq_ticks))
    ax.set_xticklabels(wavelength_ticks)

    ax.set_xlabel("Wavelength (km)", fontsize=14)
    ax.set_ylabel(
        r"RAPSD $\left[\log_{10}\left(\frac{(mm/h)^2}{km}\right)\right]$", fontsize=14
    )
    # ax.set_ylabel(r"$\log_{10}(\rm{RAPSD})$ $\left(\frac{(mm/h)^2}{km}\right)$", fontsize=14)

    outfn = os.path.join(config["output_path"], f"RAPSD_{leadtime:02d}.pdf")
    plt.savefig(outfn, bbox_inches="tight")

plt.figure()
for nowcast_method in useful_scales.keys():
    if not nowcast_method in analysis_types:
        continue
    plt.plot(
        leadtimes,
        useful_scales[nowcast_method],
        lw=1.5,
        label=config["method_labels"][nowcast_method],
    )

plt.ylim(bottom=0)

plt.grid()
plt.legend(fontsize=12)

plt.xlabel("Lead time (minutes)", fontsize=14)
plt.ylabel("Smallest useful scale (km)", fontsize=14)

outfn = os.path.join(config["output_path"], "useful_scales.pdf")
plt.savefig(outfn, bbox_inches="tight")
