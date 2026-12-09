"""Plot ETS, POD, FAR and BIAS and the longest useful lead times based on POD
and FAR.

Configuration files
-------------------
- config/figures/verification/plot_det_cat_metrics.yaml

Input
-----
- Verification results produced by running calculate_deterministic_metrics.py

Output
------
- Plots of ETS, POD, FAR and BIAS and the corresponding maximum useful lead
  times (figures 12, 13 and A6 in the manuscript).
"""

from collections import defaultdict
import os
import pickle

from matplotlib import pyplot as plt
import numpy as np
import yaml

from pysteps.verification import detcatscores

config = yaml.safe_load(open("plot_det_cat_metrics.yaml", "r"))

fn = os.path.join(config["paths"]["data"], "results_det_cat.dat")
results_det_cat = pickle.load(open(fn, "rb"))

max_leadtime_index = defaultdict(lambda: defaultdict(dict))

for threshold in results_det_cat.keys():
    for nowcast_method in results_det_cat[threshold].keys():
        if not nowcast_method in config["method_labels"]:
            continue

        pod_values = []
        far_values = []

        leadtimes = sorted(results_det_cat[threshold][nowcast_method].keys())
        for leadtime in leadtimes:
            pod_values.append(
                detcatscores.det_cat_fct_compute(
                    results_det_cat[threshold][nowcast_method][leadtime],
                    scores=["POD"],
                )["POD"]
            )
            far_values.append(
                detcatscores.det_cat_fct_compute(
                    results_det_cat[threshold][nowcast_method][leadtime],
                    scores=["FAR"],
                )["FAR"]
            )

        pod_values = np.array(pod_values)
        far_values = np.array(far_values)

        mask = np.logical_and(pod_values > 0.5, far_values < 0.5)
        idx = np.where(mask)[0]
        if len(idx) > 0:
            max_leadtime_index[nowcast_method][threshold] = np.max(np.where(mask)[0])
        else:
            max_leadtime_index[nowcast_method][threshold] = None

# Plot ETS, POD, FAR and BIAS
for threshold in results_det_cat.keys():
    for metric in ["ETS", "POD", "FAR", "BIAS"]:
        plt.figure()

        min_value = 1e6
        max_value = -1e6

        i = 0
        nowcast_methods = sorted(results_det_cat[threshold].keys())
        sel_nowcast_methods = []

        for nowcast_method in nowcast_methods:
            if not nowcast_method in config["method_labels"]:
                continue

            values = []

            leadtimes = sorted(results_det_cat[threshold][nowcast_method].keys())
            sel_leadtimes = []

            for leadtime in leadtimes:
                if leadtime > 120:
                    break
                values.append(
                    detcatscores.det_cat_fct_compute(
                        results_det_cat[threshold][nowcast_method][leadtime],
                        scores=[metric],
                    )[metric]
                )
                sel_leadtimes.append(leadtime)

            ls = config["plotting"]["linestyles"][i]
            mr = config["plotting"]["markers"][i]
            plt.plot(
                sel_leadtimes,
                values,
                linestyle=ls,
                marker=mr,
                label=config["method_labels"][nowcast_method],
                lw=config["plotting"]["linewidth"],
            )

            min_value = min(min_value, np.nanmin(values))
            max_value = max(max_value, np.nanmax(values))

            sel_nowcast_methods.append(nowcast_method)

            i += 1

        idx = [
            max_leadtime_index[m][threshold]
            for m in sel_nowcast_methods
            if max_leadtime_index[m][threshold] is not None
        ]
        if len(idx) > 0:
            idx = np.max(idx)
            max_leadtime = leadtimes[idx]
            plt.plot(
                [max_leadtime, max_leadtime],
                [min_value, max_value],
                "--",
                color="gray",
                linewidth=2,
                zorder=-1000,
            )

        plt.xticks(sel_leadtimes)

        plt.xlabel("Lead time (minutes)", fontsize=14)
        plt.ylabel(metric, fontsize=14)

        plt.legend(fontsize=14)
        plt.grid()

        thr = int(threshold) if int(threshold) == threshold else threshold
        fn = os.path.join(config["paths"]["output"], f"{metric}_{thr}.pdf")
        plt.savefig(fn, bbox_inches="tight")
        plt.close()

# Plot the longest useful lead times based on the condition that POD > 0.5 and
# FAR < 0.5
plt.figure()

i = 0
for nowcast_method in sorted(max_leadtime_index.keys()):
    thresholds = []
    values = []

    for threshold in sorted(max_leadtime_index[nowcast_method].keys()):
        idx = max_leadtime_index[nowcast_method][threshold]
        thresholds.append(threshold)
        if idx is not None:
            lt = leadtimes[idx]
            values.append(lt)
        else:
            values.append(np.nan)

    ls = config["plotting"]["linestyles"][i]
    mr = config["plotting"]["markers"][i]
    plt.plot(
        thresholds,
        values,
        linestyle=ls,
        marker=mr,
        label=config["method_labels"][nowcast_method],
        lw=config["plotting"]["linewidth"],
    )

    i += 1

plt.xlim(0.5, config["plotting"]["max_leadtime_max_rain_rate"])

plt.xlabel("Rain rate threshold (mm/h)", fontsize=14)
plt.ylabel("MULT (minutes)", fontsize=14)

plt.legend(fontsize=14)
plt.grid()

fn = "POD_FAR_max_leadtimes.pdf"
fn = os.path.join(config["paths"]["output"], fn)
plt.savefig(fn, bbox_inches="tight")
plt.close()
