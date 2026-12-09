"""Plot ROC curves and areas under the curves (AUC).

Configuration files
-------------------
- config/figures/verification/plot_roc_curves.yaml

Input
-----
- Verification results produced by running calculate_probabilistic_metrics.py

Output
------
- Plotted ROC curves and AUC curves (Figure 14 in the manuscript).
"""

from collections import defaultdict
import os
import pickle

from matplotlib import pyplot as plt
import yaml

from pysteps.verification import probscores

from plotting import plot_rocs

config = yaml.safe_load(open("plot_roc_curves.yaml", "r"))

fn = os.path.join(config["data_path"], "results_roc.dat")
results = pickle.load(open(fn, "rb"))

# For selected lead times plot ROC curves with different thresholds
to_int = lambda x: int(x) if int(x) == x else x

for nowcast_method in sorted(results.keys()):
    if not nowcast_method in config["method_labels"].keys():
        continue

    for leadtime in results[nowcast_method].keys():
        x_values = []
        y_values = []
        thresholds = []
        prob_thrs = []

        for i, threshold in enumerate(sorted(results[nowcast_method][leadtime].keys())):
            if threshold in config["selected_thresholds"]:
                r = results[nowcast_method][leadtime][threshold]
                x, y = probscores.ROC_curve_compute(r, compute_area=False)
                x_values.append(x)
                y_values.append(y)

                thresholds.append(threshold)
                prob_thrs.append(r["prob_thrs"])

        plot_rocs(
            x_values,
            y_values,
            [str(to_int(v)) + " mm/h" for v in thresholds],
            "fixed_leadtime",
            nowcast_method,
            config["output_path"],
            fixed_leadtime=leadtime,
            prob_thrs=prob_thrs,
        )

    # For selected thresholds plot ROC curves with different lead times
    for threshold in thresholds:
        x_values = []
        y_values = []
        leadtimes = []
        prob_thrs = []

        for i, leadtime in enumerate(sorted(results[nowcast_method].keys())):
            if leadtime in config["selected_lead_times"]:
                r = results[nowcast_method][leadtime][threshold]
                x, y = probscores.ROC_curve_compute(r, compute_area=False)
                x_values.append(x)
                y_values.append(y)

                leadtimes.append(leadtime)
                prob_thrs.append(r["prob_thrs"])

        plot_rocs(
            x_values,
            y_values,
            [str(v) + " min" for v in leadtimes],
            "fixed_threshold",
            nowcast_method,
            config["output_path"],
            fixed_threshold=threshold,
            prob_thrs=prob_thrs,
        )

# Plot areas under the ROC curves
roc_areas = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
leadtimes = sorted(results[nowcast_method].keys())

for nowcast_method in sorted(results.keys()):
    for leadtime in results[nowcast_method].keys():
        for threshold in results[nowcast_method][leadtime].keys():
            r = results[nowcast_method][leadtime][threshold]
            x, y, area = probscores.ROC_curve_compute(r, compute_area=True)

            roc_areas[threshold][nowcast_method][leadtime] = area

for threshold in roc_areas.keys():
    plt.figure()

    for nowcast_method in sorted(roc_areas[threshold].keys()):
        if nowcast_method in config["method_labels"].keys():
            values = []

            for leadtime in sorted(roc_areas[threshold][nowcast_method]):
                values.append(roc_areas[threshold][nowcast_method][leadtime])

            plt.plot(
                leadtimes,
                values,
                "o-",
                label=config["method_labels"][nowcast_method],
                lw=3,
            )

    plt.legend(fontsize=14)
    plt.grid()

    plt.xticks(leadtimes)

    plt.xlabel("Lead time (minutes)", fontsize=14)
    plt.ylabel("AUC", fontsize=14)

    thr = str(int(threshold) if threshold == int(threshold) else threshold)
    fn = os.path.join(config["output_path"], f"ROC_areas_{thr}.pdf")
    plt.savefig(fn, bbox_inches="tight")
    plt.close()
