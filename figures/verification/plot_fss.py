"""Plot the fractions skill scores (FSS).

Configuration files
-------------------
- config/figures/verification/plot_fss.yaml

Input
-----
- Verification results produced by running calculate_deterministic_metrics.py

Output
------
- Plots of FSS and the corresponding maximum useful lead times (figures 17 and
  18 in the manuscript).
"""

from collections import defaultdict
import os
import pickle

from matplotlib import cm, colors, pyplot as plt
import numpy as np
import yaml

from pysteps.verification import spatialscores

config = yaml.safe_load(open("plot_fss.yaml", "r"))

fn = os.path.join(config["paths"]["data"], "results_fss.dat")
results = pickle.load(open(fn, "rb"))

leadtimes = sorted(results.keys())
nowcast_methods = set()
scales = set()
thresholds = set()

# Plot FSS with respect to lead time with different combinations of
# precipitation intensity thresholds and window sizes.

fss_values = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

for leadtime in sorted(results.keys()):
    for nowcast_method in results[leadtime].keys():
        if not nowcast_method in config["method_labels"].keys():
            continue

        nowcast_methods.add(nowcast_method)

        for threshold in results[leadtime][nowcast_method].keys():
            for scale in results[leadtime][nowcast_method][threshold].keys():
                fss = results[leadtime][nowcast_method][threshold][scale]
                v = spatialscores.fss_compute(fss)
                fss_values[threshold][scale][nowcast_method].append(v)

                scales.add(scale)

            thresholds.add(threshold)

max_leadtimes = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))

for threshold in fss_values.keys():
    for scale in fss_values[threshold].keys():
        for nowcast_method in fss_values[threshold][scale].keys():
            if not nowcast_method in config["method_labels"]:
                continue

            leadtime_index = 0
            for fss_value in fss_values[threshold][scale][nowcast_method]:
                if fss_value < 0.5:
                    break
                leadtime_index += 1

            if leadtime_index > 0:
                max_leadtimes[threshold][scale][nowcast_method] = leadtimes[
                    leadtime_index - 1
                ]
            else:
                max_leadtimes[threshold][scale][nowcast_method] = -1

for threshold_index, threshold in enumerate(fss_values.keys()):
    for scale in fss_values[threshold].keys():
        plt.figure()

        methods = sorted(fss_values[threshold][scale].keys())

        min_value = 1e6
        max_value = 1e-6

        for method_index, method in enumerate(methods):
            ls = config["plotting"]["markers"][method_index] + "-"
            vals = fss_values[threshold][scale][method]
            plt.plot(leadtimes, vals, ls, label=config["method_labels"][method], lw=3)

            min_value = min(min_value, np.nanmin(vals))
            max_value = max(max_value, np.nanmax(vals))

        max_leadtime = np.max(
            [max_leadtimes[threshold][scale][method] for method in methods]
        )
        if max_leadtime > 0:
            plt.plot(
                [max_leadtime, max_leadtime],
                [min_value, max_value],
                "--",
                color="gray",
                linewidth=2,
                zorder=-1000,
            )

        plt.xticks(leadtimes)

        plt.xlabel("Lead time (minutes)", fontsize=14)
        plt.ylabel("FSS", fontsize=14)

        plt.legend(fontsize=14)
        plt.grid()

        thr = int(threshold) if int(threshold) == threshold else threshold
        scale = scale * config["input"]["spatial_scale"]
        scl = int(scale) if int(scale) == scale else scale

        fn = f"FSS_{thr}_{scl}.pdf"
        fn = os.path.join(config["paths"]["output"], fn)
        plt.savefig(fn, bbox_inches="tight")
        plt.close()

# Plot gridded estimates of maximum lead time where FSS > 0.5. Rain rate
# threshold is on the x-axis and window size is on the y-axis.

scales = sorted(list(scales))
thresholds = sorted(list(thresholds))

fss_values = defaultdict(lambda: defaultdict(list))

for leadtime in leadtimes:
    for nowcast_method in nowcast_methods:
        if not nowcast_method in config["method_labels"]:
            continue

        for threshold_index, threshold in enumerate(
            sorted(results[leadtime][nowcast_method].keys())
        ):
            for scale_index, scale in enumerate(
                sorted(results[leadtime][nowcast_method][threshold].keys())
            ):
                fss_obj = results[leadtime][nowcast_method][threshold][scale]
                val = spatialscores.fss_compute(fss_obj)
                fss_values[nowcast_method][(threshold_index, scale_index)].append(val)

max_leadtime_grids = {}

for nowcast_method in nowcast_methods:
    max_leadtime_grid = (
        np.ones((len(scales), len(thresholds))) * config["plotting"]["max_leadtime"]
    )
    for key in fss_values[nowcast_method].keys():
        fss_idx = np.where(np.array(fss_values[nowcast_method][key]) < 0.5)[0]
        if len(fss_idx) > 0:
            leadtime_idx = fss_idx[0]
            max_leadtime_grid[key[1], key[0]] = leadtimes[leadtime_idx]

    max_leadtime_grids[nowcast_method] = max_leadtime_grid

    plt.figure(figsize=(12, 4))

    cmap = cm.viridis
    r = np.arange(-7.5, 202.5, 15)
    norm = colors.BoundaryNorm(r, cmap.N)

    im = plt.imshow(
        max_leadtime_grid,
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        origin="lower",
        extent=(0, len(thresholds), 0, len(scales)),
    )

    to_int = lambda x: int(x) if int(x) == x else x
    remove_decimals = lambda x: [to_int(y) for y in x]

    plt.xticks(
        np.arange(len(thresholds)) + 0.5, remove_decimals(np.array(sorted(thresholds)))
    )
    plt.yticks(
        np.arange(len(scales)) + 0.5,
        remove_decimals(np.array(sorted(scales)) * config["input"]["spatial_scale"]),
    )

    cb = plt.colorbar(im)
    cb.set_ticks(r[:-1] + 7.5, minor=False)
    cb.set_ticks([], minor=True)
    cb.set_label("Max. lead time with useful skill (minutes)")

    plt.xlabel("Rain rate threshold (mm/h)", fontsize=14)
    plt.ylabel("Window size (km)", fontsize=14)

    fn = f"FSS_max_leadtimes_heatmap_{nowcast_method}.pdf"
    fn = os.path.join(config["paths"]["output"], fn)
    plt.savefig(fn, bbox_inches="tight")
    plt.close()

if "extrapolation" in nowcast_methods and "simvp_plus" in nowcast_methods:
    plt.figure(figsize=(12, 4))

    diff = max_leadtime_grids["extrapolation"] - max_leadtime_grids["simvp_plus"]

    cmap = cm.RdBu_r
    r = np.arange(-97.5, 112.5, 15)
    norm = colors.BoundaryNorm(r, cmap.N)

    im = plt.imshow(
        diff,
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        origin="lower",
        extent=(0, len(thresholds), 0, len(scales)),
    )

    to_int = lambda x: int(x) if int(x) == x else x
    remove_decimals = lambda x: [to_int(y) for y in x]

    plt.xticks(
        np.arange(len(thresholds)) + 0.5, remove_decimals(np.array(sorted(thresholds)))
    )
    plt.yticks(
        np.arange(len(scales)) + 0.5,
        remove_decimals(np.array(sorted(scales)) * config["input"]["spatial_scale"]),
    )

    cb = plt.colorbar(im)
    cb.set_ticks(r[:-1] + 7.5, minor=False)
    cb.set_ticks([], minor=True)
    cb.set_label("Difference in max. lead time (minutes)")

    plt.xlabel("Rain rate threshold (mm/h)", fontsize=14)
    plt.ylabel("Window size (km)", fontsize=14)

    fn = "FSS_max_leadtimes_heatmap_difference.pdf"
    fn = os.path.join(config["paths"]["output"], fn)
    plt.savefig(fn, bbox_inches="tight")
    plt.close()
