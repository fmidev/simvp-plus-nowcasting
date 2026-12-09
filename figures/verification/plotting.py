"""Utility methods for plotting verification metrics."""

import os

from matplotlib import pyplot as plt


def plot_reliability_diagram(
    x,
    y,
    reldiag_type,
    nowcast_method,
    leadtime,
    threshold,
    output_path,
    labels=None,
):
    plt.figure()

    if labels == None:
        labels = [None] * len(x)

    for x_, y_, label in zip(x, y, labels):
        plt.plot(x_, y_, "o-", label=label, lw=3)

    plt.plot([0, 1], [0, 1], "--", color="gray")

    if len(x) > 1:
        plt.legend(fontsize=14)

    plt.grid()

    plt.xlabel("Forecast probability", fontsize=14)
    plt.ylabel("Observed relative frequency", fontsize=14)

    fn = f"reldiag_{reldiag_type}_{nowcast_method}"

    if leadtime is not None:
        fn += f"_{leadtime:02d}"
    if threshold is not None:
        threshold = str(int(threshold) if threshold == int(threshold) else threshold)
        fn += f"_{threshold}"
    fn += ".png"

    fn = os.path.join(output_path, fn)
    plt.savefig(fn, bbox_inches="tight", dpi=300)
    plt.close()


def plot_rocs(
    x,
    y,
    labels,
    plot_type,
    nowcast_method,
    output_path,
    fixed_leadtime=None,
    fixed_threshold=None,
    prob_thrs=None,
):
    plt.figure()

    for i, (x_, y_, label) in enumerate(zip(x, y, labels)):
        plt.plot(x_, y_, "o-", label=label, lw=3)

        if prob_thrs is not None and i == 0:
            plt.text(x_[1] - 0.01, y_[1] + 0.04, prob_thrs[0][1], fontsize=12)

    plt.xlabel("POFD", fontsize=14)
    plt.ylabel("POD", fontsize=14)

    fn = f"ROC_curves_{plot_type}_{nowcast_method}"

    if fixed_leadtime is not None:
        fn += f"_{fixed_leadtime:02d}"
    if fixed_threshold is not None:
        thr = str(
            int(fixed_threshold)
            if fixed_threshold == int(fixed_threshold)
            else fixed_threshold
        )
        fn += f"_{thr}"
    fn += ".pdf"

    plt.legend(fontsize=14)
    plt.grid()

    fn = os.path.join(output_path, fn)
    plt.savefig(fn, bbox_inches="tight")
    plt.close()
