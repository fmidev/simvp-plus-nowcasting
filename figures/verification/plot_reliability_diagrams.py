"""Plot reliability diagrams.

Configuration files
-------------------
- config/figures/verification/plot_reliability_diagrams.yaml

Input
-----
- Verification results produced by running calculate_probabilistic_metrics.py

Output
------
- Plotted reliability diagrams (Figure 15 in the manuscript).
"""

import os
import pickle

import yaml

from pysteps.verification import probscores

import plotting

config = yaml.safe_load(open("plot_reliability_diagrams.yaml", "r"))

fn = os.path.join(config["verification_path"], "results_reldiag.dat")
verif_results = pickle.load(open(fn, "rb"))

# For selected lead times plot reliability diagrams with different thresholds
to_int = lambda x: int(x) if int(x) == x else x

for nowcast_method in config["nowcast_methods"]:
    for leadtime in config["fixed_lead_times"]:
        x_vals = []
        y_vals = []

        sel_thresholds = []

        thresholds = verif_results[nowcast_method][leadtime].keys()
        for threshold in thresholds:
            if threshold in config["plotted_thresholds"]:
                r = verif_results[nowcast_method][leadtime][threshold]
                x, y = probscores.reldiag_compute(r)
                x_vals.append(x)
                y_vals.append(y)
                sel_thresholds.append(threshold)

        plotting.plot_reliability_diagram(
            x_vals,
            y_vals,
            "fixed_lead_time",
            nowcast_method,
            leadtime,
            None,
            config["output_path"],
            labels=[to_int(v) for v in sel_thresholds],
        )

# For selected thresholds plot reliability diagrams with different lead times
for nowcast_method in config["nowcast_methods"]:
    leadtimes = verif_results[nowcast_method].keys()
    for threshold in config["fixed_thresholds"]:
        x_vals = []
        y_vals = []

        sel_leadtimes = []

        for leadtime in leadtimes:
            if leadtime in config["plotted_lead_times"]:
                r = verif_results[nowcast_method][leadtime][threshold]
                x, y = probscores.reldiag_compute(r)
                x_vals.append(x)
                y_vals.append(y)
                sel_leadtimes.append(leadtime)

        plotting.plot_reliability_diagram(
            x_vals,
            y_vals,
            "fixed_threshold",
            nowcast_method,
            None,
            threshold,
            config["output_path"],
            labels=[str(v) for v in sel_leadtimes],
        )
