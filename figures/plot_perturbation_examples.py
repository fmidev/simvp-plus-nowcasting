"""Plot examples of nowcast errors and their distribution and autocorrelation,
simulated errors and perturbed nowcasts (figures 7, 8 and 9 in the manuscript)."""

from datetime import datetime, timedelta

from matplotlib import pyplot as plt
import numpy as np
import yaml

from pysteps.visualization import precipfields

import datasources
import perturbations

config = yaml.safe_load(open("../config/figures/plot_perturbation_examples.yaml", "r"))

selected_time = datetime.strptime(config["input"]["time"], "%Y%m%d%H%M")

for leadtime in config["output"]["leadtimes"]:
    obs = datasources.read_opera_composite(
        config["input"]["opera_path"], "NIMBUS", selected_time
    )
    obs = obs[
        config["input"]["crop_rect"][0] : config["input"]["crop_rect"][1],
        config["input"]["crop_rect"][2] : config["input"]["crop_rect"][3],
    ]

    nowcast_param_estim = datasources.read_deterministic_nowcast(
        selected_time - timedelta(minutes=leadtime),
        config["input"]["nowcast_path"],
        "simvp_plus",
        [leadtime],
    )[0]

    nowcast_param_estim = nowcast_param_estim[
        config["input"]["crop_rect"][0] : config["input"]["crop_rect"][1],
        config["input"]["crop_rect"][2] : config["input"]["crop_rect"][3],
    ]
    nowcast_param_estim[nowcast_param_estim < config["thresholds"]["rainrate"]] = 0

    errors = obs / nowcast_param_estim
    rain_mask = np.logical_and(
        nowcast_param_estim >= config["thresholds"]["rainrate"],
        obs >= config["thresholds"]["rainrate"],
    )
    errors[~rain_mask] = np.nan

    generator = perturbations.estimate_generator(
        errors, plot_figures=True, leadtime=leadtime
    )

    pert_field = perturbations.generate(
        generator, 1, leadtime, plot_figures=True, leadtime=leadtime
    )

    nowcast = datasources.read_deterministic_nowcast(
        selected_time, config["input"]["nowcast_path"], "simvp_plus", [leadtime]
    )[0]

    nowcast = nowcast[
        config["input"]["crop_rect"][0] : config["input"]["crop_rect"][1],
        config["input"]["crop_rect"][2] : config["input"]["crop_rect"][3],
    ]
    nowcast[nowcast < config["thresholds"]["rainrate"]] = 0

    nowcast_perturbed = nowcast * pert_field

    obs[obs < config["thresholds"]["plotted_rainrate"]] = 0
    precipfields.plot_precip_field(obs)
    plt.savefig(f"uk_event_observed_{leadtime:02d}.png", bbox_inches="tight", dpi=300)
    plt.close()

    nowcast[nowcast < config["thresholds"]["plotted_rainrate"]] = 0
    precipfields.plot_precip_field(nowcast)
    plt.savefig(f"uk_event_nowcast_{leadtime:02d}.png", bbox_inches="tight", dpi=300)
    plt.close()

    nowcast_perturbed[nowcast_perturbed < config["thresholds"]["plotted_rainrate"]] = 0
    precipfields.plot_precip_field(nowcast_perturbed)
    plt.savefig(
        f"uk_event_nowcast_perturbed_{leadtime:02d}.png", bbox_inches="tight", dpi=300
    )
    plt.close()
