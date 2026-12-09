"""Plot Figure A5 in the manuscript showing the cumulative distribution
functions (CDFs) of the raw and CDF-transformed SimVP nowcasts and the
corresponding observed rain rate field."""

from datetime import datetime, timedelta
import os

from matplotlib import pyplot as plt
import numpy as np
import yaml

import datasources

config = yaml.safe_load(open("../config/figures/plot_cdf_transform.yaml", "r"))

nowcast_start_time = datetime.strptime(config["time"], "%Y%m%d%H%M")
nowcast_target_time = nowcast_start_time + timedelta(minutes=config["leadtime"])

config_datasource = yaml.safe_load(open("../config/datasources.yaml", "r"))[
    "opera_nimbus_rain_rate"
]


def read_nowcast(method, mask=None):
    filename = f"nowcast_{method}_{nowcast_start_time.year}{nowcast_start_time.month:02d}{nowcast_start_time.day:02d}{nowcast_start_time.hour:02d}{nowcast_start_time.minute:02d}_{config['leadtime']:03d}.npz"
    filename = os.path.join(
        config["nowcast_path"],
        f"{nowcast_start_time.year}",
        f"{nowcast_start_time.month:02d}",
        f"{nowcast_start_time.day:02d}",
        filename,
    )

    nowcast = np.load(filename)["nowcast"]

    if config["crop_rect"] is not None:
        nowcast = nowcast[
            config["crop_rect"][0] : config["crop_rect"][1],
            config["crop_rect"][2] : config["crop_rect"][3],
        ]

    if mask is not None:
        nowcast = nowcast[mask]

    return sorted(nowcast.flatten())


def read_obs():
    obs = datasources.read_opera_composite(
        config_datasource["path"],
        "NIMBUS",
        nowcast_target_time,
        bbox=config["crop_rect"],
    )

    # if config["crop_rect"] is not None:
    #     obs = obs[
    #         config["crop_rect"][0] : config["crop_rect"][1],
    #         config["crop_rect"][2] : config["crop_rect"][3],
    #     ]

    if config["use_obs_mask"]:
        mask = np.isfinite(obs)
        obs = obs[mask]
    else:
        obs[~np.isfinite(obs)] = 0
        obs = obs.flatten()
        mask = None

    return sorted(obs), mask


obs_values, obs_mask = read_obs()

nowcast_values_p = read_nowcast("simvp_plus", mask=obs_mask)
nowcast_values_np = read_nowcast("simvp_plus_np", mask=obs_mask)

plt.figure()

plt.plot(
    nowcast_values_np,
    np.arange(len(nowcast_values_np)) / len(nowcast_values_np),
    "r-",
    label="Raw nowcast",
)
plt.plot(
    nowcast_values_p,
    np.arange(len(nowcast_values_p)) / len(nowcast_values_p),
    "g-",
    label="Transformed nowcast",
)
plt.plot(
    obs_values, np.arange(len(obs_values)) / len(obs_values), "b-", label="Observed"
)

plt.xlim(config["plot_x_range"][0], config["plot_x_range"][1])
plt.ylim(config["plot_y_range"][0], config["plot_y_range"][1])

plt.legend(fontsize=14)
plt.grid()

plt.xlabel("Rain rate (mm/h)", fontsize=14)
plt.ylabel("Cumulative frequency", fontsize=14)

plt.savefig("cdf_transform.pdf", bbox_inches="tight")
plt.close()
