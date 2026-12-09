"""Plot the figures produced by running plot_nowcast_examples.py in a table
(figures A2-A4 in the manuscript). When running plot_nowcast_examples.py, set
basemap to 'false' in the configuration file."""

from datetime import datetime
import os

import matplotlib as mpl

mpl.rcParams["axes.linewidth"] = 0.3
from matplotlib import image as mpimg, pyplot as plt

import yaml

import plotting

config = yaml.safe_load(
    open("../config/figures/plot_nowcast_time_series_table.yaml", "r")
)

nowcast_time = datetime.strptime(config["nowcast_time"], "%Y%m%d%H%M")
cr = config["nowcast_crop_rects"][config["nowcast_time"]]

fig, axs = plt.subplots(
    len(config["nowcast_methods"]), config["num_nowcast_time_steps"], figsize=(14, 6)
)

for i, nowcast_method in enumerate(config["nowcast_methods"]):
    for j, timestep in enumerate(range(config["num_nowcast_time_steps"])):
        leadtime = (j + 1) * 15

        if nowcast_method != "observed":
            filename = (
                f"nowcast_{nowcast_method}_{config['nowcast_time']}_{leadtime:03d}"
            )
            if "ensemble_members" in nowcast_method:
                filename += "_01"
            filename += ".png"
        else:
            filename = f"observed_{config['nowcast_time']}_{leadtime:03d}.png"

        filename = os.path.join(
            config["nowcast_plot_path"],
            f"{nowcast_time.year}",
            f"{nowcast_time.month:02d}",
            f"{nowcast_time.day:02d}",
            filename,
        )

        if os.path.exists(filename):
            data = mpimg.imread(filename)

            data = data[cr[0] : cr[1], cr[2] : cr[3]]

            axs[i, j].imshow(data)

            axs[i, j].set_xticks([])
            axs[i, j].set_yticks([])

            if i == 0:
                axs[i, j].set_xlabel(f"{leadtime}", fontsize=8)
                axs[i, j].xaxis.set_label_position("top")
            if j == 0:
                axs[i, j].set_ylabel(
                    config["method_labels"][nowcast_method], fontsize=6
                )

plotting.plot_precip_colorbar(
    fig, axs, min_rain_rate=config["min_rain_rate"], anchor=(1.2, 0.5)
)

plt.suptitle("Lead time (minutes)", fontsize=10, x=0.62, y=0.94)
plt.subplots_adjust(wspace=-0.8, hspace=0.1)

fn = os.path.join(
    config["output_path"], f"nowcast_time_series_{config['nowcast_time']}.png"
)
plt.savefig(fn, dpi=config["dpi"], bbox_inches="tight")
