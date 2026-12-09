"""Example plots of different nowcasts and observed precipitation (figures 6,
9 and  11 in the manuscript)."""

from datetime import datetime, timedelta
import os

from matplotlib import pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import pyproj

import yaml

from pysteps.visualization.precipfields import plot_precip_field

import datasources
import plotting

config = yaml.safe_load(open("../config/figures/plot_nowcast_examples.yaml", "r"))

timestep = config["nowcasts"]["timestep"]
max_leadtime = config["nowcasts"]["max_leadtime"]
leadtimes = np.arange(timestep, max_leadtime + timestep, timestep)

proj = pyproj.Proj(config["georef"]["projection"])

x1, y1 = proj(config["georef"]["ll_lon"], config["georef"]["ll_lat"])
x2, y2 = proj(config["georef"]["ur_lon"], config["georef"]["ur_lat"])

if config["plotting"]["basemap"]:
    geodata = {}

    geodata["x1"] = x1
    geodata["y1"] = y1
    geodata["x2"] = x2
    geodata["y2"] = y2
    geodata["projection"] = config["georef"]["projection"]
    geodata["yorigin"] = "upper"
else:
    geodata = None

fig_bbox = Bbox([[0.7, 0.3], [5.8, 4.35]])

for event in config["events"].values():
    starttime = datetime.strptime(str(event["starttime"]), "%Y%m%d%H%M")
    endtime = datetime.strptime(str(event["endtime"]), "%Y%m%d%H%M")

    if config["plotting"]["basemap"]:
        ll_x, ll_y = proj(event["ll_lon"], event["ll_lat"])
        ur_x, ur_y = proj(event["ur_lon"], event["ur_lat"])

        raster_bbox = None
        plot_bbox = (ll_x, ll_y, ur_x, ur_y)
    else:
        ll_x, ll_y = event["x_min"], event["y_min"]
        ur_x, ur_y = event["x_max"], event["y_max"]

        raster_bbox = (ll_y, ur_y, ll_x, ur_x)
        plot_bbox = None

    curtime = starttime
    while curtime <= endtime:
        ts = datetime.strftime(curtime, "%Y%m%d%H%M")

        outpath = os.path.join(
            config["output_path"],
            f"{curtime.year}",
            f"{curtime.month:02d}",
            f"{curtime.day:02d}",
        )
        if not os.path.exists(outpath):
            os.makedirs(outpath)

        for leadtime in leadtimes:
            for nowcast_method in config["nowcasts"]["methods"]:
                path = config["nowcasts"]["deterministic_path"]
                filename = datasources.get_opera_composite_filename(
                    config["radar_archive_path"], "NIMBUS", curtime
                )

                if os.path.exists(filename):
                    if "ensemble_mean" in nowcast_method:
                        nowcast_method_ = nowcast_method.replace("_ensemble_mean", "")
                        nowcasts = datasources.read_ensemble_nowcast(
                            curtime,
                            config["nowcasts"]["ensemble_path"],
                            nowcast_method_,
                            [leadtime],
                            config["nowcasts"]["num_ensemble_members"],
                            mean=True,
                            bbox=raster_bbox,
                        )
                    elif "ensemble_members" in nowcast_method:
                        nowcast_method_ = nowcast_method.replace(
                            "_ensemble_members", ""
                        )
                        nowcasts = datasources.read_ensemble_nowcast(
                            curtime,
                            config["nowcasts"]["ensemble_path"],
                            nowcast_method_,
                            [leadtime],
                            config["nowcasts"]["num_ensemble_members"],
                            mean=False,
                            bbox=raster_bbox,
                        )[0, :]
                    elif "observed" not in nowcast_method:
                        path = config["nowcasts"]["deterministic_path"]
                        nowcasts = datasources.read_deterministic_nowcast(
                            curtime,
                            path,
                            nowcast_method,
                            [leadtime],
                            bbox=raster_bbox,
                        )
                    else:
                        continue

                    # if not config["plotting"]["basemap"]:
                    #     nowcasts = nowcasts[:, ll_y:ur_y, ll_x:ur_x]

                    nowcasts[nowcasts < config["plotting"]["min_rain_rate"]] = 0

                    for i in range(
                        min(len(nowcasts), config["plotting"]["num_ensemble_members"])
                    ):
                        fig = plt.figure()
                        ax = fig.gca()
                        if config["plotting"]["basemap"]:
                            ax.set_axis_off()

                        if "ensemble_members" in nowcast_method:
                            fn = f"nowcast_{nowcast_method}_{ts}_{leadtime:03d}_{i+1:02d}.png"
                            selected_nowcast = nowcasts[i]
                        else:
                            fn = f"nowcast_{nowcast_method}_{ts}_{leadtime:03d}.png"
                            selected_nowcast = nowcasts[0]

                        ax = plot_precip_field(
                            selected_nowcast,
                            ax=ax,
                            units="mm/h",
                            bbox=plot_bbox,
                            colorbar=False,
                            geodata=geodata,
                            map_kwargs={"drawlonlatlines": True},
                        )
                        plotting.plot_precip_colorbar(
                            fig,
                            ax,
                            min_rain_rate=config["plotting"]["min_rain_rate"],
                            anchor=(-0.12, 0.5),
                        )

                        plt.savefig(
                            os.path.join(outpath, fn),
                            bbox_inches=fig_bbox,
                            # bbox_inches="tight",
                            # pad_inches=0.2,
                            dpi=300,
                        )

                        plt.close()

            for obs_leadtime in [0, int(leadtime)]:
                try:
                    obs = datasources.read_opera_composite(
                        config["radar_archive_path"],
                        "nimbus",
                        curtime + timedelta(minutes=obs_leadtime),
                        bbox=raster_bbox,
                    )

                    # if not config["plotting"]["basemap"]:
                    #     obs = obs[ll_y:ur_y, ll_x:ur_x]

                    obs[obs < config["plotting"]["min_rain_rate"]] = 0

                    fig = plt.figure()
                    ax = fig.gca()
                    if config["plotting"]["basemap"]:
                        ax.set_axis_off()

                    ax = plot_precip_field(
                        obs,
                        ax=ax,
                        units="mm/h",
                        bbox=plot_bbox,
                        colorbar=False,
                        geodata=geodata,
                        map_kwargs={"drawlonlatlines": True},
                    )
                    plotting.plot_precip_colorbar(
                        fig,
                        ax,
                        min_rain_rate=config["plotting"]["min_rain_rate"],
                        anchor=(-0.12, 0.5),
                    )

                    fn = f"observed_{ts}_{obs_leadtime:03d}.png"
                    plt.savefig(
                        os.path.join(outpath, fn),
                        bbox_inches=fig_bbox,
                        # bbox_inches="tight",
                        # pad_inches=0.2,
                        dpi=300,
                    )

                    plt.close()
                except FileNotFoundError:
                    pass

        curtime = curtime + timedelta(minutes=15)
