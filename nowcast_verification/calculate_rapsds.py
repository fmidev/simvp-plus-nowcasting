"""Calculate radially averaged power spectra (RAPSD) of selected nowcasts and
the corresponding observations.

Configuration files
-------------------
- config/datasources.yaml
- config/nowcast_verification/calculate_rapsds.yaml

Input
-----
- yaml file containing event definitions
- Nowcasts produced by running generate_nowcasts.py
- OPERA rain rate composites in ODIM HDF5 format

Output
------
- pickle files containing the RAPSDs calculated for the selected events and
  nowcasts
"""

from collections import defaultdict
from datetime import datetime, timedelta
import os
import pickle

import numpy as np
import yaml

from pysteps.utils.spectral import rapsd as calculate_rapsd

import datasources
import util

config = yaml.safe_load(open("config/nowcast_verification/calculate_rapsds.yaml", "r"))

nowcast_methods = config["nowcasts"]["methods"]
max_leadtime = config["nowcasts"]["num_timesteps"] * 15
leadtimes = list(range(15, max_leadtime + 15, 15))

config_datasources = yaml.safe_load(open("config/datasources.yaml", "r"))
config_datasource = config_datasources[config["input"]["datasource"]]

events = yaml.safe_load(open(config["input"]["event_file"], "r"))

if config["excluded_time_intervals"] is not None:
    f = lambda s: datetime.strptime(s, "%Y%m%d%H%M")
    excluded_time_intervals = [
        [f(ti[0]), f(ti[1])] for ti in config["excluded_time_intervals"]
    ]
else:
    excluded_time_intervals = []

results = defaultdict(lambda: defaultdict(list))

for event_name in events.keys():
    event = events[event_name]

    starttime = datetime.strptime(str(event["starttime"]), "%Y%m%d%H%M")
    endtime = datetime.strptime(str(event["endtime"]), "%Y%m%d%H%M")

    bbox = util.get_bounding_box(
        event["ll_lon"], event["ll_lat"], event["ur_lon"], event["ur_lat"], config
    )

    curtime = starttime
    while curtime <= endtime:
        curtime_excluded = False
        for et in excluded_time_intervals:
            if curtime >= et[0] and curtime <= et[1]:
                curtime_excluded = True
                break

        if curtime_excluded:
            curtime = curtime + timedelta(minutes=15)
            continue

        try:
            obs_raster = datasources.read_opera_composite(
                config_datasource["path"], "NIMBUS", curtime
            )

            print(
                f"{curtime}: read observations",
                flush=True,
            )

            obs_raster[~np.isfinite(obs_raster)] = 0
            obs_raster[
                obs_raster < config["input_processing"]["zero_rain_rate_threshold"]
            ] = 0

            rapsd, freq = calculate_rapsd(
                obs_raster,
                fft_method=np.fft,
                return_freq=True,
                normalize=False,
            )
            results["observed"][0].append(rapsd)

            print(f"Calculated RAPSD for {curtime} / observed", flush=True)
        except FileNotFoundError:
            print(f"{curtime}: observations not found", flush=True)
            continue

        for nowcast_method in nowcast_methods:
            try:
                for leadtime in leadtimes:
                    if "ensemble" not in nowcast_method:
                        # nowcast_path = os.path.join(
                        #     config["input"]["nowcast_path"], nowcast_method
                        # )
                        nowcast_raster = datasources.read_deterministic_nowcast(
                            curtime,
                            config["input"]["nowcast_path"],
                            nowcast_method,
                            [leadtime],
                        )[0]
                    elif "ensemble" in nowcast_method:
                        if "ensemble_mean" in nowcast_method:
                            # nowcast_path = os.path.join(
                            #     config["input"]["ensemble_nowcast_path"],
                            #     nowcast_method.replace("_ensemble_mean", ""),
                            # )
                            nowcast_method_ = nowcast_method.replace(
                                "_ensemble_mean", ""
                            )
                            nowcast_raster = datasources.read_ensemble_nowcast(
                                curtime,
                                config["input"]["ensemble_nowcast_path"],
                                nowcast_method_,
                                [leadtime],
                                num_ensemble_members=config["nowcasts"][
                                    "num_ensemble_members"
                                ],
                                mean=True,
                            )[0]
                        elif "ensemble_member" in nowcast_method:
                            # nowcast_path = os.path.join(
                            #     config["input"]["ensemble_nowcast_path"],
                            #     nowcast_method.replace("_ensemble_member", ""),
                            # )
                            nowcast_method_ = nowcast_method.replace(
                                "_ensemble_member", ""
                            )
                            nowcast_raster = datasources.read_ensemble_nowcast(
                                curtime,
                                config["input"]["ensemble_nowcast_path"],
                                nowcast_method_,
                                [leadtime],
                                num_ensemble_members=1,
                            )[0, 0, :]
                        else:
                            raise ValueError(f"unknown nowast method {nowcast_method}")

                    nowcast_raster[~np.isfinite(nowcast_raster)] = 0
                    nowcast_raster[
                        nowcast_raster
                        < config["input_processing"]["zero_rain_rate_threshold"]
                    ] = 0

                    rapsd, freq = calculate_rapsd(
                        nowcast_raster,
                        fft_method=np.fft,
                        return_freq=True,
                        normalize=False,
                    )
                    results[nowcast_method][leadtime].append(rapsd)

                    print(
                        f"Calculated RAPSD for {curtime} / {nowcast_method} / {leadtime}",
                        flush=True,
                    )
            except FileNotFoundError:
                print(
                    f"{curtime} / {leadtime} / {nowcast_method}: nowcast files missing",
                    flush=True,
                )
                continue

        curtime = curtime + timedelta(minutes=15)

results["freq"] = freq

fn = os.path.join(config["output"]["path"], "results_rapsd.dat")
pickle.dump(util.defaultdict_to_dict(results), open(fn, "wb"))
