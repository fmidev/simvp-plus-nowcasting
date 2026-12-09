"""Calculate deterministic verification metrics: ETS, POD, FAR, BIAS and FSS
for the selected nowcasts.

Configuration files
-------------------
- config/nowcast_verification/calculate_deterministic_metrics.yaml

Input
-----
- yaml file containing event definitions
- Nowcasts produced by running generate_nowcasts.py
- OPERA rain rate composites in ODIM HDF5 format

Output
------
- pickle files containing the deterministic verification metrics calculated for
  the selected events and nowcasts
"""

from collections import defaultdict
from datetime import datetime, timedelta
import os
import pickle

import yaml

from pysteps.verification import detcatscores, detcontscores, spatialscores

from nowcast_verification import util as verif_util

import datasources
import util

config = yaml.safe_load(
    open("config/nowcast_verification/calculate_deterministic_metrics.yaml", "r")
)

nowcast_methods = config["nowcasts"]["methods"]
max_leadtime = config["nowcasts"]["num_timesteps"] * 15
leadtimes = list(range(15, max_leadtime + 15, 15))

det_cat_thresholds = config["verification"]["det_cat_thresholds"]
fss_thresholds = config["verification"]["fss_thresholds"]
fss_scales = config["verification"]["fss_scales"]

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


def init_verif_det_cat():
    verif_det_cat = defaultdict(lambda: defaultdict(dict))

    for nowcast_method in nowcast_methods:
        for threshold in det_cat_thresholds:
            for leadtime in leadtimes:
                verif_det_cat[threshold][nowcast_method][leadtime] = (
                    detcatscores.det_cat_fct_init(threshold)
                )

    return verif_det_cat


def init_verif_det_cont():
    verif_det_cont = defaultdict(lambda: defaultdict(dict))

    for nowcast_method in nowcast_methods:
        for threshold in fss_thresholds:
            for leadtime in leadtimes:
                verif_det_cont[nowcast_method][
                    leadtime
                ] = detcontscores.det_cont_fct_init()

    return verif_det_cont


def init_verif_fss():
    verif_fss = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    for nowcast_method in nowcast_methods:
        for threshold in fss_thresholds:
            for scale in fss_scales:
                for leadtime in leadtimes:
                    verif_fss[leadtime][nowcast_method][threshold][scale] = (
                        spatialscores.fss_init(threshold, scale)
                    )

    return verif_fss


verif_det_cat = init_verif_det_cat()
verif_det_cont = init_verif_det_cont()
verif_fss = init_verif_fss()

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

        for leadtime_index, leadtime in enumerate(leadtimes):
            try:
                ref_obs_raster = datasources.read_opera_composite(
                    config_datasource["path"],
                    "NIMBUS",
                    curtime + timedelta(minutes=leadtime),
                )

                print(
                    f"{curtime} / {leadtime}: read reference observations",
                    flush=True,
                )

                ref_obs_raster = ref_obs_raster[bbox[0] : bbox[1], bbox[2] : bbox[3]]
                ref_obs_raster[
                    ref_obs_raster
                    < config["input_processing"]["zero_rain_rate_threshold"]
                ] = 0
            except IOError:
                print(f"{curtime} / {leadtime}: reference observations not found")
                continue

            for nowcast_method in nowcast_methods:
                try:
                    if nowcast_method == "persistence":
                        nowcast_raster = verif_util.get_persistence_nowcast(
                            curtime, config_datasource, 1, bbox=bbox
                        )[0]
                    else:
                        if "ensemble_mean" not in nowcast_method:
                            nowcast_raster = datasources.read_deterministic_nowcast(
                                curtime,
                                config["input"]["nowcast_path"],
                                nowcast_method,
                                [leadtime],
                            )[0]
                        else:
                            nowcast_method_ = nowcast_method.replace(
                                "_ensemble_mean", ""
                            )
                            nowcast_raster = datasources.read_ensemble_nowcast(
                                curtime,
                                config["input"]["ensemble_nowcast_path"],
                                nowcast_method_,
                                [leadtime],
                                config["nowcasts"]["num_ensemble_members"],
                                mean=True,
                            )[0]

                        nowcast_raster = nowcast_raster[
                            bbox[0] : bbox[1], bbox[2] : bbox[3]
                        ]

                    print(
                        f"{curtime} / {leadtime} / {nowcast_method}: read nowcast file",
                        flush=True,
                    )

                    nowcast_raster[
                        nowcast_raster
                        < config["input_processing"]["zero_rain_rate_threshold"]
                    ] = 0

                    for threshold in det_cat_thresholds:
                        detcatscores.det_cat_fct_accum(
                            verif_det_cat[threshold][nowcast_method][leadtime],
                            nowcast_raster,
                            ref_obs_raster,
                        )
                        detcontscores.det_cont_fct_accum(
                            verif_det_cont[nowcast_method][leadtime],
                            nowcast_raster,
                            ref_obs_raster,
                        )

                        print(
                            f"{curtime} / {leadtime} / {nowcast_method} / {threshold}: accumulated categorical metrics",
                            flush=True,
                        )

                    for threshold in fss_thresholds:
                        for scale in fss_scales:
                            spatialscores.fss_accum(
                                verif_fss[leadtime][nowcast_method][threshold][scale],
                                nowcast_raster,
                                ref_obs_raster,
                            )

                            print(
                                f"{curtime} / {leadtime} / {nowcast_method} / {threshold} / {scale}: accumulated FSS metrics",
                                flush=True,
                            )
                except FileNotFoundError:
                    print(
                        f"{curtime} / {leadtime} / {nowcast_method}: nowcast files missing",
                        flush=True,
                    )
                    continue

        curtime = curtime + timedelta(minutes=15)

fn = os.path.join(config["output"]["path"], "results_det_cat.dat")
pickle.dump(util.defaultdict_to_dict(verif_det_cat), open(fn, "wb"))

fn = os.path.join(config["output"]["path"], "results_det_cont.dat")
pickle.dump(util.defaultdict_to_dict(verif_det_cont), open(fn, "wb"))

fn = os.path.join(config["output"]["path"], "results_fss.dat")
pickle.dump(util.defaultdict_to_dict(verif_fss), open(fn, "wb"))
