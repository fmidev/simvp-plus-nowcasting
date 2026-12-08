"""Calculate ensemble and probabilistic verification metrics: reliability
diagram, ROC, and rank histogram for the selected nowcasts.

Configuration files
-------------------
- config/nowcast_verification/calculate_probabilistic_metrics.yaml

Input
-----
- yaml file containing event definitions
- Ensemble nowcasts produced by running generate_nowcasts.py and
  generate_ensemble_nowcasts.py
- OPERA rain rate composites in ODIM HDF5 format

Output
------
- pickle files containing the probabilistic verification metrics calculated for
  the selected events and nowcasts
"""

from collections import defaultdict
from datetime import datetime, timedelta
import os
import pickle

import yaml

from pysteps.postprocessing.ensemblestats import excprob

from pysteps.verification import ensscores, probscores

import datasources
import util

config = yaml.safe_load(
    open("config/nowcast_verification/calculate_probabilistic_metrics.yaml", "r")
)

nowcast_methods = config["nowcasts"]["methods"]
max_leadtime = config["nowcasts"]["num_timesteps"] * 15
leadtimes = list(range(15, max_leadtime + 15, 15))

reldiag_rain_rate_thresholds = config["verification"]["reliability_diagrams"][
    "rain_rate_thresholds"
]
roc_rain_rate_thresholds = config["verification"]["roc_curves"]["rain_rate_thresholds"]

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


def init_verif():
    if "rank_histogram" in config["verification"]["metrics"]:
        verif_rankhist = defaultdict(lambda: defaultdict(dict))
    else:
        verif_rankhist = None

    if "reliability_diagram" in config["verification"]["metrics"]:
        verif_reldiag = defaultdict(lambda: defaultdict(dict))
    else:
        verif_reldiag = None

    if "ROC_curve" in config["verification"]["metrics"]:
        verif_roc = defaultdict(lambda: defaultdict(dict))
    else:
        verif_roc = None

    for nowcast_method in nowcast_methods:
        if "rank_histogram" in config["verification"]["metrics"]:
            for leadtime in leadtimes:
                # TODO: Implement the min_pct option in pysteps.
                verif_rankhist[nowcast_method][leadtime] = ensscores.rankhist_init(
                    config["nowcasts"]["num_ensemble_members"],
                    X_min=0.5,
                    min_pct=0.5,
                )

        for leadtime in leadtimes:
            if "reliability_diagram" in config["verification"]["metrics"]:
                for threshold in reldiag_rain_rate_thresholds:
                    verif_reldiag[nowcast_method][leadtime][threshold] = (
                        probscores.reldiag_init(threshold, n_bins=10)
                    )
            if "ROC_curve" in config["verification"]["metrics"]:
                for threshold in roc_rain_rate_thresholds:
                    verif_roc[nowcast_method][leadtime][threshold] = (
                        probscores.ROC_curve_init(threshold, n_prob_thrs=11)
                        # probscores.ROC_curve_init(threshold, n_prob_thrs=49)
                    )

    return verif_rankhist, verif_reldiag, verif_roc


verif_rankhist, verif_reldiag, verif_roc = init_verif()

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
            except FileNotFoundError:
                print(f"{curtime} / {leadtime}: reference observations missing")
                continue

            for nowcast_method in nowcast_methods:
                try:
                    nowcast_raster = datasources.read_ensemble_nowcast(
                        curtime,
                        config["input"]["nowcast_path"],
                        nowcast_method,
                        [leadtime],
                        config["nowcasts"]["num_ensemble_members"],
                    )[0]

                    print(
                        f"{curtime} / {leadtime} / {nowcast_method}: read nowcast file",
                        flush=True,
                    )

                    nowcast_raster = nowcast_raster[
                        :, bbox[0] : bbox[1], bbox[2] : bbox[3]
                    ]
                    nowcast_raster[
                        nowcast_raster
                        < config["input_processing"]["zero_rain_rate_threshold"]
                    ] = 0

                    prob_nowcasts = {}

                    for threshold in (
                        reldiag_rain_rate_thresholds + roc_rain_rate_thresholds
                    ):
                        if not threshold in prob_nowcasts.keys():
                            prob_nowcast = excprob(nowcast_raster, threshold)
                            prob_nowcasts[threshold] = prob_nowcast

                    if "reliability_diagram" in config["verification"]["metrics"]:
                        for threshold in reldiag_rain_rate_thresholds:
                            probscores.reldiag_accum(
                                verif_reldiag[nowcast_method][leadtime][threshold],
                                prob_nowcasts[threshold],
                                ref_obs_raster,
                            )

                        print(
                            f"{curtime} / {leadtime} / {nowcast_method}: accumulated reliability diagrams",
                            flush=True,
                        )

                    if "ROC_curve" in config["verification"]["metrics"]:
                        for threshold in roc_rain_rate_thresholds:
                            probscores.ROC_curve_accum(
                                verif_roc[nowcast_method][leadtime][threshold],
                                prob_nowcasts[threshold],
                                ref_obs_raster,
                            )

                        print(
                            f"{curtime} / {leadtime} / {nowcast_method}: accumulated ROC curves",
                            flush=True,
                        )

                    if "rank_histogram" in config["verification"]["metrics"]:
                        ensscores.rankhist_accum(
                            verif_rankhist[nowcast_method][leadtime],
                            nowcast_raster,
                            ref_obs_raster,
                        )

                        print(
                            f"{curtime} / {leadtime} / {nowcast_method}: accumulated rank histograms",
                            flush=True,
                        )
                except FileNotFoundError:
                    print(
                        f"{curtime} / {leadtime} / {nowcast_method}: nowcast files missing",
                        flush=True,
                    )
                    continue

        curtime = curtime + timedelta(minutes=15)

if "rank_histogram" in config["verification"]["metrics"]:
    fn = os.path.join(config["output"]["path"], "results_rankhist.dat")
    pickle.dump(util.defaultdict_to_dict(verif_rankhist), open(fn, "wb"))

if "reliability_diagram" in config["verification"]["metrics"]:
    fn = os.path.join(config["output"]["path"], "results_reldiag.dat")
    pickle.dump(util.defaultdict_to_dict(verif_reldiag), open(fn, "wb"))

if "ROC_curve" in config["verification"]["metrics"]:
    fn = os.path.join(config["output"]["path"], "results_roc.dat")
    pickle.dump(util.defaultdict_to_dict(verif_roc), open(fn, "wb"))
