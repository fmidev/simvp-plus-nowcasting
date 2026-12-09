"""Miscellaneous utility methods."""

from datetime import datetime

import pyproj
import yaml


def defaultdict_to_dict(d):
    for k, v in d.items():
        if isinstance(v, dict):
            d[k] = defaultdict_to_dict(v)

    return dict(d)


def get_bounding_box(bb_ll_lon, bb_ll_lat, bb_ur_lon, bb_ur_lat, config):
    cgr = config["georef"]

    proj = pyproj.Proj(config["georef"]["projection"])

    ll_x, ll_y = proj(cgr["ll_lon"], cgr["ll_lat"])
    ur_x, ur_y = proj(cgr["ur_lon"], cgr["ur_lat"])

    bb_ll_x, bb_ll_y = proj(bb_ll_lon, bb_ll_lat)
    bb_ur_x, bb_ur_y = proj(bb_ur_lon, bb_ur_lat)

    i1 = int((ur_y - bb_ur_y) / (ur_y - ll_y) * cgr["ysize"])
    i2 = int((ur_y - bb_ll_y) / (ur_y - ll_y) * cgr["ysize"]) + 1
    j1 = int((bb_ll_x - ll_x) / (ur_x - ll_x) * cgr["xsize"])
    j2 = int((bb_ur_x - ll_x) / (ur_x - ll_x) * cgr["xsize"]) + 1

    return i1, i2, j1, j2


def read_event_file_old(filename):
    f = open(filename, "r")

    time_ranges = []

    def conv(s):
        s = s.split(" - ")
        return [datetime.strptime(s_.strip("\n"), "%Y-%m-%d %H:%M") for s_ in s]

    lines = f.readlines()
    for l in lines:
        time_ranges.append(conv(l))

    f.close()

    return time_ranges


def read_event_time_ranges(filename):
    events = yaml.safe_load(open(filename, "r"))
    time_ranges = []

    for name in events.keys():
        event = events[name]

        starttime = datetime.strptime(event["starttime"], "%Y%m%d%H%M")
        endtime = datetime.strptime(event["endtime"], "%Y%m%d%H%M")

        time_ranges.append((starttime, endtime))

    return time_ranges
