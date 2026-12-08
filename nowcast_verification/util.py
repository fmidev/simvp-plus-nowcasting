"""Utility methods for nowcast verification."""

import numpy as np
import pyproj

import datasources


def defaultdict_to_dict(d):
    for k, v in d.items():
        if isinstance(v, dict):
            d[k] = defaultdict_to_dict(v)

    return dict(d)


def get_bounding_box(bb_ll_lon, bb_ll_lat, bb_ur_lon, bb_ur_lat, config):
    proj = pyproj.Proj(config["georef"]["projection"])

    ll_x, ll_y = proj(config["georef"]["ll_lon"], config["georef"]["ll_lat"])
    ur_x, ur_y = proj(config["georef"]["ur_lon"], config["georef"]["ur_lat"])

    bb_ll_x, bb_ll_y = proj(bb_ll_lon, bb_ll_lat)
    bb_ur_x, bb_ur_y = proj(bb_ur_lon, bb_ur_lat)

    i1 = int((ur_y - bb_ur_y) / (ur_y - ll_y) * config["georef"]["ysize"])
    i2 = int((ur_y - bb_ll_y) / (ur_y - ll_y) * config["georef"]["ysize"]) + 1
    j1 = int((bb_ll_x - ll_x) / (ur_x - ll_x) * config["georef"]["xsize"])
    j2 = int((bb_ur_x - ll_x) / (ur_x - ll_x) * config["georef"]["xsize"]) + 1

    return i1, i2, j1, j2


def get_persistence_nowcast(time, config_datasource, num_timesteps, bbox=None):
    raster = datasources.read_opera_composite(time, config_datasource)
    if bbox is not None:
        raster = raster[bbox[0] : bbox[1], bbox[2] : bbox[3]]

    return np.stack([raster] * num_timesteps)
