"""Utility methods for nowcast verification."""

import numpy as np

import datasources


def get_persistence_nowcast(time, config_datasource, num_timesteps, bbox=None):
    raster = datasources.read_opera_composite(time, config_datasource)
    if bbox is not None:
        raster = raster[bbox[0] : bbox[1], bbox[2] : bbox[3]]

    return np.stack([raster] * num_timesteps)
