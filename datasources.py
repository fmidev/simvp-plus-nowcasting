"""Methods for reading nowcasts and the corresponding verification observations."""

from datetime import datetime
import os

import numpy as np

import pysteps


def get_nowcast_filename(time, root_path, method, leadtime, variable="radar"):
    path = os.path.join(
        root_path, f"{time.year}", f"{time.month:02d}", f"{time.day:02d}"
    )

    timestamp = datetime.strftime(time, "%Y%m%d%H%M")

    if method in ["extrapolation", "simvp"] or "simvp" in method:
        fn = f"nowcast_{method}_{timestamp}_{leadtime:03d}.npz"
    else:
        raise ValueError(f"nowcast method '{method}' not implemented")

    return os.path.join(path, fn)


def get_ensemble_nowcast_filename(time, root_path, method, leadtime, ensemble_member):
    path = os.path.join(
        root_path, f"{time.year}", f"{time.month:02d}", f"{time.day:02d}"
    )

    timestamp = datetime.strftime(time, "%Y%m%d%H%M")
    fn = f"nowcast_{method}_{timestamp}_{leadtime:03d}_{ensemble_member+1:02d}.npz"

    return os.path.join(path, fn)


def get_obs_filename(curtime, datasource, **kwargs):
    if "odyssey" in datasource or "nimbus" in datasource:
        timestamp = datetime.strftime(curtime, "%Y%m%d%H%M%S")

        if datasource == "odyssey_rainrate":
            data_dir = "Odyssey"
            fn_prefix = "T_PAAH21"
        elif datasource == "nimbus_rainrate":
            data_dir = "NIMBUS"
            fn_prefix = "T_PAAH22"
        elif datasource == "nimbus_accum":
            data_dir = "NIMBUS"
            fn_prefix = "T_PASH22"

        filename = f"{fn_prefix}_C_EUOC_{timestamp}.hdf"
        path = os.path.join(
            "/arch/radar/raw",
            f"{curtime.year}",
            f"{curtime.month:02d}",
            f"{curtime.day:02d}",
            "eu_compo",
            data_dir,
        )

        return os.path.join(path, filename)
    else:
        raise ValueError(f"data source {datasource} not implemented")


def read_deterministic_nowcast(time, path, method, leadtimes, bbox=None):
    out = []

    if method in ["extrapolation", "linda", "simvp"] or "simvp_" in method:
        key = "nowcast"
    elif "simvp_" in method:
        key = None

    for leadtime in leadtimes:
        filename = get_nowcast_filename(time, path, method, leadtime)
        arr = np.load(filename)
        if key is not None:
            arr = arr[key]
        out.append(arr)

    out = np.stack(out)

    if bbox is not None:
        out = out[:, bbox[0] : bbox[1], bbox[2] : bbox[3]]

    return out


def read_ensemble_nowcast(
    time, root_path, method, leadtimes, num_ensemble_members, mean=False, bbox=None
):
    out = []

    for leadtime in leadtimes:
        arr = []
        for i in range(num_ensemble_members):
            filename = get_ensemble_nowcast_filename(
                time, root_path, method, leadtime, i
            )
            arr.append(np.load(filename)["nowcast"])
        out.append(np.stack(arr))

    out = np.stack(out)

    if bbox is not None:
        out = out[:, :, bbox[0] : bbox[1], bbox[2] : bbox[3]]

    if not mean:
        return out
    else:
        return np.mean(out, axis=1)


def read_opera_composite(radar_archive_path, opera_product, time, bbox=None):
    """Read OPERA composite from a HDF5 file in the ODIM format."""
    timestamp = (
        f"{time.year}{time.month:02d}{time.day:02d}{time.hour:02d}{time.minute:02d}00"
    )
    if opera_product == "ODYSSEY":
        prodpath = "Odyssey"
        prodid = "T_PAAH21"
    else:
        prodpath = "NIMBUS"
        prodid = "T_PAAH22"

    filename = f"{prodid}_C_EUOC_{timestamp}.hdf"
    filename = os.path.join(
        radar_archive_path,
        f"{time.year}",
        f"{time.month:02d}",
        f"{time.day:02d}",
        "eu_compo",
        prodpath,
        filename,
    )

    importer = pysteps.io.get_method("odim_hdf5", "importer")
    raster, _, _ = importer(filename)

    if bbox is not None:
        raster = raster[bbox[0] : bbox[1], bbox[2] : bbox[3]]

    return raster
