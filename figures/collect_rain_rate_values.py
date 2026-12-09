"""Go through OPERA rain rate composites during the study period and collect
pixel values into a list. Also collect the numbers of zero and nozero values."""

from datetime import datetime, timedelta
import gzip
import pickle

import numpy as np
import yaml

from datasources import read_opera_composite
import util

config = yaml.safe_load(open("../config/figures/collect_rain_rate_values.yaml", "r"))
events = yaml.safe_load(open(f"../{config['input']['event_file']}", "r"))

rain_rate_values = []
num_zero_values = 0

for event_index, event_key in enumerate(sorted(events.keys())):
    event = events[event_key]
    time_range = datetime.strptime(event["starttime"], "%Y%m%d%H%M"), datetime.strptime(
        event["endtime"], "%Y%m%d%H%M"
    )
    curtime = time_range[0]

    bbox = util.get_bounding_box(
        event["ll_lon"],
        event["ll_lat"],
        event["ur_lon"],
        event["ur_lat"],
        config,
    )

    while curtime <= time_range[1]:
        rain_rates = read_opera_composite(
            config["input"]["opera_path"], "nimbus", curtime, bbox=bbox
        )

        print(f"Processed OPERA composite at {curtime}")

        rain_rate_values.extend(rain_rates[rain_rates > 0])
        num_zero_values += np.sum(rain_rates == 0)

        curtime = curtime + timedelta(minutes=15)

out = {
    "nonzero_values": rain_rate_values,
    "num_zero_values": num_zero_values,
    "config": config,
}

with gzip.open(config["output"]["filename"], "wb") as f:
    pickle.dump(out, f)
