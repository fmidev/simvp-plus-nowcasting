"""Miscellaneous utility methods."""

from datetime import datetime

import yaml


def read_event_time_ranges(filename):
    events = yaml.safe_load(open(filename, "r"))
    time_ranges = []

    for name in events.keys():
        event = events[name]

        starttime = datetime.strptime(event["starttime"], "%Y%m%d%H%M")
        endtime = datetime.strptime(event["endtime"], "%Y%m%d%H%M")

        time_ranges.append((starttime, endtime))

    return time_ranges
