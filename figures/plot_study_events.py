"""Plot the study domain and the events on a map (figure 2 in the manuscript)."""

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pyproj
import yaml

config = yaml.safe_load(open("../config/figures/plot_study_events.yaml", "r"))

events = config["events"].values()

proj = pyproj.Proj(config["output"]["projection"])

ll_x, ll_y = proj(config["output"]["ll_lon"], config["output"]["ll_lat"])
ur_x, ur_y = proj(config["output"]["ur_lon"], config["output"]["ur_lat"])

fig = plt.figure()
projection = ccrs.LambertAzimuthalEqualArea(
    central_longitude=10,
    central_latitude=55,
    false_easting=1950000,
    false_northing=-2100000,
)
ax = fig.add_subplot(1, 1, 1, projection=projection)
ax.set_extent([ll_x, ur_x, ll_y, ur_y], crs=projection)

ax.add_feature(cfeature.LAND)
ax.add_feature(cfeature.OCEAN)
ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
ax.add_feature(cfeature.BORDERS, linewidth=0.5)
ax.add_feature(cfeature.LAKES)
ax.add_feature(cfeature.RIVERS, linewidth=0.5)

for event_number, event in enumerate(events):
    x1, y1 = proj(event["ll_lon"], event["ll_lat"])
    x2, y2 = proj(event["ur_lon"], event["ur_lat"])
    rect = Rectangle(
        (x1, y1), x2 - x1, y2 - y1, edgecolor="red", fill=False, zorder=1e6
    )
    ax.add_artist(rect)
    ax.text(
        event["number_x"],
        event["number_y"],
        str(event_number + 1),
        alpha=0.75,
        bbox={
            "facecolor": "white",
            "edgecolor": "black",
            "boxstyle": "round",
            "pad": 0.1,
        },
    )

plt.savefig("study_events.png", bbox_inches="tight", dpi=300)
