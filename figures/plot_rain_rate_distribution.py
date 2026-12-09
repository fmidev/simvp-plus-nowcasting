"""Plot original and log-transformed distributions of observed rain rates in
the study dataset (figure 5 in the manuscript). Use the dataset collected by
running collect_rain_rate_values.py. Normal and log-normal distributions are
fitted to the original and log-transformed rain rates, respectively."""

import gzip
import pickle

from matplotlib import pyplot as plt
import numpy as np
from scipy import stats
import yaml

config = yaml.safe_load(open("../config/figures/plot_rain_rate_distribution.yaml", "r"))

with gzip.open(config["input_filename"], "rb") as f:
    data = pickle.load(f)

fig = plt.figure()

if config["plot_zero_bin"]:
    ax1 = fig.gca()
    ax2 = ax1.twinx()
else:
    ax2 = fig.gca()

values = np.array(data["nonzero_values"])
augmented_values = np.array(list(values) + [0] * data["num_zero_values"])

hc = config["histograms"]["lognormal"]
hist, bin_edges = np.histogram(
    values,
    bins=hc["num_bins"],
    range=(hc["minval"], hc["maxval"]),
)
norm_factor = np.sum(hist) * (bin_edges[1] - bin_edges[0])
hist_norm = hist / norm_factor

if config["plot_zero_bin"]:
    ax1.bar(
        [-(bin_edges[1] - bin_edges[0])],
        [data["num_zero_values"] / norm_factor],
        width=bin_edges[1] - bin_edges[0],
        align="edge",
        color="black",
    )

ax2.bar(
    bin_edges[:-1],
    hist_norm,
    width=bin_edges[1] - bin_edges[0],
    align="edge",
    color="gray",
    edgecolor="black",
)

fit_params = stats.fit(
    stats.lognorm, values, guess=(0.1, 3), bounds=[(0.01, 10), (0.01, 10)]
).params
x = np.linspace(hc["minval"], hc["maxval"], 10000)
ax2.plot(x, stats.lognorm.pdf(x, *fit_params), "r-")

plt.xlabel("Rain rate (mm/h)", fontsize=14)
if config["plot_zero_bin"]:
    ax1.set_ylabel("Relative frequency of zero values", fontsize=14)
ax2.set_ylabel("Relative frequency of nonzero values", fontsize=14)

if config["plot_title_text"]:
    plt.title(f"Nonzero / zero values: {len(values)} / {data['num_zero_values']}")

plt.savefig("rainrate_distribution.pdf", bbox_inches="tight")
plt.close()

fig = plt.figure()

if config["plot_zero_bin"]:
    ax = fig.gca()
    ax2 = ax.twinx()
else:
    ax2 = fig.gca()

values = np.log(np.array(data["nonzero_values"]))

hc = config["histograms"]["normal"]
hist, bin_edges = np.histogram(
    values,
    bins=hc["num_bins"],
    range=(hc["minval"], hc["maxval"]),
)
norm_factor = np.sum(hist) * (bin_edges[1] - bin_edges[0])
hist_norm = hist / norm_factor

if config["plot_zero_bin"]:
    ax.bar(
        [bin_edges[0] - (bin_edges[1] - bin_edges[0])],
        [data["num_zero_values"] / norm_factor],
        width=bin_edges[1] - bin_edges[0],
        align="edge",
        color="black",
    )

ax2.bar(
    bin_edges[:-1],
    hist_norm,
    width=bin_edges[1] - bin_edges[0],
    align="edge",
    color="gray",
    edgecolor="black",
)

mask = values >= config["fitting"]["normal"]["rainrate_thr"]
fit_params = stats.fit(
    stats.norm, values[mask], guess=(-1, 3), bounds=[(-5, 5), (0.1, 10)]
).params
x = np.linspace(hc["minval"], hc["maxval"], 1000)
ax2.plot(x, stats.norm.pdf(x, *fit_params), "r-")

plt.xlabel("log(rain rate)", fontsize=14)
if config["plot_zero_bin"]:
    ax.set_ylabel("Relative frequency of zero values", fontsize=14)
ax2.set_ylabel("Relative frequency of nonzero values", fontsize=14)

if config["plot_title_text"]:
    plt.title(f"Nonzero / zero values: {len(values)} / {data['num_zero_values']}")

plt.savefig("rainrate_distribution_log_trans.pdf", bbox_inches="tight")
plt.close()

num_all_values = len(values) + data["num_zero_values"]

print(f"Total dataset size: {num_all_values}")
print(f"Number of nonzero values: {len(values)}")
print(f"Number of zero values: {data['num_zero_values']}")
print(f"Percentage of nonzero values: {len(values) / num_all_values}")
