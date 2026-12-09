"""Miscellaneous utility methods for plotting."""

from matplotlib import colorizer

from pysteps.visualization.precipfields import get_colormap


def plot_precip_colorbar(figure, axis, min_rain_rate=None, anchor=(0, 0.5)):
    cmap, norm, clevs, clevs_str = get_colormap(
        "intensity", units="mm/h", colorscale="pysteps"
    )
    cr = colorizer.Colorizer(norm=norm, cmap=cmap)
    cb = figure.colorbar(
        colorizer.ColorizingArtist(cr),
        ax=axis,
        ticks=clevs,
        extend="max",
        shrink=0.75,
        anchor=anchor,
    )
    cb.set_label("Precipitation intensity [mm/h]")

    if min_rain_rate is not None:
        cb.ax.set_ylim(min_rain_rate, 160)
