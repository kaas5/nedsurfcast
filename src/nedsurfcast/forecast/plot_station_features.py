"""
Plot the depth and fetch distance of every station
====================================================

The location table of the stations (group station_location, forecast/preprocess.py section 7) as one polar panel
per station: the over-water distance to land per coming-from direction (fetch), on the real coastline (EMODnet
DTM) and on GFS's 0.25 deg coastline, with the depth at the buoy in the panel title. Directions are on a compass
(north up, clockwise); a ray of RAY_MAX_KM means open sea.

Reads fcfg.FORECAST_STATIC_FILE (in git), or the zarr if that file is missing.

Run from anywhere with:
    python -m nedsurfcast.forecast.plot_station_features
    python -m nedsurfcast.forecast.plot_station_features --station K133 EPL3 --save station_features.png
"""

import argparse
import math
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from nedsurfcast.forecast.preprocess import RAY_MAX_KM, load, load_forecast_static

COLORS = {"real coastline (EMODnet)": "#257de0", "GFS coastline (0.25 deg)": "#f47230"}
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
N_COLS = 4
MAX_NAME = 30                   # characters of the station name in a panel title


def load_location(stations: list[str] | None = None) -> tuple[xr.Dataset, dict[str, str]]:
    """station_location and the station names, from the static file or the zarr."""
    static = load_forecast_static()
    if static is not None:
        st, loc = static
    else:
        st, loc = load("stations").load(), load("station_location").load()
    if stations:
        unknown = set(stations) - set(loc["station"].values)
        if unknown:
            raise ValueError(f"unknown stations {sorted(unknown)}; choose from {list(loc['station'].values)}")
        loc = loc.sel(station=stations)
    names = {s: str(st["station_name"].sel(station=s).values) for s in loc["station"].values}
    return loc, names


def _closed(direction: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Repeat the first point at the end so the polar line closes."""
    return np.deg2rad(np.r_[direction, direction[0]]), np.r_[values, values[0]]


def plot_station_features(loc: xr.Dataset, names: dict[str, str]):
    stations = list(loc["station"].values)
    n_cols = min(N_COLS, len(stations))
    n_rows = math.ceil(len(stations) / n_cols)
    header, footer = 1.6, 0.9                                            # inches
    width, height = max(3.6 * n_cols, 7.0), 4.2 * n_rows + header + footer
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(width, height), subplot_kw={"projection": "polar"},
                             squeeze=False)
    fig.subplots_adjust(left=0.04, right=0.96, top=1 - header / height, bottom=footer / height, wspace=0.35, hspace=0.55)
    direction = loc["direction"].values
    variables = dict(zip(COLORS, ("distance_to_land", "gfs_distance_to_land")))
    for ax, s in zip(axes.flat, stations):
        for label, v in variables.items():
            ax.plot(*_closed(direction, loc[v].sel(station=s).values), color=COLORS[label], lw=1.5, label=label)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_ylim(0, RAY_MAX_KM)
        ax.set_yticks([100, 250, 500])
        ax.set_yticklabels(["100", "250", "500 km"], color=INK_2, fontsize=7)
        ax.set_rlabel_position(112.5)
        ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
        ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"], color=INK_2, fontsize=8)
        ax.grid(color=GRID, lw=0.8)
        ax.spines["polar"].set_color(GRID)
        depth = float(loc["depth"].sel(station=s))
        name = textwrap.shorten(names.get(s, ""), MAX_NAME, placeholder="...")
        ax.set_title(f"{s}  depth {depth:.1f} m\n{name}", color=INK, fontsize=9, pad=18)
    for ax in axes.flat[len(stations):]:
        ax.set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=INK_2,
               bbox_to_anchor=(0.5, 1 - 0.45 / height))
    fig.suptitle("Fetch per coming-from direction and depth at each station", color=INK, fontsize=12,
                 y=1 - 0.1 / height)
    note = (f"Fetch: over-water distance to land along a ray from the buoy, capped at {RAY_MAX_KM:g} km (open sea). "
            "Depth: EMODnet DTM at the buoy.")
    fig.text(0.5, 0.15 / height, textwrap.fill(note, int(width * 14)), ha="center", va="bottom", color=INK_2,
             fontsize=8)
    return fig


def summary(loc: xr.Dataset) -> str:
    """Depth and fetch towards the main directions, as a table."""
    import pandas as pd

    d = loc["distance_to_land"]
    return pd.DataFrame({"depth (m)": loc["depth"].values,
                         **{f"fetch {n} (km)": d.sel(direction=a).values
                            for n, a in (("N", 0), ("NW", 315), ("W", 270), ("SW", 225))}},
                        index=loc["station"].values).round(1).to_string()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Plot the depth and fetch distance of every station")
    ap.add_argument("--station", nargs="+", help="only these stations, e.g. K133 EPL3")
    ap.add_argument("--save", metavar="FILE", help="save the figure instead of showing it")
    a = ap.parse_args()

    loc, names = load_location(a.station)
    print(summary(loc))
    fig = plot_station_features(loc, names)
    if a.save:
        fig.savefig(a.save, dpi=110, bbox_inches="tight")
        print(f"Saved {a.save}")
    else:
        plt.show()
