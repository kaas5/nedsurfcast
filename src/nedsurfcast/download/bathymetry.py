"""
Download the EMODnet bathymetry (DTM) of the North Sea (forecast pipeline)
===========================================================================

One file emodnet/bathymetry_north_sea.nc: elevation (lat, lon) in m, negative below sea level, positive on
land, resampled to RESOLUTION over BOX. The WCS refuses large areas, so it is fetched in TILE_DEG tiles.
forecast/preprocess.py uses it for the station_location group (depth and exposure per direction).

Run from anywhere with: python -m nedsurfcast.download.bathymetry [--overwrite]
"""

import io

import numpy as np
import xarray as xr

from nedsurfcast import config as cfg

WCS_URL = "https://ows.emodnet-bathymetry.eu/wcs"
COVERAGE = "emodnet__mean"           # EMODnet DTM: negative = below sea level, positive = land elevation
BOX = dict(lat=(49.0, 61.0), lon=(-5.0, 12.0))   # deg; covers the North Sea and its coasts
RESOLUTION = 0.01                    # deg (~1 km); the DTM itself is ~115 m
TILE_DEG = 1.0                       # deg; BOX must be a whole number of tiles
BATHYMETRY_FILE = cfg.RAW_DIR / "emodnet" / "bathymetry_north_sea.nc"


def download_bathymetry(overwrite: bool = False) -> xr.DataArray:
    """EMODnet DTM resampled to RESOLUTION over BOX -> elevation (lat, lon) in m, negative below sea level."""
    if BATHYMETRY_FILE.exists() and not overwrite:
        return xr.open_dataarray(BATHYMETRY_FILE)
    import requests
    from PIL import Image

    def tile(la0, la1, lo0, lo1):           # the WCS refuses large areas: fetch TILE_DEG tiles
        n_la, n_lo = round((la1 - la0) / RESOLUTION), round((lo1 - lo0) / RESOLUTION)
        params = [("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"), ("coverageId", COVERAGE),
                  ("subset", f"Lat({la0},{la1})"), ("subset", f"Long({lo0},{lo1})"), ("format", "image/tiff"),
                  ("scalesize", f"i({n_lo}),j({n_la})")]          # i = longitude, j = latitude
        r = requests.get(WCS_URL, params=params, timeout=300)
        r.raise_for_status()
        if "tiff" not in r.headers.get("content-type", ""):
            raise RuntimeError(f"EMODnet WCS returned {r.headers.get('content-type')}: {r.text[:500]}")
        a = np.array(Image.open(io.BytesIO(r.content)), dtype=np.float32)     # row 0 = north
        assert a.shape == (n_la, n_lo), a.shape
        return a

    (lat0, lat1), (lon0, lon1) = BOX["lat"], BOX["lon"]
    n_lat, n_lon = round((lat1 - lat0) / RESOLUTION), round((lon1 - lon0) / RESOLUTION)
    lat_edges, lon_edges = np.arange(lat0, lat1 + 1e-9, TILE_DEG), np.arange(lon0, lon1 + 1e-9, TILE_DEG)
    rows = []
    for la1, la0 in zip(lat_edges[::-1][:-1], lat_edges[::-1][1:]):           # north to south
        rows.append(np.hstack([tile(la0, la1, lo0, lo1) for lo0, lo1 in zip(lon_edges[:-1], lon_edges[1:])]))
    elev = np.vstack(rows)
    assert elev.shape == (n_lat, n_lon), elev.shape
    lat = lat1 - (np.arange(n_lat) + 0.5) * (lat1 - lat0) / n_lat
    lon = lon0 + (np.arange(n_lon) + 0.5) * (lon1 - lon0) / n_lon
    da = xr.DataArray(elev[::-1], coords={"lat": lat[::-1], "lon": lon}, dims=("lat", "lon"), name="elevation",
                      attrs={"units": "m", "source": f"{WCS_URL} {COVERAGE}", "positive": "up"})
    BATHYMETRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    da.to_netcdf(BATHYMETRY_FILE)
    print(f"bathymetry: {da.shape} written to {BATHYMETRY_FILE}")
    return da


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Download the EMODnet bathymetry of the North Sea")
    ap.add_argument("--overwrite", action="store_true", help="download again even if the file exists")
    download_bathymetry(overwrite=ap.parse_args().overwrite)
