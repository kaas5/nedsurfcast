"""
Forecast dataset: GFS-Wave forecasts and RWS buoy spectra at the buoy stations
================================================================================

Archived GFS-Wave forecasts (wind sea + swell 1-3 partitions and bulk fields) at the RWS buoy stations, with
the measured buoy spectrum at every valid time. The spectrum correction model (forecast/load_data.py,
forecast/models.py) learns the buoy spectrum from the GFS spectrum rebuilt from its partitions:

    1. GFS runs (fcfg.GFSWAVE_CYCLES, lead times fcfg.GFSWAVE_LEAD_HOURS) in cfg.DATE_RANGE
    2. per station the nearest sea cell (peak period/direction, stored partitions) and the sea cells around it
       (bilinear: bulk fields and the rebuilt spectrum)
    3. buoy spectra averaged over +-BUOY_SPECTRA_WINDOW at every GFS valid time, and the GFS spectrum rebuilt
       from the partitions (JONSWAP per partition) at each sea corner and interpolated bilinearly, on the same
       frequency bins at every run, lead and station

Zarr groups (one store, fcfg.PARTITION_ZARR):
    sea_mask       (lat, lon)        GFS's sea cells (where HTSGW exists): the stations' GFS cells and GFS's
                                     0.25 deg coastline (gfs_distance_to_land)
    stations       (station,)        position, nearest sea cell, validation group
    station_times  (time, lead_hours, station[, partition])   bulk context at the station: HTSGW, wind
                                     (bilinear), PERPW/DIRPW (nearest), the GFS partitions at the nearest cell
                                     (wind sea, swell 1-3: hs, tp, dir), buoy Hm0, whether a spectrum exists,
                                     issue_hour (time,) and valid_hour (time, lead_hours): hour of day (UTC)
                                     of the issue time (the cycle, 0/6/12/18) and of the valid time
    spectra        (time, lead_hours, station, freq)   averaged buoy spectrum (energy, direction, spread)
    gfs_rebuilt    (time, lead_hours, station, freq)   the GFS spectrum rebuilt from its partitions at each
                                     sea corner (JONSWAP per partition with fcfg.GFS_SPECTRUM_SHAPE,
                                     rebuild_spectra) and interpolated with the bilinear weights of HTSGW
                                     (rebuild_at_station: energy per bin, direction as a vector mean),
                                     at EVERY run/lead/station, also without a buoy spectrum:
                                     the model input and the history features (forecast/load_data.py: the
                                     spectrum at earlier valid times, from the same run or an earlier run)
    gfs_station_spectra (time, lead_hours, station, freq)   GFS's own point spectra at K133/EPL3
    station_location (station, [direction])   depth at the buoy and per coming-from direction the over-water
                                     distance to land (EMODnet DTM and GFS's 0.25 deg coastline) and the mean
                                     depth along the ray: location and fetch features (forecast/load_data.py)

Outside the zarr, fcfg.FORECAST_STATIC_FILE (section 7, kept in git): the stations, their GFS cells and
station_location in one small file, so live forecasts (forecast/predict.py) run without the zarr.

`time` is the issue time; valid_time = time + lead_hours. Model inputs and targets are not stored:
forecast/load_data.py builds them from these groups.

Run from anywhere with:
python -m nedsurfcast.forecast.preprocess [--station-spectra | --location | --forecast-static | --time-variables]
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from nedsurfcast import config as cfg
from nedsurfcast.common.buoys import match_to_sea_cell
from nedsurfcast.common.grouping import group_points
from nedsurfcast.common.partition import average_spectra, jonswap, load_spectra, shape_parameters
from nedsurfcast.download.bathymetry import download_bathymetry
from nedsurfcast.download.rws_spectra import RWS_SPECTRA_DF, RWS_SPECTRA_NBINS
from nedsurfcast.forecast import config as fcfg

GRID_STEP = 0.25            # deg, GFS global.0p25
# Station location (section 6): rays from every station in every direction over the EMODnet DTM
# (download/bathymetry.py)
N_DIRECTIONS = 360                   # 1 deg
RAY_STEP_KM = 0.5                    # finer than the grid, so narrow dunes/islands are not stepped over
RAY_MAX_KM = 500.0                   # longer rays (or leaving the DTM) count as open sea
RAY_DEPTH_KM = 50.0                  # mean depth over the first part of the ray
MIN_DEPTH = 1.0                      # m; floor for depths (buoys near the surf zone, DTM noise)
KM_PER_DEG = 111.195
PARTITIONS = ["wind_sea", "swell_1", "swell_2", "swell_3"]     # order of the partitions in extract_gfs_cells
CFGRIB_NAMES = {"WVHGT": "shww", "WVPER": "mpww", "WVDIR": "wvdir", "SWELL": "shts", "SWPER": "mpts",
                "SWDIR": "swdir", "HTSGW": "swh", "PERPW": "perpw", "DIRPW": "dirpw", "UGRD": "u", "VGRD": "v"}


# ---------------------------------------------------------------------------
# 1. GFS FORECAST RUNS
# ---------------------------------------------------------------------------

def gfs_files() -> list:
    """Downloaded runs (gfswave_YYYYMMDD_HHz.nc) with an issue time in cfg.DATE_RANGE at fcfg.GFSWAVE_CYCLES
    (the download also fetches the other runs of the day, fcfg.GFSWAVE_DOWNLOAD_CYCLES)."""
    files = sorted(fcfg.GFSWAVE_DIR.glob("gfswave_[0-9]*_[0-9][0-9]z.nc"))
    start, end = pd.Timestamp(cfg.START_DATE), pd.Timestamp(cfg.END_DATE)
    files = [f for f in files if start <= pd.to_datetime(f.stem.split("_")[1]) < end
             and int(f.stem.split("_")[2][:2]) in fcfg.GFSWAVE_CYCLES]
    if not files:
        raise FileNotFoundError(f"No GFS-Wave runs in {fcfg.GFSWAVE_DIR} for {start:%Y-%m-%d}..{end:%Y-%m-%d}; "
                                "run python -m nedsurfcast.download.gfs")
    return files


def gfs_sea_mask(filename) -> xr.DataArray:
    """GFS's sea cells (lat, lon): where HTSGW exists at the first lead time of a run."""
    with xr.open_dataset(filename) as ds:
        mask = ds[CFGRIB_NAMES["HTSGW"]].isel(lead_hours=0).notnull().load()
    return mask.drop_vars([c for c in mask.coords if c not in ("lat", "lon")]).rename("sea_mask")


# ---------------------------------------------------------------------------
# 2. STATIONS, THEIR GRID CELLS AND GFS VALUES THERE
# ---------------------------------------------------------------------------

def station_cells(sea_mask: xr.DataArray, lat: float, lon: float) -> dict:
    """Nearest sea cell + the 4 grid points around the station with bilinear weights (land points dropped)."""
    near_lat, near_lon = match_to_sea_cell(sea_mask.where(sea_mask).to_dataset(name="sea"), lat, lon, var="sea")
    lat0, lon0 = np.floor(lat / GRID_STEP) * GRID_STEP, np.floor(lon / GRID_STEP) * GRID_STEP
    fy, fx = (lat - lat0) / GRID_STEP, (lon - lon0) / GRID_STEP
    corners = [(lat0, lon0, (1 - fy) * (1 - fx)), (lat0, lon0 + GRID_STEP, (1 - fy) * fx),
               (lat0 + GRID_STEP, lon0, fy * (1 - fx)), (lat0 + GRID_STEP, lon0 + GRID_STEP, fy * fx)]
    corners = [(round(a, 4), round(o, 4), w) for a, o, w in corners
               if bool(sea_mask.sel(lat=round(a, 4), lon=round(o, 4), method="nearest"))]
    w = np.array([c[2] for c in corners])
    return {"nearest": (near_lat, near_lon),
            "corners": [(a, o) for a, o, _ in corners],
            "weights": w / w.sum() if len(w) else w}


def extract_gfs_cells(files, cells: list[tuple[float, float]]) -> xr.Dataset:
    """GFS values at the given cells for every run -> (time, lead_hours, cell[, partition]).

    Partitions: index 0 = wind sea, 1..3 = swell 1..3, as hs/tp/dir. Also HTSGW, PERPW, DIRPW and wind.
    Reads the run files one by one, which is much faster than selecting points from the dask dataset.
    Only lead times in fcfg.GFSWAVE_LEAD_HOURS (the archive files hold more, fcfg.GFSWAVE_DOWNLOAD_LEAD_HOURS).
    """
    lats = xr.DataArray([c[0] for c in cells], dims="cell")
    lons = xr.DataArray([c[1] for c in cells], dims="cell")
    n = CFGRIB_NAMES
    runs = []
    for i, f in enumerate(files):
        with xr.open_dataset(f) as ds:
            ds = ds.sel(lead_hours=[h for h in ds["lead_hours"].values if h in fcfg.GFSWAVE_LEAD_HOURS])
            pt = ds.sel(lat=lats, lon=lons).load()

        def parts(wind_sea, swell):
            return np.stack([pt[n[wind_sea]].values] + [pt[n[swell]].isel(swell_partition=k).values for k in range(3)], -1)

        dims, dims_p = ("lead_hours", "cell"), ("lead_hours", "cell", "partition")
        runs.append(xr.Dataset(
            {"hs": (dims_p, parts("WVHGT", "SWELL")), "tp": (dims_p, parts("WVPER", "SWPER")),
             "dir": (dims_p, parts("WVDIR", "SWDIR")),
             "htsgw": (dims, pt[n["HTSGW"]].values), "perpw": (dims, pt[n["PERPW"]].values),
             "dirpw": (dims, pt[n["DIRPW"]].values), "u10": (dims, pt[n["UGRD"]].values),
             "v10": (dims, pt[n["VGRD"]].values), "valid_time": ("lead_hours", pt["valid_time"].values)},
            coords={"lead_hours": pt.lead_hours.values, "time": pt.time.values}))
        if (i + 1) % 50 == 0:
            print(f"  GFS: {i + 1}/{len(files)} runs read")
    return xr.concat(runs, "time")


def rebuild_spectra(parts: np.ndarray, htsgw: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GFS partitions (..., 4, 3) with (hs, tp, dir), partition 0 = wind sea, and HTSGW (...) at the same cell
    -> the spectrum rebuilt from them on frequencies f: energy (m2/Hz) and energy-weighted mean direction (deg,
    coming from), (..., n_freq), float32. Each partition gets a JONSWAP shape (fcfg.GFS_SPECTRUM_SHAPE,
    common.partition.shape_parameters); absent partitions (NaN or 0 m) are skipped.
    HTSGW tells a calm sea from missing data: in a near-flat sea (HTSGW below ~0.1 m) GFS reports no partitions
    at all, which gives a zero spectrum; only where HTSGW is missing too (missing run or lead time) the spectrum
    is NaN."""
    p = parts.reshape(-1, 4, 3)
    present = np.isfinite(p[:, :, :2]).all(-1) & (np.nan_to_num(p[:, :, 0]) > 0)
    missing = ~np.isfinite(np.asarray(htsgw, float).reshape(-1))
    i, j = np.nonzero(present)
    hs, fp, rad = p[i, j, 0], 1 / p[i, j, 1], np.deg2rad(p[i, j, 2])
    gamma, n = shape_parameters(fp, fcfg.GFS_SPECTRUM_SHAPE)
    e_k = jonswap(f, hs, fp, gamma, n)                                   # (partitions, freq)
    e, es, ec = (np.zeros((len(p), len(f))) for _ in range(3))
    np.add.at(e, i, e_k)
    np.add.at(es, i, e_k * np.sin(rad)[:, None])
    np.add.at(ec, i, e_k * np.cos(rad)[:, None])
    d = np.where(e > 0, np.rad2deg(np.arctan2(es, ec)) % 360, np.nan)
    e[missing] = np.nan
    shape = parts.shape[:-2] + (len(f),)
    return e.reshape(shape).astype(np.float32), d.reshape(shape).astype(np.float32)


def interpolate_spectra(energy: np.ndarray, direction: np.ndarray, weights) -> tuple[np.ndarray, np.ndarray]:
    """Spectra at the sea corners (..., corner, freq) -> the bilinear spectrum (..., freq), float32: energy per
    bin weighted with the corner weights (linear in energy, like HTSGW), direction as the energy-weighted vector
    mean of the corners (so 350 and 10 deg give 0, not 180). NaN if a corner is missing."""
    w = np.asarray(weights, float)[:, None]
    e = np.asarray(energy, float)
    rad = np.deg2rad(np.asarray(direction, float))
    e_out = (e * w).sum(-2)
    es = (np.nan_to_num(e * np.sin(rad)) * w).sum(-2)                   # empty bins (direction NaN) add nothing
    ec = (np.nan_to_num(e * np.cos(rad)) * w).sum(-2)
    with np.errstate(invalid="ignore"):
        d = np.where(e_out > 0, np.rad2deg(np.arctan2(es, ec)) % 360, np.nan)
    return e_out.astype(np.float32), d.astype(np.float32)


def rebuild_at_station(parts: np.ndarray, htsgw: np.ndarray, corners: list[int], weights,
                       f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GFS partitions (..., cell, 4, 3) and HTSGW (..., cell) at the grid cells -> the station's spectrum
    (..., freq): rebuilt at each of its sea corners (indices into cell; rebuild_spectra) and interpolated with the
    bilinear weights (interpolate_spectra), the same weights as HTSGW and wind. The partitions themselves are not
    interpolated: neighbouring cells can number the same swell differently."""
    e, d = rebuild_spectra(parts[..., corners, :, :], htsgw[..., corners], f)
    return interpolate_spectra(e, d, weights)


def time_variables(times: np.ndarray, valid: np.ndarray) -> dict:
    """Issue times (time,) and valid times (time, lead) -> the station_times variables issue_hour (the cycle) and
    valid_hour: hour of day in UTC, int8."""
    hour = lambda t: pd.DatetimeIndex(np.asarray(t).ravel()).hour.to_numpy().astype(np.int8).reshape(np.shape(t))
    return {"issue_hour": ("time", hour(times), {"units": "h", "long_name": "hour of the issue time (UTC): cycle"}),
            "valid_hour": (("time", "lead_hours"), hour(valid),
                           {"units": "h", "long_name": "hour of the valid time (UTC)"})}


def _distance_km(lat1, lon1, lat2, lon2):
    # Equirectangular, accurate enough over the North Sea
    dx = (np.asarray(lon2) - lon1) * 111.32 * np.cos(np.deg2rad(lat1))
    dy = (np.asarray(lat2) - lat1) * 110.57
    return np.hypot(dx, dy)


# ---------------------------------------------------------------------------
# 3. BUOY AND REBUILT GFS SPECTRA AT THE STATIONS
# ---------------------------------------------------------------------------

def spectrum_freqs() -> tuple[np.ndarray, np.ndarray]:
    """Buoy frequency bin centres and the mask of the bins inside the partitioning range."""
    f = np.arange(RWS_SPECTRA_NBINS) * RWS_SPECTRA_DF + RWS_SPECTRA_DF / 2
    lo, hi = fcfg.BUOY_PARTITION_KWARGS["f_range"]
    return f, (f >= lo) & (f <= hi)


def buoy_hm0(averaged: xr.Dataset) -> np.ndarray:
    """Hm0 (m) of averaged buoy spectra (time, freq) within fcfg.BUOY_PARTITION_KWARGS["f_range"]."""
    df = float(np.median(np.diff(averaged["freq"].values)))
    e = averaged["energy_density"].sel(freq=slice(*fcfg.BUOY_PARTITION_KWARGS["f_range"]))
    return (4 * np.sqrt(e.sum("freq", min_count=1) * df)).values


def build_station_dataset() -> dict[str, xr.Dataset]:
    """GFS runs in cfg.DATE_RANGE and the buoy spectra at their valid times -> the zarr groups sea_mask,
    stations, station_times, spectra and gfs_rebuilt (module docstring)."""
    files = gfs_files()
    sea_mask = gfs_sea_mask(files[0])
    print(f"GFS: {len(files)} runs at {fcfg.GFSWAVE_CYCLES}z, sea mask {dict(sea_mask.sizes)}")

    # stations with spectra in the period
    stations = {}
    for st in cfg.RWS_SPECTRA_STATIONS:
        try:
            spectra = load_spectra(cfg.RWS_SPECTRA_DIR, st, cfg.START_DATE, cfg.END_DATE)
        except FileNotFoundError:
            print(f"{st}: no spectra downloaded, skipping")
            continue
        if spectra.sizes["time"] == 0:
            print(f"{st}: no spectra in {cfg.START_DATE:%Y-%m-%d}..{cfg.END_DATE:%Y-%m-%d}, skipping")
            continue
        lat, lon = float(spectra.attrs["lat"]), float(spectra.attrs["lon"])
        stations[st] = dict(spectra=spectra, lat=lat, lon=lon, **station_cells(sea_mask, lat, lon))
    names = list(stations)

    cells = sorted({c for s in stations.values() for c in [s["nearest"], *s["corners"]]})
    cell_index = {c: i for i, c in enumerate(cells)}
    print(f"{len(names)} stations, {len(cells)} grid cells; reading GFS at those cells")
    pts = extract_gfs_cells(files, cells)
    valid = pts["valid_time"].values                                    # (time, lead)
    valid_times = np.unique(valid.ravel())
    n_time, n_lead = valid.shape
    print(f"GFS: {n_time} runs x {n_lead} lead times read")
    hs, tp, dr = pts["hs"].values, pts["tp"].values, pts["dir"].values      # (time, lead, cell, partition)

    f_buoy, f_sel = spectrum_freqs()
    f_spec = f_buoy[f_sel]
    parts_cells = np.stack([hs, tp, dr], -1)                             # (time, lead, cell, partition, 3)
    htsgw_cells = pts["htsgw"].values                                    # (time, lead, cell)
    near_cells = [cell_index[stations[st]["nearest"]] for st in names]
    parts = parts_cells[:, :, near_cells]                                # (time, lead, station, partition, 3)

    station_times = {v: np.full((n_time, n_lead, len(names)), np.nan)
                     for v in ("gfs_htsgw", "gfs_u10", "gfs_v10", "gfs_perpw", "gfs_dirpw", "buoy_hm0")}
    spec_shape = (n_time, n_lead, len(names), len(f_spec))
    spectra_out = {v: np.full(spec_shape, np.nan, dtype=np.float32)
                   for v in ("buoy_energy", "buoy_direction", "buoy_spread")}
    gfs_energy, gfs_direction = (np.full(spec_shape, np.nan, dtype=np.float32) for _ in range(2))
    valid_pos = np.searchsorted(valid_times, valid)                      # (time, lead) -> index in valid_times
    for k, st in enumerate(names):
        s = stations[st]
        averaged = average_spectra(s["spectra"], window=fcfg.BUOY_SPECTRA_WINDOW).reindex(time=valid_times)
        for v, src in (("buoy_energy", "energy_density"), ("buoy_direction", "direction"), ("buoy_spread", "spread")):
            spectra_out[v][:, :, k, :] = averaged[src].values[:, f_sel][valid_pos]
        b_hm0 = buoy_hm0(averaged)
        station_times["buoy_hm0"][:, :, k] = b_hm0[valid_pos]
        near = cell_index[s["nearest"]]
        corners = [cell_index[c] for c in s["corners"]] or [near]
        w = s["weights"] if len(s["corners"]) else np.array([1.0])

        # bulk context: bilinear for the smooth fields, nearest for peak period/direction
        for v, src in (("gfs_htsgw", "htsgw"), ("gfs_u10", "u10"), ("gfs_v10", "v10")):
            station_times[v][:, :, k] = np.einsum("tlc,c->tl", pts[src].values[:, :, corners], w)
        station_times["gfs_perpw"][:, :, k] = pts["perpw"].values[:, :, near]
        station_times["gfs_dirpw"][:, :, k] = pts["dirpw"].values[:, :, near]
        # GFS spectrum rebuilt from the partitions at each sea corner, interpolated with the same weights
        gfs_energy[:, :, k], gfs_direction[:, :, k] = rebuild_at_station(parts_cells, htsgw_cells, corners, w, f_spec)
        print(f"{st}: {int(np.isfinite(station_times['buoy_hm0'][:, :, k]).sum())} run/lead times with a buoy spectrum")

    coords_tl = {"time": pts.time.values, "lead_hours": pts.lead_hours.values}
    out = {"sea_mask": sea_mask.to_dataset()}

    near_lat = np.array([stations[st]["nearest"][0] for st in names])
    near_lon = np.array([stations[st]["nearest"][1] for st in names])
    lat = np.array([stations[st]["lat"] for st in names])
    lon = np.array([stations[st]["lon"] for st in names])
    out["stations"] = xr.Dataset({
        "lat": ("station", lat), "lon": ("station", lon),
        "nearest_lat": ("station", near_lat), "nearest_lon": ("station", near_lon),
        "nearest_km": ("station", _distance_km(lat, lon, near_lat, near_lon)),
        "n_sea_corners": ("station", np.array([len(stations[st]["corners"]) for st in names])),
        "station_group": ("station", group_points(near_lat, near_lon, cfg.BUOY_GROUP_DISTANCE_KM)),
        "station_name": ("station", np.array([stations[st]["spectra"].attrs.get("station_name", "") for st in names])),
    }, coords={"station": names})

    dims_p = ("time", "lead_hours", "station", "partition")
    out["station_times"] = xr.Dataset(
        {v: (("time", "lead_hours", "station"), a) for v, a in station_times.items()} |
        {"valid_time": (("time", "lead_hours"), valid), "has_buoy": (("time", "lead_hours", "station"),
                                                                     np.isfinite(station_times["buoy_hm0"])),
         "gfs_part_hs": (dims_p, parts[..., 0], {"units": "m", "long_name": "GFS partition height, nearest cell"}),
         "gfs_part_tp": (dims_p, parts[..., 1], {"units": "s", "long_name": "GFS partition mean period"}),
         "gfs_part_dir": (dims_p, parts[..., 2], {"units": "degree", "long_name": "GFS partition direction, "
                                                  "coming from"})}
        | time_variables(pts.time.values, valid),
        coords=coords_tl | {"station": names, "partition": PARTITIONS})

    out["spectra"] = xr.Dataset(
        {v: (("time", "lead_hours", "station", "freq"), a) for v, a in spectra_out.items()},
        coords=coords_tl | {"station": names, "freq": f_spec})
    out["spectra"]["freq"].attrs = {"units": "Hz", "long_name": "centre of the 10 mHz buoy frequency bin"}
    out["spectra"]["buoy_energy"].attrs = {"units": "m2/Hz"}
    for v in ("buoy_direction", "buoy_spread"):
        out["spectra"][v].attrs = {"units": "degree"}

    out["gfs_rebuilt"] = xr.Dataset(
        {"energy": (("time", "lead_hours", "station", "freq"), gfs_energy,
                    {"units": "m2/Hz", "long_name": "JONSWAP per GFS partition (fcfg.GFS_SPECTRUM_SHAPE), summed"}),
         "direction": (("time", "lead_hours", "station", "freq"), gfs_direction,
                       {"units": "degree", "long_name": "mean direction per bin, coming from"})},
        coords=coords_tl | {"station": names, "freq": f_spec},
        attrs={"description": "GFS spectrum rebuilt from the partitions at the sea corners around the station and "
                              "interpolated bilinearly (as HTSGW), every run/lead/station"})
    return out


# ---------------------------------------------------------------------------
# 4. WRITE AND READ
# ---------------------------------------------------------------------------

def save(groups: dict[str, xr.Dataset]):
    attrs = {
        "description": "GFS-Wave forecasts and RWS buoy spectra at the buoy stations",
        "time": "issue time of the forecast run; valid_time = time + lead_hours",
        "buoy_partition_kwargs": json.dumps(fcfg.BUOY_PARTITION_KWARGS),
        "buoy_spectra_window": fcfg.BUOY_SPECTRA_WINDOW,
        "gfs_spectrum_shape": json.dumps(fcfg.GFS_SPECTRUM_SHAPE),
        "period": f"{cfg.START_DATE:%Y-%m-%d}..{cfg.END_DATE:%Y-%m-%d}",
    }
    if fcfg.PARTITION_ZARR.exists():
        shutil.rmtree(fcfg.PARTITION_ZARR)
    for name, ds in groups.items():
        ds = ds.copy()
        for v in ds.variables:
            ds[v].encoding = {}            # netCDF encodings are not valid for Zarr
        ds.attrs = attrs
        ds.to_zarr(str(fcfg.PARTITION_ZARR), group=name, mode="a" if fcfg.PARTITION_ZARR.exists() else "w")
        print(f"  wrote group {name}: {dict(ds.sizes)}")
    print(f"Saved to {fcfg.PARTITION_ZARR}")


def load(group: str) -> xr.Dataset:
    return xr.open_zarr(str(fcfg.PARTITION_ZARR), group=group)


# ---------------------------------------------------------------------------
# 5. GFS POINT SPECTRA IN THE BUOY FORMAT
# ---------------------------------------------------------------------------

def _rebin_cumulative(density: np.ndarray, edges_from: np.ndarray, edges_to: np.ndarray) -> np.ndarray:
    """Re-bin densities (..., n_from) per Hz to other bins, preserving energy: the cumulative integral is
    interpolated at the new edges (uniform density within an old bin) and differenced again."""
    cum = np.concatenate([np.zeros(density.shape[:-1] + (1,)), np.cumsum(density * np.diff(edges_from), -1)], -1)
    idx = np.clip(np.searchsorted(edges_from, edges_to) - 1, 0, len(edges_from) - 2)
    w = np.clip((edges_to - edges_from[idx]) / (edges_from[idx + 1] - edges_from[idx]), 0, 1)
    cum_to = cum[..., idx] * (1 - w) + cum[..., idx + 1] * w
    return np.diff(cum_to, axis=-1) / np.diff(edges_to)


def gfs_spectrum_to_buoy_bins(energy: np.ndarray, freq: np.ndarray, direction_to: np.ndarray):
    """GFS point spectra E(f, theta) -> the buoy format.

    energy (..., direction, frequency) in m2/Hz/rad on GFS's log-spaced frequencies, directions nautical
    "going to" (degrees). Returns energy density (..., n_bins) in m2/Hz and the mean direction per bin
    (degrees, "coming from") on the buoy's 10 mHz bins within the partition range. The mean direction is
    the energy-weighted vector average, the same definition as the buoy's mean direction per frequency.
    """
    f_buoy, f_sel = spectrum_freqs()
    centres = f_buoy[f_sel]
    edges_to = np.r_[centres - RWS_SPECTRA_DF / 2, centres[-1] + RWS_SPECTRA_DF / 2]
    ratio = freq[1] / freq[0]                                       # log-spaced: geometric bin edges
    edges_from = np.r_[freq[0] / np.sqrt(ratio), np.sqrt(freq[1:] * freq[:-1]), freq[-1] * np.sqrt(ratio)]

    dtheta = 2 * np.pi / len(direction_to)
    rad_from = np.deg2rad((np.asarray(direction_to) + 180) % 360)[:, None]
    missing = ~np.isfinite(energy).any(axis=(-2, -1))
    e = np.nan_to_num(energy)
    e_f = _rebin_cumulative(e.sum(-2) * dtheta, edges_from, edges_to)
    e_sin = _rebin_cumulative((e * np.sin(rad_from)).sum(-2) * dtheta, edges_from, edges_to)
    e_cos = _rebin_cumulative((e * np.cos(rad_from)).sum(-2) * dtheta, edges_from, edges_to)
    direction = np.where(e_f > 0, np.rad2deg(np.arctan2(e_sin, e_cos)) % 360, np.nan)
    e_f[missing] = np.nan
    direction[missing] = np.nan
    return e_f, direction


def load_gfs_station_spectra(times: np.ndarray, leads: np.ndarray) -> xr.Dataset:
    """Downloaded point spectra (download/gfs.py --spectra) in the buoy format
    -> (time, lead_hours, station, freq), stations named after the RWS station at the same spot."""
    f_buoy, f_sel = spectrum_freqs()
    names = list(fcfg.GFSWAVE_SPEC_STATIONS.values())
    shape = (len(times), len(leads), len(names), int(f_sel.sum()))
    energy = np.full(shape, np.nan, dtype=np.float32)
    direction = np.full(shape, np.nan, dtype=np.float32)
    n_found = 0
    for it, t in enumerate(pd.to_datetime(times)):
        path = fcfg.GFSWAVE_SPEC_DIR / f"gfswave_spec_{t:%Y%m%d}_{t:%H}z.nc"
        if not path.exists():
            continue
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        n_found += 1
        e, d = gfs_spectrum_to_buoy_bins(ds["energy"].values, ds["frequency"].values, ds["direction"].values)
        for gfs_name, rws_name in fcfg.GFSWAVE_SPEC_STATIONS.items():
            if gfs_name not in ds.station.values:
                continue
            k = names.index(rws_name)
            s = list(ds.station.values).index(gfs_name)
            il = [list(leads).index(h) for h in ds.lead_hours.values if h in leads]
            src = [i for i, h in enumerate(ds.lead_hours.values) if h in leads]
            energy[it, il, k] = e[s, src]
            direction[it, il, k] = d[s, src]
    print(f"GFS point spectra: {n_found} of {len(times)} runs found in {fcfg.GFSWAVE_SPEC_DIR}")
    out = xr.Dataset(
        {"gfs_spec_energy": (("time", "lead_hours", "station", "freq"), energy, {"units": "m2/Hz"}),
         "gfs_spec_direction": (("time", "lead_hours", "station", "freq"), direction,
                                {"units": "degree", "long_name": "mean direction per bin, coming from"})},
        coords={"time": times, "lead_hours": leads, "station": names, "freq": f_buoy[f_sel]},
        attrs={"description": "GFS-Wave point spectra (station output) re-binned to the buoy frequency bins",
               "gfs_stations": json.dumps(fcfg.GFSWAVE_SPEC_STATIONS)})
    return out


def append_time_variables():
    """Add (or replace) issue_hour and valid_hour (time_variables) in the group station_times of the existing
    fcfg.PARTITION_ZARR, without rebuilding the dataset."""
    st = load("station_times")
    ds = xr.Dataset(time_variables(st["time"].values, st["valid_time"].values))     # no coords: they exist
    ds.to_zarr(str(fcfg.PARTITION_ZARR), group="station_times", mode="a")
    print(f"  added to group station_times: {list(ds.data_vars)}")


def append_gfs_station_spectra():
    """Add (or replace) the group gfs_station_spectra in fcfg.PARTITION_ZARR, on the runs and lead
    times of the existing dataset, without rebuilding the other groups."""
    st = load("station_times")
    ds = load_gfs_station_spectra(st["time"].values, st["lead_hours"].values)
    group_dir = fcfg.PARTITION_ZARR / "gfs_station_spectra"
    if group_dir.exists():
        shutil.rmtree(group_dir)
    ds.to_zarr(str(fcfg.PARTITION_ZARR), group="gfs_station_spectra", mode="a")
    print(f"  wrote group gfs_station_spectra: {dict(ds.sizes)}")


# ---------------------------------------------------------------------------
# 6. STATION LOCATION: bathymetry and exposure per direction (feature tokens "location"/"fetch")
# ---------------------------------------------------------------------------

def _sample(elev: xr.DataArray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Nearest-cell elevation; NaN outside the grid."""
    la, lo = elev["lat"].values, elev["lon"].values
    i = np.round((lat - la[0]) / (la[1] - la[0])).astype(int)
    j = np.round((lon - lo[0]) / (lo[1] - lo[0])).astype(int)
    inside = (i >= 0) & (i < len(la)) & (j >= 0) & (j < len(lo))
    out = np.full(lat.shape, np.nan)
    out[inside] = elev.values[i[inside], j[inside]]
    return out


_S = np.arange(1, int(RAY_MAX_KM / RAY_STEP_KM) + 1) * RAY_STEP_KM          # km along a ray


def _rays(elev: xr.DataArray, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Elevation along a ray in every direction (direction, step), the index of the first land step (len(_S)
    if none) and the over-water distance to land (km, RAY_MAX_KM if none). Land = elevation >= 0; NaN
    (outside the grid) is open sea."""
    theta = np.deg2rad(np.arange(N_DIRECTIONS) * 360 / N_DIRECTIONS)
    # flat-earth steps are accurate enough over a few hundred km at these latitudes
    ray_lat = lat + np.outer(np.cos(theta), _S) / KM_PER_DEG
    ray_lon = lon + np.outer(np.sin(theta), _S) / (KM_PER_DEG * np.cos(np.deg2rad(lat)))
    e = _sample(elev, ray_lat, ray_lon)
    land = e >= 0
    first = np.where(land.any(1), land.argmax(1), len(_S))
    dist = np.where(first < len(_S), _S[np.minimum(first, len(_S) - 1)], RAY_MAX_KM)
    return e, first, dist


def gfs_distance_to_land(lats, lons) -> np.ndarray:
    """Over-water distance to land per direction (n, N_DIRECTIONS) as GFS sees it: rays from the given GFS
    cells over the 0.25 deg GFS sea mask (an approximation of the coastline of GFS-Wave's model grids)."""
    sea = load("sea_mask")["sea_mask"].load()
    elev = xr.where(sea, -1.0, 1.0)                     # same convention as the DTM: land >= 0
    return np.array([_rays(elev, lat, lon)[2] for lat, lon in zip(lats, lons)])


def location_table(lats, lons, elev: xr.DataArray) -> dict[str, np.ndarray]:
    """Depth h0 (n,), distance to land D (n, N_DIRECTIONS) in km and mean ray depth h_ray (n, N_DIRECTIONS)."""
    s = _S
    h0, dist, h_ray = [], [], []
    for lat, lon in zip(lats, lons):
        e, first, d = _rays(elev, lat, lon)                                    # (direction, step)
        dist.append(d)
        near = (s[None, :] <= RAY_DEPTH_KM) & (np.arange(len(s))[None, :] < first[:, None])
        depth = np.where(near & np.isfinite(e), np.maximum(-e, MIN_DEPTH), np.nan)
        with np.errstate(invalid="ignore"):
            h_ray.append(np.where(near.any(1), np.nanmean(depth, 1), MIN_DEPTH))
        h0.append(max(-float(_sample(elev, np.array([lat]), np.array([lon]))[0]), MIN_DEPTH))
    return {"depth": np.array(h0), "distance_to_land": np.array(dist), "ray_depth": np.array(h_ray)}


def build_station_location() -> xr.Dataset:
    """Location table at the buoy positions of the dataset's stations: depth, and per coming-from direction
    the over-water distance to land (real coastline and GFS's 0.25 deg coastline) and the mean ray depth."""
    stations = load("stations").load()
    t = location_table(stations["lat"].values, stations["lon"].values, download_bathymetry())
    gfs_dist = gfs_distance_to_land(stations["nearest_lat"].values, stations["nearest_lon"].values)
    return xr.Dataset(
        {"depth": ("station", t["depth"], {"units": "m"}),
         "distance_to_land": (("station", "direction"), t["distance_to_land"],
                              {"units": "km", "long_name": "over-water distance to land towards direction",
                               "capped_at": RAY_MAX_KM}),
         "gfs_distance_to_land": (("station", "direction"), gfs_dist,
                                  {"units": "km", "long_name": "distance to land on the 0.25 deg GFS sea mask, "
                                   "from the station's GFS cell", "capped_at": RAY_MAX_KM}),
         "ray_depth": (("station", "direction"), t["ray_depth"],
                       {"units": "m", "long_name": f"mean depth over the first {RAY_DEPTH_KM:g} km of the ray"})},
        coords={"station": stations["station"].values, "direction": np.arange(N_DIRECTIONS) * 360 / N_DIRECTIONS},
        attrs={"description": "station depth and per-direction exposure from the EMODnet DTM",
               "direction": "deg, coming-from (the ray points towards where the waves come from)"})


def _append_group(name: str, ds: xr.Dataset):
    """Add (or replace) one group in fcfg.PARTITION_ZARR without rebuilding the other groups."""
    group_dir = fcfg.PARTITION_ZARR / name
    if group_dir.exists():
        shutil.rmtree(group_dir)
    ds.to_zarr(str(fcfg.PARTITION_ZARR), group=name, mode="a")
    print(f"  wrote group {name}: {dict(ds.sizes)}")


def append_station_location():
    """(Re)build the group station_location (location and fetch features of the spectrum model)."""
    ds = build_station_location()
    _append_group("station_location", ds)
    d = ds["distance_to_land"]
    print(pd.DataFrame({"depth (m)": ds["depth"].values, **{f"D from {n} (km)": d.sel(direction=a).values
                        for n, a in (("N", 0), ("E", 90), ("SW", 225), ("W", 270), ("NW", 315))},
                        "ray depth NW (m)": ds["ray_depth"].sel(direction=315).values},
                       index=ds["station"].values).round(1).to_string())


# ---------------------------------------------------------------------------
# 7. STATIC FILE FOR LIVE FORECASTS (forecast/predict.py without the zarr)
# ---------------------------------------------------------------------------

MAX_CORNERS = 4


def export_forecast_static(path=None) -> xr.Dataset:
    """What a live forecast needs from this dataset, in one small netCDF file (fcfg.FORECAST_STATIC_FILE, kept
    in git), so forecast/predict.py runs without the zarr (e.g. in GitHub Actions). Two groups:
        stations          per station of cfg.RWS_SPECTRA_STATIONS: lat, lon, station_name, nearest sea cell,
                          and the bilinear sea corners and weights of station_cells (corner_lat, corner_lon,
                          corner_weight; NaN-padded to MAX_CORNERS; no sea corner -> the nearest cell, weight 1)
        station_location  the group station_location for these stations (location and fetch features)
    Rebuild it after rebuilding the stations or station_location groups:
    python -m nedsurfcast.forecast.preprocess --forecast-static"""
    path = Path(path or fcfg.FORECAST_STATIC_FILE)
    st = load("stations").load()
    loc = load("station_location").load()
    sea_mask = load("sea_mask")["sea_mask"].load()
    names = [s for s in st["station"].values if s in cfg.RWS_SPECTRA_STATIONS]
    corner_lat, corner_lon, corner_w = (np.full((len(names), MAX_CORNERS), np.nan) for _ in range(3))
    for k, s in enumerate(names):
        c = station_cells(sea_mask, float(st["lat"].sel(station=s)), float(st["lon"].sel(station=s)))
        stored = (float(st["nearest_lat"].sel(station=s)), float(st["nearest_lon"].sel(station=s)))
        assert np.allclose(c["nearest"], stored), f"{s}: nearest cell {c['nearest']} != dataset {stored}"
        corners, w = (c["corners"], c["weights"]) if len(c["corners"]) else ([stored], np.array([1.0]))
        corner_lat[k, :len(corners)] = [a for a, _ in corners]
        corner_lon[k, :len(corners)] = [o for _, o in corners]
        corner_w[k, :len(corners)] = w
    stations = xr.Dataset(
        {"lat": ("station", st["lat"].sel(station=names).values),
         "lon": ("station", st["lon"].sel(station=names).values),
         "station_name": ("station", st["station_name"].sel(station=names).values.astype(str)),
         "nearest_lat": ("station", st["nearest_lat"].sel(station=names).values),
         "nearest_lon": ("station", st["nearest_lon"].sel(station=names).values),
         "corner_lat": (("station", "corner"), corner_lat), "corner_lon": (("station", "corner"), corner_lon),
         "corner_weight": (("station", "corner"), corner_w,
                           {"long_name": "bilinear weight of the sea corner (HTSGW, wind, rebuilt spectrum); "
                                         "NaN = no corner"})},
        coords={"station": names},
        attrs={"description": "stations of the forecast dataset for live forecasts (forecast/predict.py)",
               "source": str(fcfg.PARTITION_ZARR), "created": pd.Timestamp.now(tz="UTC").isoformat(),
               "gfs_spectrum_shape": json.dumps(fcfg.GFS_SPECTRUM_SHAPE)})
    location = loc.sel(station=names)
    path.parent.mkdir(parents=True, exist_ok=True)
    stations.to_netcdf(path, mode="w", group="stations")
    location.to_netcdf(path, mode="a", group="station_location")
    print(f"{path}: {len(names)} stations ({path.stat().st_size / 1024:.0f} kB)")
    return stations


def load_forecast_static(path=None) -> tuple[xr.Dataset, xr.Dataset] | None:
    """(stations, station_location) from the static file of export_forecast_static, or None if it is missing."""
    path = Path(path or fcfg.FORECAST_STATIC_FILE)
    if not path.exists():
        return None
    with xr.open_dataset(path, group="stations") as st, xr.open_dataset(path, group="station_location") as loc:
        return st.load(), loc.load()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build the forecast dataset (all groups unless a flag is given)")
    ap.add_argument("--station-spectra", action="store_true",
                    help="only (re)build the gfs_station_spectra group in the existing dataset")
    ap.add_argument("--location", action="store_true",
                    help="only (re)build the station_location group in the existing dataset")
    ap.add_argument("--forecast-static", action="store_true",
                    help="only (re)write the static file of the live forecasts (fcfg.FORECAST_STATIC_FILE)")
    ap.add_argument("--time-variables", action="store_true",
                    help="only add issue_hour and valid_hour to the station_times group of the existing dataset")
    args = ap.parse_args()
    everything = not (args.station_spectra or args.location or args.forecast_static or args.time_variables)
    if args.time_variables:
        append_time_variables()
    if everything:
        save(build_station_dataset())
    if everything or args.station_spectra:
        append_gfs_station_spectra()
    if everything or args.location:
        append_station_location()
    if everything or args.location or args.forecast_static:
        export_forecast_static()
