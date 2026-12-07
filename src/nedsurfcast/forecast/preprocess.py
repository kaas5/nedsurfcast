"""
Forecast dataset: GFS-Wave wave systems matched to buoy wave systems
======================================================================

Archived GFS-Wave forecasts (wind sea + swell 1-3) are compared with wave systems measured by
the RWS buoys (partitions of the measured spectra, common/partition.py):

    1. buoy partitions at every GFS valid time (spectra averaged over +-BUOY_SPECTRA_WINDOW)
    2. GFS partitions at the station's nearest sea cell, merged to the buoy's resolution
       (merge_unresolvable: systems a 1D buoy cannot separate become one)
    3. Hungarian matching on peak frequency and direction (match_partitions)
    4. every GFS system becomes one sample: its matched buoy system is the target, or the
       target is "absent" (false alarm). Buoy systems without a GFS partner are misses.

One sample per GFS system removes the slot-order problem: there is no "swell 1 vs swell 1".

Zarr groups (one store, fcfg.PARTITION_ZARR):
    grid           (time, lead_hours, [swell_partition,] lat, lon)  GFS fields, unmerged, + sea_mask
    stations       (station,)        position, nearest sea cell, validation group
    station_times  (time, lead_hours, station)   bulk context at the station: HTSGW, wind (bilinear),
                                                 PERPW/DIRPW (nearest), buoy Hm0, whether a spectrum exists
    samples        (sample,)         one row per merged GFS system at a station
    misses         (miss,)           buoy systems that no GFS system matched
    spectra        (time, lead_hours, station, freq)   averaged buoy spectrum (energy, direction, spread)
                                     and the GFS spectrum rebuilt from its partitions (JONSWAP per partition
                                     with fcfg.GFS_SPECTRUM_SHAPE, common.partition.synthesize_spectrum)
                                     on the same frequency bins
    gfs_station_spectra (time, lead_hours, station, freq)   GFS's own point spectra at K133/EPL3
    gfs_rebuilt    (time, lead_hours, station, freq)   the rebuilt GFS spectrum at EVERY run/lead/station,
                                     also without a buoy spectrum (history features of the spectrum model)
    gfs_nowcast    (valid_time, station, freq)   rebuilt spectrum of the latest GFS state (f000/f003 of the
                                     00/06/12/18z runs): history features before the issue time
    station_location (station, [direction])   depth at the buoy and per coming-from direction the over-water
                                     distance to land (EMODnet DTM and GFS's 0.25 deg coastline) and the mean
                                     depth along the ray: location and fetch features (forecast/load_data.py)

Outside the zarr, fcfg.FORECAST_STATIC_FILE (section 8, kept in git): the stations, their GFS cells and
station_location in one small file, so live forecasts (forecast/predict.py) run without the zarr.

`time` is the issue time; valid_time = time + lead_hours. Samples and misses index the other
groups with time_idx, lead_idx and station. Model inputs and targets are not stored: forecast/load_data.py
builds them from these groups.

Run from anywhere with: python -m nedsurfcast.forecast.preprocess [--station-spectra | --rebuilt-spectra | --location |
                                                                   --forecast-static]
"""

import io
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from nedsurfcast import config as cfg
from nedsurfcast.common.buoys import match_to_sea_cell
from nedsurfcast.common.grouping import group_points
from nedsurfcast.common.partition import (average_spectra, jonswap, load_spectra, match_partitions,
                                          merge_unresolvable, partition_dataset, partition_distance,
                                          shape_parameters, synthesize_spectrum)
from nedsurfcast.forecast import config as fcfg

GRID_STEP = 0.25            # deg, GFS global.0p25
HS_SMALL = 0.3              # m; only used to split the report into small and large systems
# Station location (section 7): EMODnet DTM, resampled, and rays from every station in every direction
WCS_URL = "https://ows.emodnet-bathymetry.eu/wcs"
COVERAGE = "emodnet__mean"           # EMODnet DTM: negative = below sea level, positive = land elevation
BOX = dict(lat=(49.0, 61.0), lon=(-5.0, 12.0))   # deg; covers the North Sea and its coasts
RESOLUTION = 0.01                    # deg (~1 km); the DTM itself is ~115 m
TILE_DEG = 1.0                       # deg; BOX must be a whole number of tiles
BATHYMETRY_FILE = cfg.RAW_DIR / "emodnet" / "bathymetry_north_sea.nc"
N_DIRECTIONS = 360                   # 1 deg
RAY_STEP_KM = 0.5                    # finer than the grid, so narrow dunes/islands are not stepped over
RAY_MAX_KM = 500.0                   # longer rays (or leaving BOX) count as open sea
RAY_DEPTH_KM = 50.0                  # mean depth over the first part of the ray
MIN_DEPTH = 1.0                      # m; floor for depths (buoys near the surf zone, DTM noise)
KM_PER_DEG = 111.195
CFGRIB_NAMES = {"WVHGT": "shww", "WVPER": "mpww", "WVDIR": "wvdir", "SWELL": "shts", "SWPER": "mpts",
                "SWDIR": "swdir", "HTSGW": "swh", "PERPW": "perpw", "DIRPW": "dirpw", "UGRD": "u", "VGRD": "v"}


# ---------------------------------------------------------------------------
# 1. GFS FORECAST RUNS
# ---------------------------------------------------------------------------

def gfs_field_names() -> list[str]:
    # "HTSGW:surface" -> "HTSGW"; "SWELL:1/2/3 in sequence" -> one "SWELL" with a swell_partition dimension
    return list(dict.fromkeys(field.split(":")[0] for field in fcfg.GFSWAVE_FIELDS))


def gfs_files() -> list:
    """Downloaded runs (gfswave_YYYYMMDD_HHz.nc) with an issue time in cfg.DATE_RANGE."""
    files = sorted(fcfg.GFSWAVE_DIR.glob("gfswave_[0-9]*_[0-9][0-9]z.nc"))
    start, end = pd.Timestamp(cfg.START_DATE), pd.Timestamp(cfg.END_DATE)
    files = [f for f in files if start <= pd.to_datetime(f.stem.split("_")[1]) < end]
    if not files:
        raise FileNotFoundError(f"No GFS-Wave runs in {fcfg.GFSWAVE_DIR} for {start:%Y-%m-%d}..{end:%Y-%m-%d}; "
                                "run python -m nedsurfcast.download.gfs")
    return files


def load_gfs_runs() -> xr.Dataset:
    """All runs in cfg.DATE_RANGE stacked along issue time -> (time, lead_hours, [swell_partition,] lat, lon)."""
    runs = [xr.open_dataset(f, chunks={}) for f in gfs_files()]
    ds = xr.concat(runs, dim="time", join="outer")   # outer: a run missing some lead times gets NaN there
    ds = ds.drop_vars([c for c in ("orderedSequenceData",) if c in ds.coords])
    ds = ds.rename({k: v for k, v in fcfg.GFSWAVE_VAR_NAMES.items() if k in ds.data_vars})
    ds = ds.sortby("time")

    missing = [v for v in gfs_field_names() if v not in ds.data_vars]
    if missing:
        raise ValueError(f"{missing} are in GFSWAVE_FIELDS but not in the downloaded runs; download again with overwrite=True")
    return ds[gfs_field_names()]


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
    """
    lats = xr.DataArray([c[0] for c in cells], dims="cell")
    lons = xr.DataArray([c[1] for c in cells], dims="cell")
    n = CFGRIB_NAMES
    runs = []
    for i, f in enumerate(files):
        with xr.open_dataset(f) as ds:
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


def gfs_parts(hs, tp, dr) -> np.ndarray:
    """(n_partitions,) arrays -> (n, 3) with (hs, fp, dir); absent partitions (NaN or 0 m) -> NaN rows."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.column_stack([hs, 1 / tp, dr]).astype(float)
    out[~(np.isfinite(hs) & (hs > 0))] = np.nan
    return out


def _distance_km(lat1, lon1, lat2, lon2):
    # Equirectangular, accurate enough over the North Sea
    dx = (np.asarray(lon2) - lon1) * 111.32 * np.cos(np.deg2rad(lat1))
    dy = (np.asarray(lat2) - lat1) * 110.57
    return np.hypot(dx, dy)


# ---------------------------------------------------------------------------
# 3. MATCHED WAVE SYSTEMS
# ---------------------------------------------------------------------------

def buoy_partitions(spectra: xr.Dataset, valid_times: np.ndarray) -> tuple[xr.Dataset, xr.Dataset]:
    """Averaged buoy spectra at the GFS valid times (time, freq) and their wave systems (time, partition)
    + hs_total (Hm0 in the partition range)."""
    averaged = average_spectra(spectra, window=fcfg.BUOY_SPECTRA_WINDOW).reindex(time=valid_times)
    return averaged, partition_dataset(averaged, max_partitions=6, **fcfg.BUOY_PARTITION_KWARGS)


def spectrum_freqs() -> tuple[np.ndarray, np.ndarray]:
    """Buoy frequency bin centres and the mask of the bins inside the partitioning range."""
    f = np.arange(fcfg.RWS_SPECTRA_NBINS) * fcfg.RWS_SPECTRA_DF + fcfg.RWS_SPECTRA_DF / 2
    lo, hi = fcfg.BUOY_PARTITION_KWARGS["f_range"]
    return f, (f >= lo) & (f <= hi)


def _other_systems(parts: np.ndarray, i: int) -> tuple[float, float, float]:
    """Order-invariant context of the systems other than i: count, combined Hs, energy-weighted direction."""
    others = np.delete(parts, i, axis=0)
    others = others[np.isfinite(others[:, 0])]
    if len(others) == 0:
        return 0, 0.0, np.nan
    e = others[:, 0] ** 2 / 16
    rad = np.deg2rad(others[:, 2])
    direction = np.rad2deg(np.arctan2(np.sum(e * np.sin(rad)), np.sum(e * np.cos(rad)))) % 360
    return len(others), float(4 * np.sqrt(e.sum())), float(direction)


def build_partition_dataset() -> dict[str, xr.Dataset]:
    files = gfs_files()
    gfs = load_gfs_runs()
    sea_mask = gfs["HTSGW"].isel(time=0, lead_hours=0).notnull().compute()
    sea_mask = sea_mask.drop_vars([c for c in sea_mask.coords if c not in ("lat", "lon")])
    print(f"GFS: {gfs.sizes['time']} runs x {gfs.sizes['lead_hours']} lead times, fields {list(gfs.data_vars)}")

    # stations with spectra in the period
    stations = {}
    for st in fcfg.RWS_SPECTRA_STATIONS:
        try:
            spectra = load_spectra(fcfg.RWS_SPECTRA_DIR, st, cfg.START_DATE, cfg.END_DATE)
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
    hs, tp, dr = pts["hs"].values, pts["tp"].values, pts["dir"].values

    # merged GFS systems per (run, lead, cell), computed once and shared by stations with the same cell
    f_buoy, f_sel = spectrum_freqs()
    f_spec = f_buoy[f_sel]
    cache = {}
    gfs_spec_cache = {}

    def cell_spectrum(it, il, c):
        # rebuilt from the raw (unmerged) partitions: the energies add up, so merging is irrelevant here
        if (it, il, c) not in gfs_spec_cache:
            gfs_spec_cache[(it, il, c)] = synthesize_spectrum(gfs_parts(hs[it, il, c], tp[it, il, c], dr[it, il, c]), f_spec,
                                                               fcfg.GFS_SPECTRUM_SHAPE)
        return gfs_spec_cache[(it, il, c)]

    def cell_systems(it, il, c):
        if (it, il, c) not in cache:
            p = gfs_parts(hs[it, il, c], tp[it, il, c], dr[it, il, c])
            if fcfg.MERGE_GFS:
                p = merge_unresolvable(p, f_buoy, fcfg.GFS_SPECTRUM_SHAPE, **fcfg.BUOY_PARTITION_KWARGS)
            cache[(it, il, c)] = p[np.isfinite(p[:, 0])] if len(p) else p
        return cache[(it, il, c)]

    station_times = {v: np.full((n_time, n_lead, len(names)), np.nan)
                     for v in ("gfs_htsgw", "gfs_u10", "gfs_v10", "gfs_perpw", "gfs_dirpw", "buoy_hm0")}
    spec_shape = (n_time, n_lead, len(names), len(f_spec))
    spectra_out = {v: np.full(spec_shape, np.nan, dtype=np.float32)
                   for v in ("buoy_energy", "buoy_direction", "buoy_spread", "gfs_energy", "gfs_direction")}
    valid_pos = np.searchsorted(valid_times, valid)                      # (time, lead) -> index in valid_times
    samples, misses = [], []
    for k, st in enumerate(names):
        s = stations[st]
        averaged, buoy = buoy_partitions(s["spectra"], valid_times)
        for v, src in (("buoy_energy", "energy_density"), ("buoy_direction", "direction"), ("buoy_spread", "spread")):
            spectra_out[v][:, :, k, :] = averaged[src].values[:, f_sel][valid_pos]
        b_all = np.stack([buoy.hs.values, buoy.fp.values, buoy.dir.values, buoy.spread.values], -1)
        b_hm0 = buoy["hs_total"].values
        tpos = {t: i for i, t in enumerate(valid_times)}
        near = cell_index[s["nearest"]]
        corners = [cell_index[c] for c in s["corners"]] or [near]
        w = s["weights"] if len(s["corners"]) else np.array([1.0])

        # bulk context: bilinear for the smooth fields, nearest for peak period/direction
        for v, src in (("gfs_htsgw", "htsgw"), ("gfs_u10", "u10"), ("gfs_v10", "v10")):
            station_times[v][:, :, k] = np.einsum("tlc,c->tl", pts[src].values[:, :, corners], w)
        station_times["gfs_perpw"][:, :, k] = pts["perpw"].values[:, :, near]
        station_times["gfs_dirpw"][:, :, k] = pts["dirpw"].values[:, :, near]

        for it in range(n_time):
            for il in range(n_lead):
                iv = tpos[valid[it, il]]
                if not np.isfinite(b_hm0[iv]):
                    continue                                    # no spectrum at this valid time
                station_times["buoy_hm0"][it, il, k] = b_hm0[iv]
                spectra_out["gfs_energy"][it, il, k], spectra_out["gfs_direction"][it, il, k] = cell_spectrum(it, il, near)
                g = cell_systems(it, il, near)
                b = b_all[iv][np.isfinite(b_all[iv][:, 0])]
                pairs, unmatched_g, unmatched_b = match_partitions(g, b, **fcfg.MATCH_KWARGS)
                partner = dict(pairs)
                key = dict(time_idx=it, lead_idx=il, station=st)
                for i in range(len(g)):
                    n_other, other_hs, other_dir = _other_systems(g, i)
                    j = partner.get(i)
                    row = dict(key, gfs_hs=g[i, 0], gfs_fp=g[i, 1], gfs_dir=g[i, 2], gfs_rank=i,
                               n_gfs_systems=len(g), other_hs=other_hs, other_dir=other_dir, matched=j is not None,
                               buoy_hs=np.nan, buoy_fp=np.nan, buoy_dir=np.nan, buoy_spread=np.nan, match_distance=np.nan)
                    if j is not None:
                        row.update(buoy_hs=b[j, 0], buoy_fp=b[j, 1], buoy_dir=b[j, 2], buoy_spread=b[j, 3],
                                   match_distance=float(partition_distance(g[i, 1], g[i, 2], b[j, 1], b[j, 2],
                                                                           fcfg.MATCH_KWARGS["sigma_f"],
                                                                           fcfg.MATCH_KWARGS["sigma_dir"])))
                    samples.append(row)
                for j in unmatched_b:
                    misses.append(dict(key, buoy_hs=b[j, 0], buoy_fp=b[j, 1], buoy_dir=b[j, 2], buoy_spread=b[j, 3],
                                       n_gfs_systems=len(g)))
        print(f"{st}: {sum(1 for r in samples if r['station'] == st)} GFS systems, "
              f"{sum(1 for r in misses if r['station'] == st)} missed buoy systems")

    coords_tl = {"time": pts.time.values, "lead_hours": pts.lead_hours.values}
    out = {}

    grid = gfs.copy()
    grid["sea_mask"] = sea_mask
    out["grid"] = grid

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

    out["station_times"] = xr.Dataset(
        {v: (("time", "lead_hours", "station"), a) for v, a in station_times.items()} |
        {"valid_time": (("time", "lead_hours"), valid), "has_buoy": (("time", "lead_hours", "station"),
                                                                     np.isfinite(station_times["buoy_hm0"]))},
        coords=coords_tl | {"station": names})

    out["spectra"] = xr.Dataset(
        {v: (("time", "lead_hours", "station", "freq"), a) for v, a in spectra_out.items()},
        coords=coords_tl | {"station": names, "freq": f_spec})
    out["spectra"]["freq"].attrs = {"units": "Hz", "long_name": "centre of the 10 mHz buoy frequency bin"}
    for v in ("buoy_energy", "gfs_energy"):
        out["spectra"][v].attrs = {"units": "m2/Hz"}
    for v in ("buoy_direction", "gfs_direction", "buoy_spread"):
        out["spectra"][v].attrs = {"units": "degree"}
    out["spectra"]["gfs_energy"].attrs["long_name"] = "JONSWAP per GFS partition (fcfg.GFS_SPECTRUM_SHAPE), summed; only where a buoy spectrum exists"
    out["samples"] = _table_to_dataset(pd.DataFrame(samples), "sample", pts, valid)
    out["misses"] = _table_to_dataset(pd.DataFrame(misses), "miss", pts, valid)
    return out


def _table_to_dataset(df: pd.DataFrame, dim: str, pts: xr.Dataset, valid: np.ndarray) -> xr.Dataset:
    """Rows -> Dataset along dim, with issue time, lead and valid time added for convenience."""
    ds = xr.Dataset({c: (dim, df[c].values) for c in df.columns})
    it, il = df["time_idx"].values, df["lead_idx"].values
    ds["time"] = (dim, pts.time.values[it])
    ds["lead_hours"] = (dim, pts.lead_hours.values[il])
    ds["valid_time"] = (dim, valid[it, il])
    ds["station"] = ds["station"].astype(str)
    return ds


# ---------------------------------------------------------------------------
# 4. WRITE AND REPORT
# ---------------------------------------------------------------------------

def save(groups: dict[str, xr.Dataset]):
    attrs = {
        "description": "GFS-Wave wave systems (merged to buoy resolution) matched to RWS buoy spectrum partitions",
        "time": "issue time of the forecast run; valid_time = time + lead_hours",
        "merge_gfs": str(fcfg.MERGE_GFS),
        "match_kwargs": json.dumps(fcfg.MATCH_KWARGS),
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
        if name == "grid":
            ds = ds.chunk({"time": 8, **{d: -1 for d in ds.dims if d != "time"}})
        ds.attrs = attrs
        ds.to_zarr(str(fcfg.PARTITION_ZARR), group=name, mode="a" if fcfg.PARTITION_ZARR.exists() else "w")
        print(f"  wrote group {name}: {dict(ds.sizes)}")
    print(f"Saved to {fcfg.PARTITION_ZARR}")


def load(group: str) -> xr.Dataset:
    return xr.open_zarr(str(fcfg.PARTITION_ZARR), group=group)


def report(samples: xr.Dataset, misses: xr.Dataset, station_times: xr.Dataset):
    s = samples[["station", "lead_hours", "gfs_hs", "matched"]].to_dataframe()
    m = misses[["station", "lead_hours", "buoy_hs"]].to_dataframe()
    s["size"] = np.where(s.gfs_hs >= HS_SMALL, f">= {HS_SMALL} m", f"< {HS_SMALL} m")
    m["size"] = np.where(m.buoy_hs >= HS_SMALL, f">= {HS_SMALL} m", f"< {HS_SMALL} m")

    def counts(by):
        c = pd.DataFrame({
            "matched": s[s.matched].groupby(by).size(),
            "unmatched_gfs": s[~s.matched].groupby(by).size(),
            "unmatched_buoy": m.groupby(by).size(),
        }).fillna(0).astype(int)
        c["false_alarm_rate"] = (c.unmatched_gfs / (c.matched + c.unmatched_gfs)).round(3)
        c["hit_rate"] = (c.matched / (c.matched + c.unmatched_buoy)).round(3)
        return c

    has = station_times["has_buoy"]
    print(f"\nRun/lead/station combinations with a buoy spectrum: {int(has.sum())} of {has.size} "
          f"({float(has.mean()):.0%}); without one there are no samples")
    total = counts(lambda _: "all")
    print("\nAll systems:"); print(total.to_string())
    print("\nBy size (GFS Hs for samples, buoy Hs for misses):"); print(counts("size").to_string())
    print("\nBy station:"); print(counts("station").to_string())
    by_lead = counts("lead_hours")
    print("\nBy lead time:"); print(by_lead.loc[[l for l in (0, 24, 48, 72) if l in by_lead.index]].to_string())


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
    edges_to = np.r_[centres - fcfg.RWS_SPECTRA_DF / 2, centres[-1] + fcfg.RWS_SPECTRA_DF / 2]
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
# 6. REBUILT GFS SPECTRA AT EVERY RUN, LEAD AND STATION
# ---------------------------------------------------------------------------

def _cell_parts(cell: xr.Dataset) -> np.ndarray:
    """GFS fields at one or more cells (no lat/lon dims) -> (..., partition, hs/tp/dir), partition 0 = wind sea."""
    return np.stack([np.concatenate([cell[w].values[..., None], cell[sw].transpose(..., "swell_partition").values], -1)
                     for w, sw in (("WVHGT", "SWELL"), ("WVPER", "SWPER"), ("WVDIR", "SWDIR"))], -1)


def _spectra_from_parts(p: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(rows, 4, 3) GFS partitions -> rebuilt energy and energy-weighted direction (rows, n_freq);
    NaN where no partition is present (missing run)."""
    present = np.isfinite(p[:, :, :2]).all(-1) & (np.nan_to_num(p[:, :, 0]) > 0)
    i, j = np.nonzero(present)
    hs, fp, rad = p[i, j, 0], 1 / p[i, j, 1], np.deg2rad(p[i, j, 2])
    gamma, n = shape_parameters(fp, fcfg.GFS_SPECTRUM_SHAPE)
    e_k = jonswap(f, hs, fp, gamma, n)                                   # (partitions, freq)
    e, es, ec = (np.zeros((len(p), len(f))) for _ in range(3))
    np.add.at(e, i, e_k)
    np.add.at(es, i, e_k * np.sin(rad)[:, None])
    np.add.at(ec, i, e_k * np.cos(rad)[:, None])
    d = np.where(e > 0, np.rad2deg(np.arctan2(es, ec)) % 360, np.nan)
    e[~present.any(1)] = np.nan
    return e, d


def rebuild_gfs_station_spectra() -> xr.Dataset:
    """GFS spectrum rebuilt from the partitions at each station's nearest cell (same shape as the group
    "spectra"), for EVERY run, lead time and station, also where no buoy spectrum exists. Used for the
    history features of the spectrum model (the spectrum at earlier valid times)."""
    stations = load("stations").load()
    grid = load("grid")
    f_buoy, f_sel = spectrum_freqs()
    f = f_buoy[f_sel]
    names = list(stations.station.values)
    shape = (grid.sizes["time"], grid.sizes["lead_hours"], len(names), len(f))
    energy = np.full(shape, np.nan, dtype=np.float32)
    direction = np.full(shape, np.nan, dtype=np.float32)
    for k, st in enumerate(names):
        cell = grid.sel(lat=float(stations["nearest_lat"].sel(station=st)),
                        lon=float(stations["nearest_lon"].sel(station=st))).load()
        e, d = _spectra_from_parts(_cell_parts(cell).reshape(-1, 4, 3), f)
        energy[:, :, k] = e.reshape(shape[0], shape[1], -1)
        direction[:, :, k] = d.reshape(shape[0], shape[1], -1)
    return xr.Dataset(
        {"energy": (("time", "lead_hours", "station", "freq"), energy, {"units": "m2/Hz"}),
         "direction": (("time", "lead_hours", "station", "freq"), direction,
                       {"units": "degree", "long_name": "mean direction per bin, coming from"})},
        coords={"time": grid["time"].values, "lead_hours": grid["lead_hours"].values, "station": names, "freq": f},
        attrs={"description": "GFS spectrum rebuilt from the partitions at the nearest cell, every run/lead/station",
               "gfs_spectrum_shape": json.dumps(fcfg.GFS_SPECTRUM_SHAPE)})


def rebuild_gfs_nowcast() -> xr.Dataset:
    """Rebuilt GFS spectrum of the latest GFS state at every 3-hourly valid time and station: f000 of the
    00/06/12/18z runs, f003 in between (00z runs from the grid, the others from fcfg.GFSWAVE_NOWCAST_DIR).
    Used for history features before the issue time, instead of the previous day's forecast."""
    stations = load("stations").load()
    grid = load("grid")
    f_buoy, f_sel = spectrum_freqs()
    f = f_buoy[f_sel]
    names = list(stations.station.values)
    lats = xr.DataArray(stations["nearest_lat"].values, dims="station")
    lons = xr.DataArray(stations["nearest_lon"].values, dims="station")
    fields = ["WVHGT", "WVPER", "WVDIR", "SWELL", "SWPER", "SWDIR"]
    leads = fcfg.GFSWAVE_NOWCAST_LEAD_HOURS

    def collect(ds):            # (time, lead_hours, ...) -> valid times and partitions (rows, station, 4, 3)
        pts = ds[fields].sel(lead_hours=leads).sel(lat=lats, lon=lons).load()
        valid = (pts["time"].values[:, None] + pts["lead_hours"].values[None, :].astype("timedelta64[h]")).ravel()
        p = _cell_parts(pts.transpose("time", "lead_hours", "station", ...))
        return valid, p.reshape(-1, len(names), 4, 3)

    pieces = [collect(grid)]
    start, end = pd.Timestamp(cfg.START_DATE), pd.Timestamp(cfg.END_DATE)
    files = [fl for fl in sorted(fcfg.GFSWAVE_NOWCAST_DIR.glob("gfswave_[0-9]*_[0-9][0-9]z.nc"))
             if start <= pd.to_datetime(fl.stem.split("_")[1]) < end]
    if not files:
        raise FileNotFoundError(f"No nowcast runs in {fcfg.GFSWAVE_NOWCAST_DIR}; "
                                "run python -m nedsurfcast.download.gfs --nowcast")
    for fl in files:
        with xr.open_dataset(fl) as ds:
            ds = ds.rename({k: v for k, v in fcfg.GFSWAVE_VAR_NAMES.items() if k in ds.data_vars})
            pieces.append(collect(ds.expand_dims("time")))
    valid = np.concatenate([v for v, _ in pieces])
    parts = np.concatenate([p for _, p in pieces])
    valid, first = np.unique(valid, return_index=True)          # sorted; the runs do not overlap
    e, d = _spectra_from_parts(parts[first].reshape(-1, 4, 3), f)
    shape = (len(valid), len(names), len(f))
    print(f"  nowcast: {len(files)} extra runs, {len(valid)} valid times, "
          f"{np.isfinite(e).all(1).mean():.1%} of (valid time, station) present")
    return xr.Dataset(
        {"energy": (("valid_time", "station", "freq"), e.reshape(shape).astype(np.float32), {"units": "m2/Hz"}),
         "direction": (("valid_time", "station", "freq"), d.reshape(shape).astype(np.float32),
                       {"units": "degree", "long_name": "mean direction per bin, coming from"})},
        coords={"valid_time": valid, "station": names, "freq": f},
        attrs={"description": "GFS spectrum rebuilt from the latest run (f000/f003) at every valid time and station",
               "gfs_spectrum_shape": json.dumps(fcfg.GFS_SPECTRUM_SHAPE)})


# ---------------------------------------------------------------------------
# 7. STATION LOCATION: bathymetry and exposure per direction (feature tokens "location"/"fetch")
# ---------------------------------------------------------------------------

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


def _sample(elev: xr.DataArray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Nearest-cell elevation; NaN outside BOX."""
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
    sea = load("grid")["sea_mask"].load()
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


def append_gfs_rebuilt():
    """(Re)build the groups gfs_rebuilt and gfs_nowcast (history features of the spectrum model)."""
    _append_group("gfs_rebuilt", rebuild_gfs_station_spectra())
    _append_group("gfs_nowcast", rebuild_gfs_nowcast())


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
# 8. STATIC FILE FOR LIVE FORECASTS (forecast/predict.py without the zarr)
# ---------------------------------------------------------------------------

MAX_CORNERS = 4


def export_forecast_static(path=None) -> xr.Dataset:
    """What a live forecast needs from this dataset, in one small netCDF file (fcfg.FORECAST_STATIC_FILE, kept
    in git), so forecast/predict.py runs without the zarr (e.g. in GitHub Actions). Two groups:
        stations          per station of fcfg.RWS_SPECTRA_STATIONS: lat, lon, station_name, nearest sea cell,
                          and the bilinear sea corners and weights of station_cells (corner_lat, corner_lon,
                          corner_weight; NaN-padded to MAX_CORNERS; no sea corner -> the nearest cell, weight 1)
        station_location  the group station_location for these stations (location and fetch features)
    Rebuild it after rebuilding the stations or station_location groups:
    python -m nedsurfcast.forecast.preprocess --forecast-static"""
    path = Path(path or fcfg.FORECAST_STATIC_FILE)
    st = load("stations").load()
    loc = load("station_location").load()
    sea_mask = load("grid")["sea_mask"].load()
    names = [s for s in st["station"].values if s in fcfg.RWS_SPECTRA_STATIONS]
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
                           {"long_name": "bilinear weight of the sea corner (HTSGW, wind); NaN = no corner"})},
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
    ap.add_argument("--rebuilt-spectra", action="store_true",
                    help="only (re)build the gfs_rebuilt and gfs_nowcast groups in the existing dataset")
    ap.add_argument("--location", action="store_true",
                    help="only (re)build the station_location group in the existing dataset")
    ap.add_argument("--forecast-static", action="store_true",
                    help="only (re)write the static file of the live forecasts (fcfg.FORECAST_STATIC_FILE)")
    args = ap.parse_args()
    everything = not (args.station_spectra or args.rebuilt_spectra or args.location or args.forecast_static)
    if everything:
        groups = build_partition_dataset()
        save(groups)
        report(groups["samples"], groups["misses"], groups["station_times"])
    if everything or args.station_spectra:
        append_gfs_station_spectra()
    if everything or args.rebuilt_spectra:
        append_gfs_rebuilt()
    if everything or args.location:
        append_station_location()
    if everything or args.location or args.forecast_static:
        export_forecast_static()
