"""
Live forecasts of the corrected spectrum at the buoy stations
===============================================================

From one GFS-Wave run (by default the newest 00z run; the model is trained on all cycles of
fcfg.GFSWAVE_CYCLES, so --issue may give any of them) the inputs are built exactly as forecast/preprocess.py and
forecast/load_data.py build them for training, the saved model (fcfg.FORECAST_MODEL, forecast/checkpoints.py)
predicts the correction, and the result is written as JSON.

Inputs (download/gfs.py --live, in fcfg.GFSWAVE_LIVE_DIR; the same file format as the archive):
    run at the issue time T, fcfg.GFSWAVE_LEAD_HOURS     GFS spectrum (rebuilt from the partitions) and bulk context
    runs at T - 6, 12, 18, 24 h, f000/f003               history features before T (fcfg.LIVE_HISTORY_LEAD_HOURS)

Per station (preprocess sections 2 and 3): the spectrum is rebuilt from the partitions at each sea corner and
interpolated bilinearly (preprocess.rebuild_at_station, float32 like the zarr; the model input and the history),
HTSGW and wind are bilinear over the same sea corners, peak period and direction nearest. load_data.history_pairs_from gives the same
history pairs as in training. Location and fetch features come from station_location (static per station).
Time features: issue_hour and valid_hour (hour of day UTC of the issue and valid time, int8), as
preprocess.time_variables writes them to the zarr; load_data.time_features turns them into sin/cos.
build_inputs on the archive (fcfg.GFSWAVE_DIR) gives the same feature matrix as load_data for the same run,
also with the history runs cut to fcfg.LIVE_HISTORY_LEAD_HOURS as download_live fetches them.

Stations, their GFS cells and station_location come from fcfg.FORECAST_STATIC_FILE (small, in git; written by
preprocess.export_forecast_static), so no zarr is needed; without that file they are read from the zarr. The
model is fcfg.FORECAST_MODEL at the pinned fcfg.FORECAST_MODEL_TIMESTAMP (local checkpoints, not in git; the operational model lives in another repo).

Output (fcfg.FORECAST_OUTPUT_DIR/forecast_YYYYMMDD_HHz.json and forecast_latest.json):
    issue_time, model, model_timestamp, created, freq (Hz), units, period_bands (Hz), stations: list of
        id, name, lat, lon, evaluated (False for cfg.TRAIN_ONLY_STATIONS: trained on, never tested)
        forecast: per lead time  lead_hours, valid_time, wind (GFS 10 m wind at the station: speed m/s, dir
            degree coming from; u and v bilinear over the sea corners, as the model input), and for "corrected" (model) and "gfs" (the rebuilt
            GFS spectrum, uncorrected):
                energy      m2/Hz per frequency bin
                direction   deg (coming from), energy-weighted mean per bin; null in empty bins
                hm0         m: total and per period band (as in the training scores)
                partitions  common.partition.partition_spectrum with fcfg.BUOY_PARTITION_KWARGS (as for the
                            buoys): hs, tp, fp, dir, f_lo, f_hi; spread is null (the model has no spread)
NaN is written as null.

Run from anywhere with: python -m nedsurfcast.forecast.predict [--issue YYYYMMDDHH] [--model NAME] [--no-download]
"""

import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from nedsurfcast.common.partition import partition_spectrum
from nedsurfcast.forecast import config as fcfg
from nedsurfcast import config as cfg
from nedsurfcast.forecast.checkpoints import load_model
from nedsurfcast.forecast.load_data import PERIOD_BANDS, _wind_from, corrected_spectrum, features, history_pairs_from
from nedsurfcast.forecast.preprocess import (extract_gfs_cells, load, rebuild_at_station,
                                             load_forecast_static, spectrum_freqs, station_cells)
from nedsurfcast.forecast.scoring import band_hm0

DECIMALS = dict(energy=5, direction=1, hm0=3, partition=4, wind_speed=1, wind_dir=0)


# ---------------------------------------------------------------------------
# 1. INPUTS, AS IN TRAINING
# ---------------------------------------------------------------------------

def _run_file(run_dir: Path, issue: dt.datetime) -> Path:
    path = Path(run_dir) / f"gfswave_{issue:%Y%m%d}_{issue:%H}z.nc"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: python -m nedsurfcast.download.gfs --live --issue {issue:%Y%m%d%H}")
    return path


def station_setup() -> dict:
    """Stations (cfg.RWS_SPECTRA_STATIONS) with their nearest sea cell, bilinear sea corners and location table:
    from the static file (fcfg.FORECAST_STATIC_FILE, preprocess.export_forecast_static), or, if it is missing,
    from the zarr dataset (as the static file was made)."""
    static = load_forecast_static()
    out = {"names": [], "lat": [], "lon": [], "label": [], "nearest": [], "corners": [], "weights": []}
    if static is not None:
        st, loc = static
        out["source"] = str(fcfg.FORECAST_STATIC_FILE)
        for s in st["station"].values:
            if s not in cfg.RWS_SPECTRA_STATIONS:
                continue
            row = st.sel(station=s)
            ok = np.isfinite(row["corner_weight"].values)
            out["names"].append(str(s))
            out["lat"].append(float(row["lat"]))
            out["lon"].append(float(row["lon"]))
            out["label"].append(str(row["station_name"].values))
            out["nearest"].append((float(row["nearest_lat"]), float(row["nearest_lon"])))
            out["corners"].append([(float(a), float(o)) for a, o in zip(row["corner_lat"].values[ok],
                                                                        row["corner_lon"].values[ok])])
            out["weights"].append(row["corner_weight"].values[ok])
        missing = set(cfg.RWS_SPECTRA_STATIONS) - set(out["names"])
        if missing:
            print(f"warning: stations {sorted(missing)} are not in {fcfg.FORECAST_STATIC_FILE.name}; "
                  "python -m nedsurfcast.forecast.preprocess --forecast-static")
        out["location"] = loc
        return out

    st = load("stations").load()
    sea_mask = load("sea_mask")["sea_mask"].load()
    out["source"] = str(fcfg.PARTITION_ZARR)
    for s in [s for s in st["station"].values if s in cfg.RWS_SPECTRA_STATIONS]:
        lat, lon = float(st["lat"].sel(station=s)), float(st["lon"].sel(station=s))
        c = station_cells(sea_mask, lat, lon)
        stored = (float(st["nearest_lat"].sel(station=s)), float(st["nearest_lon"].sel(station=s)))
        assert np.allclose(c["nearest"], stored), f"{s}: nearest cell {c['nearest']} != dataset {stored}"
        out["names"].append(str(s))
        out["lat"].append(lat)
        out["lon"].append(lon)
        out["label"].append(str(st["station_name"].sel(station=s).values))
        out["nearest"].append(stored)
        out["corners"].append(c["corners"] or [stored])
        out["weights"].append(c["weights"] if len(c["corners"]) else np.array([1.0]))
    out["location"] = load("station_location").load()
    return out


def _cells(stations: dict) -> tuple[list, dict]:
    cells = sorted({c for k in range(len(stations["names"])) for c in [stations["nearest"][k], *stations["corners"][k]]})
    return cells, {c: i for i, c in enumerate(cells)}


def _parts(pts: xr.Dataset, cell_idx: list[int]) -> np.ndarray:
    """extract_gfs_cells output of one run -> partitions (lead, station, 4, 3) with (hs, tp, dir)."""
    return np.stack([pts[v].values[0][:, cell_idx] for v in ("hs", "tp", "dir")], -1)


def _rebuilt(pts: xr.Dataset, stations: dict, cell_index: dict, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """extract_gfs_cells output of one run -> rebuilt spectra (lead, station, freq), rebuilt at each station's sea
    corners and interpolated with the bilinear weights, as in the zarr group gfs_rebuilt (float32, as load_data)."""
    parts = _parts(pts, list(range(len(cell_index))))                      # (lead, cell, 4, 3)
    htsgw = pts["htsgw"].values[0]                                         # (lead, cell)
    out = [rebuild_at_station(parts, htsgw, [cell_index[c] for c in corners], w, f)
           for corners, w in zip(stations["corners"], stations["weights"])]
    return np.stack([e for e, _ in out], 1), np.stack([d for _, d in out], 1)


def history_runs(issue: dt.datetime) -> list[dt.datetime]:
    """The runs before `issue` that the history features need (oldest first)."""
    n = fcfg.LIVE_HISTORY_HOURS // fcfg.HISTORY_RUN_INTERVAL
    return [issue - dt.timedelta(hours=k * fcfg.HISTORY_RUN_INTERVAL) for k in range(n, 0, -1)]


def build_inputs(issue: dt.datetime, run_dir: Path = None, stations: dict = None) -> dict:
    """The `data` dict of load_data.load_data for every (lead, station) of run `issue`, without buoy data:
    gfs_energy, gfs_direction, freq, index, meta, history_pairs (so load_data.features works unchanged).
    run_dir defaults to the live folder; fcfg.GFSWAVE_DIR (the archive) gives the training inputs."""
    run_dir = Path(run_dir or fcfg.GFSWAVE_LIVE_DIR)
    stations = stations or station_setup()
    names = stations["names"]
    f_buoy, f_sel = spectrum_freqs()
    f = f_buoy[f_sel]
    cells, cell_index = _cells(stations)
    near = [cell_index[c] for c in stations["nearest"]]
    leads = np.array(fcfg.GFSWAVE_LEAD_HOURS)

    # the run itself
    pts = extract_gfs_cells([_run_file(run_dir, issue)], cells)
    if list(pts["lead_hours"].values) != list(leads):
        raise ValueError(f"run {issue:%Y%m%d %H}z has lead times {pts['lead_hours'].values}, expected {leads}")
    parts = _parts(pts, near)                                              # (lead, station, 4, 3)
    n_lead, n_st = parts.shape[:2]
    gfs_e, gfs_d = _rebuilt(pts, stations, cell_index, f)                   # model input, (lead, station, freq)
    bulk = {}
    for v, src in (("gfs_htsgw", "htsgw"), ("gfs_u10", "u10"), ("gfs_v10", "v10")):
        a = pts[src].values[0]                                             # (lead, cell)
        bulk[v] = np.stack([a[:, [cell_index[c] for c in stations["corners"][k]]] @ stations["weights"][k]
                            for k in range(n_st)], 1)
    bulk["gfs_perpw"] = pts["perpw"].values[0][:, near].astype(float)     # float64, as station_times
    bulk["gfs_dirpw"] = pts["dirpw"].values[0][:, near].astype(float)

    # rebuilt spectra of the earlier runs and this run (time, lead, station, freq), for the history
    runs = history_runs(issue) + [issue]
    e_all = np.full((len(runs), n_lead, n_st, len(f)), np.nan, np.float32)
    d_all = np.full_like(e_all, np.nan)
    e_all[-1], d_all[-1] = gfs_e, gfs_d
    for jt, run in enumerate(runs[:-1]):
        path = Path(run_dir) / f"gfswave_{run:%Y%m%d}_{run:%H}z.nc"
        if not path.exists():
            print(f"warning: {path.name} missing, history before {issue:%Y-%m-%d %H}z from the other runs only")
            continue
        prev = extract_gfs_cells([path], cells)
        pe, pd_ = _rebuilt(prev, stations, cell_index, f)
        for j, h in enumerate(prev["lead_hours"].values):
            if h in leads:
                e_all[jt, list(leads).index(h)], d_all[jt, list(leads).index(h)] = pe[j], pd_[j]

    # rows ordered like load_data: (time, lead, station)
    il, ist = (a.ravel() for a in np.meshgrid(np.arange(n_lead), np.arange(n_st), indexing="ij"))
    it = np.full_like(il, len(runs) - 1)
    t_issue = np.datetime64(issue, "ns")
    meta = pd.DataFrame({"time": np.full(len(il), t_issue), "station": np.array(names)[ist],
                         "lead_hours": leads[il]} | {v: a[il, ist] for v, a in bulk.items()})
    meta["issue_hour"] = np.int8(issue.hour)                               # as preprocess.time_variables
    meta["valid_hour"] = ((issue.hour + leads[il]) % 24).astype(np.int8)
    data = {"gfs_energy": gfs_e[il, ist], "gfs_direction": gfs_d[il, ist],
            "freq": f, "index": (it, il, ist), "meta": meta, "station_location": stations["location"]}
    data["history_pairs"] = history_pairs_from(e_all, d_all, np.array([np.datetime64(r, "ns") for r in runs]),
                                               leads, data["index"])
    return data


# ---------------------------------------------------------------------------
# 2. FORECAST AND JSON
# ---------------------------------------------------------------------------

def _round(a, decimals):
    """Array -> nested list with NaN as None."""
    a = np.round(np.asarray(a, float), decimals)
    return [None if not np.isfinite(v) else float(v) for v in a]


def spectrum_summary(energy: np.ndarray, direction: np.ndarray, f: np.ndarray, spread: np.ndarray = None) -> dict:
    """One spectrum -> {energy, direction, hm0, partitions} as in the forecast JSON (module docstring).
    spread (deg per bin, measured spectra only) gives the partitions a spread; without it spread is null."""
    e = energy[None]
    hm0 = {"total": band_hm0(e, f)[0]} | {band: band_hm0(e, f, lo, hi)[0] for band, (lo, hi) in PERIOD_BANDS.items()}
    parts = partition_spectrum(f, energy, direction, spread, **fcfg.BUOY_PARTITION_KWARGS)
    keys = ("hs", "tp", "fp", "dir", "spread", "f_lo", "f_hi")
    return {"energy": _round(energy, DECIMALS["energy"]), "direction": _round(direction, DECIMALS["direction"]),
            "hm0": dict(zip(hm0, _round(list(hm0.values()), DECIMALS["hm0"]))),
            "partitions": [dict(zip(keys, _round([p[k] for k in keys], DECIMALS["partition"]))) for p in parts]}


def wind_summary(data: dict) -> list[dict]:
    """Per row of data["meta"]: the GFS 10 m wind at the station {speed (m/s), dir (deg, coming from)}, as the
    model gets it (load_data._wind_from: u and v bilinear over the sea corners, then speed and direction)."""
    wind_dir, speed = _wind_from(data)
    return [{"speed": s, "dir": d % 360 if d is not None else None}
            for s, d in zip(_round(speed, DECIMALS["wind_speed"]), _round(wind_dir, DECIMALS["wind_dir"]))]


def forecast(issue: dt.datetime, model_name: str = None, run_dir: Path = None) -> dict:
    """Corrected spectra of run `issue` at every station and lead time -> the JSON structure (module docstring)."""
    model_name = model_name or fcfg.FORECAST_MODEL
    # the pinned model; another model (--model): its newest checkpoint
    model = load_model(model_name, fcfg.FORECAST_MODEL_TIMESTAMP if model_name == fcfg.FORECAST_MODEL else None)
    stations = station_setup()
    data = build_inputs(issue, run_dir, stations)
    f = data["freq"]
    if not np.allclose(model.freq, f):
        raise ValueError("the model was trained on other frequency bins")
    energy, direction = corrected_spectrum(data, model.predict(features(data, model.feature_set)))
    m = data["meta"]
    wind = wind_summary(data)
    out = {"issue_time": f"{issue:%Y-%m-%dT%H:%MZ}", "model": model.name, "model_timestamp": model.timestamp,
           "created": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%MZ}", "freq": _round(f, 4),
           "units": {"energy": "m2/Hz", "direction": "degree, coming from", "hm0": "m", "hs": "m", "tp": "s",
                     "fp": "Hz", "dir": "degree, coming from", "f_lo": "Hz", "f_hi": "Hz",
                     "wind_speed": "m/s", "wind_dir": "degree, coming from"},
           "period_bands": {band: [lo, hi] for band, (lo, hi) in PERIOD_BANDS.items()}, "stations": []}
    for k, name in enumerate(stations["names"]):
        rows = np.flatnonzero(m["station"].to_numpy() == name)
        rows = rows[np.argsort(m["lead_hours"].to_numpy()[rows])]
        out["stations"].append({
            "id": name, "name": stations["label"][k], "lat": stations["lat"][k], "lon": stations["lon"][k],
            "evaluated": name not in cfg.TRAIN_ONLY_STATIONS,
            "forecast": [{"lead_hours": int(m["lead_hours"].iat[r]),
                          "valid_time": f"{issue + dt.timedelta(hours=int(m['lead_hours'].iat[r])):%Y-%m-%dT%H:%MZ}",
                          "wind": wind[r],
                          "corrected": spectrum_summary(energy[r], direction[r], f),
                          "gfs": spectrum_summary(data["gfs_energy"][r], data["gfs_direction"][r], f)}
                         for r in rows]})
    return out


def write(result: dict, out_dir: Path = None) -> Path:
    out_dir = Path(out_dir or fcfg.FORECAST_OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    issue = dt.datetime.strptime(result["issue_time"], "%Y-%m-%dT%H:%MZ")
    path = out_dir / f"forecast_{issue:%Y%m%d}_{issue:%H}z.json"
    path.write_text(json.dumps(result, separators=(",", ":")), encoding="utf8")
    shutil.copyfile(path, out_dir / "forecast_latest.json")
    return path


if __name__ == "__main__":
    import argparse

    from nedsurfcast.download.gfs import download_live, latest_issue

    ap = argparse.ArgumentParser(description="Live forecast of the corrected spectrum at the buoy stations")
    ap.add_argument("--issue", help="issue time YYYYMMDDHH (default: the newest complete 00z run)")
    ap.add_argument("--model", help=f"model name in MODELS (default {fcfg.FORECAST_MODEL})")
    ap.add_argument("--no-download", action="store_true", help="use the files already in GFSWAVE_LIVE_DIR")
    args = ap.parse_args()
    issue = dt.datetime.strptime(args.issue, "%Y%m%d%H") if args.issue else None
    if not args.no_download:
        issue = download_live(issue)
    elif issue is None:
        issue = latest_issue()
    path = write(forecast(issue, args.model))
    print(f"forecast of the {issue:%Y-%m-%d %H}z run written to {path} (and forecast_latest.json)")
