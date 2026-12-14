"""
Download measured RWS wave spectra from the RWsOS API (forecast pipeline)
===========================================================================

Per station and month one file rws_spectra/<station>/<station>_YYYY_MM.nc with dims (time, freq):
    energy_density   (m2/Hz)        variance density per 10 mHz bin
    direction        (deg)          mean direction per frequency, nautical "coming from"
    spread           (deg)          directional spread per frequency

Spectra arrive every 30 minutes. The API only holds about one year of values (older events
are null), so run this regularly.

A month file is complete if it was downloaded after the month ended (attribute "downloaded", for older files
without it the file's modification time). Complete files are skipped; the running month and months
downloaded while they were running are downloaded again. The new file replaces the old one only if it has
at least as many spectra (the API drops old values: a late refresh must not lose data).

Run from anywhere with: python -m nedsurfcast.download.rws_spectra
"""

import datetime as dt
import os

import numpy as np
import xarray as xr

from nedsurfcast import config as cfg

MISSING = 99999
HEADERS = {"User-Agent": "nedsurfcast"}

RWS_SPECTRA_URL = "https://rwsos.rws.nl/wb-api/dd/2.0"
RWS_SPECTRA_SOURCE = "S_1"                    # "meting" (measurement)
RWS_SPECTRA_SERIES = {                        # API observationTypeId -> variable name, 51 frequency bins each
    "GD.28-78": "energy_density",             # cm2 s (converted to m2/Hz on download)
    "GR.1-51": "direction",                   # mean direction per frequency (deg, coming from)
    "GR.52-102": "spread",                    # directional spread per frequency (deg)
}
RWS_SPECTRA_NBINS = 51                        # bin i covers [10 i, 10 i + 10) mHz
RWS_SPECTRA_DF = 0.01                         # Hz

def _get_json(session, path: str, **params) -> dict:
    r = session.get(f"{RWS_SPECTRA_URL}/{path}", params=params, headers=HEADERS, timeout=300)
    r.raise_for_status()
    return r.json()


def list_spectrum_stations(session) -> dict[str, tuple[str, float, float]]:
    """Station code -> (name, lat, lon) for every station that publishes spectra."""
    d = _get_json(session, "locations/geojson", sourceName=RWS_SPECTRA_SOURCE,
                  observationTypeId=next(iter(RWS_SPECTRA_SERIES)), boundingBox="[2,48.56,7.5,57]")
    out = {}
    for feature in d["features"]:
        props = feature["properties"]
        lon, lat = feature["geometry"]["coordinates"][:2]
        out.setdefault(props["id"], (props.get("locationName", ""), lat, lon))
    return out


def _fetch_series(session, station: str, obs_id: str, start: dt.datetime, end: dt.datetime):
    """One series over [start, end) -> (times, array (n_times, nbins)) with NaN for missing values."""
    # endTime is inclusive in the API, stop one second early so months do not overlap
    d = _get_json(session, "timeseries", observationTypeId=obs_id, sourceName=RWS_SPECTRA_SOURCE,
                  locationCode=station, startTime=f"{start:%Y-%m-%dT%H:%M:%SZ}",
                  endTime=f"{end - dt.timedelta(seconds=1):%Y-%m-%dT%H:%M:%SZ}")
    rows, meta = {}, {}
    for result in d.get("results", []):
        meta = result
        for event in result["events"]:
            values = event.get("value")
            if isinstance(values, list) and len(values) == RWS_SPECTRA_NBINS:
                t = np.datetime64(event["timeStamp"].replace("Z", ""), "ns")
                rows[t] = [np.nan if v is None or v == MISSING else v for v in values]
    times = np.array(sorted(rows), dtype="datetime64[ns]")
    values = np.array([rows[t] for t in times], dtype=float).reshape(-1, RWS_SPECTRA_NBINS)
    return times, values, meta


def _downloaded_at(filename) -> dt.datetime:
    """When the file was downloaded (UTC): its "downloaded" attribute, else its modification time."""
    with xr.open_dataset(filename) as ds:
        stamp = ds.attrs.get("downloaded")
    if stamp:
        return dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
    return dt.datetime.fromtimestamp(os.path.getmtime(filename), dt.timezone.utc).replace(tzinfo=None)


def _n_spectra(filename) -> int:
    with xr.open_dataset(filename) as ds:
        return ds.sizes["time"]


def download_station_month(session, station: str, month: dt.datetime, overwrite: bool = False):
    """One station-month (the whole month, whatever the start and end of the run). Skipped if the file
    is complete (downloaded after the month ended), unless overwrite. An existing file is only replaced by
    one with at least as many spectra."""
    month_end = (month.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    out_dir = cfg.RWS_SPECTRA_DIR / station
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = out_dir / f"{station}_{month:%Y_%m}.nc"
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    if filename.exists() and not overwrite:
        downloaded = _downloaded_at(filename)
        if downloaded >= month_end:
            print(f"{filename.name}: complete (downloaded {downloaded:%Y-%m-%d}), skipping")
            return
        print(f"{filename.name}: downloaded {downloaded:%Y-%m-%d %H:%M} before the month ended, refreshing")

    series, meta = {}, {}
    for obs_id, name in RWS_SPECTRA_SERIES.items():
        times, values, m = _fetch_series(session, station, obs_id, month, month_end)
        series[name] = xr.DataArray(values, dims=("time", "freq"), coords={"time": times})
        meta = meta or m

    ds = xr.Dataset(series)   # outer join on time
    ds["energy_density"] = ds["energy_density"] / 1e4               # cm2 s = cm2/Hz -> m2/Hz
    ds = ds.dropna("time", how="all", subset=["energy_density"])    # the API keeps empty events for old dates
    if ds.sizes["time"] == 0:
        print(f"{station} {month:%Y-%m}: no spectra with values, nothing written")
        return

    df = RWS_SPECTRA_DF
    ds = ds.assign_coords(freq=np.arange(RWS_SPECTRA_NBINS) * df + df / 2)   # bin centres (Hz)
    ds["freq"].attrs = {"units": "Hz", "long_name": "centre of the 10 mHz frequency bin"}
    ds["energy_density"].attrs = {"units": "m2/Hz", "long_name": "variance density"}
    ds["direction"].attrs = {"units": "degree", "long_name": "mean wave direction per frequency (coming from)"}
    ds["spread"].attrs = {"units": "degree", "long_name": "directional spread per frequency"}

    lon, lat = meta.get("location", {}).get("geometry", {}).get("coordinates", [np.nan, np.nan])[:2]
    ds.attrs = {"station": station, "station_name": meta.get("location", {}).get("properties", {}).get("locationName", ""),
                "lat": lat, "lon": lon, "source": f"{RWS_SPECTRA_URL} ({RWS_SPECTRA_SOURCE})",
                "downloaded": f"{now:%Y-%m-%dT%H:%M:%SZ}"}   # complete if >= the month's end
    n_old = _n_spectra(filename) if filename.exists() else 0
    if ds.sizes["time"] < n_old:
        print(f"WARNING {filename.name}: download has {ds.sizes['time']} spectra, the existing file {n_old}: kept the existing file")
        return
    tmp = filename.with_suffix(".nc.tmp")                           # write fully, then replace
    ds.to_netcdf(tmp)
    os.replace(tmp, filename)
    print(f"{filename.name}: {ds.sizes['time']} spectra written" + (f" (was {n_old})" if n_old else ""))


def download_rws_spectra(stations=None, start: dt.datetime = cfg.START_DATE, end: dt.datetime = cfg.END_DATE,
                         overwrite: bool = False):
    """All months touching [start, end) for every station (default RWS_SPECTRA_STATIONS)."""
    import requests

    stations = stations or cfg.RWS_SPECTRA_STATIONS
    with requests.Session() as session:
        for station in stations:
            month = start.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            while month < end:
                download_station_month(session, station, month, overwrite)
                month = (month.replace(day=28) + dt.timedelta(days=4)).replace(day=1)


if __name__ == "__main__":
    download_rws_spectra()
