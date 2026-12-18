"""
Forecast configuration: archived NOAA GFS-Wave forecasts + RWS buoys
======================================================================
"""

from pathlib import Path

from nedsurfcast import config as cfg

FORECAST_DIR = cfg.PROCESSED_DIR / "forecast"
FORECAST_DIR.mkdir(parents=True, exist_ok=True)

""" Archived NOAA GFS-Wave (WAVEWATCH III) forecasts, s3://noaa-gfs-bdp-pds (available from 2021-03) """
GFSWAVE_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
GFSWAVE_GRID = "global.0p25"     # global.0p16 stops at 52.5N, atlocn.0p16 is the western Atlantic only
#GFSWAVE_CYCLES = [0]             # issue hours per day (0, 6, 12, 18 available)
#GFSWAVE_LEAD_HOURS = list(range(0, 73, 3))
GFSWAVE_CYCLES = [0, 6, 12, 18]             # issue hours per day (0, 6, 12, 18 available)
GFSWAVE_LEAD_HOURS = list(range(0, 121, 3))


# History features (forecast/load_data.py): the GFS spectrum at earlier valid times, from the same run or, before
# its issue time, from the earlier runs at this interval (h): the latest run covering that time
HISTORY_RUN_INTERVAL = 6

# The archive download (download/gfs.py, gridded fields and point spectra) fetches these runs and lead times. Training (forecast/preprocess.py),
# scoring and live forecasts use GFSWAVE_CYCLES and GFSWAVE_LEAD_HOURS.
GFSWAVE_DOWNLOAD_CYCLES = [0, 6, 12, 18]
GFSWAVE_DOWNLOAD_LEAD_HOURS = list(range(0, 121, 3))
# GRIB messages to keep, as "<VAR>:<level>" in the .idx files; each message is the full global field
GFSWAVE_FIELDS = [
    "HTSGW:surface",             # significant wave height (m)
    "PERPW:surface",             # peak period (s)
    "DIRPW:surface",             # peak direction (deg)
    "UGRD:surface",              # 10 m wind forcing (m/s); WIND/WDIR in the file are the same wind as speed/direction
    "VGRD:surface",
    "WVHGT:surface",             # wind sea partition: height, period, direction
    "WVPER:surface",
    "WVDIR:surface",
    # swell partitions, "1 in sequence" is the most energetic; the order swaps between time steps
    *[f"{var}:{n} in sequence" for n in (1, 2, 3) for var in ("SWELL", "SWPER", "SWDIR")],
]
GFSWAVE_DIR = cfg.RAW_DIR / "gfswave"

# GFS-Wave point output: full 2D spectra at a few stations (gfs.YYYYMMDD/HH/wave/station/bulls.tHHz/gfswave.<ID>.spec)
GFSWAVE_SPEC_STATIONS = {"K13": "K133", "EURO": "EPL3"}   # GFS station -> RWS spectrum station at the same spot
GFSWAVE_SPEC_DIR = cfg.RAW_DIR / "gfswave_spectra"

# cfgrib variable name -> NCEP name used in GFSWAVE_FIELDS; the preprocessed dataset uses the NCEP names
GFSWAVE_VAR_NAMES = {
    "swh": "HTSGW", "perpw": "PERPW", "dirpw": "DIRPW", "u": "UGRD", "v": "VGRD",
    "shts": "SWELL", "mpts": "SWPER", "swdir": "SWDIR",
    "shww": "WVHGT", "mpww": "WVPER", "wvdir": "WVDIR",
}


# Buoy spectrum partitioning (common/partition.py), tuned with forecast/check_partitions.py
BUOY_SPECTRA_WINDOW = "60min"                 # spectra averaged over [t - window, t + window] before partitioning
BUOY_PARTITION_KWARGS = dict(                 # passed to partition_spectrum
    f_range=(0.03, 0.5),                      # Hz; below 0.03 the buoy data is unreliable
    trough_ratio=0.6,
    min_df=0.02,
    max_dir_diff=60.0,
    min_hs=0.1,
)

""" Forecast dataset: GFS-Wave and buoy spectra at the stations (forecast/preprocess.py) """
# JONSWAP shape per GFS partition when rebuilding a 1D spectrum (common.partition.shape_parameters): gamma
# and tail exponent n (E ~ f^-n) from "lo" below t_lo to "hi" above t_hi seconds peak period. Fitted to GFS's
# own point spectra at K13/EURO by forecast/fit_spectrum_shape.py (classic JONSWAP: gamma 3.3, n 5).
# The hi values sit on the bounds (gamma >= 1, n >= 3): GFS's long-period partitions are broad.
GFS_SPECTRUM_SHAPE = dict(t_lo=8, t_hi=14, gamma=(1.74, 1.00), tail=(4.40, 3.00))
PARTITION_ZARR = FORECAST_DIR / "gfswave_partitions.zarr"

""" Spectrum correction model (forecast/train_vs_gfs_point.py, forecast/train_vs_buoys.py): score tables """
SPECTRUM_MODEL_DIR = FORECAST_DIR / "spectrum_model"
# trained PyTorch models of the spectrum correction (forecast/train_final.py, forecast/checkpoints.py):
# <model name>_<YYYYmmdd-HHMMSS>.pt, ensemble members <model name>_<YYYYmmdd-HHMMSS>_<n>.pt (n = 1, 2, ...)
CHECKPOINT_DIR = cfg.ROOT / "checkpoints"

""" Live forecasts (download/gfs.py --live, forecast/predict.py) """
# the newest 00z run and the shortest lead times (LIVE_HISTORY_LEAD_HOURS) of the runs before it, up to
# LIVE_HISTORY_HOURS back (history features); same file format as the archive, separate folder
LIVE_HISTORY_LEAD_HOURS = [0, 3]
LIVE_HISTORY_HOURS = 24                       # = the longest lag of load_data.HISTORY_LAGS
GFSWAVE_LIVE_DIR = cfg.RAW_DIR / "gfswave_live"
FORECAST_MODEL = "cnn-hlf-time"               # name in forecast/models.MODELS, loaded from CHECKPOINT_DIR
FORECAST_MODEL_TIMESTAMP = "20261218-151216"  # pinned, local checkpoints (the operational model
                                              # lives in another repo); change both after training
# stations, their GFS cells and station_location for live forecasts without the zarr (in git;
# python -m nedsurfcast.forecast.preprocess --forecast-static)
FORECAST_STATIC_FILE = Path(__file__).parent / "static" / "forecast_static.nc"
FORECAST_OUTPUT_DIR = FORECAST_DIR / "forecasts"   # forecast_YYYYMMDD_HHz.json + forecast_latest.json
EXAMPLES_DIR = FORECAST_DIR / "examples"      # forecast/examples.py: best/worst corrected historical forecasts
