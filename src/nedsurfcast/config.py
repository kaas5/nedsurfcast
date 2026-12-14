"""
Shared configuration for the nowcast and forecast pipelines
=============================================================

Pipeline-specific settings live in nowcast/config.py and forecast/config.py.
"""

from pathlib import Path
import datetime as dt

# ---------------------------------------------------------------------------
# 0. PATHS — absolute, so scripts work from any working directory
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
BUOY_DIR = RAW_DIR / "buoys"
RWS_SPECTRA_DIR = RAW_DIR / "rws_spectra"

# North Sea bounding box (lon_min, lon_max, lat_min, lat_max)
DOMAIN = dict(lon=slice(-4, 9), lat=slice(62, 51))  # note: lat often descending in ERA5

# Period of the measured RWS wave spectra (the RWsOS API keeps about one year; values start 2025-10-31).
# The nowcast data (ERA5, CMEMS, buoys in data/raw) was downloaded for 2024-01-01 .. 2025-01-01.
START_DATE = dt.datetime(2025, 11, 1) #dt.datetime(2025, 11, 1)
END_DATE = dt.datetime(2026, 12, 9)
DATE_RANGE = slice(START_DATE, END_DATE)

DUTCH_COAST = dict(lat=(51.2, 53.9), lon=(2.5, 7.3))  # (min, max) box for gridded residual predictions

# ---------------------------------------------------------------------------
# 1. RWS BUOYS
# ---------------------------------------------------------------------------

WAVE_VARS = ["VHM0", "VTM10", "VMDR"]    # sig. wave height, period, mean direction (CMEMS names, also used for the buoys)
RWS_WAVE_VARS = ["Hm0", "Tm-10", "Th0"]   # golfhoogte (cm), golfperiode (s, spectraal moment, m-10 nadruk op swell), golfrichting (graad)
RWS_TO_WAVE_VARS = {"Hm0": "VHM0", "Tm-10": "VTM10", "Th0": "VMDR"}

BUOY_IGNORE_LIST = ['honte.kaloot',
                    'pasvanterneuzen',
                    'vaarwaterlangshoofdplaat',
                    'vaarwaterlangshoofdplaat.4',
                    'valkenisse.overloop.nabijboei65a',
                    'marollegat',
                    'keeten',
                    'oosterschelde.4',
                    'hansweert.2',
                    'hansweert.2overloop',
                    'hansweert',
                    'bath.2',
                    'rilland.bath',
                    'markermeer.midden',
                    'markermeer.trintelzand',
                    'rotterdamsehoek.meetpaalfl2',
                    'ameland.nes',
                    'denhoorntexel.waddenzee.gatvandestier',
                    'denhelder.waddenzee.mondingnieuwehaven',
                    'oudewestereems.zuid',
                    'uithuizerwad',
                    'eemshaven.waddenzee',
                    # sheltered behind structures / in estuaries, not representable on the WW3 grid
                    'hoekvanholland.maeslantkering.beneden.noord',
                    'haringvlietsluizen.buiten',
                    'oudewestereems.noord.boei',
                    'stortemelk.oost',
                    'stortemelk.west']


RWS_VALID_QUALITY_CODES = ['00']  # 00 = normal value, 99 = missing/unreliable
# Physically plausible (min, max) per buoy variable; values outside are measurement errors or fill values
VALID_RANGE = {
    "VHM0": (0.0, 20.0),    # m
    "VTM10": (1.0, 25.0),   # s
    "VMDR": (0.0, 360.0),   # degrees
}
BUOY_GROUP_DISTANCE_KM = 15.0     # buoys whose matched cells are closer than this are held out together

""" Measured RWS wave spectra from the RWsOS viewer API (https://rwsos.rws.nl/viewer/) """
# The API only keeps about one year of spectra: older events exist but carry null values
# (checked 2026-11: values start 2025-10-31 for every station). Download regularly to build an archive.
RWS_SPECTRA_STATIONS = [                      # open sea and open coast; estuaries/sheltered buoys left out
    "K133",                                   # K13 Alpha (53.22N 3.22E), also a GFS-Wave station
    # EPL/EPL3, A12/A122 and MUNS/MUN1 publish identical spectra where both exist (copies, not separate
    # sensors): use one code per pair. SCHB/SCB2 are two different buoys at the same position.
    "EPL3",                                   # Euro platform (51.99N 3.28E), also a GFS-Wave station
    "A122",                                   # A12 platform (55.42N 3.82E); hardly any data after 2026-02
    "E131",                                   # Maasgeul E13 buoy
    "MUN1",                                   # Noordzee munitiestortplaats
    "SCHB", "SCB2",                           # Schouwenbank directional waveriders
    "HKZWN", "HKZWZ",                         # Hollandse Kust Zuid wind farm
    "HKNWN", "HKNWZ",                         # Hollandse Kust Noord wind farm
    "HKWWN", "HKWWZ",                         # Hollandse Kust West wind farm
    "IJG1",                                   # IJgeul IJ11 buoy
    "MMND",                                   # Maasmond (training only, see TRAIN_ONLY_STATIONS)
    "SGAT",                                   # Schulpengat
]
# Stations used for training but never as test station (no test fold, not scored): MMND is sheltered by the
# harbour dams (land within 5 km in ~half of the directions), far outside the open coast the scores are meant
# for. In training it covers the sheltered end of the location features (without it SGAT extrapolates).
TRAIN_ONLY_STATIONS = ["MMND"]