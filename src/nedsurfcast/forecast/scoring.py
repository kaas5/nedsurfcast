"""
Folds and scores of the spectrum correction model
===================================================

Folds (unseen stations in unseen time blocks). The issue times are split in cycles of CYCLE_DAYS (~2 months)
from the first issue time; the last HOLDOUT_DAYS of every full cycle are a holdout block (~15% of the time),
the rest is training time. Training leaves out the blocks a fold uses plus TEST_GAP_HOURS on both sides of them
(forecasts up to the longest lead time of neighbouring runs share valid times, plus a day against
autocorrelation). The holdout blocks have two roles:
    search blocks  SEARCH_BLOCKS (one winter, one summer block): only for the hyperparameter search
                   (search_folds, forecast/tune_cnn.py), never tested
    test blocks    the other blocks, in rotation (holdout_folds): every test block is tested once, with the
                   next test block (cyclic) as validation block for early stopping
Stations: a fold tests a held-out station group and validates on another held-out group; both groups are left
out of training entirely (also outside the blocks), so the test and the early stopping both judge unseen
stations.
    holdout_folds   per station group and test block: test the group in that block, validate on the next group
                    (cyclic, that has spectra there) in the next test block; train on everything else (incl. the search blocks and the
                    other test blocks) outside the two blocks +- TEST_GAP_HOURS: ~90% of the time
    search_folds    per set of station groups and search block: score the set in that block, validate on one
                    group of the next sets in the other search block; train outside ALL holdout blocks +-
                    TEST_GAP_HOURS (the search never sees a test block)
cfg.TRAIN_ONLY_STATIONS train in every fold but are never tested, validated or scored.

Metrics, per spectrum compared with the measured (averaged buoy) spectrum, columns METRICS:
    sqrt(E)       amplitude per bin, sqrt(E) - sqrt(E_buoy): the energy part of the training target
    direction     energy-weighted direction vectors per bin: the direction part of the target
    Hm0           total wave height over the buoy's frequency range
    Hm0 T<6 s / Hm0 6-10 s / Hm0 T>10 s    wave height of the energy in the bins of that period band
                  (T <= 6 s | 6 < T <= 10 s | T > 10 s)
Scores, pooled over all scored rows (sums of squares over rows, so larger groups weigh more):
    rmse          sqrt(sum err^2 / n)
    nrmse         sqrt(sum err^2 / sum measured^2): the error relative to the size of what was measured
                  (for direction: the measured energy-weighted vectors)
    skill         1 - sqrt(sum err^2 / sum err_baseline^2): improvement over a baseline spectrum
Bootstrap intervals resample whole forecast runs (consecutive lead times of one run are correlated).
"""

import numpy as np
import pandas as pd

from nedsurfcast import config as cfg
from nedsurfcast.forecast import config as fcfg
from nedsurfcast.forecast.load_data import PERIOD_BANDS, weighted_vector

EVAL_MIN_LEAD = 3               # h; lead 0 is the GFS analysis, not a forecast
SCORE_LEADS = [3, 6, 12, 24, 48, 72, 96, 120]
CYCLE_DAYS = 61                 # ~2 months: training time + one holdout block
HOLDOUT_DAYS = 9                # holdout block at the end of every full cycle (~15%)
SEARCH_BLOCKS = (0, 3)          # holdout blocks reserved for the hyperparameter search (winter, summer)
MIN_VALIDATION = 500            # spectra a validation group needs in its block (otherwise the next group)
TEST_GAP_HOURS = max(fcfg.GFSWAVE_LEAD_HOURS) + 24
BOOTSTRAP = 1000
SEED = 0
METRICS = ["sqrt(E)", "direction", "Hm0", "Hm0 T<6 s", "Hm0 6-10 s", "Hm0 T>10 s"]
KINDS = ("rmse", "nrmse", "skill")


# ---------------------------------------------------------------------------
# 1. FOLDS
# ---------------------------------------------------------------------------

Fold = tuple[str, np.ndarray, np.ndarray, np.ndarray]        # (label, is_train, is_val, is_test) row masks


def holdout_blocks(meta: pd.DataFrame) -> list[np.ndarray]:
    """Row masks of the holdout blocks: the last HOLDOUT_DAYS of every full CYCLE_DAYS cycle of issue times."""
    times = meta["time"].to_numpy()
    days = (times - times.min()) / np.timedelta64(1, "D")
    n_full = int((days.max() + 0.25) // CYCLE_DAYS)                  # + one 6-hourly step: the last run's period
    cycle, pos = days // CYCLE_DAYS, days % CYCLE_DAYS
    return [(cycle == c) & (pos >= CYCLE_DAYS - HOLDOUT_DAYS) for c in range(n_full)]


def _near(times: np.ndarray, block: np.ndarray) -> np.ndarray:
    """Rows within TEST_GAP_HOURS of a (contiguous) block: left out of training."""
    gap = np.timedelta64(TEST_GAP_HOURS, "h")
    return (times >= times[block].min() - gap) & (times <= times[block].max() + gap)


def block_roles(meta: pd.DataFrame) -> str:
    """Text table of the holdout blocks: index, role, first and last issue time."""
    times = pd.DatetimeIndex(meta["time"].to_numpy())
    lines = []
    for k, b in enumerate(holdout_blocks(meta)):
        role = "search" if k in SEARCH_BLOCKS else "test/validation"
        lines.append(f"  block {k}: {times[b].min():%Y-%m-%d %H} - {times[b].max():%Y-%m-%d %H}  {role}")
    return (f"Holdout blocks (last {HOLDOUT_DAYS} days of every {CYCLE_DAYS}-day cycle, +- {TEST_GAP_HOURS} h "
            f"left out of training around the blocks a fold uses):\n" + "\n".join(lines))


def _station_groups(meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    station, groups = meta["station"].to_numpy(), meta["buoy_group"].to_numpy()
    testable = ~np.isin(station, cfg.TRAIN_ONLY_STATIONS)
    return station, groups, testable


def _names(station, groups, testable, ids) -> str:
    return "/".join(sorted(np.unique(station[np.isin(groups, ids) & testable])))


def _validation_group(groups, testable, block, candidates):
    """The first of the candidate group ids with at least MIN_VALIDATION spectra in the block (stations are
    not measured everywhere all year)."""
    for h in candidates:
        if ((groups == h) & testable & block).sum() >= MIN_VALIDATION:
            return h
    raise ValueError("no station group with enough spectra in the validation block")


def holdout_folds(data: dict, test_groups=None) -> list[Fold]:
    """Per station group (test_groups: only these group ids) and test block in which it has spectra: test the
    group in the block, validate on the next group (cyclic, with at least MIN_VALIDATION spectra there) in the
    next test block (cyclic); train without both groups and outside both blocks +- TEST_GAP_HOURS. Every
    test-block row of a group is tested exactly once."""
    m = data["meta"]
    times = m["time"].to_numpy()
    station, groups, testable = _station_groups(m)
    blocks = holdout_blocks(m)
    test_ids = [k for k in range(len(blocks)) if k not in SEARCH_BLOCKS]
    group_ids = np.unique(groups[testable])
    folds = []
    for gi, g in enumerate(group_ids):
        if test_groups is not None and g not in test_groups:
            continue
        others = np.roll(group_ids, -gi)[1:]                         # the next groups, cyclic
        for i, k in enumerate(test_ids):
            is_test = (groups == g) & testable & blocks[k]
            if not is_test.any():
                continue
            v = test_ids[(i + 1) % len(test_ids)]
            h = _validation_group(groups, testable, blocks[v], others)
            is_train = ~np.isin(groups, [g, h]) & ~_near(times, blocks[k]) & ~_near(times, blocks[v])
            label = (f"{_names(station, groups, testable, [g])} block {k} "
                     f"(val {_names(station, groups, testable, [h])} block {v})")
            folds.append((label, is_train, (groups == h) & testable & blocks[v], is_test))
    return folds


def search_folds(data: dict, n_sets: int) -> list[Fold]:
    """For the hyperparameter search: the testable station groups in n_sets sets (round robin over the sorted
    ids); per search block and set (with spectra in the block): score the set in the block, validate on the
    first group of the next sets with enough spectra there (_validation_group) in the other search block; train
    without both, outside ALL holdout blocks +- TEST_GAP_HOURS."""
    m = data["meta"]
    times = m["time"].to_numpy()
    station, groups, testable = _station_groups(m)
    blocks = holdout_blocks(m)
    outside = ~np.any([_near(times, b) for b in blocks], 0)
    group_ids = np.unique(groups[testable])
    sets = [group_ids[i::n_sets] for i in range(n_sets)]
    folds = []
    for j, b in enumerate(SEARCH_BLOCKS):
        v = SEARCH_BLOCKS[(j + 1) % len(SEARCH_BLOCKS)]
        for i, held in enumerate(sets):
            if not (np.isin(groups, held) & testable & blocks[b]).any():
                continue
            h = _validation_group(groups, testable, blocks[v], np.concatenate(sets[i + 1:] + sets[:i]))
            out = np.isin(groups, held) | (groups == h)
            label = (f"{_names(station, groups, testable, held)} block {b} "
                     f"(val {_names(station, groups, testable, [h])} block {v})")
            folds.append((label, ~out & outside, (groups == h) & testable & blocks[v],
                          np.isin(groups, held) & testable & blocks[b]))
    return folds


# ---------------------------------------------------------------------------
# 2. SCORES
# ---------------------------------------------------------------------------

def band_hm0(energy: np.ndarray, f: np.ndarray, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    df = float(np.median(np.diff(f)))
    sel = (f >= lo) & (f < hi)
    return 4 * np.sqrt(energy[:, sel].sum(1) * df)


def _terms(sets: dict, data: dict, rows: np.ndarray) -> tuple[dict, dict]:
    """Per scored row: squared error per metric of every set, and the squared measured value per metric."""
    f = data["freq"]
    eb, db = data["buoy_energy"][rows].astype(float), data["buoy_direction"][rows].astype(float)   # float64 sums
    bs, bc = weighted_vector(eb, db)
    hb = {"Hm0": band_hm0(eb, f)} | {f"Hm0 {b}": band_hm0(eb, f, lo, hi) for b, (lo, hi) in PERIOD_BANDS.items()}
    ref = {"sqrt(E)": eb.mean(1), "direction": ((bs ** 2 + bc ** 2) / 2).mean(1)} | {k: v ** 2 for k, v in hb.items()}
    err = {}
    for name, (e, d) in sets.items():
        e, d = e[rows].astype(float), d[rows].astype(float)
        vs, vc = weighted_vector(e, d)
        t = {"sqrt(E)": ((np.sqrt(e) - np.sqrt(eb)) ** 2).mean(1),
             "direction": (((vs - bs) ** 2 + (vc - bc) ** 2) / 2).mean(1),
             "Hm0": (band_hm0(e, f) - hb["Hm0"]) ** 2}
        t |= {f"Hm0 {b}": (band_hm0(e, f, lo, hi) - hb[f"Hm0 {b}"]) ** 2 for b, (lo, hi) in PERIOD_BANDS.items()}
        err[name] = t
    return err, ref


def _score(err: float, ref: float, base: float, n: int, kind: str) -> float:
    if kind == "rmse":
        return np.sqrt(err / n)
    if kind == "nrmse":
        return np.sqrt(err / ref)
    return 1 - np.sqrt(err / base)


def score_table(sets: dict, data: dict, rows: np.ndarray, kind: str, baseline: str | None = None,
                by: np.ndarray | None = None) -> pd.DataFrame:
    """Score per set (and per value of `by` over the rows, e.g. station), columns n + METRICS.
    kind: "rmse", "nrmse" (vs the measurements) or "skill" (vs the set named `baseline`)."""
    assert kind in KINDS and (kind != "skill" or baseline in sets)
    err, ref = _terms(sets, data, rows)
    keys = np.full(int(rows.sum()), "all", dtype=object) if by is None else by[rows]
    records = []
    for g in pd.unique(keys):
        r = keys == g
        for name in sets:
            rec = {"group": g, "spectrum": name, "n": int(r.sum())}
            for k in METRICS:
                base = err[baseline][k][r].sum() if kind == "skill" else np.nan
                rec[k] = float(_score(err[name][k][r].sum(), ref[k][r].sum(), base, r.sum(), kind))
            records.append(rec)
    return pd.DataFrame(records).set_index(["group", "spectrum"])


def bootstrap(sets: dict, data: dict, rows: np.ndarray, kind: str, baseline: str | None = None) -> pd.DataFrame:
    """Score with a 95% interval ("x [lo, hi]") over BOOTSTRAP resamples of whole forecast runs."""
    err, ref = _terms(sets, data, rows)
    run = pd.factorize(data["meta"]["time"].to_numpy()[rows])[0]
    n_runs = run.max() + 1
    rng = np.random.default_rng(SEED)
    w = np.stack([np.bincount(rng.integers(0, n_runs, n_runs), minlength=n_runs) for _ in range(BOOTSTRAP)])
    per_run = lambda v: np.bincount(run, v, n_runs)
    counts = per_run(np.ones(len(run)))
    records = []
    for name in sets:
        if kind == "skill" and name == baseline:
            continue
        rec = {"spectrum": name}
        for k in METRICS:
            e, r = per_run(err[name][k]), per_run(ref[k])
            b = per_run(err[baseline][k]) if kind == "skill" else np.full(n_runs, np.nan)
            point = _score(e.sum(), r.sum(), b.sum(), counts.sum(), kind)
            samples = _score(w @ e, w @ r, w @ b, w @ counts, kind)
            lo, hi = np.percentile(samples, [2.5, 97.5])
            fmt = "{:.3f}" if kind == "rmse" else "{:+.1%}" if kind == "skill" else "{:.1%}"
            rec[k] = f"{fmt.format(point)} [{fmt.format(lo)}, {fmt.format(hi)}]"
        records.append(rec)
    return pd.DataFrame(records).set_index("spectrum")


def by_lead(sets: dict, data: dict, rows: np.ndarray, kind: str, baseline: str | None = None,
            metrics=("sqrt(E)", "Hm0")) -> pd.DataFrame:
    """Score per lead time in SCORE_LEADS: rows = sets, columns = (metric, lead time)."""
    lead = data["meta"]["lead_hours"].to_numpy()
    t = score_table(sets, data, rows & np.isin(lead, SCORE_LEADS), kind, baseline, by=lead)
    t = t[list(metrics)].reset_index().rename(columns={"group": "lead (h)"})
    return t.pivot(index="spectrum", columns="lead (h)", values=list(metrics)).reindex(list(sets))


# ---------------------------------------------------------------------------
# 3. PRINTING
# ---------------------------------------------------------------------------

def formatted(table: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Percent for skill and nrmse, 3 decimals for rmse; n stays an integer."""
    fmt = {"rmse": "{:.3f}", "nrmse": "{:.1%}", "skill": "{:+.1%}"}[kind]
    out = table.copy().astype(object)
    for c in table.columns:
        if c != "n":
            out[c] = [fmt.format(v) if np.isfinite(v) else "" for v in table[c]]
    return out


def setup_pandas():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", 500)
