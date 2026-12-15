"""
Corrected spectra against the buoy measurements at every station
==================================================================

Every station is a test station. Folds (scoring.station_group_folds): per station group two folds, on the even
and on the odd ~monthly blocks; each trains without the group and without its test blocks (+-
scoring.TEST_GAP_HOURS) and predicts the group inside its blocks: unseen stations in unseen months. Together
every station is tested over the whole year. --months odd: only the folds on the odd blocks (the final
evaluation after tuning on the even blocks with forecast/tune_cnn.py); --months even: only the even ones.

Score against the measurements: the normalised error (scoring, "nrmse")

    nrmse = sqrt(sum (prediction - measured)^2 / sum measured^2)      (0 = perfect; lower is better)

pooled over the test rows of all folds, lead times >= scoring.EVAL_MIN_LEAD. The rebuilt GFS spectrum (the
model input) is scored the same way as the reference.

Printed: nrmse per model with 95% bootstrap intervals over forecast runs, the RMSE and the Hm0 tables below;
these twice, over all lead times (up to 120 h) and over lead times <= SHORT_HORIZON (72 h, to compare with the
earlier models that were trained and scored up to 72 h only, as forecast/train_vs_gfs_point.py). Then the nrmse
and the Hm0 RMSE per lead time. The same text is saved to fcfg.SPECTRUM_MODEL_DIR/buoys_results_<months>.txt, followed by the nrmse of every model per
fold and station (to find problems at individual stations).

Hm0 against GFS at every station: only two stations have a GFS point spectrum (forecast/train_vs_gfs_point.py),
but GFS's own significant wave height HTSGW (bilinear over the sea corners, as the model input) exists
everywhere. On the same rows, the Hm0 of the rebuilt and the corrected spectra and HTSGW are compared with the
measured Hm0 (scoring.band_hm0 over the buoy bins, as the Hm0 metric): bias, RMSE and the skill against HTSGW,
1 - sqrt(sum err^2 / sum err_HTSGW^2), per station, pooled (95% bootstrap interval over runs) and the RMSE per
lead time (in the same txt file). HTSGW integrates GFS's whole
frequency range, the buoy Hm0 only 0.035-0.495 Hz; above 0.5 Hz there is little energy, mostly in very low seas.

Run from anywhere with: python -m nedsurfcast.forecast.train_vs_buoys [--models NAME ...] [--months even|odd]
"""

from datetime import datetime

import numpy as np
import pandas as pd

from nedsurfcast.forecast import config as fcfg
from nedsurfcast.forecast.load_data import corrected_spectrum, load_data
from nedsurfcast.forecast.models import MODELS, predict_folds
from nedsurfcast.forecast.scoring import (BOOTSTRAP, EVAL_MIN_LEAD, SCORE_LEADS, SEED, band_hm0, bootstrap, by_lead,
                                          formatted, score_table, setup_pandas, station_group_folds)

RECONSTRUCTION = "GFS reconstruction"
HTSGW = "GFS HTSGW"
SHORT_HORIZON = 72          # h; also scored up to this lead time (the earlier models only had 72 h)


MONTHS = {"all": (0, 1), "even": (0,), "odd": (1,)}


# ---------------------------------------------------------------------------
# Hm0 against GFS's own wave height (HTSGW) at every station
# ---------------------------------------------------------------------------

def _hm0_errors(sets: dict, data: dict, rows: np.ndarray) -> tuple[np.ndarray, dict]:
    """Measured Hm0 and Hm0 - measured per spectrum on the rows, HTSGW first."""
    f = data["freq"]
    measured = band_hm0(data["buoy_energy"][rows].astype(float), f)
    hm0 = {HTSGW: data["meta"]["gfs_htsgw"].to_numpy()[rows]}
    hm0 |= {name: band_hm0(e[rows].astype(float), f) for name, (e, _) in sets.items()}
    return measured, {name: h - measured for name, h in hm0.items()}


def hm0_vs_htsgw(sets: dict, data: dict, rows: np.ndarray, by: np.ndarray) -> pd.DataFrame:
    """Hm0 per value of `by` (e.g. station; "all" = pooled): n, mean measured Hm0, and per spectrum the bias,
    RMSE and the skill against HTSGW, 1 - sqrt(sum err^2 / sum err_HTSGW^2) (positive = better than GFS)."""
    measured, err = _hm0_errors(sets, data, rows)
    keys = by[rows]
    records = []
    for g in ["all"] + sorted(pd.unique(keys)):
        r = np.ones(len(keys), bool) if g == "all" else keys == g
        base = (err[HTSGW][r] ** 2).sum()
        for name, e in err.items():
            records.append({"group": g, "spectrum": name, "n": int(r.sum()), "buoy Hm0": measured[r].mean(),
                            "bias": e[r].mean(), "rmse": np.sqrt((e[r] ** 2).mean()),
                            "skill vs HTSGW": 1 - np.sqrt((e[r] ** 2).sum() / base)})
    return pd.DataFrame(records).set_index(["group", "spectrum"])


def hm0_bootstrap(sets: dict, data: dict, rows: np.ndarray) -> pd.DataFrame:
    """Pooled skill against HTSGW with a 95% interval over BOOTSTRAP resamples of whole forecast runs."""
    _, err = _hm0_errors(sets, data, rows)
    run = pd.factorize(data["meta"]["time"].to_numpy()[rows])[0]
    n_runs = run.max() + 1
    rng = np.random.default_rng(SEED)
    w = np.stack([np.bincount(rng.integers(0, n_runs, n_runs), minlength=n_runs) for _ in range(BOOTSTRAP)])
    sq = {name: np.bincount(run, e ** 2, n_runs) for name, e in err.items()}
    out = {}
    for name in sets:
        point = 1 - np.sqrt(sq[name].sum() / sq[HTSGW].sum())
        lo, hi = np.percentile(1 - np.sqrt((w @ sq[name]) / (w @ sq[HTSGW])), [2.5, 97.5])
        out[name] = f"{point:+.1%} [{lo:+.1%}, {hi:+.1%}]"
    return pd.Series(out, name="Hm0 skill vs HTSGW").to_frame()


def _hm0_formatted(t: pd.DataFrame) -> pd.DataFrame:
    out = t.copy().astype(object)
    for c in ("buoy Hm0", "bias", "rmse"):
        out[c] = [f"{v:+.3f}" if c == "bias" else f"{v:.3f}" for v in t[c]]
    out["skill vs HTSGW"] = ["" if s == HTSGW else f"{v:+.1%}"
                             for (_, s), v in zip(t.index, t["skill vs HTSGW"])]
    return out


def run(models: dict = MODELS, months: str = "all"):
    data = load_data()
    m = data["meta"]
    station = m["station"].to_numpy()
    folds = station_group_folds(data, MONTHS[months])
    print(f"{len(m)} spectra at {len(np.unique(station))} stations; {len(folds)} folds ({months} months); "
          f"models: {list(models)}")
    pred = predict_folds(data, folds, models)

    scored = m["lead_hours"].to_numpy() >= EVAL_MIN_LEAD
    for p in pred.values():
        scored &= np.isfinite(p).all(1)
    scoring = f"Scoring {int(scored.sum())} spectra (lead times >= {EVAL_MIN_LEAD} h, {m.loc[scored, 'time'].nunique()} runs)"
    print(f"\n{scoring}")

    sets = {RECONSTRUCTION: (data["gfs_energy"], data["gfs_direction"])}
    sets |= {name: corrected_spectrum(data, np.nan_to_num(y)) for name, y in pred.items()}

    lead = m["lead_hours"].to_numpy()
    hm0_ok = np.isfinite(m["gfs_htsgw"].to_numpy())
    horizons = {f"all lead times ({EVAL_MIN_LEAD}-{lead[scored].max()} h)": scored,
                f"lead times {EVAL_MIN_LEAD}-{SHORT_HORIZON} h": scored & (lead <= SHORT_HORIZON)}

    setup_pandas()
    sections, results = [], {}
    for horizon, r in horizons.items():
        nrmse = score_table(sets, data, r, "nrmse").droplevel("group")
        rmse = score_table(sets, data, r, "rmse").droplevel("group")
        boot = bootstrap(sets, data, r, "nrmse")
        hm0_rows = r & hm0_ok
        hm0 = hm0_vs_htsgw(sets, data, hm0_rows, station)
        hm0_boot = hm0_bootstrap(sets, data, hm0_rows)
        results[horizon] = nrmse
        tables = [
            ("RMSE against the buoy (lower is better)", formatted(rmse, "rmse")),
            ("Normalised error against the buoy, 95% bootstrap interval over forecast runs", boot),
            ("Normalised error against the buoy, sqrt(sum err^2 / sum measured^2), all folds pooled "
             "(lower is better)", formatted(nrmse, "nrmse")),
            (f"Hm0 (m) against the buoy: GFS's own wave height (HTSGW, bilinear) and the Hm0 of the spectra, "
             f"per station ({int(hm0_rows.sum())} spectra)", _hm0_formatted(hm0)),
            ("Hm0 skill against HTSGW per station (positive = better than GFS)",
             hm0["skill vs HTSGW"].unstack("spectrum")[list(sets)].map(lambda v: f"{v:+.1%}")),
            ("Hm0 skill against HTSGW, all stations pooled, 95% bootstrap interval over forecast runs", hm0_boot),
        ]
        title = f"===== {horizon}: {int(r.sum())} spectra, {m.loc[r, 'time'].nunique()} runs ====="
        sections.append(title + "\n\n" + "\n\n".join(f"{t}:\n{table.to_string()}" for t, table in tables))

    leads = by_lead(sets, data, scored, "nrmse")
    hm0_leads = hm0_vs_htsgw(sets, data, scored & hm0_ok & np.isin(lead, SCORE_LEADS), lead)["rmse"]
    hm0_leads = hm0_leads.drop(index="all", level="group").unstack("group").reindex([HTSGW, *sets])
    hm0_leads.columns.name = "lead (h)"
    sections.append("\n\n".join([
        "Normalised error against the buoy per lead time (lower is better):\n"
        + leads.map(lambda v: f"{v:.1%}").to_string(),
        "Hm0 RMSE (m) per lead time:\n" + hm0_leads.map(lambda v: f"{v:.3f}").to_string()]))

    per_fold = []
    for label, _, is_test in folds:
        t = score_table(sets, data, scored & is_test, "nrmse", by=station).reset_index()
        per_fold.append(t.rename(columns={"group": "station"}).assign(fold=label))
    per_fold = pd.concat(per_fold).set_index(["fold", "station", "spectrum"])

    text = "\n\n\n".join(sections)
    print(f"\n{text}")

    out = fcfg.SPECTRUM_MODEL_DIR
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"buoys_results_{months}.txt"
    header = (f"Corrected spectra against the buoys ({datetime.now():%Y-%m-%d %H:%M}), {len(folds)} folds "
              f"({months} months), models: {list(models)}\n{scoring}\n\n")
    per_fold_text = (f"Normalised error per fold and station, {next(iter(horizons))} (lower is better):\n"
                     + formatted(per_fold, "nrmse").to_string())
    path.write_text(header + text + "\n\n" + per_fold_text + "\n", encoding="utf-8")
    print(f"\nResults saved to {path} (with the normalised error per fold and station at the end)")
    return results, per_fold


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Normalised error of the corrected spectra against the buoys")
    ap.add_argument("--models", nargs="+", choices=list(MODELS), help="subset of the models (default all)")
    ap.add_argument("--months", choices=list(MONTHS), default="all",
                    help="test blocks: all, or only the even / odd ones (odd: evaluation after tune_cnn.py)")
    args = ap.parse_args()
    run({k: v for k, v in MODELS.items() if args.models is None or k in args.models}, args.months)
