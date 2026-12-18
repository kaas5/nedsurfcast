"""
Corrected spectra against GFS's own forecast spectrum (K133 / EPL3)
=====================================================================

The models correct a GFS spectrum that is rebuilt from the GFS partitions. GFS also publishes its real forecast
spectrum at a few points; at the stations where such a point spectrum exists (fcfg.GFSWAVE_SPEC_STATIONS) the
fair question is whether the corrected spectrum beats GFS's own forecast:

    skill = 1 - RMSE(model vs buoy) / RMSE(GFS point spectrum vs buoy)      (> 0: better than GFS)

Folds (scoring.holdout_folds, only for the station groups of these stations): per group and test block one
fold, trained without the group and the validation group outside the test and validation block (+-
scoring.TEST_GAP_HOURS); every test block is tested (the search blocks, scoring.SEARCH_BLOCKS, are not). Scored over lead
times >= scoring.EVAL_MIN_LEAD on the spectra where the point spectrum exists (the runs and lead times of
download/gfs.py --spectra, after preprocess.py --station-spectra). The rebuilt GFS spectrum (the
model input) is shown as well.

Printed: skill per model (both stations pooled, and per station), with 95% bootstrap intervals over forecast
runs; plus the RMSE against the buoy. These tables twice: over all lead times (up to 120 h) and over lead times
<= SHORT_HORIZON (72 h, to compare with the earlier models that were trained and scored up to 72 h only).
Then the skill per lead time. The same text is saved to fcfg.SPECTRUM_MODEL_DIR/gfs_point_results.txt.

Run from anywhere with: python -m nedsurfcast.forecast.train_vs_gfs_point [--models NAME ...]
"""

from datetime import datetime

import numpy as np

from nedsurfcast.forecast import config as fcfg
from nedsurfcast.forecast.load_data import corrected_spectrum, load_data
from nedsurfcast.forecast.models import MODELS, predict_folds
from nedsurfcast.forecast.scoring import (EVAL_MIN_LEAD, block_roles, bootstrap, by_lead, formatted, holdout_folds,
                                          score_table, setup_pandas)

BASELINE = "GFS point spectrum"
RECONSTRUCTION = "GFS reconstruction"
SHORT_HORIZON = 72          # h; also scored up to this lead time (the earlier models only had 72 h)


def run(models: dict = MODELS):
    data = load_data()
    m = data["meta"]
    station = m["station"].to_numpy()
    print(f"{int(data['has_point'].sum())} spectra with a GFS point spectrum at "
          f"{sorted(np.unique(station[data['has_point']]))}; models: {list(models)}\n{block_roles(m)}")
    point_groups = np.unique(m["buoy_group"].to_numpy()[data["has_point"]])
    pred = predict_folds(data, holdout_folds(data, point_groups), models)

    rows = data["has_point"] & (m["lead_hours"].to_numpy() >= EVAL_MIN_LEAD)
    for p in pred.values():
        rows &= np.isfinite(p).all(1)
    scored = (f"Scoring {int(rows.sum())} spectra (lead times >= {EVAL_MIN_LEAD} h, {m.loc[rows, 'time'].nunique()} "
              f"runs, stations {sorted(np.unique(station[rows]))})")
    print(f"\n{scored}")

    sets = {BASELINE: (data["point_energy"], data["point_direction"]),
            RECONSTRUCTION: (data["gfs_energy"], data["gfs_direction"])}
    sets |= {name: corrected_spectrum(data, np.nan_to_num(y)) for name, y in pred.items()}

    lead = m["lead_hours"].to_numpy()
    horizons = {f"all lead times ({EVAL_MIN_LEAD}-{lead[rows].max()} h)": rows,
                f"lead times {EVAL_MIN_LEAD}-{SHORT_HORIZON} h": rows & (lead <= SHORT_HORIZON)}

    setup_pandas()
    sections, results = [], {}
    for horizon, r in horizons.items():
        skill = score_table(sets, data, r, "skill", BASELINE)
        skill_st = score_table(sets, data, r, "skill", BASELINE, by=station)
        rmse = score_table(sets, data, r, "rmse")
        boot = bootstrap(sets, data, r, "skill", BASELINE)
        results[horizon] = skill, skill_st
        tables = [
            ("RMSE against the buoy, stations pooled (lower is better)", formatted(rmse.droplevel("group"), "rmse")),
            (f"Skill per station vs the {BASELINE}",
             formatted(skill_st.drop(index=BASELINE, level="spectrum"), "skill")),
            (f"Skill vs the {BASELINE}, 95% bootstrap interval over forecast runs", boot),
            (f"Skill vs the {BASELINE} (1 - RMSE / RMSE_point), stations pooled",
             formatted(skill.droplevel("group").drop(index=BASELINE), "skill")),
        ]
        title = f"===== {horizon}: {int(r.sum())} spectra, {m.loc[r, 'time'].nunique()} runs ====="
        sections.append(title + "\n\n" + "\n\n".join(f"{t}:\n{table.to_string()}" for t, table in tables))
    leads = by_lead(sets, data, rows, "skill", BASELINE)
    sections.append(f"Skill vs the {BASELINE} per lead time:\n"
                    + leads.drop(index=BASELINE).map(lambda v: f"{v:+.1%}").to_string())
    text = "\n\n\n".join(sections)
    print(f"\n{text}")

    out = fcfg.SPECTRUM_MODEL_DIR
    out.mkdir(parents=True, exist_ok=True)
    path = out / "gfs_point_results.txt"
    header = (f"Corrected spectra vs the {BASELINE} ({datetime.now():%Y-%m-%d %H:%M}), "
              f"models: {list(models)}\n{block_roles(m)}\n"
              f"{scored}\n\n")
    path.write_text(header + text + "\n", encoding="utf-8")
    print(f"\nTables saved to {path}")
    return results


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Skill of the corrected spectra vs GFS's point spectra")
    ap.add_argument("--models", nargs="+", choices=list(MODELS), help="subset of the models (default all)")
    args = ap.parse_args()
    run({k: v for k, v in MODELS.items() if args.models is None or k in args.models})
