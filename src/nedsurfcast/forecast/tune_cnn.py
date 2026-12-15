"""
Hyperparameter search for the CNN models with Optuna
======================================================

Searches the learning rate (learning_rate_init), dropout and number of convolutional layers (n_layers: residual
blocks, each widens the window a bin sees by kernel_size - 1 bins) of the CNN models of models.MODELS
(TUNE_MODELS by default; any cnn* model with --models), each as a single network (n_seeds=1, fixed seed, so the trials differ only in their hyperparameters).
All other settings are models.CNN_KWARGS (max_iter, early stopping, channels, kernel_size, ...).

Folds: as forecast/train_vs_buoys.py (unseen stations in unseen months), but only on the EVEN test blocks; the
odd blocks are left for the final evaluation with the chosen values:
    python -m nedsurfcast.forecast.train_vs_buoys --models cnn-hlf cnn-time cnn-hlf-time --months odd
To keep a trial affordable the station groups are held out in N_GROUP_SETS sets (round robin over the sorted
group ids) instead of one by one: N_GROUP_SETS trainings per trial. Each trains without its held-out groups and
without the even blocks (+- scoring.TEST_GAP_HOURS) and predicts the held-out groups inside the even blocks.
fcfg.TRAIN_ONLY_STATIONS train in every fold and are never scored.

Objective (minimised): RMSE of sqrt(E) per bin between the corrected and the measured (buoy) spectra, pooled
over the test rows of all folds with lead times >= scoring.EVAL_MIN_LEAD (scoring, "rmse", column METRIC).
The RMSE of direction and Hm0 and the epochs per fold (trained / best) are kept per trial for reference.
Pruning (MedianPruner): after each fold the pooled RMSE so far is reported; a trial that is worse than the
median of the earlier trials at the same fold is stopped.

The studies (one per model) are kept in OUT_DIR/optuna.db, so a search can be stopped and continued: running
again adds --trials new trials. The first trial of a new study is the current CNN_KWARGS (the reference).
Results per model in OUT_DIR/tune_<model>.txt, rewritten after every trial.

Run from anywhere with: python -m nedsurfcast.forecast.tune_cnn [--models cnn-hlf cnn-time ...] [--trials 30]
"""

import argparse
from datetime import datetime

import numpy as np
import optuna
import pandas as pd

from nedsurfcast.forecast import config as fcfg
from nedsurfcast.forecast.load_data import corrected_spectrum, features, load_data, targets
from nedsurfcast.forecast.models import CNN_KWARGS, MODELS, SpectrumCNN, fit_model
from nedsurfcast.forecast.scoring import EVAL_MIN_LEAD, METRICS, score_table, test_block

TUNE_MODELS = ["cnn-hlf", "cnn-time", "cnn-hlf-time"]          # default of --models
N_TRIALS = 30
N_GROUP_SETS = 4                         # trainings per trial
PARITY = 0                               # 0: test on the even blocks (the odd ones are for the evaluation)
LEARNING_RATE = (1e-5, 1e-2)             # log-uniform
DROPOUT = (0.0, 0.6, 0.05)               # low, high, step
N_LAYERS = (2, 10)                       # low, high (integer); window 1 + n_layers * (kernel_size - 1) bins
SEARCHED = ["learning_rate_init", "dropout", "n_layers"]
METRIC = "sqrt(E)"
REPORTED = ["sqrt(E)", "direction", "Hm0"]
OUT_DIR = fcfg.SPECTRUM_MODEL_DIR / "tuning"
STUDY_VERSION = "even-blocks_sqrtE_layers"      # part of the study name: change it when the folds or metric change


# ---------------------------------------------------------------------------
# 1. FOLDS AND SCORES
# ---------------------------------------------------------------------------

def tuning_folds(data: dict, n_sets: int = N_GROUP_SETS) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(label, is_train, is_test) per set of station groups, on the test blocks of PARITY."""
    m = data["meta"]
    station, groups = m["station"].to_numpy(), m["buoy_group"].to_numpy()
    testable = ~np.isin(station, fcfg.TRAIN_ONLY_STATIONS)
    in_block, near_block, _ = test_block(m, PARITY, 2)
    group_ids = np.unique(groups[testable])
    folds = []
    for k in range(n_sets):
        held_out = np.isin(groups, group_ids[k::n_sets])
        names = "/".join(sorted(np.unique(station[held_out & testable])))
        folds.append((names, ~held_out & ~near_block, held_out & testable & in_block))
    return folds


def rmse_scores(data: dict, y: np.ndarray, rows: np.ndarray) -> dict[str, float]:
    """RMSE per metric (scoring.METRICS) of the spectra corrected with residuals y, over `rows`."""
    sets = {"model": corrected_spectrum(data, np.nan_to_num(y))}
    return score_table(sets, data, rows, "rmse").loc[("all", "model"), METRICS].to_dict()


# ---------------------------------------------------------------------------
# 2. OBJECTIVE
# ---------------------------------------------------------------------------

def objective(trial: optuna.Trial, data: dict, X: np.ndarray, Y: np.ndarray, folds: list,
              scored: np.ndarray) -> float:
    lr = trial.suggest_float("learning_rate_init", *LEARNING_RATE, log=True)
    dropout = trial.suggest_float("dropout", DROPOUT[0], DROPOUT[1], step=DROPOUT[2])
    n_layers = trial.suggest_int("n_layers", *N_LAYERS)
    kw = CNN_KWARGS | {"learning_rate_init": lr, "dropout": dropout, "n_layers": n_layers}
    times = data["meta"]["time"].to_numpy()
    pred = np.full(Y.shape, np.nan, np.float32)
    tested = np.zeros(len(Y), bool)
    epochs = []
    for step, (label, is_train, is_test) in enumerate(folds):
        model = fit_model(SpectrumCNN(cnn_kwargs=kw, n_seeds=1), X[is_train], Y[is_train], times[is_train],
                          data["freq"])
        y_train = Y[is_train]
        pred[is_test] = np.clip(model.predict(X[is_test]), y_train.min(0), y_train.max(0))   # as fit_predict
        net = model.nets_[0]
        epochs.append(f"{net.n_iter_}/{int(np.argmax(net.validation_scores_)) + 1}")
        tested |= is_test
        scores = rmse_scores(data, pred, scored & tested)
        print(f"    trial {trial.number}, fold {step + 1}/{len(folds)} ({label}): epochs {epochs[-1]}, "
              f"{METRIC} RMSE so far {scores[METRIC]:.4f}", flush=True)
        trial.set_user_attr("epochs", " ".join(epochs))
        trial.report(scores[METRIC], step)
        if trial.should_prune():
            raise optuna.TrialPruned()
    for k in REPORTED:
        trial.set_user_attr(k, scores[k])
    return scores[METRIC]


# ---------------------------------------------------------------------------
# 3. RESULTS
# ---------------------------------------------------------------------------

def write_results(study: optuna.Study, name: str, header: str):
    """All trials of the study (best first) -> OUT_DIR/tune_<name>.txt."""
    rows = []
    for t in study.trials:
        rows.append({"trial": t.number, "state": t.state.name, "learning_rate_init": t.params.get("learning_rate_init"),
                     "dropout": t.params.get("dropout"), "n_layers": t.params.get("n_layers"),
                     f"RMSE {METRIC}": t.value if t.value is not None else
                     (list(t.intermediate_values.values())[-1] if t.intermediate_values else np.nan),
                     **{f"RMSE {k}": t.user_attrs.get(k, np.nan) for k in REPORTED if k != METRIC},
                     "epochs (trained/best per fold)": t.user_attrs.get("epochs", ""),
                     "minutes": t.duration.total_seconds() / 60 if t.duration else np.nan})
    table = pd.DataFrame(rows)
    if len(table):
        table = table.sort_values([f"RMSE {METRIC}"], key=lambda c: c.where(table["state"] == "COMPLETE", np.inf))
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = (f"Best trial {study.best_trial.number}: learning_rate_init {study.best_params['learning_rate_init']:.2e}, "
            f"dropout {study.best_params['dropout']:.2f}, n_layers {study.best_params['n_layers']}, "
            f"RMSE {METRIC} {study.best_value:.4f}" if done
            else "No completed trial yet")
    fmt = {"learning_rate_init": "{:.2e}".format, "dropout": "{:.2f}".format, "minutes": "{:.1f}".format,
           "n_layers": lambda v: "" if pd.isna(v) else f"{int(v)}"}
    fmt |= {c: "{:.4f}".format for c in table.columns if c.startswith("RMSE")}
    text = table.to_string(index=False, formatters=fmt, na_rep="") if len(table) else ""
    note = "(the RMSE of a PRUNED trial is the pooled value over the folds it completed)"
    (OUT_DIR / f"tune_{name}.txt").write_text(f"{header}\n{best}\n\n{text}\n{note}\n", encoding="utf-8")


def tune(name: str, data: dict, Y: np.ndarray, folds: list, scored: np.ndarray, n_trials: int):
    make, fs = MODELS[name]
    X = features(data, fs)
    study = optuna.create_study(
        study_name=f"{name}_{STUDY_VERSION}", storage=f"sqlite:///{(OUT_DIR / 'optuna.db').as_posix()}",
        direction="minimize", load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=0),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    if not study.trials:                                  # reference: the current settings
        study.enqueue_trial({k: CNN_KWARGS[k] for k in SEARCHED})

    test_rows = scored & np.any([te for _, _, te in folds], 0)
    reference = rmse_scores(data, np.zeros_like(Y), test_rows)
    fixed = {k: v for k, v in CNN_KWARGS.items() if k not in SEARCHED}
    header = (f"Optuna search, model {name} (features {fs}), single network (n_seeds=1), "
              f"updated {datetime.now():%Y-%m-%d %H:%M}\n"
              f"Folds: {len(folds)} sets of station groups on the even test blocks: {[f[0] for f in folds]}\n"
              f"Objective: RMSE of {METRIC} against the buoy, {int(test_rows.sum())} test spectra, lead times >= "
              f"{EVAL_MIN_LEAD} h (lower is better); GFS reconstruction (no correction): "
              + ", ".join(f"{k} {reference[k]:.4f}" for k in REPORTED) + "\n"
              f"Search: learning_rate_init {LEARNING_RATE} (log), dropout {DROPOUT[:2]} step {DROPOUT[2]}, "
              f"n_layers {N_LAYERS}\n"
              f"Fixed: {fixed}\n")
    print(f"\n{name}: study {study.study_name}, {len(study.trials)} earlier trials, {n_trials} new", flush=True)
    study.optimize(lambda t: objective(t, data, X, Y, folds, scored), n_trials=n_trials,
                   callbacks=[lambda s, t: write_results(s, name, header)], gc_after_trial=True)
    write_results(study, name, header)
    if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        print(f"{name}: best {study.best_params}, RMSE {METRIC} {study.best_value:.4f}; "
              f"results in {OUT_DIR / f'tune_{name}.txt'}")


def run(models: list[str] = TUNE_MODELS, n_trials: int = N_TRIALS):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    Y = targets(data)
    folds = tuning_folds(data)
    scored = data["meta"]["lead_hours"].to_numpy() >= EVAL_MIN_LEAD
    for label, is_train, is_test in folds:
        print(f"  fold {label}: train {int(is_train.sum())}, test {int((is_test & scored).sum())} spectra")
    for name in models:
        tune(name, data, Y, folds, scored, n_trials)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Optuna search of the CNN learning rate, dropout and number of layers")
    ap.add_argument("--models", nargs="+", choices=[k for k in MODELS if k.startswith("cnn")], default=TUNE_MODELS)
    ap.add_argument("--trials", type=int, default=N_TRIALS, help="new trials per model (added to earlier ones)")
    args = ap.parse_args()
    run(args.models, args.trials)
