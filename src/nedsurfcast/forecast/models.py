"""
Models of the spectrum correction
===================================

Every model predicts the target of forecast/load_data.py (per-bin residual of the rebuilt GFS spectrum) from
one feature set. MODELS maps a short name to (estimator factory, feature set):

    ridge       ridge regression on the GFS spectrum and bulk context
    ridge-hlf   the same + history per period band + location + fetch mismatch
    mlp         MLP (common/torch_mlp.py, GPU if available) on the GFS spectrum and bulk context: one joint
                network for the energy and the direction outputs (EnergyDirectionMLP)
    mlp-hlf     the same + history per period band + location + fetch mismatch
    cnn         1D CNN over the frequency bins (common/torch_cnn.py): per bin the GFS spectrum variables, the
                bin frequency and the bulk context as channels; stacked convolutions widen the window
                (SpectrumCNN); an ensemble of N_SEEDS networks with different seeds, averaged
    cnn-hlf     the same + history per period band + location + fetch mismatch (as extra bulk channels)
    cnn-time, cnn-hlf-time   cnn and cnn-hlf + the hour of day of the valid time and of the issue time
                (load_data.time_features, extra bulk channels): to test whether time of day helps

One joint network, not one per block: separate networks were worse on energy (the direction outputs help the
shared layers). The loss (training and early stopping) weighs the energy and the direction block with learned
uncertainties (Kendall, Gal & Cipolla 2018, see common/torch_mlp.py; loss_blocks): at the optimum each block
counts half. A plain mean squared error over all outputs gave the 94 direction outputs ~92% of the loss (twice
as many outputs, each ~5x the variance of a sqrt(E) output). Dropout 0.3 after every hidden layer: the best of a sweep (0.1-0.5, and L2 alpha 1e-3 to 100 without
dropout) on the all-station folds. Early stopping validates on an explicit validation set (validation=(X, Y):
in the folds of scoring another held-out station group in another holdout block); without one (train_final) on
time blocks of the training issue times (validation_blocks, scoring.TEST_GAP_HOURS left out around them), not
on random rows that share days with the training rows.
The CNN trains the same way (same loss, dropout, early stopping); dropout 0.5 and 5 layers of kernel 5 were
the best of a sweep (3-10 layers, kernel 3-7, dropout 0.1-0.5). SpectrumCNN(n_seeds=n) averages n networks
that differ only in their random seed (initialisation, batch order, dropout).

All estimators include median imputation (empty bands give NaN features) and standardisation (for the CNN per
spectral variable over all bins, torch_cnn.BlockScaler).
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nedsurfcast.common.torch_cnn import BlockScaler, TorchCNNRegressor
from nedsurfcast.common.torch_mlp import TorchMLPRegressor
from nedsurfcast.forecast.load_data import features, targets
from nedsurfcast.forecast.scoring import TEST_GAP_HOURS

RIDGE_ALPHA = 10.0
MLP_KWARGS = dict(hidden_layer_sizes=(128, 64), alpha=1e-3, learning_rate_init=1e-3, batch_size=256,
                  max_iter=100, early_stopping=True, n_iter_no_change=5, random_state=0, dropout=0.3,
                  validation_blocks=2, n_time_blocks=20, validation_gap=np.timedelta64(TEST_GAP_HOURS, "h"))
CNN_KWARGS = dict(learning_rate_init=2.465924709326679e-05, dropout=0.65, n_layers=5,
                  alpha=0.01607052406803658, batch_size=256, max_iter=100, early_stopping=True, n_iter_no_change=5, 
                  random_state=0, validation_blocks=2, n_time_blocks=20, validation_gap=np.timedelta64(TEST_GAP_HOURS, "h"), 
                  channels=64, kernel_size=5)# window of 1 + 5 * 4 = 21 bins (0.21 Hz)
# validation_blocks, n_time_blocks, validation_gap: only used without an explicit validation set (train_final)
N_SPECTRAL = 4                                                 # per-bin blocks at the front of the gfs features
FULL = "gfs+history-bands+location+fetch"

N_ENSEMBLE_SEEDS = 5


def loss_blocks(nf: int) -> list[slice]:
    """The two tasks of the uncertainty-weighted loss (load_data.targets layout): nf sqrt(E) outputs (energy),
    then 2 nf direction outputs."""
    return [slice(0, nf), slice(nf, 3 * nf)]


def ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=RIDGE_ALPHA))


class EnergyDirectionMLP(RegressorMixin, BaseEstimator):
    """MLP pipeline for the target of load_data.targets (first third: sqrt(E) per bin = energy, the rest:
    direction vectors).
        split=False     one network for all outputs (default)
        split=True      separate networks for the energy and the direction block
    fit(X, Y, groups=times, validation=(X_val, Y_val)): early stopping on the validation set, or without one on
    time blocks of the issue times."""

    def __init__(self, split=False, mlp_kwargs=None):
        self.split = split
        self.mlp_kwargs = mlp_kwargs

    def fit(self, X, Y, groups=None, validation=None):
        kw = MLP_KWARGS if self.mlp_kwargs is None else self.mlp_kwargs
        nf = Y.shape[1] // 3
        self.blocks_ = [slice(0, nf), slice(nf, None)] if self.split else [slice(None)]
        self.parts_ = []
        for sl in self.blocks_:
            net = TorchMLPRegressor(**kw)
            pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), net)
            prep = pipe[:-1].fit(X)                                   # the same step objects as in pipe
            val = None if validation is None else (prep.transform(validation[0]), validation[1][:, sl])
            blocks = None if self.split else loss_blocks(nf)                # split: one block per network
            net.fit(prep.transform(X), Y[:, sl], groups=groups, validation=val, loss_blocks=blocks)
            self.parts_.append(pipe)
        return self

    def predict(self, X):
        return np.hstack([p.predict(X) for p in self.parts_])


def mlp():
    return EnergyDirectionMLP()


class SpectrumCNN(RegressorMixin, BaseEstimator):
    """CNN pipeline for the target of load_data.targets: X from load_data.features (the gfs block starts with
    N_SPECTRAL per-bin blocks: log10 E, sqrt E, direction sin, cos; every other column is a bulk channel).
    fit(X, Y, groups=times, freq=bin frequencies, validation=(X_val, Y_val)): early stopping on the validation
    set (without one: on time blocks of the issue times), frequency as position channel.
    n_seeds > 1: an ensemble of networks with random_state, random_state + 1, ...; predict averages them."""

    def __init__(self, cnn_kwargs=None, n_seeds=1):
        self.cnn_kwargs = cnn_kwargs
        self.n_seeds = n_seeds

    def fit(self, X, Y, groups=None, freq=None, validation=None):
        kw = CNN_KWARGS if self.cnn_kwargs is None else self.cnn_kwargs
        nf = Y.shape[1] // 3
        self.prep_ = make_pipeline(SimpleImputer(strategy="median"), BlockScaler(N_SPECTRAL, nf))
        Xs = self.prep_.fit_transform(X)
        val = None if validation is None else (self.prep_.transform(validation[0]), validation[1])
        seed = kw.get("random_state", 0)
        self.nets_ = [TorchCNNRegressor(n_bins=nf, n_spectral=N_SPECTRAL, positions=freq,
                                        **(kw | {"random_state": seed + k})).fit(Xs, Y, groups=groups,
                                                                                         validation=val, loss_blocks=loss_blocks(nf))
                      for k in range(self.n_seeds)]
        return self

    def predict_members(self, X) -> np.ndarray:
        """(n_seeds, n, n_outputs): the prediction of every network."""
        Xs = self.prep_.transform(X)
        return np.stack([net.predict(Xs) for net in self.nets_])

    def predict(self, X):
        return self.predict_members(X).mean(0)


def cnn():
    return SpectrumCNN()

def cnn_ensemble():
    return SpectrumCNN(n_seeds=N_ENSEMBLE_SEEDS)


MODELS = {
    "ridge": (ridge, "gfs"),
    "ridge-hlf": (ridge, FULL),
    "mlp": (mlp, "gfs"),
    "mlp-hlf": (mlp, FULL),
    "cnn": (cnn_ensemble, "gfs"),
    "cnn-hlf": (cnn_ensemble, FULL),
    "cnn-time": (cnn_ensemble, "gfs+time"),
    "cnn-hlf-time": (cnn_ensemble, FULL + "+time"),
}


def fit_model(model, X_train, Y_train, times_train=None, freq=None, validation=None):
    """Fit an estimator from MODELS. validation=(X_val, Y_val) goes to the networks for early stopping; without
    it times_train (issue times of the training rows) lets them validate on time blocks. freq (bin
    frequencies) goes to the CNN. Ridge has no early stopping and ignores both."""
    if isinstance(model, SpectrumCNN):
        return model.fit(X_train, Y_train, groups=times_train, freq=freq, validation=validation)
    if isinstance(model, EnergyDirectionMLP):
        return model.fit(X_train, Y_train, groups=times_train, validation=validation)
    return model.fit(X_train, Y_train)


def fit_predict(make, X_train, Y_train, X_test, times_train=None, freq=None, validation=None) -> np.ndarray:
    """Fit a fresh estimator and predict (clipped to the range of the training targets)."""
    model = fit_model(make(), X_train, Y_train, times_train, freq, validation)
    return np.clip(model.predict(X_test), Y_train.min(0), Y_train.max(0))


def predict_folds(data: dict, folds: list, models: dict = MODELS) -> dict[str, np.ndarray]:
    """folds: (label, is_train, is_val, is_test) boolean masks over the rows (scoring.holdout_folds); is_val is
    the early-stopping set. Returns per model the out-of-sample
    residuals (float32, NaN in rows that no fold tests). Only one feature matrix is held at a time (memory of the
    full dataset): built when the first model of its feature set trains, kept for the next model with the same set."""
    Y = targets(data)
    times = data["meta"]["time"].to_numpy()
    pred = {name: np.full(Y.shape, np.nan, np.float32) for name in models}
    X, X_set = None, None
    for name, (make, fs) in models.items():
        if fs != X_set:
            X, X_set = None, fs
            X = features(data, fs)
        for label, is_train, is_val, is_test in folds:
            pred[name][is_test] = fit_predict(make, X[is_train], Y[is_train], X[is_test], times[is_train],
                                              data["freq"], (X[is_val], Y[is_val]))
            print(f"  {name}, {label}: trained on {int(is_train.sum())}, validated on {int(is_val.sum())}, "
                  f"predicted {int(is_test.sum())} spectra", flush=True)
    return pred
