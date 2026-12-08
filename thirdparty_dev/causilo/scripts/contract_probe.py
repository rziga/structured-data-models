"""Probe upstream Causilo 1.5 public boundary behavior for CONTRACT.md.

Run from `thirdparty_dev/causilo/code/` with the upstream venv:
    HF_HUB_OFFLINE=1 .venv/bin/python ../scripts/contract_probe.py
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from causilo import CausiloClassifier, CausiloRegressor

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
ROWS, QUERIES = 40, 6
grid = np.arange(ROWS + QUERIES)
X = np.c_[np.sin(grid * 0.7), np.cos(grid * 0.3) * 2, (grid % 7) - 3.0]
X_fit, X_query = X[:ROWS], X[ROWS:]
y_class = (X_fit[:, 0] + X_fit[:, 2] > 0).astype(int)
y_value = X_fit @ [1.5, -2.0, 0.5] + 10

classifier = CausiloClassifier(n_estimators=1, device="cpu", checkpoint_path=WEIGHTS / "classifier")
regressor = CausiloRegressor(n_estimators=1, device="cpu", checkpoint_path=WEIGHTS / "regressor")


def probe(name, run):
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = run()
        note = f" [warning: {caught[0].category.__name__}]" if caught else ""
        print(f"OK   {name}: {result}{note}")
    except Exception as error:
        print(f"ERR  {name}: {type(error).__name__}: {error}")


def proba(model, fit_X, fit_y, query, **params):
    return model.set_params(**params).fit(fit_X, fit_y).predict_proba(query)


def close(a, b):
    return bool(np.allclose(a, b, rtol=1e-5, atol=1e-6))


print("== inputs and targets")
probe("y as (n, 1) column", lambda: proba(classifier, X_fit, y_class[:, None], X_query).shape)
probe("y with 2 targets (n, 2)", lambda: proba(classifier, X_fit, np.c_[y_class, y_class], X_query).shape)
probe("regressor y with 2 targets", lambda: regressor.fit(X_fit, np.c_[y_value, y_value]).predict(X_query).shape)
probe("NaN class target", lambda: proba(classifier, X_fit, np.where(grid[:ROWS] == 3, np.nan, y_class), X_query))
probe("inf regression target", lambda: regressor.fit(X_fit, np.where(grid[:ROWS] == 3, np.inf, y_value)).predict(X_query))
probe("string labels, classes_", lambda: (proba(classifier, X_fit, np.where(y_class, "yes", "no"), X_query).shape, classifier.classes_.tolist()))
probe("single class", lambda: proba(classifier, X_fit, np.zeros(ROWS, dtype=int), X_query).shape)
probe("float labels (regression-like)", lambda: proba(classifier, X_fit, y_value, X_query).shape)
probe("sample_count", lambda: proba(classifier, X_fit, y_class, X_query).shape == classifier.fit(X_fit, y_class, sample_count=grid[:ROWS] % 3).predict_proba(X_query).shape)

print("== classes")
y_many = grid[:ROWS] % 12
probe("12 classes (ECOC) predict_proba", lambda: (proba(classifier, X_fit, y_many, X_query).shape, close(classifier.predict_proba(X_query).sum(1), 1)))
probe("12 classes predict_logits", lambda: classifier.predict_logits(X_query).shape)
probe("12 classes with n_estimators=4", lambda: proba(classifier, X_fit, y_many, X_query, n_estimators=4).shape)
classifier.set_params(n_estimators=1)
probe("10 classes native logits", lambda: classifier.fit(X_fit, grid[:ROWS] % 10).predict_logits(X_query).shape)

print("== missing and non-finite values")
nan_fit = X_fit.copy(); nan_fit[::5, 1] = np.nan
nan_query = X_query.copy(); nan_query[0, :] = np.nan
probe("NaN in fit and query (incl. all-NaN query row)", lambda: np.isfinite(proba(classifier, nan_fit, y_class, nan_query)).all())
probe("inf in fit X", lambda: proba(classifier, np.where(grid[:ROWS, None] == 3, np.inf, X_fit), y_class, X_query))
probe("inf in query X", lambda: classifier.fit(X_fit, y_class).predict_proba(np.where(grid[ROWS:, None] == ROWS, np.inf, X_query)))
all_nan = np.c_[X_fit, np.full(ROWS, np.nan)]
probe("all-NaN fit column = dropping it", lambda: close(proba(classifier, all_nan, y_class, np.c_[X_query, X_query[:, :1]]), proba(classifier, X_fit, y_class, X_query)))
constant = np.c_[X_fit, np.ones(ROWS)]
probe("constant fit column, varying in query = dropping it", lambda: close(proba(classifier, constant, y_class, np.c_[X_query, X_query[:, :1] * 100]), proba(classifier, X_fit, y_class, X_query)))
probe("single context row", lambda: proba(classifier, X_fit[:1], y_class[:1], X_query).shape)

print("== column semantics")
order = [2, 0, 1]
probe("permuted numpy columns give the same output", lambda: close(proba(classifier, X_fit[:, order], y_class, X_query[:, order]), proba(classifier, X_fit, y_class, X_query)))
duplicate = np.c_[X_fit, X_fit[:, 0]]
probe("duplicate column differs from dropping it", lambda: not close(proba(classifier, duplicate, y_class, np.c_[X_query, X_query[:, 0]]), proba(classifier, X_fit, y_class, X_query)))
frame_fit = pd.DataFrame(X_fit, columns=["a", "b", "c"])
frame_query = pd.DataFrame(X_query, columns=["a", "b", "c"])
probe("DataFrame query with reordered columns", lambda: close(proba(classifier, frame_fit, y_class, frame_query[["c", "a", "b"]]), classifier.predict_proba(frame_query)))
probe("DataFrame query with wrong names", lambda: classifier.fit(frame_fit, y_class).predict_proba(frame_query.rename(columns={"c": "z"})))
probe("numpy query with wrong width", lambda: classifier.fit(X_fit, y_class).predict_proba(X_query[:, :2]))

print("== column types")
mixed_fit = frame_fit.assign(
    flag=grid[:ROWS] % 2 == 0, color=pd.Categorical(np.array(["r", "g", "b"])[grid[:ROWS] % 3]),
    word=np.array(["x", "y"], dtype=object)[grid[:ROWS] % 2],
)
mixed_query = frame_query.assign(flag=True, color=pd.Categorical(["r", "g", "b", "r", "g", "b"]), word=["x", "new", None, "y", "x", "y"])
probe("bool, categorical and object string columns, unseen and None category", lambda: np.isfinite(proba(classifier, mixed_fit, y_class, mixed_query)).all())
probe("datetime column", lambda: proba(classifier, frame_fit.assign(when=pd.Timestamp("2026-01-01")), y_class, frame_query.assign(when=pd.Timestamp("2026-01-01"))))
high_card = frame_fit.assign(item=[f"i{i}" for i in range(ROWS)])
probe("high-cardinality column (40 levels <= 50)", lambda: proba(classifier, high_card, y_class, frame_query.assign(item="i3")).shape)

print("== query rows")
probe("empty query", lambda: classifier.fit(X_fit, y_class).predict_proba(X_query[:0]))
probe("rows predicted alone equal batch", lambda: close(np.vstack([classifier.fit(X_fit, y_class).predict_proba(X_query[i:i + 1]) for i in range(QUERIES)]), classifier.predict_proba(X_query)))

print("== outputs")
probe("classifier proba/logits/predict", lambda: (classifier.predict_proba(X_query).shape, classifier.predict_logits(X_query).shape, classifier.predict(X_query).dtype))
probe("softmax(logits) = proba", lambda: close(np.exp(l := classifier.predict_logits(X_query)) / np.exp(l).sum(1, keepdims=True), classifier.predict_proba(X_query)))
for estimators in (1, 8):
    regressor.set_params(n_estimators=estimators).fit(X_fit, y_value)
    probe(f"regressor E={estimators} mean/median/raw/quantiles", lambda: (
        regressor.predict(X_query).shape, regressor.predict(X_query, output_type="median").shape,
        regressor.predict(X_query, output_type="raw").shape,
        regressor.predict(X_query, output_type="quantiles", quantiles=[0.1, 0.5, 0.9]).shape,
    ))
probe("regressor raw is sorted", lambda: bool((np.diff(regressor.predict(X_query, output_type="raw"), axis=1) >= 0).all()))
