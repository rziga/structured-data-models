"""Smoke test: upstream Causilo 1.5 loads the pinned local weights and predicts.

Run from `thirdparty_dev/causilo/code/` with the upstream venv:
    HF_HUB_OFFLINE=1 .venv/bin/python ../scripts/smoke.py
"""

from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split

from causilo import CausiloClassifier, CausiloRegressor

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
classifier = CausiloClassifier(device="cpu", checkpoint_path=WEIGHTS / "classifier").fit(X_train, y_train)
proba = classifier.predict_proba(X_test)
assert proba.shape == (len(X_test), 2) and np.isfinite(proba).all()
np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
print(f"classifier: proba {proba.shape}, accuracy {accuracy_score(y_test, classifier.predict(X_test)):.4f}")

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
regressor = CausiloRegressor(device="cpu", checkpoint_path=WEIGHTS / "regressor").fit(X_train, y_train)
pred = regressor.predict(X_test)
assert pred.shape == (len(X_test),) and np.isfinite(pred).all()
print(f"regressor: pred {pred.shape}, r2 {r2_score(y_test, pred):.4f}")
