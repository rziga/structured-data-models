"""`smoke_public.py` with upstream's preprocessing cut down to SDM's interim recipe.

Temporary, until step 10 ports the full preprocessing. Patched out, in this
process only: column canonicalization (columns keep their input order), the
ensemble plan (every estimator gets +1 column signs, no class shift, a +1
target sign and no trimming), and the feature views (raw values instead of the
identity view's standardization and compression). Kept: label encoding,
target standardization, logit averaging with softmax, quantile averaging and
inverse standardization.

Run from `thirdparty_dev/causilo/code/` with the upstream venv:
    HF_HUB_OFFLINE=1 .venv/bin/python ../scripts/smoke_public_interim.py
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import causilo.v1_5.data.columns as columns_module
import causilo.v1_5.data.ensemble as ensemble_module
import causilo.v1_5.data.feature_views as views_module
from causilo import CausiloClassifier, CausiloRegressor

ROOT = Path(__file__).resolve().parents[1]

# Columns: one group per column, in input order.
columns_module._ordered_groups = lambda table, indices: ([index] for index in indices)

# Ensemble plan: identical estimators.
make_ensemble_plan = ensemble_module.make_ensemble_plan


def identity_plan(**kwargs):
    plan = make_ensemble_plan(**kwargs)
    count, n_features = plan.feature_signs.shape
    return replace(
        plan,
        feature_signs=np.ones((count, n_features), dtype=np.float32),
        target_signs=None if plan.target_signs is None else np.ones(count, dtype=np.float32),
        class_permutations=None
        if plan.class_permutations is None
        else np.tile(np.arange(plan.class_permutations.shape[1]), (count, 1)),
        feature_views=(0,) * count,
        trim_count=0,
    )


ensemble_module.make_ensemble_plan = identity_plan

# Feature views: the identity view carries the raw values.
fit_block, transform_block = views_module._FittedBlock.fit, views_module._FittedBlock.transform


def fit_raw(cls, table, weights, outputs, selected_view):
    block = fit_block.__func__(cls, table, weights, outputs, selected_view)
    if outputs[0] is not None:
        outputs[0][:] = table
    return block


def transform_raw(self, table, outputs):
    transform_block(self, table, outputs)
    outputs[0][:] = table


views_module._FittedBlock.fit = classmethod(fit_raw)
views_module._FittedBlock.transform = transform_raw

g = torch.Generator().manual_seed(0)
x = torch.randn(60, 4, generator=g)
y_cls = (x[:, 0] + x[:, 1] > 0).long()
y_reg = x[:, 0] * 2 + x[:, 2]
x_context, x_query = x[:40].numpy(), x[40:].numpy()

classifier = CausiloClassifier(device="cpu", checkpoint_path=ROOT / "weights" / "classifier")
classifier.fit(x_context, y_cls[:40].numpy())
proba = classifier.predict_proba(x_query)
print("classification", proba.shape, f"accuracy {(proba.argmax(-1) == y_cls[40:].numpy()).mean():.2f}")

regressor = CausiloRegressor(device="cpu", checkpoint_path=ROOT / "weights" / "regressor")
regressor.fit(x_context, y_reg[:40].numpy())
raw = regressor.predict(x_query, output_type="raw")
median = regressor.predict(x_query, output_type="median")
print("regression", raw.shape, f"median RMSE {np.sqrt(((median - y_reg[40:].numpy()) ** 2).mean()):.3f}")

torch.save(
    {"proba": torch.from_numpy(proba), "raw": torch.from_numpy(raw), "median": torch.from_numpy(median)},
    ROOT / "refs" / "smoke_public_interim.pt",
)
