"""Upstream public estimators with the local weights on a small synthetic table.

Run from `thirdparty_dev/causilo/code/` with the upstream venv:
    HF_HUB_OFFLINE=1 .venv/bin/python ../scripts/smoke_public.py

Same data as the SDM smoke run (torch generator seed 0); saves the outputs to
`refs/smoke_public.pt` for comparison.
"""

from pathlib import Path

import numpy as np
import torch

from causilo import CausiloClassifier, CausiloRegressor

ROOT = Path(__file__).resolve().parents[1]

g = torch.Generator().manual_seed(0)
x = torch.randn(60, 4, generator=g)
y_cls = (x[:, 0] + x[:, 1] > 0).long()
y_reg = x[:, 0] * 2 + x[:, 2]
x_context, x_query = x[:40].numpy(), x[40:].numpy()

# Default settings: 4 estimators for classification, 8 for regression.
classifier = CausiloClassifier(device="cpu", checkpoint_path=ROOT / "weights" / "classifier")
classifier.fit(x_context, y_cls[:40].numpy())
proba = classifier.predict_proba(x_query)
accuracy = (proba.argmax(-1) == y_cls[40:].numpy()).mean()
print("classification", proba.shape, f"accuracy {accuracy:.2f}")

regressor = CausiloRegressor(device="cpu", checkpoint_path=ROOT / "weights" / "regressor")
regressor.fit(x_context, y_reg[:40].numpy())
target = y_reg[40:].numpy()
outputs = {}
for output_type in ("mean", "median", "raw"):
    outputs[output_type] = regressor.predict(x_query, output_type=output_type)
for output_type in ("mean", "median"):
    rmse = np.sqrt(((outputs[output_type] - target) ** 2).mean())
    print(f"regression {output_type} RMSE {rmse:.3f}")
print("regression raw", outputs["raw"].shape, f"target std {target.std(ddof=1):.3f}")

torch.save(
    {"proba": torch.from_numpy(proba)} | {key: torch.from_numpy(value) for key, value in outputs.items()},
    ROOT / "refs" / "smoke_public.pt",
)
