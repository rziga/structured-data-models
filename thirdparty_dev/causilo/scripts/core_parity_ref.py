"""Upstream core outputs with the real weights, for `core_parity.py` (plan step 7).

Run from `thirdparty_dev/causilo/code/` with the upstream venv:
    HF_HUB_OFFLINE=1 .venv/bin/python ../scripts/core_parity_ref.py

Saves `refs/core_parity_{classifier,regressor}.pt` with the inputs and the native outputs.
"""

import math
from pathlib import Path

import torch

from causilo.model_selection import read_local_checkpoint
from causilo.v1_5.checkpoints import load_checkpoint
from causilo.v1_5.execution.runner import ModelRunner
from reference import check, distinct_values

torch.set_grad_enabled(False)
ROOT = Path(__file__).resolve().parents[1]

# E members, R_TRAIN context and R_TEST query rows, C features: all distinct.
E, R_TRAIN, R_TEST, C = 2, 20, 6, 5
x = distinct_values(E, R_TRAIN + R_TEST, C, offset=0.3, scale=2.0)
x[..., 3] = x[..., 3].round()  # Ties for the ECDF ranks.
x[0, 1, 2] = x[1, 22, 0] = math.nan  # Missing context and query cells.
x[1, 4, 1] = math.inf  # A non-finite context cell.
targets = {
    "classifier": (torch.arange(E * R_TRAIN) % 10).reshape(E, R_TRAIN).float(),
    "regressor": distinct_values(E, R_TRAIN, offset=1.1),
}

for folder, task in (("classifier", "classification"), ("regressor", "regression")):
    model = load_checkpoint(read_local_checkpoint(ROOT / "weights" / folder), task).eval()
    y = targets[folder]
    out = ModelRunner(model, torch.device("cpu"))._predict_direct(x, y, num_classes=0, weights=None)
    check(out)
    print(f"# {folder}: x {tuple(x.shape)}, y {tuple(y.shape)} -> out {tuple(out.shape)}")
    torch.save({"x": x, "y": y, "out": out}, ROOT / "refs" / f"core_parity_{folder}.pt")
