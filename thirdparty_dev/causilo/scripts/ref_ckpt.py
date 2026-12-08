"""Parity references for `sdm/models/causilov1_5/ckpt.py` (test/models/causilov1_5/test_ckpt.py).

Every upstream parameter is set by formula from its index in the sorted state
dict, so the SDM test can rebuild the same state dict from its keys alone.

Run from `thirdparty_dev/causilo/code/` with the upstream venv:
    .venv/bin/python ../scripts/ref_ckpt.py
"""

import math
from types import SimpleNamespace

import torch

from reference import check, distinct_values, show

torch.set_grad_enabled(False)


def scale(name: str) -> float:
    if "norm" in name:
        return 1.0
    if name.endswith(".bias"):
        return 0.1
    if ".scaling." in name and ".2." in name:
        return 0.05
    return 0.4


def ckpt() -> None:
    # Upstream fixes heads, inducing points and quantiles; shrink them so the
    # reference stays small. Patch before building the modules.
    import causilo.v1_5.nn.column as column_module
    import causilo.v1_5.nn.prediction as prediction_module
    import causilo.v1_5.nn.row as row_module
    from causilo.v1_5.execution.runner import ModelRunner
    from causilo.v1_5.nn.model import Model
    from causilo.v1_5.nn.model_config import ROW_LATENTS

    column_module.COLUMN_HEADS, column_module.COLUMN_LATENTS = 2, 7
    row_module.ROW_HEADS = 2
    prediction_module.PREDICTION_HEADS, prediction_module.NUM_QUANTILES = 2, 3

    D, NUM_LAYERS = 4, 2
    nan = math.nan
    table = torch.tensor([
        [0.7, nan, 1.9],
        [-1.3, 0.2, -0.4],
        [0.7, -0.6, 0.3],
        [2.4, -0.6, nan],
        [-0.2, 1.1, -0.4],
    ])
    for task, num_classes, targets in (
        ("classification", 10, torch.tensor([2.0, 0.0, 7.0])),
        ("regression", 0, torch.tensor([0.3, -1.1, 0.8])),
    ):
        config = SimpleNamespace(
            width=D, column_depth=NUM_LAYERS, prediction_depth=NUM_LAYERS, max_classes=num_classes,
            prediction_width=ROW_LATENTS * D,
        )
        module = Model(config).eval()
        state = module.state_dict()
        for i, name in enumerate(sorted(state)):
            state[name].copy_(distinct_values(*state[name].shape, offset=0.1 * i, scale=scale(name)))

        out = ModelRunner(module, torch.device("cpu"))._predict_direct(
            table[None], targets[None], num_classes=0, weights=None,
        )[0]
        check(out)
        show(f"expected_{task}", out)


if __name__ == "__main__":
    ckpt()
