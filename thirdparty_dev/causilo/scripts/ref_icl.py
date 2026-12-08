"""Parity references for `sdm/models/causilov1_5/icl.py` (test/models/causilov1_5/test_icl.py).

Run from `thirdparty_dev/causilo/code/` with the upstream venv:
    .venv/bin/python ../scripts/ref_icl.py
"""

from types import SimpleNamespace

import torch
from ref_row_embedding import attention_layer_spec
from reference import check, distinct_values, show

torch.set_grad_enabled(False)


def prediction_spec(num_layers: int) -> dict:
    """Upstream weights of the target embedding, prediction layers and head."""
    spec = {
        "target.projection.weight": (0.6, 2.0),
        "target.projection.bias": (0.7, 0.1),
        "head.normalize.weight": (0.8, 1.0),
        "head.hidden.weight": (0.9, 0.4),
        "head.hidden.bias": (1.0, 0.1),
        "head.output.weight": (1.1, 0.4),
        "head.output.bias": (1.2, 0.1),
    }
    for i in range(num_layers):
        spec |= attention_layer_spec(
            f"layers.{i}.", 2.0 + 10 * i, scaling=True, feedforward=True
        )
    return spec


def icl() -> None:
    # Upstream fixes the heads and quantiles; shrink them so the reference
    # stays small. Patch before building the modules.
    import causilo.v1_5.nn.prediction as prediction_module
    from causilo.v1_5.execution.predictor import PredictionRunner

    prediction_module.PREDICTION_HEADS, prediction_module.NUM_QUANTILES = 2, 3

    # R rows, the first R_TRAIN as context; D channels; two layers.
    R, R_TRAIN, D, NUM_LAYERS = 5, 3, 8, 2
    rows = distinct_values(R, D, offset=0.3, scale=1.5)
    for task, num_classes, targets in (
        ("classification", 10, torch.tensor([2.0, 0.0, 7.0])),
        ("regression", 0, torch.tensor([0.3, -1.1, 0.8])),
    ):
        config = SimpleNamespace(
            prediction_width=D,
            prediction_depth=NUM_LAYERS,
            max_classes=num_classes,
        )
        block = prediction_module.PredictionBlock(config).eval()
        spec = prediction_spec(NUM_LAYERS)
        params = dict(block.named_parameters())
        assert params.keys() == spec.keys(), sorted(
            params.keys() ^ spec.keys()
        )
        for name, (offset, scale) in spec.items():
            params[name].copy_(
                distinct_values(
                    *params[name].shape, offset=offset, scale=scale
                )
            )

        # Without slicing to a class count, as `num_classes=0`.
        out = PredictionRunner(block, torch.device("cpu"))(
            rows[None], targets[None], num_classes=0
        )[0]
        check(out)
        show(f"expected_{task}", out)


if __name__ == "__main__":
    icl()
