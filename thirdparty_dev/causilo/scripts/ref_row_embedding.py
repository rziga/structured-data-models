"""Parity references for `sdm/models/causilov1_5/row_embedding.py` (test/models/causilov1_5/test_row_embedding.py).

Run from `thirdparty_dev/causilo/code/` with the upstream venv:
    .venv/bin/python ../scripts/ref_row_embedding.py
"""

import math
from types import SimpleNamespace

import torch

from causilo.v1_5.nn.model_config import ROW_LATENTS
from causilo.v1_5.nn.row import RowLayer
from reference import check, distinct_values, fill_parameters, show

torch.set_grad_enabled(False)


def row_layer_spec() -> dict[str, tuple[float, float]]:
    spec = {}
    for name, shift in (("gather", 0.0), ("broadcast", 2.0)):
        spec |= {
            f"{name}.projection.weight": (1.0 + shift, 0.5),
            f"{name}.projection.bias": (1.1 + shift, 0.1),
            f"{name}.output.weight": (1.2 + shift, 0.4),
            f"{name}.output.bias": (1.3 + shift, 0.1),
            f"{name}.scaling.length.0.weight": (1.4 + shift, 0.5),
            f"{name}.scaling.length.0.bias": (1.5 + shift, 0.3),
            f"{name}.scaling.length.2.weight": (1.6 + shift, 0.05),
            f"{name}.scaling.length.2.bias": (1.7 + shift, 0.1),
            f"{name}.scaling.content.0.weight": (1.8 + shift, 0.4),
            f"{name}.scaling.content.0.bias": (1.9 + shift, 0.2),
            f"{name}.scaling.content.2.weight": (2.0 + shift, 0.05),
            f"{name}.scaling.content.2.bias": (2.1 + shift, 0.05),
            f"{name}_norm.weight": (2.2 + shift, 1.0),
        }
    return spec | {
        "feedforward.value.weight": (4.3, 0.4),
        "feedforward.value.bias": (4.4, 0.1),
        "feedforward.gate.weight": (4.5, 0.4),
        "feedforward.gate.bias": (4.6, 0.1),
        "feedforward.output.weight": (4.7, 0.3),
        "feedforward.output.bias": (4.8, 0.1),
        "feedforward_norm.weight": (4.9, 1.0),
    }


def row_layer() -> None:
    # K readout tokens (fixed upstream), C cells, D channels in H heads. Rows
    # are only a batch axis here.
    K, C, D, H = ROW_LATENTS, 5, 6, 2
    tokens = distinct_values(K, D, offset=5.3, scale=1.2)
    cells = distinct_values(C, D, offset=6.4, scale=1.5)

    for final in (False, True):
        module = RowLayer(D, H, final=final)
        fill_parameters(module, row_layer_spec())
        captured = {}
        for name in ("gather", "broadcast"):
            for gain in ("length", "content"):
                getattr(getattr(module, name).scaling, gain).register_forward_hook(
                    lambda _, __, out, key=(name, gain): captured.__setitem__(key, out.abs().max().item())
                )
        out_tokens, out_cells = module(tokens, cells)
        limits = {"length": math.log(8), "content": math.log(2)}
        print(f"# final={final}: max gain input / radius "
              f"{max(value / limits[gain] for (_, gain), value in captured.items()):.2f}")
        check(out_tokens)
        show(f"expected_tokens_final={final}", out_tokens)
        if not final:
            check(out_cells)
            show("expected_cells", out_cells)


def attention_layer_spec(prefix: str, base: float, *, scaling: bool, feedforward: bool) -> dict:
    """Upstream `AttentionLayer` weights; every offset starts at `base`."""
    spec = {
        "attention.projection.weight": (0.0, 0.5),
        "attention.projection.bias": (0.1, 0.1),
        "attention.output.weight": (0.2, 0.4),
        "attention.output.bias": (0.3, 0.1),
        "attention_norm.weight": (0.4, 1.0),
    }
    if scaling:
        spec |= {
            "attention.scaling.length.0.weight": (0.5, 0.5),
            "attention.scaling.length.0.bias": (0.6, 0.3),
            "attention.scaling.length.2.weight": (0.7, 0.05),
            "attention.scaling.length.2.bias": (0.8, 0.1),
            "attention.scaling.content.0.weight": (0.9, 0.4),
            "attention.scaling.content.0.bias": (1.0, 0.2),
            "attention.scaling.content.2.weight": (1.1, 0.05),
            "attention.scaling.content.2.bias": (1.2, 0.05),
        }
    if feedforward:
        spec |= {
            "feedforward.value.weight": (1.3, 0.4),
            "feedforward.value.bias": (1.4, 0.1),
            "feedforward.gate.weight": (1.5, 0.4),
            "feedforward.gate.bias": (1.6, 0.1),
            "feedforward.output.weight": (1.7, 0.3),
            "feedforward.output.bias": (1.8, 0.1),
            "feedforward_norm.weight": (1.9, 1.0),
        }
    return {f"{prefix}{name}": (base + offset, scale) for name, (offset, scale) in spec.items()}


def encoder_spec(num_layers: int) -> dict:
    """Upstream weights of the cell embedding, column and row layers and pooling."""
    spec = {
        "feature_embedding.frequencies": (0.1, 0.3),
        "feature_embedding.rank_frequencies": (0.2, 0.8),
        "feature_embedding.projection.weight": (0.3, 0.3),
        "feature_embedding.projection.bias": (0.4, 0.1),
        "feature_embedding.missing": (0.5, 0.5),
        "feature_embedding.target.projection.weight": (0.6, 0.5),
        "feature_embedding.target.projection.bias": (0.7, 0.1),
        "row.latents": (0.8, 1.0),
        "row.output_norm.weight": (0.9, 1.0),
    }
    for i in range(num_layers):
        base = 1.0 + 10 * i
        column = f"columns.layers.{i}."
        spec[f"{column}latents"] = (base, 1.0)
        spec |= attention_layer_spec(f"{column}gather.", base + 0.05, scaling=True, feedforward=True)
        spec |= attention_layer_spec(f"{column}broadcast.", base + 2.05, scaling=False, feedforward=True)
        row = f"row.layers.{i}."
        for name, shift in (("gather", 4.05), ("broadcast", 6.05)):
            for key, value in attention_layer_spec("", base + shift, scaling=True, feedforward=False).items():
                key = key.replace("attention_norm", f"{name}_norm").replace("attention.", f"{name}.")
                spec[f"{row}{key}"] = value
        for key, value in attention_layer_spec("", base + 8.05, scaling=False, feedforward=True).items():
            if key.startswith("feedforward"):
                spec[f"{row}{key}"] = value
    return spec


def row_embedding() -> None:
    # Upstream fixes heads and inducing points per layer; shrink them so the
    # reference stays small. Patch before building the modules.
    import causilo.v1_5.nn.column as column_module
    import causilo.v1_5.nn.row as row_module
    from causilo.v1_5.execution.column import column_features
    from causilo.v1_5.execution.runner import ModelRunner
    from causilo.v1_5.nn.model import Model

    column_module.COLUMN_HEADS, column_module.COLUMN_LATENTS = 2, 7
    row_module.ROW_HEADS = 2

    # R rows, the first R_TRAIN as context; C columns; D channels.
    R, R_TRAIN, C, D, NUM_LAYERS = 5, 3, 3, 4, 2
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
            width=D, column_depth=NUM_LAYERS, prediction_depth=1, max_classes=num_classes,
            prediction_width=ROW_LATENTS * D,
        )
        model = Model(config).eval()
        spec = encoder_spec(NUM_LAYERS)
        # The prediction block is unused here and keeps its initial weights.
        params = dict(model.named_parameters())
        encoder = {name: param for name, param in params.items() if not name.startswith("prediction.")}
        assert encoder.keys() == spec.keys(), sorted(encoder.keys() ^ spec.keys())
        with torch.no_grad():
            for name, (offset, scale) in spec.items():
                params[name].copy_(distinct_values(*params[name].shape, offset=offset, scale=scale))

        rows = ModelRunner(model, torch.device("cpu"))._encode_rows(
            column_features(table[None]), targets[None],
        )[0]  # [R, K * D]
        check(rows)
        show(f"expected_{task}", rows.unflatten(-1, (ROW_LATENTS, D)))


if __name__ == "__main__":
    row_layer()
    row_embedding()
