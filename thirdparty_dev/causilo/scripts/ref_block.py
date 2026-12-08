"""Parity references for `sdm/models/causilov1_5/block.py` (test/models/causilov1_5/test_block.py).

Run from `thirdparty_dev/causilo/code/` with the upstream venv:
    .venv/bin/python ../scripts/ref_block.py
"""

import math

import torch

from causilo.v1_5.nn.column import ColumnLayer
from causilo.v1_5.nn.layers.attention import Attention, AttentionLayer
from causilo.v1_5.nn.layers.normalization import create_norm
from causilo.v1_5.nn.layers.scaling import CONTENT_GAIN_LIMIT, LENGTH_GAIN_LIMIT, QueryScale
from reference import check, distinct_values, fill_parameters, show

torch.set_grad_enabled(False)


class RowStep(torch.nn.Module):
    """Upstream's row-layer attention step without a feed-forward (`RowLayer._gather`)."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.attention = Attention(width, heads, scale_query=True)
        self.attention_norm = create_norm(width)

    def forward(self, rows: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return rows + self.attention(self.attention_norm(rows), self.attention_norm(context))


def query_scaling() -> None:
    # SDM layout [S, H, C]; upstream takes [B, H, S, C]. Leading axes only
    # broadcast, so the reference covers positions, heads and channels.
    S, H, C, key_len = 2, 3, 4, 7
    module = QueryScale(heads=H, head_width=C)
    fill_parameters(module, {
        "length.0.weight": (0.1, 0.5),
        "length.0.bias": (0.2, 0.3),
        "length.2.weight": (0.3, 0.075),
        "length.2.bias": (0.4, 0.2),
        "content.0.weight": (0.5, 0.4),
        "content.0.bias": (0.6, 0.2),
        "content.2.weight": (0.7, 0.08),
        "content.2.bias": (0.8, 0.1),
    })
    query = distinct_values(S, H, C, offset=0.9)

    # Both gains must stay in tanh's active range.
    length = module.length(torch.tensor([[math.log(key_len)]]))
    content = module.content(query)
    print(f"# |length| / ln {LENGTH_GAIN_LIMIT:g} <= {length.abs().max() / math.log(LENGTH_GAIN_LIMIT):.2f}")
    print(f"# |content| / ln {CONTENT_GAIN_LIMIT:g} <= {content.abs().max() / math.log(CONTENT_GAIN_LIMIT):.2f}")

    out = module(query.transpose(0, 1)[None], key_len)[0].transpose(0, 1)
    check(out)
    show("expected", out)


def attention_layer_spec(
    *, scaling: bool, feedforward: bool, shift: float = 0.0, prefix: str = ""
) -> dict[str, tuple[float, float]]:
    """Weight formula of an upstream `AttentionLayer`; `shift` moves every offset."""
    spec = {
        "attention.projection.weight": (1.0, 0.5),
        "attention.projection.bias": (1.1, 0.1),
        "attention.output.weight": (1.2, 0.4),
        "attention.output.bias": (1.3, 0.1),
        "attention_norm.weight": (1.4, 1.0),
    }
    if scaling:
        spec |= {
            "attention.scaling.length.0.weight": (1.5, 0.5),
            "attention.scaling.length.0.bias": (1.6, 0.3),
            "attention.scaling.length.2.weight": (1.7, 0.05),
            "attention.scaling.length.2.bias": (1.8, 0.1),
            "attention.scaling.content.0.weight": (1.9, 0.4),
            "attention.scaling.content.0.bias": (2.0, 0.2),
            "attention.scaling.content.2.weight": (2.1, 0.05),
            "attention.scaling.content.2.bias": (2.2, 0.05),
        }
    if feedforward:
        spec |= {
            "feedforward.value.weight": (2.3, 0.4),
            "feedforward.value.bias": (2.4, 0.1),
            "feedforward.gate.weight": (2.5, 0.4),
            "feedforward.gate.bias": (2.6, 0.1),
            "feedforward.output.weight": (2.7, 0.3),
            "feedforward.output.bias": (2.8, 0.1),
            "feedforward_norm.weight": (2.9, 1.0),
        }
    return {prefix + name: (offset + shift, scale) for name, (offset, scale) in spec.items()}


def transformer_block() -> None:
    # R query rows, KV key/value rows, D channels in H heads of D // H.
    R, KV, D, H = 5, 4, 6, 2
    rows = distinct_values(R, D, offset=3.1, scale=1.5)
    context = distinct_values(KV, D, offset=4.2, scale=1.5)

    def gains(module):
        # Inputs of both bounded gains, relative to their tanh radius.
        captured = {}
        for name in ("length", "content"):
            getattr(module.attention.scaling, name).register_forward_hook(
                lambda _, __, out, name=name: captured.__setitem__(name, out.abs().max().item())
            )
        return captured

    # Keys and values from the first KV rows (prediction layers, column gather).
    module = AttentionLayer(D, H, expansion=2, scale_query=True)
    fill_parameters(module, attention_layer_spec(scaling=True, feedforward=True))
    captured = gains(module)
    out = module(rows, context_rows=KV)
    print(f"# scaled, feed-forward: |length| / ln 8 <= {captured['length'] / math.log(8):.2f}, "
          f"|content| / ln 2 <= {captured['content'] / math.log(2):.2f}")
    check(out)
    show("expected_scaled", out)

    # Separate keys and values, no query scaling (column broadcast).
    module = AttentionLayer(D, H, expansion=2, scale_query=False)
    fill_parameters(module, attention_layer_spec(scaling=False, feedforward=True))
    out = module(rows, context)
    check(out)
    show("expected_unscaled", out)

    # No feed-forward (row-layer gather and broadcast).
    module = RowStep(D, H)
    fill_parameters(module, attention_layer_spec(scaling=True, feedforward=False))
    captured = gains(module)
    out = module(rows, context)
    print(f"# scaled, no feed-forward: |length| / ln 8 <= {captured['length'] / math.log(8):.2f}, "
          f"|content| / ln 2 <= {captured['content'] / math.log(2):.2f}")
    check(out)
    show("expected_no_mlp", out)


def column_layer() -> None:
    # R rows, of which the first R_TRAIN are context; M inducing points; D
    # channels in H heads.
    R, R_TRAIN, M, D, H = 5, 4, 7, 6, 2
    module = ColumnLayer(D, H, expansion=2, latents=M)
    fill_parameters(module, {
        "latents": (6.5, 1.0),
        **attention_layer_spec(scaling=True, feedforward=True, prefix="gather."),
        # Shifted, so swapping the two blocks changes the output.
        **attention_layer_spec(scaling=False, feedforward=True, shift=3.0, prefix="broadcast."),
    })
    rows = distinct_values(R, D, offset=3.1, scale=1.5)

    out = module(rows, context_rows=R_TRAIN)
    check(out)
    show("expected", out)


if __name__ == "__main__":
    query_scaling()
    transformer_block()
    column_layer()
