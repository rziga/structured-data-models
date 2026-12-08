"""Parity references for `sdm/models/causilov1_5/cell_embedding.py` (test/models/causilov1_5/test_cell_embedding.py).

Run from `thirdparty_dev/causilo/code/` with the upstream venv:
    .venv/bin/python ../scripts/ref_cell_embedding.py
"""

import math
from types import SimpleNamespace

import torch

from causilo.v1_5.nn.ecdf import ecdf_ranks, fit_ecdf_context
from causilo.v1_5.nn.embeddings import FeatureEmbedding
from reference import fill_parameters, show

torch.set_grad_enabled(False)

nan, inf = math.nan, math.inf


def ranks() -> None:
    # [R, C] with the first R_TRAIN rows as context. Column 0 has ties; column
    # 1 has no finite context value; column 2 has +inf in the context. The
    # query rows exercise ties, values outside the context range, NaN and -inf.
    R_TRAIN = 4
    table = torch.tensor([
        [0.5, nan, -1.0],
        [-0.25, nan, 2.0],
        [0.5, nan, inf],
        [1.5, nan, 2.0],
        [0.5, 3.0, 2.0],
        [-2.0, nan, nan],
        [9.0, -inf, 0.75],
    ])
    # A second table, so ranks must stay within their own table.
    x = torch.stack([table, -table])

    out = ecdf_ranks(x, fit_ecdf_context(x, R_TRAIN))
    show("expected", out)


def cell_embedding() -> None:
    # [R, C] with the first R_TRAIN rows as context; D channels. Ties, NaN in
    # the context and in a query, a value above the context range, and -inf.
    R_TRAIN, D = 3, 4
    x = torch.tensor([
        [0.7, nan],
        [-1.3, 0.2],
        [0.7, -0.6],
        [2.4, -0.6],
        [-inf, nan],
    ])
    # `ModelConfig` requires a width divisible by 8; the module reads only these.
    module = FeatureEmbedding(SimpleNamespace(width=D, max_classes=0))
    fill_parameters(module, {
        "frequencies": (0.1, 0.3),
        "rank_frequencies": (0.2, 0.8),
        "projection.weight": (0.3, 0.3),
        "projection.bias": (0.4, 0.1),
        "missing": (0.5, 0.5),
        "target.projection.weight": (0.6, 1.0),  # Unused without targets.
        "target.projection.bias": (0.7, 1.0),
    })

    # Upstream embeds [E, C, R, 1] with columns as batch items.
    features = x.mT[None, ..., None]
    out = module(features, fit_ecdf_context(features, R_TRAIN), None)
    show("expected", out[0].transpose(0, 1))  # [R, C, D]


if __name__ == "__main__":
    ranks()
    cell_embedding()
