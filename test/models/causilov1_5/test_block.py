# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import Tensor

from sdm.models.causilov1_5.block import BoundedQASSMax
from sdm.testing import withCUDA


def _distinct_values(*shape: int, offset: float, scale: float = 1.0) -> Tensor:
    # Distinct, mixed-sign values, as in the upstream reference script.
    values = torch.arange(math.prod(shape)) * 0.37 + offset
    return values.sin().reshape(shape) * scale


def _fill_parameters(
    module: torch.nn.Module,
    spec: dict[str, tuple[float, float]],
) -> None:
    params = dict(module.named_parameters())
    assert params.keys() == spec.keys()
    with torch.no_grad():
        for name, (offset, scale) in spec.items():
            param = params[name]
            param.copy_(
                _distinct_values(*param.size(), offset=offset, scale=scale)
            )


@withCUDA
def test_bounded_qassmax(device: torch.device) -> None:
    # Reference: `causilo.v1_5.nn.layers.scaling.QueryScale`.
    module = BoundedQASSMax(channels=4, num_heads=3, device=device)
    _fill_parameters(
        module,
        {
            "scale.0.weight": (0.1, 0.5),
            "scale.0.bias": (0.2, 0.3),
            "scale.2.weight": (0.3, 0.075),
            "scale.2.bias": (0.4, 0.2),
            "gate.0.weight": (0.5, 0.4),
            "gate.0.bias": (0.6, 0.2),
            "gate.2.weight": (0.7, 0.08),
            "gate.2.bias": (0.8, 0.1),
        },
    )
    # Leading axes only broadcast: two positions, three heads, four channels.
    query = _distinct_values(2, 3, 4, offset=0.9).to(device)

    out = module(query, key_len=7)

    expected = torch.tensor(
        [
            [
                [4.5803366, 2.0881341, 0.25172228, 0.45410177],
                [3.3950958, 1.3418036, 0.0076641981, -0.10535666],
                [-1.7561831, -3.8649914, -0.51376885, -0.1979149],
            ],
            [
                [-4.3144436, -1.1227591, -0.056403067, 0.090595312],
                [2.6415482, 2.9467838, 0.32449958, 0.28472206],
                [2.4385812, 2.691726, 0.18613411, 0.003353178],
            ],
        ]
    )
    torch.testing.assert_close(out, expected.to(device))
