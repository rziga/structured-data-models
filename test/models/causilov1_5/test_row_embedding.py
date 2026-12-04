# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import Tensor

from sdm.models.causilov1_5.row_embedding import RowLayer
from sdm.testing import withCUDA


def _distinct_values(*shape: int, offset: float, scale: float = 1.0) -> Tensor:
    # Distinct, mixed-sign values, as in the upstream reference scripts.
    values = torch.arange(math.prod(shape)) * 0.37 + offset
    return values.sin().reshape(shape) * scale


def _fill_parameters(
    module: torch.nn.Module,
    spec: dict[str, tuple[float, float]],
) -> None:
    # Every parameter from `{name: (offset, scale)}`; all must be listed.
    params = dict(module.named_parameters())
    assert params.keys() == spec.keys()
    with torch.no_grad():
        for name, (offset, scale) in spec.items():
            param = params[name]
            param.copy_(
                _distinct_values(*param.size(), offset=offset, scale=scale)
            )


def _row_layer(final: bool, device: torch.device) -> RowLayer:
    # Six channels in two heads; weights as in the upstream reference.
    module = RowLayer(channels=6, num_heads=2, final=final, device=device)
    spec = {}
    for name, shift in (("gather", 0.0), ("broadcast", 2.0)):
        scaling = f"{name}.attn.sdpa.query_scaling"
        spec |= {
            f"{name}.attn.qkv_lin.weight": (1.0 + shift, 0.5),
            f"{name}.attn.qkv_lin.bias": (1.1 + shift, 0.1),
            f"{name}.attn.out_lin.weight": (1.2 + shift, 0.4),
            f"{name}.attn.out_lin.bias": (1.3 + shift, 0.1),
            f"{scaling}.scale.0.weight": (1.4 + shift, 0.5),
            f"{scaling}.scale.0.bias": (1.5 + shift, 0.3),
            f"{scaling}.scale.2.weight": (1.6 + shift, 0.05),
            f"{scaling}.scale.2.bias": (1.7 + shift, 0.1),
            f"{scaling}.gate.0.weight": (1.8 + shift, 0.4),
            f"{scaling}.gate.0.bias": (1.9 + shift, 0.2),
            f"{scaling}.gate.2.weight": (2.0 + shift, 0.05),
            f"{scaling}.gate.2.bias": (2.1 + shift, 0.05),
            f"{name}.query_norm.weight": (2.2 + shift, 1.0),
        }
    spec |= {
        "mlp.1.up_lin.weight": (4.3, 0.4),
        "mlp.1.up_lin.bias": (4.4, 0.1),
        "mlp.1.gate_lin.weight": (4.5, 0.4),
        "mlp.1.gate_lin.bias": (4.6, 0.1),
        "mlp.1.down_lin.weight": (4.7, 0.3),
        "mlp.1.down_lin.bias": (4.8, 0.1),
        "mlp.0.weight": (4.9, 1.0),
    }
    _fill_parameters(module, spec)
    return module


@withCUDA
def test_row_layer(device: torch.device) -> None:
    # Reference: `causilo.v1_5.nn.row.RowLayer` with `final=False`.
    module = _row_layer(final=False, device=device)
    readout_token = _distinct_values(4, 6, offset=5.3, scale=1.2).to(device)
    x = _distinct_values(5, 6, offset=6.4, scale=1.5).to(device)

    out_readout_token, out_x = module(readout_token, x)

    expected_readout_token = torch.tensor(
        [
            [
                -0.78380334,
                -0.95058912,
                -0.55237758,
                0.47221667,
                0.53089768,
                0.37644792,
            ],
            [
                1.2213569,
                0.58696467,
                1.4074484,
                0.99646252,
                0.0047409832,
                0.14880611,
            ],
            [
                -0.59082508,
                -0.87655133,
                -0.91354424,
                -1.4522114,
                -1.0482228,
                -1.0963342,
            ],
            [
                -0.63222682,
                -0.43761736,
                0.14000337,
                0.58336949,
                0.76846588,
                1.1002892,
            ],
        ]
    )
    expected_x = torch.tensor(
        [
            [
                0.11050318,
                0.46287274,
                1.3317864,
                1.1709266,
                1.2995569,
                1.5601784,
            ],
            [
                0.98267019,
                0.60717332,
                0.0702696,
                -0.63414943,
                -0.98246688,
                -1.3665942,
            ],
            [
                -1.7175081,
                -1.2661098,
                -1.4116486,
                -1.1129367,
                -0.20143002,
                -0.074654996,
            ],
            [
                0.64725965,
                0.89512938,
                1.6205019,
                1.2560836,
                1.1754856,
                1.2575331,
            ],
            [
                0.5191415,
                0.10149208,
                -0.52972525,
                -1.1169254,
                -1.3196585,
                -1.5981824,
            ],
        ]
    )
    torch.testing.assert_close(
        out_readout_token, expected_readout_token.to(device)
    )
    torch.testing.assert_close(out_x, expected_x.to(device))


@withCUDA
def test_final_row_layer(device: torch.device) -> None:
    # Reference: `causilo.v1_5.nn.row.RowLayer` with `final=True`.
    module = _row_layer(final=True, device=device)
    readout_token = _distinct_values(4, 6, offset=5.3, scale=1.2).to(device)
    x = _distinct_values(5, 6, offset=6.4, scale=1.5).to(device)

    out_readout_token, out_x = module(readout_token, x)

    expected_readout_token = torch.tensor(
        [
            [
                -0.7567693,
                -1.0140319,
                -0.50441527,
                0.48079616,
                0.47259143,
                0.43522298,
            ],
            [
                1.2645421,
                0.49769494,
                1.4734384,
                1.0058291,
                -0.073751271,
                0.23509292,
            ],
            [
                -0.57854462,
                -0.89359766,
                -0.90522933,
                -1.4450322,
                -1.0653034,
                -1.083002,
            ],
            [
                -0.65534437,
                -0.42309231,
                0.14500649,
                0.56250614,
                0.78939664,
                1.0957532,
            ],
        ]
    )
    torch.testing.assert_close(
        out_readout_token, expected_readout_token.to(device)
    )
    torch.testing.assert_close(out_x, x)
