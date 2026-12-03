# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import torch

from sdm.models.causilov1_5.cell_embedding import ecdf_ranks, fit_ecdf
from sdm.testing import withCUDA


@withCUDA
def test_ecdf_ranks(device: torch.device) -> None:
    # Reference: `causilo.v1_5.nn.ecdf.ecdf_ranks` and `fit_ecdf_context`.
    # Column 0 has ties; column 1 has no finite context value; column 2 has
    # +inf in the context. The last three rows are queries with ties, values
    # outside the context range, NaN and -inf.
    nan, inf = math.nan, math.inf
    table = torch.tensor(
        [
            [0.5, nan, -1.0],
            [-0.25, nan, 2.0],
            [0.5, nan, inf],
            [1.5, nan, 2.0],
            [0.5, 3.0, 2.0],
            [-2.0, nan, nan],
            [9.0, -inf, 0.75],
        ],
        device=device,
    )
    # A second table, so ranks must stay within their own table.
    x = torch.stack([table, -table])

    out = ecdf_ranks(x, fit_ecdf(x[..., :4, :]))

    expected = torch.tensor(
        [
            [
                [0.5, torch.nan, 0.16666667],
                [0.125, torch.nan, 0.66666669],
                [0.5, torch.nan, torch.nan],
                [0.875, torch.nan, 0.66666669],
                [0.5, torch.nan, 0.66666669],
                [0, torch.nan, torch.nan],
                [1, torch.nan, 0.33333334],
            ],
            [
                [0.5, torch.nan, 0.83333331],
                [0.875, torch.nan, 0.33333334],
                [0.5, torch.nan, torch.nan],
                [0.125, torch.nan, 0.33333334],
                [0.5, torch.nan, 0.33333334],
                [1, torch.nan, torch.nan],
                [0, torch.nan, 0.66666669],
            ],
        ]
    )
    torch.testing.assert_close(out, expected.to(device), equal_nan=True)
