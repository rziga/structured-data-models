# Portions derived from Causilo:
# Copyright 2026 Nums AI Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

import math
from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import Linear, Parameter

from sdm.cache import Cache


class CellEmbedding(torch.nn.Module):
    def __init__(
        self,
        channels: int,
        num_frequencies: int,
        num_rank_frequencies: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.freq = Parameter(torch.randn(num_frequencies, **factory_kwargs))
        self.rank_freq = Parameter(
            torch.randn(num_rank_frequencies, **factory_kwargs)
        )
        # Inputs: value waves, the value itself, rank waves.
        self.lin = Linear(
            2 * num_frequencies + 1 + 2 * num_rank_frequencies,
            channels,
            **factory_kwargs,
        )
        self.nan_lin = Linear(1, channels, bias=False, **factory_kwargs)

    def forward(
        self,
        x: Tensor,  # [..., R, C]
        *,
        train_size: int | None = None,
        cache: Cache | None = None,
    ) -> Tensor:  # [..., R, C, D]
        if cache is not None and cache.is_replaying:
            ecdf = cast(Tensor, cache["cell_ecdf"])
        else:
            assert train_size is not None
            ecdf = self.fit_ecdf(x[..., :train_size, :])

        if cache is not None and cache.is_recording:
            cache["cell_ecdf"] = ecdf

        ranks = self.ecdf_ranks(x, ecdf)  # [..., R, C]
        missing = x.isnan()
        values = x.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)

        waves = self._fourier(values, self.freq)  # [..., R, C, 2F]
        waves = waves.masked_fill(missing.unsqueeze(-1), 0.0)
        rank_waves = self._fourier(ranks.nan_to_num(), self.rank_freq)
        rank_waves = rank_waves.masked_fill(
            ~ranks.isfinite().unsqueeze(-1), 0.0
        )

        features = torch.cat([waves, values.unsqueeze(-1), rank_waves], dim=-1)
        nan_emb = self.nan_lin(missing.unsqueeze(-1).to(x.dtype))
        return self.lin(features) + nan_emb

    @staticmethod
    def fit_ecdf(
        x: Tensor,  # [..., R_train, C]
    ) -> Tensor:  # [..., C, R_train]
        # Sorted context values of each column, non-finite values last.
        dtype = torch.promote_types(x.dtype, torch.float32)
        ecdf = x.to(dtype).mT
        ecdf = ecdf.masked_fill(~ecdf.isfinite(), torch.inf)
        return ecdf.sort(dim=-1).values

    @staticmethod
    def ecdf_ranks(x: Tensor, ecdf: Tensor) -> Tensor:  # [..., R, C]
        # Mid-ranks `(#less + #less-or-equal) / 2 / #finite` among a column's
        # finite context values; NaN for non-finite values and for columns
        # without a finite context value.
        queries = x.to(ecdf.dtype).mT.contiguous()  # [..., C, R]
        finite = queries.isfinite()
        queries = queries.masked_fill(~finite, 0.0)
        left = torch.searchsorted(ecdf, queries)
        right = torch.searchsorted(ecdf, queries, right=True)
        count = ecdf.isfinite().sum(dim=-1, keepdim=True)  # [..., C, 1]
        ranks = (left + right).to(ecdf.dtype) * 0.5 / count.clamp_min(1)
        ranks = ranks.masked_fill(~finite | (count == 0), torch.nan)
        return ranks.mT

    @staticmethod
    def _fourier(x: Tensor, freq: Tensor) -> Tensor:  # [..., 2F]
        phases = 2 * math.pi * x.unsqueeze(-1) * freq
        return torch.cat([phases.sin(), phases.cos()], dim=-1)
