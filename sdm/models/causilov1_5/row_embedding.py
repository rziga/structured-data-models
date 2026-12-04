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

from typing import Any

import torch
from torch import Tensor
from torch.nn import Sequential

from sdm.models.causilov1_5.block import (
    BoundedQASSMax,
    CausiloV1_5TransformerBlock,
)
from sdm.nn import RMSNorm, SwiGLU


class RowLayer(torch.nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        final: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.final = final

        def block() -> CausiloV1_5TransformerBlock:
            return CausiloV1_5TransformerBlock(
                channels=channels,
                num_heads=num_heads,
                query_scaling=BoundedQASSMax(
                    channels=channels // num_heads,
                    num_heads=num_heads,
                    **factory_kwargs,
                ),
                mlp=False,
                **factory_kwargs,
            )

        self.gather = block()
        self.broadcast = block()
        # Only the readout tokens get a feed-forward.
        self.mlp = Sequential(
            RMSNorm(channels, eps=1e-5, **factory_kwargs),
            SwiGLU(channels, 2 * channels, **factory_kwargs),
        )

    def forward(
        self,
        readout_token: Tensor,  # [..., K, D]
        x: Tensor,  # [..., C, D]
    ) -> tuple[Tensor, Tensor]:  # [..., K, D], [..., C, D]
        K = readout_token.size(-2)
        if self.final:
            # Gather twice into the readout tokens; the cells stay as they are.
            for block in (self.broadcast, self.gather):
                context = torch.cat([readout_token, x], dim=-2)
                readout_token = block(readout_token, key_value=context)
        else:
            # Gather into the readout tokens from the readout tokens and cells,
            # then broadcast the gathered readout tokens back to all of them.
            context = torch.cat([readout_token, x], dim=-2)  # [..., K + C, D]
            readout_token = self.gather(readout_token, key_value=context)
            x = torch.cat([readout_token, x], dim=-2)
            x = self.broadcast(x, key_value=readout_token)
            readout_token, x = x.split([K, x.size(-2) - K], dim=-2)
        return readout_token + self.mlp(readout_token), x
