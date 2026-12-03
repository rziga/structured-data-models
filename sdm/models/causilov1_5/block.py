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

import math

import torch
from torch import Tensor

from sdm.nn import QASSMax


# TODO: This would be clearer as an option of `sdm.nn.QASSMax`, which only
# differs in how it turns the scale and gate MLP outputs into gains.
class BoundedQASSMax(QASSMax):
    r"""Query-Aware Scalable SoftMax (:class:`~sdm.nn.QASSMax`) with bounded
    gains, as used in Causilo 1.5.

    For a query tensor :math:`q` and key length :math:`n`, this module returns
    a scaled query

    .. math::

        \tilde{q}_{hi} = q_{hi} \cdot
          b_{L_s}\left(
            \mathrm{MLP}_{\mathrm{base}}(\log(\max(n, 1)))_{hi}
          \right)
          \cdot b_{L_g}\left(\mathrm{MLP}_{\mathrm{gate}}(q_h)_i\right),

    where :math:`b_L(x) = \exp(\log L \cdot \tanh(x / \log L))` bounds a gain
    to :math:`(1 / L, L)`, with :math:`L_s` the ``scale_limit`` and
    :math:`L_g` the ``gate_limit``. The MLPs are those of
    :class:`~sdm.nn.QASSMax`.

    Args:
        channels: The number of channels per attention head.
        num_heads: The number of query attention heads.
        hidden_channels: The hidden width of the scale and gate MLPs.
        scale_limit: The bound of the length-dependent scale.
        gate_limit: The bound of the query-dependent gate.
        device: The device.
        dtype: The dtype.
    """  # noqa: D205

    def __init__(
        self,
        channels: int,
        num_heads: int,
        hidden_channels: int = 64,
        scale_limit: float = 8.0,
        gate_limit: float = 2.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            channels=channels,
            num_heads=num_heads,
            hidden_channels=hidden_channels,
            device=device,
            dtype=dtype,
        )
        self.scale_limit = scale_limit
        self.gate_limit = gate_limit

    def forward(
        self,
        query: Tensor,  # [..., S, H, C]
        *,
        key_len: Tensor | int,  # [..., 1] or [..., S] or scalar
    ) -> Tensor:  # [..., S, H, C]
        r""":meta private:"""  # noqa: D415
        if isinstance(key_len, Tensor):
            log_key_len = key_len.float().clamp(min=1.0).log().to(query.dtype)
        else:
            log_key_len = query.new_tensor(math.log(max(key_len, 1)))
            log_key_len = log_key_len.view([1] * (query.dim() - 2))
        scale = self.scale(log_key_len.unsqueeze(-1))  # [..., S or 1, H * C]
        scale = scale.unflatten(-1, (query.size(-2), query.size(-1)))
        gate = self.gate(query)
        scale = self._bound(scale, limit=self.scale_limit)
        gate = self._bound(gate, limit=self.gate_limit)
        return query * (scale * gate)

    @staticmethod
    def _bound(x: Tensor, limit: float) -> Tensor:
        radius = math.log(limit)
        return (radius * (x.float() / radius).tanh()).exp().to(x.dtype)
