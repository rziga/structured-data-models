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

import torch
from torch import Tensor


def fit_ecdf(x: Tensor) -> Tensor:  # [..., R_train, C] -> [..., C, R_train]
    """Sort the context values of each column, non-finite values last.

    Args:
        x: Context rows with shape ``[..., R_train, C]``.
    """
    dtype = torch.promote_types(x.dtype, torch.float32)
    ecdf = x.to(dtype).mT
    ecdf = ecdf.masked_fill(~ecdf.isfinite(), torch.inf)
    return ecdf.sort(dim=-1).values


def ecdf_ranks(x: Tensor, ecdf: Tensor) -> Tensor:  # [..., R, C]
    """Mid-ranks of values among the finite context values of their column.

    A value's rank is ``(#less + #less-or-equal) / 2 / #finite``, in
    ``[0, 1]``. Non-finite values, and every value of a column without a
    finite context value, get NaN.

    Args:
        x: Rows with shape ``[..., R, C]``.
        ecdf: Sorted context values from :func:`fit_ecdf`, with shape
            ``[..., C, R_train]``.
    """
    queries = x.to(ecdf.dtype).mT.contiguous()  # [..., C, R]
    finite = queries.isfinite()
    queries = queries.masked_fill(~finite, 0.0)
    left = torch.searchsorted(ecdf, queries)
    right = torch.searchsorted(ecdf, queries, right=True)
    count = ecdf.isfinite().sum(dim=-1, keepdim=True)  # [..., C, 1]
    ranks = (left + right).to(ecdf.dtype) * 0.5 / count.clamp_min(1)
    ranks = ranks.masked_fill(~finite | (count == 0), torch.nan)
    return ranks.mT
