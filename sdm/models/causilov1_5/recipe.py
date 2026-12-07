# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sdm.processing as sp


# TODO: Upstream's preprocessing (plan step 10). For now, the target encoding
# and output restoration only.
def default_recipe() -> sp.Recipe:  # noqa: D103
    return sp.Recipe(
        features=sp.StypeDispatch(
            categorical=[
                sp.AlignCategories(),
                sp.ToNumerical(),
            ],
        ),
        target=sp.StypeDispatch(
            categorical=sp.AlignCategories(sort_by="value"),
            numerical=sp.Standardize(),
        ),
        output=[
            sp.AverageEstimators(),
            sp.TaskDispatch(classification=sp.Softmax()),
        ],
    )
