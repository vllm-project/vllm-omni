# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Lazy NPU Transformer plans for Qwen-Image-2.1."""


def _catlass():
    from .catlass.transformer import CatlassTransformer

    return CatlassTransformer


DEFAULT_PLAN = "catlass"
PLANS = {"catlass": _catlass}
