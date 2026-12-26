# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-scoped failures shared by encoder clients and model runtimes."""


class EncoderRequestError(RuntimeError):
    """An encoder request failed without invalidating unrelated requests."""


class EncoderBatchRejectedError(EncoderRequestError):
    """The encoder rejected a batch and the channel is still usable."""
