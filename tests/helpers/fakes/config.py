# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Small Hugging Face config types for tests."""

from transformers import PretrainedConfig


def make_fake_config_class(
    model_type: str,
    *,
    architectures: tuple[str, ...] | None = None,
) -> type[PretrainedConfig]:
    """Create a distinct config type with class-level Hugging Face metadata."""
    attributes: dict[str, object] = {"__module__": __name__, "model_type": model_type}
    if architectures is not None:
        attributes["architectures"] = architectures
    return type("FakeConfig", (PretrainedConfig,), attributes)
