# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pinned VAD artifacts shared by Qwen3-Omni realtime tests."""

from unittest.mock import Mock

import pytest


@pytest.fixture(scope="module")
def cached_smart_turn_artifact() -> str:
    """Prepare the pinned Smart Turn artifact before the serving subprocess starts."""
    from tests.entrypoints.openai_api.helpers import SEMANTIC_VAD_MODEL_PATH
    from vllm_omni.engine.duplex.smart_turn import (
        SMART_TURN_FILENAME,
        SMART_TURN_REPO_ID,
        SMART_TURN_REVISION,
    )

    if SEMANTIC_VAD_MODEL_PATH is not None:
        return SEMANTIC_VAD_MODEL_PATH

    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=SMART_TURN_REPO_ID, filename=SMART_TURN_FILENAME, revision=SMART_TURN_REVISION)


@pytest.fixture(scope="module")
def cached_silero_vad_artifact() -> str:
    """Prepare the pinned artifact before the serving subprocess starts."""
    from tests.entrypoints.openai_api.helpers import SERVER_VAD_MODEL_PATH
    from vllm_omni.engine.duplex.vad import (
        SILERO_VAD_FILENAME,
        SILERO_VAD_REPO_ID,
        SILERO_VAD_REVISION,
    )

    if SERVER_VAD_MODEL_PATH is not None:
        return SERVER_VAD_MODEL_PATH

    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=SILERO_VAD_REPO_ID,
        filename=SILERO_VAD_FILENAME,
        revision=SILERO_VAD_REVISION,
    )


def _resolve_chat_params(chat_params, *, template_config=None, template_kwargs=None, mm_processor_kwargs=None):
    """Stand-in for ``BaseRenderer.resolve_chat_params`` on test doubles.

    Mirrors upstream's no-startup-config branch: request params are kept and
    the caller's template kwargs / MM processor kwargs become the defaults.
    """
    return chat_params.with_defaults(
        template_kwargs,
        default_mm_processor_kwargs=mm_processor_kwargs,
    )


@pytest.fixture(autouse=True)
def _stub_resolve_chat_params_on_mock_renderers():
    """Give ``MagicMock`` renderers a real ``resolve_chat_params``.

    Upstream moved the startup chat-template defaults off the serving classes
    and into ``BaseRenderer.resolve_chat_params``, which
    ``OmniOpenAIServingChat._preprocess_chat`` now calls. Tests that drive the
    real ``_preprocess_chat`` with a mocked renderer must therefore supply that
    method; install it on such doubles only (real renderers and explicit stubs
    are left untouched).
    """
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    original = OmniOpenAIServingChat._preprocess_chat

    async def _preprocess_chat(self, *args, **kwargs):
        renderer = kwargs.get("renderer")
        if renderer is None:
            renderer = getattr(self, "renderer", None)
        if renderer is not None and isinstance(getattr(renderer, "resolve_chat_params", None), Mock):
            renderer.resolve_chat_params = _resolve_chat_params
        return await original(self, *args, **kwargs)

    OmniOpenAIServingChat._preprocess_chat = _preprocess_chat
    try:
        yield
    finally:
        OmniOpenAIServingChat._preprocess_chat = original
