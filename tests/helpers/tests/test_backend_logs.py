# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Backend evidence must reflect both MM encoders, across vLLM log formats."""

import pytest

from tests.helpers.backend_logs import assert_mm_encoder_backend

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ENCODERS = ("thinker.audio_tower.", "thinker.visual.")
BACKEND = "ROCM_AITER_FA"

V035_PREFIX = (
    "\x1b[0;36m(StageEngineCoreProc_stage0_replica0 pid=2231)\x1b[0;0m "
    "\x1b[32mINFO\x1b[0m \x1b[90m12-10 09:30:47\x1b[0m \x1b[90m[utils.py:415]\x1b[0m "
)
V035_LOG = "\n".join(
    [
        V035_PREFIX + "Backends selected for Qwen3OmniMoeForConditionalGeneration (Qwen/Qwen3-Omni-30B-A3B-Instruct):",
        V035_PREFIX + "  attention |    59 | ROCM_AITER_FA            | "
        "thinker.audio_tower.layers.[0-31].self_attn.attn, thinker.visual.blocks.[0-26].attn.attn",
        V035_PREFIX
        + "  attention |    48 | TRITON_ATTN              | thinker.language_model.model.layers.[0-47].self_attn.attn",
    ]
)
V034_LOG = (
    "2026-11-24T09:34:39.228Z(StageEngineCoreProc_stage0_replica0 pid=2191) INFO 11-24 09:24:44 "
    "[mm_encoder_attention.py:372] Using AttentionBackendEnum.ROCM_AITER_FA for MMEncoderAttention."
)

HEADER = "Backends selected for Qwen3OmniMoeForConditionalGeneration (Qwen/Qwen3-Omni-30B-A3B-Instruct):"
AUDIO = "thinker.audio_tower.layers.[0-31].self_attn.attn"
VISION = "thinker.visual.blocks.[0-26].attn.attn"


@pytest.mark.parametrize("stage_log", [V035_LOG, V034_LOG])
def test_recorded_aiter_selections(stage_log: str) -> None:
    """Accept real stage-0 evidence from AMD builds 18561 and 17377."""
    assert_mm_encoder_backend(stage_log, BACKEND, ENCODERS)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("indices", ["[0-31]", "[0, 2-5]", "[0-31 (16)]", "0"])
def test_inventory_rows_may_be_split_and_reordered(reverse: bool, indices: str) -> None:
    """Grouping and compacted module indices cannot change selected backends."""
    rows = [
        f"attention | 32 | {BACKEND} | {AUDIO.replace('[0-31]', indices)}",
        f"attention | 27 | {BACKEND} | {VISION}",
        "attention | 48 | TRITON_ATTN | thinker.language_model.model.layers.[0-47].self_attn.attn",
    ]
    if reverse:
        rows.reverse()
    assert_mm_encoder_backend(HEADER + "\n" + "\n".join(rows), BACKEND, ENCODERS)


@pytest.mark.parametrize(
    "rows",
    [
        "",
        f"attention | 27 | {BACKEND} | {VISION}",
        f"attention | 32 | {BACKEND} | {AUDIO}",
        f"attention | 59 | TORCH_SDPA | {AUDIO}, {VISION}",
        f"attention | 32 | {BACKEND} | {AUDIO}\nattention | 27 | TORCH_SDPA | {VISION}",
        f"attention | 27 | {BACKEND} | {VISION}\nattention | 32 | TORCH_SDPA | {AUDIO}",
        f"attention | 59 | {BACKEND} | {AUDIO}, {VISION}\nattention | 1 | TORCH_SDPA | thinker.visual.blocks.[1].attn.attn",
        f"linear | 59 | {BACKEND} | {AUDIO}, {VISION}",
        f"attention | 0 | {BACKEND} | {AUDIO}, {VISION}",
        f"attention | 59 | {BACKEND}_FAKE | {AUDIO}, {VISION}",
        f"attention | 48 | {BACKEND} | thinker.language_model.model.layers.[0-47].self_attn.attn",
        f"attention | 59 | {BACKEND} | unrelated.{AUDIO}, unrelated.{VISION}",
        f"attention | 59 | {BACKEND} | {AUDIO},\n{VISION}",
    ],
)
def test_inventory_requires_both_encoders_without_fallback(rows: str) -> None:
    """A backend mention cannot substitute for each encoder's selected backend."""
    with pytest.raises(AssertionError, match="every MM encoder scope"):
        assert_mm_encoder_backend(HEADER + "\n" + rows, BACKEND, ENCODERS)


@pytest.mark.parametrize(
    "stage_log",
    [
        "",
        "Available backends: ROCM_AITER_FA, TORCH_SDPA",
        "Configured VLLM_ROCM_USE_AITER=1",
        "Using AttentionBackendEnum.ROCM_AITER_FA for Attention.",
        "Using AttentionBackendEnum.TORCH_SDPA for MMEncoderAttention.",
        V034_LOG + "\nUsing AttentionBackendEnum.TORCH_SDPA for MMEncoderAttention.",
        f"attention | 59 | {BACKEND} | {AUDIO}, {VISION}",
    ],
)
def test_missing_or_wrong_selection_fails(stage_log: str) -> None:
    """Require selection evidence, not availability or requested configuration."""
    with pytest.raises(AssertionError, match="MMEncoderAttention"):
        assert_mm_encoder_backend(stage_log, BACKEND, ENCODERS)


def test_legacy_positive_cannot_mask_incomplete_inventory() -> None:
    """An available inventory takes precedence over a legacy selection line."""
    with pytest.raises(AssertionError, match="every MM encoder scope"):
        assert_mm_encoder_backend(V034_LOG + "\n" + HEADER, BACKEND, ENCODERS)


def test_encoder_scopes_cannot_be_empty() -> None:
    """Empty expected scopes must not make an inventory pass vacuously."""
    with pytest.raises(ValueError, match="At least one"):
        assert_mm_encoder_backend(V035_LOG, BACKEND, ())
