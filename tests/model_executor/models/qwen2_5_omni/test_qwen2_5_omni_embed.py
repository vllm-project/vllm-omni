# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Unit tests for Qwen2.5-Omni embed_input_ids to verify embeddings are
correctly assigned to audio/image/video token positions.

Regression test for: https://github.com/vllm-project/vllm/issues/34506
  - Non-interleaved mixed modalities (audio + image + video) should correctly
    assign audio embeddings to audio positions, image to image, video to video.
  - Interleaved (use_audio_in_video) should also work correctly.
"""

import functools
from types import SimpleNamespace

import pytest
import torch
from pytest_mock import MockerFixture
from vllm.multimodal.utils import set_mm_embedding_modality

from vllm_omni.model_executor.models.common.audio_in_video import check_interleaved_audio_video

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@functools.lru_cache(maxsize=1)
def _qwen2_5_omni_thinker_mod():
    """Load vLLM thinker only at first use so collection does not import model_executor too early."""
    import vllm.model_executor.models.qwen2_5_omni_thinker as m

    return m


# Fake token IDs
AUDIO_TOKEN_ID = 1001
IMAGE_TOKEN_ID = 1002
VIDEO_TOKEN_ID = 1003
TEXT_TOKEN_ID = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_token_seq(audio_n: int, image_n: int, video_n: int, text_prefix: int = 3, text_sep: int = 2):
    """
    Build a flat token sequence:
      [text_prefix] [AUDIO * audio_n] [text_sep] [IMAGE * image_n]
      [text_sep] [VIDEO * video_n] [text_sep]
    Returns (input_ids tensor, is_multimodal mask, positions dict).
    """
    tokens = (
        [TEXT_TOKEN_ID] * text_prefix
        + [AUDIO_TOKEN_ID] * audio_n
        + [TEXT_TOKEN_ID] * text_sep
        + [IMAGE_TOKEN_ID] * image_n
        + [TEXT_TOKEN_ID] * text_sep
        + [VIDEO_TOKEN_ID] * video_n
        + [TEXT_TOKEN_ID] * text_sep
    )
    input_ids = torch.tensor(tokens)
    is_multimodal = (input_ids == AUDIO_TOKEN_ID) | (input_ids == IMAGE_TOKEN_ID) | (input_ids == VIDEO_TOKEN_ID)
    return input_ids, is_multimodal


def make_interleaved_seq(video_chunks: list[int], audio_chunks: list[int], text_prefix: int = 2):
    """
    Build an interleaved sequence like use_audio_in_video:
      [text] [V*v0] [A*a0] [V*v1] [A*a1] ...
    """
    tokens = [TEXT_TOKEN_ID] * text_prefix
    for v, a in zip(video_chunks, audio_chunks):
        tokens += [VIDEO_TOKEN_ID] * v + [AUDIO_TOKEN_ID] * a
    input_ids = torch.tensor(tokens)
    is_multimodal = (input_ids == VIDEO_TOKEN_ID) | (input_ids == AUDIO_TOKEN_ID)
    return input_ids, is_multimodal


# ---------------------------------------------------------------------------
# Tests for check_interleaved_audio_video
# ---------------------------------------------------------------------------


class TestCheckInterleavedAudioVideo:
    def test_non_interleaved_audio_then_video(self):
        """Audio entirely before video -> not interleaved."""
        input_ids, is_multimodal = make_token_seq(5, 0, 4)
        is_video = is_multimodal & (input_ids == VIDEO_TOKEN_ID)
        is_audio = is_multimodal & (input_ids == AUDIO_TOKEN_ID)
        assert not check_interleaved_audio_video(is_video, is_audio, is_video.sum().item(), is_audio.sum().item())

    def test_non_interleaved_with_image(self):
        """Audio + image + video (the mixed_modalities case) -> not interleaved."""
        input_ids, is_multimodal = make_token_seq(5, 4, 6)
        is_video = is_multimodal & (input_ids == VIDEO_TOKEN_ID)
        is_audio = is_multimodal & (input_ids == AUDIO_TOKEN_ID)
        assert not check_interleaved_audio_video(is_video, is_audio, is_video.sum().item(), is_audio.sum().item())

    def test_no_audio(self):
        """Video only -> not interleaved."""
        input_ids, is_multimodal = make_token_seq(0, 0, 6)
        is_video = is_multimodal & (input_ids == VIDEO_TOKEN_ID)
        is_audio = is_multimodal & (input_ids == AUDIO_TOKEN_ID)
        assert not check_interleaved_audio_video(is_video, is_audio, is_video.sum().item(), is_audio.sum().item())

    def test_interleaved(self):
        """V A V A interleaved -> True."""
        input_ids, is_multimodal = make_interleaved_seq([4, 4], [3, 3])
        is_video = is_multimodal & (input_ids == VIDEO_TOKEN_ID)
        is_audio = is_multimodal & (input_ids == AUDIO_TOKEN_ID)
        assert check_interleaved_audio_video(is_video, is_audio, is_video.sum().item(), is_audio.sum().item())


# ---------------------------------------------------------------------------
# Tests for embed_input_ids via a minimal mock
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _omni_qwen2_5_thinker_cls():
    """vllm_omni's thinker override, loaded lazily like the upstream one."""
    from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni_thinker import (
        Qwen2_5OmniThinkerForConditionalGeneration,
    )

    return Qwen2_5OmniThinkerForConditionalGeneration


def make_mock_model(mocker: MockerFixture, hidden: int = 8, thinker_cls=None):
    """
    Return a minimal mock of Qwen2_5OmniThinkerForConditionalGeneration
    that has enough structure to run embed_input_ids.

    ``thinker_cls`` selects whose ``embed_input_ids`` the mock dispatches to.
    It defaults to upstream's. Use the selected class as the mock spec so
    zero-argument ``super()`` in omni's override resolves correctly.
    """
    m = _qwen2_5_omni_thinker_mod()
    Qwen2_5OmniThinkerForConditionalGeneration = m.Qwen2_5OmniThinkerForConditionalGeneration
    if thinker_cls is None:
        thinker_cls = Qwen2_5OmniThinkerForConditionalGeneration

    model = mocker.Mock(spec=thinker_cls)

    # Config with token IDs
    cfg = mocker.Mock()
    cfg.video_token_index = VIDEO_TOKEN_ID
    cfg.audio_token_index = AUDIO_TOKEN_ID
    model.config = cfg
    model._has_oov_mm_tokens = False

    def fake_lm_embed(ids: torch.Tensor) -> torch.Tensor:
        # Use .clone() so the tensor is contiguous (expand() creates a strided
        # view with shared memory, which masked_scatter_ cannot handle).
        return ids.float().unsqueeze(-1).expand(-1, hidden).clone()

    lang_model = SimpleNamespace(embed_input_ids=fake_lm_embed)
    model.get_language_model = mocker.Mock(return_value=lang_model)

    from vllm.model_executor.models.interfaces import SupportsMultiModal

    model._embed_text_input_ids = lambda *a, **kw: SupportsMultiModal._embed_text_input_ids(model, *a, **kw)

    def fake_super_embed(ids, mm_embs=None, *, is_multimodal=None):
        return SupportsMultiModal.embed_input_ids(
            model,
            ids,
            mm_embs,
            is_multimodal=is_multimodal,
        )

    model.embed_input_ids = lambda *a, **kw: thinker_cls.embed_input_ids(model, *a, **kw)

    model._super_embed_input_ids = fake_super_embed

    return model, hidden


def build_mm_embeds(audio_n, image_n, video_n, hidden, audio_val=10.0, image_val=20.0, video_val=30.0):
    """
    Build multimodal_embeddings list in position order (audio, image, video).
    Each embedding is filled with a distinct constant so we can verify placement.
    """
    embs = []
    if audio_n:
        embs.append(set_mm_embedding_modality(torch.full((audio_n, hidden), audio_val), "audio"))
    if image_n:
        embs.append(set_mm_embedding_modality(torch.full((image_n, hidden), image_val), "image"))
    if video_n:
        embs.append(set_mm_embedding_modality(torch.full((video_n, hidden), video_val), "video"))
    return embs


def test_embed_multimodal_splits_images_with_qwen2_5_visual_signature(mocker: MockerFixture):
    from vllm.config import get_current_vllm_config

    model = object.__new__(_omni_qwen2_5_thinker_cls())
    torch.nn.Module.__init__(model)
    model.vllm_config = get_current_vllm_config()
    pixels = torch.arange(48, dtype=torch.float32).reshape(12, 4)
    grid = torch.tensor([[1, 2, 2], [1, 2, 4]])
    embeddings = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    model.visual = mocker.Mock(dtype=pixels.dtype, spatial_merge_size=2, return_value=embeddings)

    first, second = model.embed_multimodal(pixel_values=pixels, image_grid_thw=grid)

    model.visual.assert_called_once_with(pixels, grid_thw=grid)
    torch.testing.assert_close(first, embeddings[:1])
    torch.testing.assert_close(second, embeddings[1:])


class TestEmbedInputIds:
    def _run(self, mocker: MockerFixture, audio_n, image_n, video_n, hidden=8):
        """
        Run embed_input_ids for a non-interleaved mixed-modality sequence.
        Returns (result_embeds, input_ids, is_multimodal).
        """
        input_ids, is_multimodal = make_token_seq(audio_n, image_n, video_n)
        mm_embeds = build_mm_embeds(audio_n, image_n, video_n, hidden)

        model, _ = make_mock_model(mocker, hidden)
        result = model.embed_input_ids(input_ids, mm_embeds, is_multimodal=is_multimodal)
        return result, input_ids, is_multimodal

    def test_audio_only(self, mocker: MockerFixture):
        """Audio-only: audio positions get audio embeddings."""
        audio_n, hidden = 5, 8
        audio_val = 10.0
        result, input_ids, is_multimodal = self._run(mocker, audio_n, 0, 0, hidden)

        audio_pos = (input_ids == AUDIO_TOKEN_ID).nonzero(as_tuple=True)[0]
        assert result[audio_pos].allclose(torch.full((audio_n, hidden), audio_val)), (
            "Audio positions should get audio embeddings"
        )

    def test_video_only(self, mocker: MockerFixture):
        """Video-only: video positions get video embeddings."""
        video_n, hidden = 6, 8
        video_val = 30.0
        result, input_ids, is_multimodal = self._run(mocker, 0, 0, video_n, hidden)

        video_pos = (input_ids == VIDEO_TOKEN_ID).nonzero(as_tuple=True)[0]
        assert result[video_pos].allclose(torch.full((video_n, hidden), video_val)), (
            "Video positions should get video embeddings"
        )

    def test_mixed_modalities_audio_goes_to_audio_pos(self, mocker: MockerFixture):
        """
        Regression test for GitHub issue #34506:
        With audio + image + video (non-interleaved), audio positions must
        receive audio embeddings (not image or video embeddings).
        """
        audio_n, image_n, video_n, hidden = 5, 4, 6, 8
        audio_val, image_val, video_val = 10.0, 20.0, 30.0

        result, input_ids, is_multimodal = self._run(mocker, audio_n, image_n, video_n, hidden)

        audio_pos = (input_ids == AUDIO_TOKEN_ID).nonzero(as_tuple=True)[0]
        image_pos = (input_ids == IMAGE_TOKEN_ID).nonzero(as_tuple=True)[0]
        video_pos = (input_ids == VIDEO_TOKEN_ID).nonzero(as_tuple=True)[0]

        mean_a = result[audio_pos].mean().item()
        assert result[audio_pos].allclose(torch.full((audio_n, hidden), audio_val)), (
            f"Audio emb wrong: expected {audio_val}, got mean={mean_a:.1f}"
        )

        mean_i = result[image_pos].mean().item()
        assert result[image_pos].allclose(torch.full((image_n, hidden), image_val)), (
            f"Image emb wrong: expected {image_val}, got mean={mean_i:.1f}"
        )

        mean_v = result[video_pos].mean().item()
        assert result[video_pos].allclose(torch.full((video_n, hidden), video_val)), (
            f"Video emb wrong: expected {video_val}, got mean={mean_v:.1f}"
        )

    def test_text_positions_unchanged(self, mocker: MockerFixture):
        """Text positions should keep their text embeddings."""
        audio_n, image_n, video_n, hidden = 3, 2, 4, 8
        result, input_ids, is_multimodal = self._run(mocker, audio_n, image_n, video_n, hidden)

        text_pos = (~is_multimodal).nonzero(as_tuple=True)[0]
        # Text tokens have value TEXT_TOKEN_ID=0, so embed -> 0.0
        assert result[text_pos].allclose(torch.zeros(len(text_pos), hidden)), (
            "Text positions should keep text embeddings"
        )

    @pytest.mark.parametrize(
        "audio_n,image_n,video_n",
        [(5, 0, 0), (0, 4, 0), (0, 0, 6), (5, 4, 6)],
        ids=["audio", "image", "video", "mixed"],
    )
    def test_non_interleaved_multimodal_single_embedding(self, mocker: MockerFixture, audio_n, image_n, video_n):
        """Omni's regular path embeds once through super() and preserves placement."""
        hidden = 8
        input_ids, is_multimodal = make_token_seq(audio_n, image_n, video_n)
        mm_embeds = build_mm_embeds(audio_n, image_n, video_n, hidden)
        model, _ = make_mock_model(mocker, hidden, thinker_cls=_omni_qwen2_5_thinker_cls())
        embed = mocker.spy(model.get_language_model(), "embed_input_ids")

        result = model.embed_input_ids(input_ids, mm_embeds, is_multimodal=is_multimodal)

        embed.assert_called_once()
        expected = input_ids.float().unsqueeze(-1).expand(-1, hidden).clone()
        for token_id, value in ((AUDIO_TOKEN_ID, 10.0), (IMAGE_TOKEN_ID, 20.0), (VIDEO_TOKEN_ID, 30.0)):
            expected[input_ids == token_id] = value
        assert torch.equal(result, expected)

    def test_interleaved_use_audio_in_video(self, mocker: MockerFixture):
        """
        Interleaved (use_audio_in_video): video chunks interleaved with audio.
        Video embeddings must go to video positions, audio to audio positions.

        Runs against **omni's** thinker override, not upstream's: this is the
        only unit-level coverage of omni's call into
        ``merge_interleaved_embeddings``, whose upstream signature dropped
        ``num_video``/``num_audio`` in vLLM #46213.
        """
        hidden = 8
        audio_val, video_val = 10.0, 30.0
        video_chunks = [4, 4]
        audio_chunks = [3, 3]
        input_ids, is_multimodal = make_interleaved_seq(video_chunks, audio_chunks)

        video_n = sum(video_chunks)  # 8
        audio_n = sum(audio_chunks)  # 6

        mm_embeds = [
            set_mm_embedding_modality(torch.full((video_n, hidden), video_val), "video"),
            set_mm_embedding_modality(torch.full((audio_n, hidden), audio_val), "audio"),
        ]

        model, _ = make_mock_model(mocker, hidden, thinker_cls=_omni_qwen2_5_thinker_cls())
        embed = mocker.spy(model.get_language_model(), "embed_input_ids")
        result = model.embed_input_ids(input_ids, mm_embeds, is_multimodal=is_multimodal)
        embed.assert_called_once()

        video_pos = (input_ids == VIDEO_TOKEN_ID).nonzero(as_tuple=True)[0]
        audio_pos = (input_ids == AUDIO_TOKEN_ID).nonzero(as_tuple=True)[0]

        assert result[video_pos].allclose(torch.full((video_n, hidden), video_val)), (
            "Interleaved: video positions should get video embeddings"
        )

        assert result[audio_pos].allclose(torch.full((audio_n, hidden), audio_val)), (
            "Interleaved: audio positions should get audio embeddings"
        )

    def test_interleaved_audio_boundaries_keep_text_embeddings(self, mocker: MockerFixture):
        from vllm.multimodal.processing.processor import PlaceholderFeaturesInfo

        from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni_thinker import (
            Qwen2_5OmniThinkerMultiModalProcessor,
        )

        processor = mocker.Mock()
        processor.info.get_hf_processor.return_value = mocker.Mock(audio_token="audio", video_token="video")
        processor.info.get_tokenizer.return_value.get_vocab.return_value = {
            "audio": AUDIO_TOKEN_ID,
            "video": VIDEO_TOKEN_ID,
        }
        # Real audio_bos/audio_eos IDs from the failing use_audio_in_video input.
        tokens = [151647, VIDEO_TOKEN_ID, AUDIO_TOKEN_ID, VIDEO_TOKEN_ID, AUDIO_TOKEN_ID, 151648]
        placeholder = PlaceholderFeaturesInfo(
            modality="video",
            item_idx=0,
            start_idx=2,
            tokens=tokens,
            is_embed=torch.ones(len(tokens), dtype=torch.bool),
        )
        placeholders = Qwen2_5OmniThinkerMultiModalProcessor._derive_audio_from_video_placeholders(
            processor,
            {"video": [placeholder]},
            {"audio": [[object()]]},
            [True],
        )

        input_ids = torch.tensor([TEXT_TOKEN_ID] * 2 + tokens + [TEXT_TOKEN_ID])
        is_multimodal = torch.zeros_like(input_ids, dtype=torch.bool)
        for modality in ("audio", "video"):
            derived = placeholders[modality][0].to_range()
            is_multimodal[derived.offset : derived.offset + derived.length] |= derived.is_embed

        model, hidden = make_mock_model(mocker, thinker_cls=_omni_qwen2_5_thinker_cls())
        text_embeddings = model.get_language_model().embed_input_ids(input_ids)
        result = model.embed_input_ids(
            input_ids,
            build_mm_embeds(audio_n=2, image_n=0, video_n=2, hidden=hidden),
            is_multimodal=is_multimodal,
        )

        is_audio = input_ids == AUDIO_TOKEN_ID
        is_video = input_ids == VIDEO_TOKEN_ID
        assert torch.equal(is_multimodal, is_audio | is_video)
        torch.testing.assert_close(result[is_audio], torch.full((2, hidden), 10.0))
        torch.testing.assert_close(result[is_video], torch.full((2, hidden), 30.0))
        torch.testing.assert_close(result[~(is_audio | is_video)], text_embeddings[~(is_audio | is_video)])


# ---------------------------------------------------------------------------
# Tests for merge_interleaved_embeddings helper
# ---------------------------------------------------------------------------


class TestMergeInterleavedEmbeddings:
    def test_basic_interleaved(self):
        """Video chunks + audio chunks scattered to correct positions."""
        m = _qwen2_5_omni_thinker_mod()
        hidden = 4
        input_ids, is_multimodal = make_interleaved_seq([3, 3], [2, 2])

        is_video = is_multimodal & (input_ids == VIDEO_TOKEN_ID)
        is_audio = is_multimodal & (input_ids == AUDIO_TOKEN_ID)
        num_video = is_video.sum().item()  # 6
        num_audio = is_audio.sum().item()  # 4

        inputs_embeds = torch.zeros(len(input_ids), hidden)
        mm_embeds = [
            set_mm_embedding_modality(torch.full((num_video, hidden), 30.0), "video"),
            set_mm_embedding_modality(torch.full((num_audio, hidden), 10.0), "audio"),
        ]

        result = m.merge_interleaved_embeddings(
            inputs_embeds,
            mm_embeds,
            is_video,
            is_audio,
            is_multimodal,
        )

        video_pos = is_video.nonzero(as_tuple=True)[0]
        audio_pos = is_audio.nonzero(as_tuple=True)[0]
        assert result[video_pos].allclose(torch.full((num_video, hidden), 30.0))
        assert result[audio_pos].allclose(torch.full((num_audio, hidden), 10.0))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
