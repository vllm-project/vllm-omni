# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from typing import Any

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.qwen3_tts import prompt_embeds_builder
from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import (
    Qwen3TTSConfig,
    Qwen3TTSTalkerConfig,
)
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    PRECOMPUTED_TEXT_IDS_KEY,
    Qwen3TTSPromptEmbedsBuilder,
)
from vllm_omni.platforms import current_omni_platform
from vllm_omni.utils.speaker_cache import SpeakerEmbeddingCache

pytestmark = [pytest.mark.core_model]


@pytest.mark.cpu
def test_batch_preprocess_projects_new_non_streaming_texts_once():
    torch.manual_seed(0)
    text_embedding = torch.nn.Embedding(64, 4)
    projection = torch.nn.Linear(4, 4)
    projected_shapes: list[tuple[int, ...]] = []

    def text_projection(x: torch.Tensor) -> torch.Tensor:
        projected_shapes.append(tuple(x.shape))
        return projection(x)

    builder = Qwen3TTSPromptEmbedsBuilder.__new__(Qwen3TTSPromptEmbedsBuilder)
    builder._text_embedding = text_embedding
    builder._text_projection = text_projection
    builder._batched_text_embeds = {}

    ids_a = list(range(1, 13))
    ids_b = list(range(20, 31))
    # Serving stores the assistant-template ids wrapped in a one-element list.
    serving_ids = [ids_a]
    buf: dict[str, dict[str, Any]] = {
        "a": {"req_id": "a", "task_type": ["CustomVoice"], PRECOMPUTED_TEXT_IDS_KEY: [ids_a]},
        "b": {"req_id": "b", "task_type": ["VoiceDesign"], PRECOMPUTED_TEXT_IDS_KEY: [torch.tensor(ids_b)]},
        "streaming": {
            "req_id": "streaming",
            "task_type": ["CustomVoice"],
            "non_streaming_mode": [False],
            PRECOMPUTED_TEXT_IDS_KEY: serving_ids,
        },
        "base": {"req_id": "base", "task_type": ["Base"], PRECOMPUTED_TEXT_IDS_KEY: serving_ids},
        "built": {
            "req_id": "built",
            "task_type": ["CustomVoice"],
            "embed": {"prefill": torch.zeros(1)},
            PRECOMPUTED_TEXT_IDS_KEY: serving_ids,
        },
    }

    builder.preprocess_infos_batch(req_infos=list(buf.values()), device=torch.device("cpu"))

    # One embedding + projection over both requests' text tokens (template stripped).
    assert projected_shapes == [(1, (len(ids_a) - 8) + (len(ids_b) - 8), 4)]
    assert set(builder._batched_text_embeds) == {"a", "b"}
    with torch.no_grad():
        for req_id, ids in (("a", ids_a), ("b", ids_b)):
            expected = projection(text_embedding(torch.tensor([ids[3:-5]])))
            torch.testing.assert_close(builder._batched_text_embeds[req_id], expected)
            assert buf[req_id][PRECOMPUTED_TEXT_IDS_KEY].tolist() == [ids]
    for skipped in ("streaming", "base", "built"):
        assert buf[skipped][PRECOMPUTED_TEXT_IDS_KEY] is serving_ids


class _Tokenizer:
    def __call__(self, text: str, **kwargs: Any) -> dict[str, torch.Tensor]:
        return {"input_ids": torch.tensor([[2, 3, 4, 5]])}


def _prompt_builder() -> Qwen3TTSPromptEmbedsBuilder:
    """Use the real constructor and prompt assembly with small embedding tables."""
    torch.manual_seed(42)
    config = Qwen3TTSConfig(tts_bos_token_id=50, tts_eos_token_id=51, tts_pad_token_id=52)
    talker_config = Qwen3TTSTalkerConfig(
        codec_nothink_id=10,
        codec_think_id=11,
        codec_think_bos_id=12,
        codec_think_eos_id=13,
        codec_pad_id=14,
        codec_bos_id=15,
        codec_language_id={"english": 16},
        spk_id={"vivian": 17, "serena": 18},
    )
    builder = Qwen3TTSPromptEmbedsBuilder(
        config=config,
        talker_config=talker_config,
        model_path="",
        text_embedding=torch.nn.Embedding(64, 4),
        text_projection=torch.nn.Linear(4, 4),
        codec_embed=torch.nn.Embedding(64, 4),
        residual_code_embeddings=lambda: [],
        speaker_encoder=torch.nn.Identity(),
        tts_pad_embed=torch.zeros(1, 4),
        encode_ref_audio_batch=lambda *args, **kwargs: [],
    )
    builder._text_tokenizer = _Tokenizer()
    return builder


@pytest.mark.cpu
def test_voice_design_stages_instruction_ids_without_host_sync(mocker):
    builder = _prompt_builder()
    copy = mocker.spy(prompt_embeds_builder, "to_device_nonblocking")
    info = {"text": ["hello"], "instruct": ["Speak calmly"], PRECOMPUTED_TEXT_IDS_KEY: [list(range(12))]}

    prompt, *_ = builder.build_prompt_embeds(task_type="VoiceDesign", info_dict=info)

    ids, device = copy.call_args.args
    assert ids.tolist() == [[2, 3, 4, 5]]
    assert device == prompt.device
    torch.testing.assert_close(prompt[:4], builder._project_text_ids(ids).squeeze(0))


@pytest.mark.cpu
def test_precomputed_text_ids_skip_tokenizer_load(mocker):
    builder = _prompt_builder()
    builder._text_tokenizer = None
    ids = list(range(12))
    tokenizer = mocker.Mock(return_value={"input_ids": torch.tensor([ids])})
    load = mocker.patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer)
    request = {"text": ["hello"], "speaker": ["Vivian"]}

    precomputed = builder.build_prompt_embeds(
        task_type="CustomVoice", info_dict={**request, PRECOMPUTED_TEXT_IDS_KEY: [ids]}
    )
    load.assert_not_called()

    from_text = builder.build_prompt_embeds(task_type="CustomVoice", info_dict=request)
    load.assert_called_once()
    tokenizer.assert_called_once()
    torch.testing.assert_close(precomputed, from_text)


@pytest.mark.cpu
@pytest.mark.parametrize("task_type", ["CustomVoice", "VoiceDesign"])
@pytest.mark.parametrize("non_streaming", [False, True])
@pytest.mark.parametrize("instruct", ["Speak calmly", ""])
def test_batched_prompt_consumption_matches_serial_and_clears_cache(task_type: str, non_streaming: bool, instruct: str):
    batched, serial = _prompt_builder(), _prompt_builder()

    def request(req_id: str, ids: list[int], speaker: str) -> dict[str, Any]:
        return {
            "req_id": req_id,
            "text": ["hello"],
            "task_type": [task_type],
            "language": ["English"],
            "speaker": [speaker],
            "instruct": [instruct],
            "non_streaming_mode": [non_streaming],
            PRECOMPUTED_TEXT_IDS_KEY: [ids],
        }

    with torch.inference_mode():
        # The same request id can be used again after its earlier prompt was consumed.
        for ids_a, ids_b in [(list(range(12)), list(range(20, 31))), (list(range(10, 24)), list(range(30, 46)))]:
            pending = [request("a", ids_a, "Vivian"), request("b", ids_b, "Serena")]
            expected = [request("a", ids_a, "Vivian"), request("b", ids_b, "Serena")]
            batched.preprocess_infos_batch(req_infos=pending, device=torch.device("cpu"))
            assert set(batched._batched_text_embeds) == ({"a", "b"} if non_streaming else set())
            for actual_info, expected_info in zip(pending, expected, strict=True):
                actual = batched.build_prompt_embeds(task_type=task_type, info_dict=actual_info)
                reference = serial.build_prompt_embeds(task_type=task_type, info_dict=expected_info)
                torch.testing.assert_close(actual[0], reference[0])
                torch.testing.assert_close(actual[1], reference[1])
                assert actual[2:] == reference[2:]
                assert PRECOMPUTED_TEXT_IDS_KEY not in actual_info
            assert not batched._batched_text_embeds
        batched.preprocess_infos_batch(req_infos=[], device=torch.device("cpu"))
        assert not batched._batched_text_embeds


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cuda", id="l4", marks=hardware_marks(res={"cuda": "L4"})),
        pytest.param("cuda", id="h100-h200", marks=hardware_marks(res={"cuda": ["H100", "H200"]})),
        pytest.param("cuda", id="mi325", marks=hardware_marks(res={"rocm": "MI325"})),
    ],
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("allow_table", [False, True])
@torch.inference_mode()
def test_projected_text_table_matches_the_projection_per_token(monkeypatch, allow_table, device):
    use_table = allow_table and current_omni_platform.is_cuda()
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: use_table)
    builder = Qwen3TTSPromptEmbedsBuilder.__new__(Qwen3TTSPromptEmbedsBuilder)
    torch.manual_seed(0)
    builder._text_embedding = torch.nn.Embedding(1000, 32).to(device)
    mlp = torch.nn.Sequential(torch.nn.Linear(32, 48), torch.nn.SiLU(), torch.nn.Linear(48, 16)).to(device)
    builder._text_projection = mlp
    builder._projected_text_table = None
    builder._projected_token_cache = {("cuda:0", (1,)): torch.zeros(1)}
    ids = torch.tensor([[5, 999, 0, 5, 321]], device=device)
    direct = mlp(builder._text_embedding(ids))
    torch.testing.assert_close(builder._project_text_ids(ids), direct)

    builder.build_projected_text_table(chunk_rows=300)  # several chunks, a partial last one
    if not use_table:
        assert builder._projected_text_table is None
        assert builder._projected_token_cache, "unsupported platforms retain the existing cache"
        torch.testing.assert_close(builder._project_text_ids(ids), direct)
        return
    assert builder._projected_text_table is not None
    assert builder._projected_text_table.shape == (1000, 16)
    assert not builder._projected_token_cache, "constants are re-projected from the table"
    torch.testing.assert_close(builder._project_text_ids(ids), direct, rtol=1e-5, atol=1e-5)


@pytest.mark.cpu
@torch.inference_mode()
def test_uploaded_voice_recomputed_after_weight_change(mocker):
    builder = _prompt_builder()
    builder._talker_config.hidden_size = 4
    builder._talker_config.num_code_groups = 1
    cache = builder._speaker_cache = SpeakerEmbeddingCache()
    offline = cache.make_cache_key("offline", "qwen3_tts_icl")
    cache.put(
        offline, {"ref_spk_embedding": torch.ones(4), "ref_code": torch.ones(3, 1, dtype=torch.long), "icl_mode": True}
    )
    info = {
        "speaker": ["alice"],
        "voice_created_at": [123],
        "text": ["hello"],
        "ref_audio": [(torch.ones(2400), 24000)],
        "ref_text": ["reference"],
        PRECOMPUTED_TEXT_IDS_KEY: [list(range(12))],
    }
    extract = mocker.patch.object(
        builder, "extract_speaker_embedding", side_effect=[torch.ones(4), torch.full((4,), 2.0)]
    )
    encode = mocker.patch.object(
        builder, "encode_ref_audio_to_code", side_effect=[torch.full((3, 1), i, dtype=torch.long) for i in (1, 2)]
    )
    key = cache.make_cache_key("alice", "qwen3_tts_icl", 123)
    for version in (1, 2):
        builder.clear_weight_caches()
        for _ in range(2):
            builder._ref_audio_artifact_cache.clear()
            builder.build_prompt_embeds(task_type="Base", info_dict=info.copy())
            cached = cache.get(key)
            assert (cached["ref_code"] == version).all()
            assert (cached["ref_spk_embedding"] == version).all()
            assert extract.call_count == encode.call_count == version
    assert cache.get(offline)["ref_code"].eq(1).all()
