# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("torchtune")

from vllm_omni.model_executor.models.miso_tts import miso_tts_mimi as mimi_module  # noqa: E402
from vllm_omni.model_executor.models.miso_tts import miso_tts_talker as talker_module  # noqa: E402
from vllm_omni.model_executor.models.miso_tts.miso_tts_mimi import MisoTTSMimiDecoder  # noqa: E402
from vllm_omni.model_executor.models.miso_tts.miso_tts_talker import (  # noqa: E402
    MisoTTSTalkerForConditionalGeneration,
)
from vllm_omni.model_executor.models.miso_tts.modeling_miso_tts import (  # noqa: E402
    MISO_NUM_CODEBOOKS,
    MISO_TTS_8B_CONFIG,
    sample_topk,
)
from vllm_omni.model_executor.models.miso_tts.pipeline import MISO_TTS_PIPELINE  # noqa: E402
from vllm_omni.model_executor.models.output_templates import OmniOutput  # noqa: E402
from vllm_omni.transformers_utils.configs.miso_tts import MisoTTSConfig  # noqa: E402

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_Q = MISO_NUM_CODEBOOKS


def test_miso_tts_config_defaults_match_upstream_vocab() -> None:
    cfg = MisoTTSConfig()
    assert cfg.model_type == "miso_tts"
    assert cfg.vocab_size == 128_256
    assert cfg.audio_vocab_size == 2051
    assert cfg.audio_num_codebooks == 32
    assert cfg.sample_rate == 24000


def test_model_args_defaults() -> None:
    assert MISO_TTS_8B_CONFIG.text_vocab_size == 128_256
    assert MISO_TTS_8B_CONFIG.audio_vocab_size == 2051
    assert MISO_TTS_8B_CONFIG.audio_num_codebooks == _Q


def test_miso_architectures_in_omni_registry() -> None:
    from vllm_omni.model_executor.models.registry import _OMNI_MODELS

    assert "MisoTTSTalkerForConditionalGeneration" in _OMNI_MODELS
    assert "MisoTTSMimiDecoder" in _OMNI_MODELS
    talker = _OMNI_MODELS["MisoTTSTalkerForConditionalGeneration"]
    assert talker[0] == "miso_tts"
    assert talker[2] == "MisoTTSTalkerForConditionalGeneration"


def test_sample_topk_respects_vocab_and_topk() -> None:
    logits = torch.zeros(2, 16)
    logits[0, 0] = 10.0
    logits[0, 1] = 9.0
    logits[0, 15] = 100.0
    sampled = sample_topk(logits, topk=2, temperature=1.0)
    assert sampled.shape == (2, 1)
    assert sampled.dtype == torch.int
    assert int(sampled[0].item()) in (0, 15)


def test_pipeline_two_stage_topology() -> None:
    assert MISO_TTS_PIPELINE.model_type == "miso_tts"
    assert len(MISO_TTS_PIPELINE.stages) == 2
    talker, mimi = MISO_TTS_PIPELINE.stages
    assert talker.stage_id == 0
    assert talker.model_stage == "miso_tts"
    assert talker.owns_tokenizer is True
    assert mimi.stage_id == 1
    assert mimi.model_arch == "MisoTTSMimiDecoder"
    assert mimi.final_output is True


def test_parse_context_normalizes_numpy_and_list_audio() -> None:
    device = torch.device("cpu")
    ctx = [
        {"speaker": 2, "text": "hi", "audio": np.array([0.1, -0.2], dtype=np.float32)},
        {"speaker": 0, "text": "x", "audio": [torch.tensor([1.0, 2.0])]},
        {"text": "no audio"},
    ]
    segs = talker_module._parse_context(ctx, device)
    assert len(segs) == 2
    assert segs[0].speaker == 2
    assert segs[0].text == "hi"
    assert segs[0].audio.tolist() == pytest.approx([0.1, -0.2])
    assert segs[1].audio.tolist() == [1.0, 2.0]


def test_build_prompt_text_segment_uses_speaker_prefix_and_text_column() -> None:
    fs = _Q + 1

    class _Tok:
        def encode(self, text: str) -> list[int]:
            assert text == "[7] hello"
            return [100, 101]

    class _Mimi:
        def encode(self, _audio: torch.Tensor) -> torch.Tensor:
            pytest.fail("text-only build should not call mimi.encode")

    model = SimpleNamespace(config=SimpleNamespace(audio_num_codebooks=_Q))
    prompt, mask, pos = talker_module._build_prompt(
        model,
        _Tok(),
        _Mimi(),
        torch.device("cpu"),
        text="hello",
        speaker=7,
        context=[],
        max_gen_frames=100,
    )
    assert prompt.shape == (1, 2, fs)
    assert mask.shape == (1, 2, fs)
    assert prompt[0, :, -1].tolist() == [100, 101]
    assert mask[0, :, -1].tolist() == [True, True]
    assert mask[0, :, :-1].eq(False).all()
    assert pos.tolist() == [[0, 1]]


def test_build_prompt_audio_segment_fills_codebook_columns() -> None:
    class _Tok:
        def encode(self, _text: str) -> list[int]:
            return [1]

    codes = torch.arange(1, _Q * 3 + 1).reshape(_Q, 3)

    class _Mimi:
        def encode(self, _audio: torch.Tensor) -> list[torch.Tensor]:
            return [codes]

    model = SimpleNamespace(config=SimpleNamespace(audio_num_codebooks=_Q))
    seg = talker_module._Segment(speaker=0, text="", audio=torch.zeros(4))
    prompt, mask, _pos = talker_module._build_prompt(
        model,
        _Tok(),
        _Mimi(),
        torch.device("cpu"),
        text="t",
        speaker=0,
        context=[seg],
        max_gen_frames=50,
    )
    assert prompt.shape == (1, 6, _Q + 1)
    assert torch.equal(prompt[0, 1:4, :-1], codes.T)
    assert prompt[0, 4, :-1].eq(0).all()
    assert mask[0, 1:5, :-1].all()
    assert not mask[0, 1:5, -1].any()
    assert mask[0, :, -1].tolist() == [True, False, False, False, False, True]


def test_talker_forward_dummy_emits_zero_codec_frames() -> None:
    talker = object.__new__(MisoTTSTalkerForConditionalGeneration)
    torch.nn.Module.__init__(talker)
    talker.config = SimpleNamespace(hidden_size=64, vocab_size=128)
    talker._model = None
    talker._device = None
    talker._sessions = {}
    talker._ar_last_chunk_flags = []

    out = talker.forward(runtime_additional_information=[{"_is_dummy": True}])
    assert isinstance(out, OmniOutput)
    codes = out.multimodal_outputs["codes"]["audio"]
    assert len(codes) == 1
    assert codes[0].shape == (1, _Q)
    assert codes[0].eq(0).all()


def test_talker_compute_logits_marks_eos_on_last_chunk_only() -> None:
    talker = object.__new__(MisoTTSTalkerForConditionalGeneration)
    torch.nn.Module.__init__(talker)
    talker.config = SimpleNamespace(vocab_size=128)
    talker._device = torch.device("cpu")
    talker._ar_last_chunk_flags = [False, True]

    hidden = torch.zeros(2, 8)
    logits = talker.compute_logits(hidden)
    assert logits.shape == (2, 128)
    assert logits[0, 1] == pytest.approx(1e6)
    assert logits[0, 2] == pytest.approx(-1e9)
    assert logits[1, 2] == pytest.approx(1e6)
    assert logits.argmax(dim=-1).tolist() == [1, 2]
    assert MISO_TTS_PIPELINE.stages[0].sampling_constraints["stop_token_ids"] == [2]


@pytest.mark.parametrize("eos", [False, True])
def test_talker_step_emits_one_codec_row(eos: bool) -> None:
    talker = object.__new__(MisoTTSTalkerForConditionalGeneration)
    torch.nn.Module.__init__(talker)

    codes = torch.zeros(1, _Q, dtype=torch.long) if eos else torch.arange(_Q).unsqueeze(0)

    class _Model:
        config = SimpleNamespace(audio_num_codebooks=_Q)

        def generate_frame(self, *_args, **_kwargs) -> torch.Tensor:
            return codes

    talker._model = _Model()
    sess = talker_module._Session(
        curr_tokens=torch.zeros(1, 1, _Q + 1, dtype=torch.long),
        curr_tokens_mask=torch.ones(1, 1, _Q + 1, dtype=torch.bool),
        curr_pos=torch.zeros(1, 1, dtype=torch.long),
        frames_left=10,
        temperature=0.9,
        topk=50,
    )
    frame, done = talker._step(sess)
    assert done is eos
    assert torch.equal(frame, codes)
    assert sess.frames_left == 9


def test_frames_from_runtime_info_codebook_major_flat() -> None:
    # flat index = q * num_frames + f  →  reshape(Q, T).T gives [T, Q]
    flat = torch.tensor([q * 10 + f for q in range(_Q) for f in range(2)], dtype=torch.long)
    info = {"codes": {"audio": flat}}
    frames = mimi_module._frames_from_runtime_info(info, torch.zeros(1))
    assert frames.shape == (2, _Q)
    assert frames[0, 0].item() == 0
    assert frames[0, 1].item() == 10
    assert frames[1, 0].item() == 1
    assert frames[1, 1].item() == 11


def test_frames_from_runtime_info_codebook_major_from_input_ids() -> None:
    rows = torch.arange(_Q * 3, dtype=torch.long).reshape(3, _Q)
    flat = rows.transpose(0, 1).reshape(-1)
    frames = mimi_module._frames_from_runtime_info(None, flat)
    assert frames.shape == (3, _Q)
    assert torch.equal(frames, rows)


def test_frames_from_runtime_info_rejects_bad_flat_length() -> None:
    info = {"codes": {"audio": torch.tensor([1, 2, 3], dtype=torch.long)}}
    frames = mimi_module._frames_from_runtime_info(info, torch.zeros(5))
    assert frames.shape == (0, _Q)
    assert frames.numel() == 0


def test_mimi_forward_dummy_returns_empty_waveform(monkeypatch: pytest.MonkeyPatch) -> None:
    decoder = object.__new__(MisoTTSMimiDecoder)
    torch.nn.Module.__init__(decoder)
    decoder._mimi = object()
    decoder._device = torch.device("cpu")
    decoder._sample_rate = 24000
    decoder._prev_decoded_samples = {}

    out = decoder.forward(
        input_ids=torch.tensor([0]),
        runtime_additional_information=[{"_is_dummy": True}],
    )
    wavs = out.multimodal_outputs["model_outputs"]
    assert len(wavs) == 1
    assert wavs[0].numel() == 0


class _FakeMimi:
    sample_rate = 24000

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        # 4 samples per frame, each carrying that frame's codebook-0 value.
        self.codes = codes
        return codes[:, :1, :].repeat_interleave(4, dim=-1).float()


@pytest.fixture
def mimi_decoder() -> MisoTTSMimiDecoder:
    decoder = object.__new__(MisoTTSMimiDecoder)
    torch.nn.Module.__init__(decoder)
    decoder._mimi = _FakeMimi()
    decoder._device = torch.device("cpu")
    decoder._sample_rate = 24000
    return decoder


def test_mimi_receives_all_frames_from_non_streaming_connector(mimi_decoder: MisoTTSMimiDecoder) -> None:
    import time
    import uuid
    from contextlib import closing

    from vllm.utils.import_utils import resolve_obj_by_qualname

    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
    from vllm_omni.core.sched.output import OmniChunkRecvHandle
    from vllm_omni.engine.stage_init_utils import get_stage_connector_spec, load_omni_transfer_config_for_model
    from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer
    from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

    path = get_deploy_config_path("miso_tts.yaml")
    deploy = load_deploy_config(path)
    deploy.async_chunk = False
    stages = merge_pipeline_deploy(MISO_TTS_PIPELINE, deploy)
    transfer = load_omni_transfer_config_for_model("miso_tts", path, deployment_scope=uuid.uuid4().hex)

    def plane(stage_id: int) -> OmniRunnerDataPlane:
        args = stages[stage_id].to_omegaconf().engine_args
        connector = get_stage_connector_spec(transfer, stage_id, async_chunk=False)
        model = SimpleNamespace(**args, stage_id=stage_id, stage_connector_config=connector)
        return OmniRunnerDataPlane(SimpleNamespace(model_config=model), model)

    rid = uuid.uuid4().hex
    request = SimpleNamespace(req_id=rid, external_req_id=rid, prompt_token_ids=[1])
    rows = [torch.arange(_Q), torch.arange(_Q) + 100]
    with closing(plane(1)) as receiver, closing(plane(0)) as sender:
        receiver.register_receivers([OmniChunkRecvHandle(request_id=rid, external_req_id=rid)])
        receiver.register_request(request)
        sender.register_request(request)
        for row in rows:
            sender.complete_outputs(
                req_ids=[rid], inter_stage_outputs=[{"codes.audio": row.unsqueeze(0)}], sampled_token_ids=[[1]]
            )
        sender.request_terminal({rid})
        deadline = time.monotonic() + 5
        while not receiver.recv_full_payload_inputs(scheduler_output=None):
            assert time.monotonic() < deadline, "Mimi did not receive the full codec payload"
            time.sleep(0.005)
        payload = receiver.pop_local_stage_payload(rid)
        assert payload is not None
        buffer = OmniIntermediateBuffer(max_num_reqs=1)
        buffer.update(0, payload)

    handoff = resolve_obj_by_qualname(stages[1].custom_process_input_func)
    (prompt,) = handoff([SimpleNamespace(finished=True)])
    mimi_decoder.forward(
        input_ids=torch.tensor(prompt["prompt_token_ids"]), runtime_additional_information=buffer.buffers
    )
    assert mimi_decoder._mimi.codes.shape == (1, _Q, len(rows))
    assert torch.equal(mimi_decoder._mimi.codes.flatten(), torch.stack(rows).T.contiguous().flatten())


def test_mimi_forward_splits_batch_and_trims_left_context(mimi_decoder: MisoTTSMimiDecoder) -> None:
    req_a = torch.tensor([[1] * _Q, [2] * _Q, [3] * _Q], dtype=torch.long).transpose(0, 1).reshape(-1)
    req_b = torch.tensor([[7] * _Q], dtype=torch.long).reshape(-1)
    out = mimi_decoder.forward(
        input_ids=torch.cat([req_a, req_b]),
        runtime_additional_information=[{"meta": {"left_context_size": 1}}, {}],
        seq_token_counts=[req_a.numel(), req_b.numel()],
    )
    wavs = out.multimodal_outputs["model_outputs"]
    assert wavs[0].tolist() == [2.0] * 4 + [3.0] * 4
    assert wavs[1].tolist() == [7.0] * 4


def test_miso_pipeline_registered() -> None:
    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES

    assert OMNI_PIPELINES["miso_tts"] is MISO_TTS_PIPELINE
    assert MISO_TTS_PIPELINE.default_deploy_config_name == "miso_tts.yaml"


def test_talker_session_released_by_bare_scheduler_id() -> None:
    talker = object.__new__(MisoTTSTalkerForConditionalGeneration)
    torch.nn.Module.__init__(talker)
    talker._sessions = {}
    sessions = []

    def _fake_session(key, info):
        if key not in talker._sessions:
            sessions.append(key)
            talker._sessions[key] = object()
        return talker._sessions[key]

    talker._session = _fake_session
    talker._step = lambda _s: (torch.zeros(_Q, dtype=torch.long), False)
    talker._model = object()
    talker.config = SimpleNamespace(hidden_size=8)
    talker._device = None
    talker._ar_last_chunk_flags = []

    info = {"global_request_id": ["req-1"], "text": "hi"}
    talker.forward(runtime_additional_information=[info])
    talker.forward(runtime_additional_information=[info])
    assert sessions == ["req-1"]

    talker.on_requests_finished({"req-1"})
    assert talker._sessions == {}


def test_talker_finishes_row_without_request_id() -> None:
    talker = object.__new__(MisoTTSTalkerForConditionalGeneration)
    torch.nn.Module.__init__(talker)
    talker._sessions = {}
    talker._model = object()
    talker.config = SimpleNamespace(hidden_size=8)
    talker._device = None
    talker._ar_last_chunk_flags = []

    out = talker.forward(runtime_additional_information=[{"text": "hi"}])
    assert out.multimodal_outputs["done"] == [True]
    assert talker._sessions == {}


def test_sample_topk_is_reproducible_with_generator() -> None:
    logits = torch.zeros(1, 64)
    first = [sample_topk(logits, 64, 1.0, torch.Generator().manual_seed(7)).item() for _ in range(3)]
    assert len(set(first)) == 1


def _session_talker() -> MisoTTSTalkerForConditionalGeneration:
    talker = object.__new__(MisoTTSTalkerForConditionalGeneration)
    torch.nn.Module.__init__(talker)
    talker._sessions = {}
    talker._model = SimpleNamespace(reset_caches=lambda: None)
    talker._text_tok = object()
    talker._mimi_encode = object()
    talker._device = torch.device("cpu")
    return talker


def test_session_keeps_every_context_segment(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def _fake_prompt(_model, _tok, _mimi, _device, _text, _speaker, context, _max_frames):
        seen.append(context)
        empty = torch.zeros(1, 1, _Q + 1, dtype=torch.long)
        return empty, empty.bool(), torch.zeros(1, 1, dtype=torch.long)

    monkeypatch.setattr(talker_module, "_build_prompt", _fake_prompt)
    segments = [
        {"text": "first", "speaker": 0, "audio": np.zeros(4)},
        {"text": "second", "speaker": 1, "audio": np.zeros(4)},
    ]
    for key, context in (("flat", segments), ("wrapped", [segments])):
        _session_talker()._session(key, {"text": "hi", "context": context})

    assert [[seg.text for seg in ctx] for ctx in seen] == [["first", "second"], ["first", "second"]]


def test_session_seed_creates_request_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = torch.zeros(1, 1, _Q + 1, dtype=torch.long)
    monkeypatch.setattr(
        talker_module,
        "_build_prompt",
        lambda *_args: (empty, empty.bool(), torch.zeros(1, 1, dtype=torch.long)),
    )
    seeded = _session_talker()._session("a", {"text": "hi", "seed": [11]})
    same_seed = _session_talker()._session("b", {"text": "hi", "seed": [11]})
    unseeded = _session_talker()._session("c", {"text": "hi"})

    assert torch.equal(torch.rand(4, generator=seeded.generator), torch.rand(4, generator=same_seed.generator))
    assert unseeded.generator is None
