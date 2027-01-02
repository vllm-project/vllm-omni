# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in ``[duplex_tokens]`` debug records for MiniCPM-o full-duplex units."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models

from tests.model_executor.models.minicpmo_4_5.helpers import stage0_vision_runtime
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext
from vllm_omni.engine.duplex.token_log import (
    DEFAULT_TOKEN_LOG_MAX_IDS,
    TOKEN_LOG_LOGGER_NAME,
    TOKEN_LOG_RUNTIME_KEY,
    TokenLogConfig,
    format_token_record,
    log_token_record,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.data_plane import MiniCPMO45DataPlaneSession
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import MiniCPMO45DuplexPlugin
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import INTERRUPTION_KEY
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    MiniCPMO45Stage0DuplexRuntime,
    _MiniCPMO45Stage0SessionState,
    _MiniCPMO45WindowUnit,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# The ids ``stage0_vision_runtime`` assigns its special tokens.
UNIT, UNIT_END, LISTEN, SPEAK, CHUNK_EOS, TURN_EOS = 1, 2, 3, 4, 8, 10
WORDS = {UNIT: "<unit>", UNIT_END: "</unit>", LISTEN: "<|listen|>", SPEAK: "<|speak|>", CHUNK_EOS: "<|chunk_eos|>"}
WORDS[TURN_EOS] = "<|turn_eos|>"
TEXT = 100
SPECIAL_TOKEN_IDS = {
    "listen_token_id": LISTEN,
    "speak_token_id": SPEAK,
    "chunk_eos_token_id": CHUNK_EOS,
    "chunk_tts_eos_token_id": 9,
    "turn_eos_token_id": TURN_EOS,
}
REQUEST_ID = "duplex-s.c2Vzc2lvbg==.e.0.r.stage0"


@pytest.fixture(autouse=True)
def tensor_parallel_rank(monkeypatch):
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni.get_tensor_model_parallel_rank",
        lambda: 0,
    )


class _Decoder:
    """Counts calls, and spells ids the way ``skip_special_tokens=False`` does."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        self.calls += 1
        assert skip_special_tokens is False
        return "".join(WORDS.get(token_id, f"[{token_id}]") for token_id in token_ids)

    def plain(self, token_ids: list[int]) -> str:
        return self(token_ids, skip_special_tokens=False)


@pytest.fixture
def records():
    """The ``[duplex_tokens]`` lines emitted while the test runs."""
    lines: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(record.getMessage())

    logger = logging.getLogger(TOKEN_LOG_LOGGER_NAME)
    handler = _Capture(level=logging.INFO)
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield lines
    logger.removeHandler(handler)
    logger.setLevel(previous)


def _token_ids(line: str) -> list[int]:
    body = line.split("token_ids=[", 1)[1].split("]", 1)[0]
    return [int(item) for item in body.split(", ") if item]


def _plane(*, thinker_only: bool, config: TokenLogConfig | None, decoder: _Decoder) -> MiniCPMO45DataPlaneSession:
    vocabulary = {f"t{index}": index for index in range(TEXT + 2)}
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="t0"))
    backend.decoder = decoders.Fuse()
    plane = MiniCPMO45DataPlaneSession(lambda *args: "pcm")
    plane.thinker_only = thinker_only
    plane.tokenizer = backend
    plane.token_log = config
    plane.token_decode = decoder.plain
    return plane


def _snapshot(token_ids: list[int], *, finished: bool = False, **metadata: object) -> SimpleNamespace:
    """A Stage0 output as the resumable request reports it: every token so far."""
    completion = SimpleNamespace(
        token_ids=list(token_ids),
        cumulative_token_ids=list(token_ids),
        text="",
        finish_reason=None,
        stop_reason=None,
        multimodal_output={},
    )
    return SimpleNamespace(
        request_id=REQUEST_ID,
        outputs=[completion],
        finished=finished,
        multimodal_output={
            "latent": np.ones((1, 16), dtype=np.float32),
            "special_token_ids": dict(SPECIAL_TOKEN_IDS),
            **metadata,
        },
    )


def _project(
    plane: MiniCPMO45DataPlaneSession,
    output: SimpleNamespace,
    **context_kwargs: object,
) -> list[dict[str, object]]:
    context = DuplexDataPlaneContext(auto_responds=True, modalities=("text",), **context_kwargs)
    return list(plane.project_output(output, context=context))


def _stage0(decoder: _Decoder, *, enabled: bool):
    runtime = stage0_vision_runtime()
    runtime.tokenizer.decode = decoder
    state = _MiniCPMO45Stage0SessionState(session_id="session")
    if enabled:
        state.token_log = TokenLogConfig.from_runtime({"max_ids": 0})
    return runtime, state


def _append(runtime, state: _MiniCPMO45Stage0SessionState, seq: int) -> dict[str, object]:
    audio = np.zeros(4, dtype=np.float32)
    result = runtime._stage_prefill_embeddings_only(state, audio, epoch=0, seq=seq, is_speech=True)
    assert result["success"]
    runtime.log_input_tokens(state, result, request_id="r1", epoch=0, seq=seq, force_listen=False)
    return result


# ---- formatting ----


def test_placeholder_runs_fold_losslessly_and_truncation_is_explicit() -> None:
    decoder = _Decoder()
    ids = [UNIT, *([11] * 64), *range(200, 210), SPEAK]
    full = format_token_record(
        direction="input",
        kind="append",
        token_ids=ids,
        decode=decoder.plain,
        config=TokenLogConfig(max_ids=0),
        fields={"session": "s1", "seq": 3, "skipped": None, "note": "a b"},
        fold_ids={11},
    )
    assert "11×64" in full and "<[11]×64>" in full
    assert "truncated" not in full
    assert full.startswith("[duplex_tokens] direction=input kind=append session=s1 seq=3 note='a b' token_ids=[")
    assert "skipped" not in full

    cut = format_token_record(
        direction="input",
        kind="append",
        token_ids=ids,
        decode=decoder.plain,
        config=TokenLogConfig(max_ids=4),
        fold_ids={11},
    )
    assert "truncated=true total=76" in cut
    assert "token_ids=[1, 11×64, ..., 209, 4]" in cut
    assert "decoded='<unit><[11]×64>…[209]<|speak|>'" in cut


def test_debug_decode_failure_does_not_interrupt_request(records: list[str]) -> None:
    def fail_decode(ids: list[int]) -> str:
        raise ValueError("invalid token")

    log_token_record(
        direction="output", kind="unit", token_ids=[42], decode=fail_decode, config=TokenLogConfig(max_ids=0)
    )
    assert not any("[duplex_tokens]" in line for line in records)


def test_carried_token_decode_failure_does_not_interrupt_append(records: list[str]) -> None:
    runtime, state = _stage0(_Decoder(), enabled=True)

    def fail_decode(*args, **kwargs):
        raise ValueError("unknown special token")

    runtime.tokenizer.decode = fail_decode
    runtime.log_input_tokens(
        state,
        {"success": True, "input_token_ids": [LISTEN], "carried_terminator_token_id": LISTEN},
        request_id="r1",
        epoch=0,
        seq=2,
        force_listen=False,
    )
    assert records == []


def test_server_config_preserves_context_caching_and_token_log() -> None:
    plugin = MiniCPMO45DuplexPlugin(lambda *args: "pcm")
    plugin.configure_server(
        DuplexSessionRuntimeConfig(token_log=True, model_custom_options={"duplex_context_caching": True})
    )
    assert plugin._duplex_context_caching
    assert plugin.data_plane.token_log is not None


def test_runtime_and_deploy_settings_validate() -> None:
    assert TokenLogConfig.from_runtime(None) is None
    assert TokenLogConfig.from_runtime({}) == TokenLogConfig(max_ids=DEFAULT_TOKEN_LOG_MAX_IDS)
    assert TokenLogConfig.from_runtime({"max_ids": True}) is None
    assert TOKEN_LOG_RUNTIME_KEY == "duplex_token_log"
    assert DuplexSessionRuntimeConfig().token_log is False
    assert DuplexSessionRuntimeConfig(token_log=True, token_log_max_ids=0).token_log_max_ids == 0
    for bad in ({"token_log": 1}, {"token_log_max_ids": -1}, {"token_log_max_ids": True}):
        with pytest.raises(ValueError, match="duplex_session.token_log"):
            DuplexSessionRuntimeConfig(**bad)


# ---- the requested regression: a carried terminator is input only ----


def test_carried_listen_is_logged_on_the_input_side_only(records: list[str]) -> None:
    decoder = _Decoder()
    runtime, state = _stage0(decoder, enabled=True)
    plane = _plane(thinker_only=True, config=TokenLogConfig(max_ids=0), decoder=decoder)

    _append(runtime, state, seq=1)
    _project(plane, _snapshot([LISTEN]))  # unit 1: the model generates only <|listen|>
    # The scheduler hands the sampled terminator back; the next append re-feeds it.
    state.pending_terminator_token = LISTEN
    _append(runtime, state, seq=2)
    _project(plane, _snapshot([LISTEN, SPEAK, TEXT, CHUNK_EOS]))  # unit 2 generates other tokens

    kinds = [line.split(" ")[1:3] for line in records]
    assert kinds == [
        ["direction=input", "kind=append"],
        ["direction=output", "kind=unit"],
        ["direction=input", "kind=append"],
        ["direction=output", "kind=unit"],
    ]
    first_input, first_output, second_input, second_output = records
    assert "carried_terminator" not in first_input
    assert _token_ids(first_output) == [LISTEN]
    assert "decoded='<|listen|>'" in first_output
    assert "source=model" in first_output and f"request='{REQUEST_ID}'" in first_output
    # Output records carry the same session id as input records, decoded from the request id.
    assert "session=session " in first_output and "session=session " in first_input
    assert "session=session " in second_output
    assert "seq=2" in second_input and "session=session " in second_input and "request=r1" in second_input
    assert "carried_terminator=3:<|listen|>" in second_input
    assert _token_ids(second_input)[:2] == [LISTEN, UNIT_END]
    # Unit 2 did not generate <|listen|> again, so the output record must not contain it.
    assert _token_ids(second_output) == [SPEAK, TEXT, CHUNK_EOS]
    assert "offset=1" in second_output
    assert "<|listen|>" not in second_output


def test_a_rescanned_unfinished_tail_is_logged_once_when_it_closes(records: list[str]) -> None:
    decoder = _Decoder()
    plane = _plane(thinker_only=True, config=TokenLogConfig(max_ids=0), decoder=decoder)
    _project(plane, _snapshot([SPEAK, TEXT]))
    _project(plane, _snapshot([SPEAK, TEXT, TEXT]))
    assert records == []
    _project(plane, _snapshot([SPEAK, TEXT, TEXT, CHUNK_EOS]))
    _project(plane, _snapshot([SPEAK, TEXT, TEXT, CHUNK_EOS]))
    assert [_token_ids(line) for line in records] == [[SPEAK, TEXT, TEXT, CHUNK_EOS]]


def test_a_replayed_append_logs_once(records: list[str]) -> None:
    runtime, state = _stage0(_Decoder(), enabled=True)
    result = _append(runtime, state, seq=1)
    runtime.log_input_tokens(state, result, request_id="r1", epoch=0, seq=1, force_listen=False)
    assert len(records) == 1


def test_preemption_restart_logs_rebuilt_prompt_not_suffix(records: list[str]) -> None:
    decoder = _Decoder()

    def unit_of(ids: list[int]) -> _MiniCPMO45WindowUnit:
        return _MiniCPMO45WindowUnit(embeds=[torch.full((1, 4), float(i)) for i in ids], token_ids=list(ids))

    helper = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    helper._carried_window_units = {}
    helper._handed_window_units = {}
    helper._embed_token = lambda token_id: torch.full((1, 4), float(token_id))
    helper.listen_token_id = LISTEN
    helper.unit_token_id = UNIT
    helper.stage_padding_token_id = lambda: 99
    helper.tokenizer = SimpleNamespace(decode=decoder)

    state = _MiniCPMO45Stage0SessionState(session_id="session")
    state.window_enabled = True
    state.token_log = TokenLogConfig(max_ids=0)
    # Pretend (epoch=1, seq=3) was already logged before preemption.
    state.token_log_last_identity = (1, 3)
    state.context_token_ids = [10, 11]
    state.context_embeds = unit_of([10, 11]).embeds
    state.window_units = [unit_of([12, 13])]
    state.pending_window_unit = unit_of([14, 15])
    state.replay_inputs = {2: ([], 0, [], torch.zeros(0, 4))}

    staged_result = {
        "success": True,
        "inputs_embeds": torch.cat(unit_of([14, 15]).embeds),
        "input_token_ids": [14, 15],
        "units_built": 1,
    }
    helper.take_staged_prefill = lambda *args: dict(staged_result)

    model = SimpleNamespace(
        model_stage="llm",
        _duplex_data_plane_helper=lambda: helper,
        _minicpmo45_duplex_session_state=lambda *args: state,
        _minicpmo45_duplex_prefill_kwargs=lambda *args: {"epoch": 1, "seq": 3, "force_listen": False},
        _commit_minicpmo45_duplex_pending_samples=lambda **kwargs: None,
        get_input_embeddings=lambda ids: ids.float().reshape(-1, 1).expand(-1, 4),
    )

    duplex_info = {
        "session_id": "session",
        "request_id": REQUEST_ID,
        "data_plane": True,
        "payload": {},
        "runtime_config": {"duplex_window_config": {"sliding_window_mode": "basic"}},
    }
    # Preemption restarts at token_offset=0 with seq > 1 and replay_inputs; prompt_len=7 includes 1 surplus pad.
    MiniCPMO45OmniForConditionalGeneration.preprocess(
        model,
        torch.zeros(7, dtype=torch.long),
        _omni_prompt_len=7,
        _omni_num_computed_tokens=0,
        duplex=duplex_info,
    )
    assert len(records) == 1
    assert "direction=input kind=append" in records[0]
    assert "window_replaced=true" in records[0]
    assert "seq=3" in records[0] and "session=session " in records[0]
    assert _token_ids(records[0]) == [10, 11, 12, 13, 99, 14, 15]

    # A follow-up chunked slice of the same rebuilt prompt must not log a duplicate record.
    staged_result["inputs_embeds"] = state.prepared_inputs_embeds
    staged_result["input_token_ids"] = list(state.prepared_input_token_ids)
    MiniCPMO45OmniForConditionalGeneration.preprocess(
        model,
        torch.zeros(3, dtype=torch.long),
        _omni_prompt_len=7,
        _omni_num_computed_tokens=4,
        duplex=duplex_info,
    )
    assert len(records) == 1


@pytest.mark.parametrize("previous_terminator", [CHUNK_EOS, None])
def test_forced_interruption_listen_is_not_labelled_carried_terminator(
    records: list[str], previous_terminator: int | None
) -> None:
    decoder = _Decoder()
    runtime, state = _stage0(decoder, enabled=True)
    state.context_token_ids = [200, 201]
    state.context_embeds = [runtime._embed_token(i) for i in state.context_token_ids]

    # Unit 1 establishes the open chunk; unit 2 is a server-forced interruption.
    payload_1 = {"type": "text", "text_token_ids": [21, 22], "force_listen": False, INTERRUPTION_KEY: False}
    kwargs_1 = MiniCPMO45OmniForConditionalGeneration._minicpmo45_duplex_prefill_kwargs(
        {"epoch": 0, "seq": 1}, payload_1
    )
    result_1 = runtime._stage_prefill_embeddings_only(state, np.empty(0, dtype=np.float32), **kwargs_1)
    assert result_1["success"]
    runtime.log_input_tokens(state, result_1, request_id="r1", epoch=0, seq=1, turn=0, force_listen=False)

    state.pending_terminator_token = previous_terminator
    payload_2 = {"type": "text", "force_listen": True, INTERRUPTION_KEY: True}
    kwargs_2 = MiniCPMO45OmniForConditionalGeneration._minicpmo45_duplex_prefill_kwargs(
        {"epoch": 0, "seq": 2}, payload_2
    )
    result_2 = runtime._stage_prefill_embeddings_only(state, np.empty(0, dtype=np.float32), **kwargs_2)
    assert result_2["success"]
    runtime.log_input_tokens(state, result_2, request_id="r1", epoch=0, seq=2, turn=1, force_listen=True)

    assert len(records) == 2
    assert _token_ids(records[1]) == [TURN_EOS, LISTEN, UNIT_END, UNIT]
    assert "carried_terminator" not in records[1]


def test_stale_open_unit_preserves_producing_turn_when_closed(records: list[str]) -> None:
    decoder = _Decoder()
    plane = _plane(thinker_only=True, config=TokenLogConfig(max_ids=0), decoder=decoder)
    ctx = {"active_response_id": "response", "active_response_turn_id": 1, "turn_id": 1}

    old = _snapshot([SPEAK, TEXT, TURN_EOS])
    old.multimodal_output["meta.duplex_turn_id"] = 0
    assert _project(plane, old, **ctx) == []
    assert records == []

    # Turn 0's open stale unit closes with LISTEN; a complete turn-1 unit follows in the same snapshot.
    current = _snapshot([SPEAK, TEXT, TURN_EOS, LISTEN, SPEAK, TEXT, CHUNK_EOS])
    current.multimodal_output["meta.duplex_turn_id"] = 1
    _project(plane, current, **ctx)

    assert [_token_ids(line) for line in records] == [
        [SPEAK, TEXT, TURN_EOS, LISTEN],
        [SPEAK, TEXT, CHUNK_EOS],
    ]
    assert "turn=0 " in records[0] and "offset=0 " in records[0]
    assert "turn=1 " in records[1] and "offset=4 " in records[1]


@pytest.mark.parametrize("finished", [False, True])
def test_stale_unterminated_stop_projects_identically_with_logging_on_and_off(
    records: list[str], finished: bool
) -> None:
    ctx = {"active_response_id": "response", "active_response_turn_id": 1, "turn_id": 1}
    traces = []
    for config in (None, TokenLogConfig(max_ids=0)):
        plane = _plane(thinker_only=True, config=config, decoder=_Decoder())
        old = _snapshot([SPEAK, TEXT, TURN_EOS])
        old.multimodal_output["meta.duplex_turn_id"] = 0
        assert _project(plane, old, **ctx) == []

        stopped = _snapshot([SPEAK, TEXT, TURN_EOS, TEXT], finished=finished)
        stopped.outputs[0].finish_reason = "length"
        stopped.multimodal_output["meta.duplex_turn_id"] = 0
        assert _project(plane, stopped, **ctx) == []
        state = plane._requests[REQUEST_ID]
        assert state.stage0_skip_open_unit
        assert state.stage0_skip_open_unit_turn == 0

        # A scheduler stop can resume the same request. Discard the old tail
        # through its terminator, then project the current turn's complete unit.
        resumed = _snapshot([SPEAK, TEXT, TURN_EOS, TEXT, TEXT, LISTEN, SPEAK, TEXT + 1, CHUNK_EOS])
        resumed.multimodal_output["meta.duplex_turn_id"] = 1
        events = _project(plane, resumed, **ctx)
        text_parts: list[str] = []
        for event in events:
            part = event.get("text", "")
            assert isinstance(part, str)
            text_parts.append(part)
        text = "".join(text_parts)
        assert f"t{TEXT + 1}" in text
        assert f"t{TEXT}" not in text
        assert not state.stage0_skip_open_unit
        traces.append(events)
    assert traces[0] == traces[1]
    assert "kind=unterminated" in records[0]
    assert "turn=0 " in records[0]


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_first_prefill_logs_effective_scheduled_prompt_rows(records: list[str], monkeypatch, rank: int) -> None:
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni.get_tensor_model_parallel_rank",
        lambda: rank,
    )
    decoder = _Decoder()

    def _make_model(token_ids: list[int], *, seq: int = 1):
        helper = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
        helper.unit_token_id = UNIT
        helper.stage_padding_token_id = lambda: 99
        helper.tokenizer = SimpleNamespace(decode=decoder)
        state = _MiniCPMO45Stage0SessionState(session_id="session")
        state.token_log = TokenLogConfig(max_ids=0)
        embeds = torch.stack([torch.full((4,), float(i)) for i in token_ids])
        helper.take_staged_prefill = lambda *args: {
            "success": True,
            "inputs_embeds": embeds,
            "input_token_ids": list(token_ids),
            "units_built": 1,
        }
        return SimpleNamespace(
            model_stage="llm",
            _duplex_data_plane_helper=lambda: helper,
            _minicpmo45_duplex_session_state=lambda *args: state,
            _minicpmo45_duplex_prefill_kwargs=lambda *args: {"epoch": 0, "seq": seq, "force_listen": False},
            _commit_minicpmo45_duplex_pending_samples=lambda **kwargs: None,
            get_input_embeddings=lambda ids: ids.float().reshape(-1, 1).expand(-1, 4),
        )

    duplex_info = {"session_id": "session", "request_id": REQUEST_ID, "data_plane": True, "payload": {}, "turn_id": 0}
    # 3-ID prompt with only 2 reserved rows: tail token 12 never reaches Stage0.
    req_ids, _, _ = MiniCPMO45OmniForConditionalGeneration.preprocess(
        _make_model([10, 11, 12]),
        torch.zeros(2, dtype=torch.long),
        _omni_prompt_len=2,
        _omni_num_computed_tokens=0,
        duplex=duplex_info,
    )
    assert req_ids.tolist() == [10, 11]
    assert len(records) == (1 if rank == 0 else 0)
    if rank == 0:
        assert _token_ids(records[0]) == req_ids.tolist()

    # Surplus reservation at offset 0 puts real pad rows into KV; chunked prefill still logs once.
    surplus_model = _make_model([10, 11, 12])
    chunk1, _, _ = MiniCPMO45OmniForConditionalGeneration.preprocess(
        surplus_model,
        torch.zeros(3, dtype=torch.long),
        _omni_prompt_len=5,
        _omni_num_computed_tokens=0,
        duplex=duplex_info,
    )
    chunk2, _, _ = MiniCPMO45OmniForConditionalGeneration.preprocess(
        surplus_model,
        torch.zeros(2, dtype=torch.long),
        _omni_prompt_len=5,
        _omni_num_computed_tokens=3,
        duplex=duplex_info,
    )
    assert chunk1.tolist() + chunk2.tolist() == [99, 99, 10, 11, 12]
    assert len(records) == (2 if rank == 0 else 0)
    if rank == 0:
        assert "token_ids=[99×2, 10, 11, 12]" in records[1]
    else:
        assert decoder.calls == 0


def test_input_append_logs_envelope_turn_across_multiple_turns(records: list[str]) -> None:
    decoder = _Decoder()
    helper = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    helper.unit_token_id = UNIT
    helper.stage_padding_token_id = lambda: 99
    helper.tokenizer = SimpleNamespace(decode=decoder)
    state = _MiniCPMO45Stage0SessionState(session_id="session")
    state.token_log = TokenLogConfig(max_ids=0)

    seq, token_ids = 1, [10, 11]
    helper.take_staged_prefill = lambda *args: {
        "success": True,
        "inputs_embeds": torch.stack([torch.full((4,), float(i)) for i in token_ids]),
        "input_token_ids": list(token_ids),
        "units_built": 1,
    }
    model = SimpleNamespace(
        model_stage="llm",
        _duplex_data_plane_helper=lambda: helper,
        _minicpmo45_duplex_session_state=lambda *args: state,
        _minicpmo45_duplex_prefill_kwargs=lambda *args: {
            "epoch": 0,
            "seq": seq,
            "force_listen": False,
        },
        _commit_minicpmo45_duplex_pending_samples=lambda **kwargs: None,
        _minicpmo45_duplex_request_session_map=lambda: {},
        get_input_embeddings=lambda ids: ids.float().reshape(-1, 1).expand(-1, 4),
    )

    MiniCPMO45OmniForConditionalGeneration.preprocess(
        model,
        torch.zeros(2, dtype=torch.long),
        req_id=REQUEST_ID,
        _omni_prompt_len=2,
        _omni_num_computed_tokens=0,
        duplex={"session_id": "session", "data_plane": True, "payload": {}, "turn_id": 0},
    )
    seq, token_ids = 2, [LISTEN, UNIT_END, UNIT]
    MiniCPMO45OmniForConditionalGeneration.preprocess(
        model,
        torch.zeros(3, dtype=torch.long),
        req_id=REQUEST_ID,
        _omni_prompt_len=5,
        _omni_num_computed_tokens=2,
        duplex={"session_id": "session", "data_plane": True, "payload": {}, "turn_id": 1},
    )

    assert len(records) == 2
    assert "turn=0 seq=1 " in records[0] and f"request='{REQUEST_ID}'" in records[0]
    assert "turn=1 seq=2 " in records[1] and f"request='{REQUEST_ID}'" in records[1]
    assert _token_ids(records[1]) == [LISTEN, UNIT_END, UNIT]


def test_buffering_listen_has_no_model_output_record(records: list[str]) -> None:
    decoder = _Decoder()
    plane = _plane(thinker_only=False, config=TokenLogConfig(max_ids=0), decoder=decoder)
    output = _snapshot([], finished=True, duplex_native_decision="listen", model_listen=False)
    output.multimodal_output["listen_source"] = "buffering"
    results = _project(plane, output)
    assert [result["is_listen"] for result in results] == [True]
    assert results[0]["model_listen"] is False
    assert records == []
    assert decoder.calls == 0


def _plugin(*, config: TokenLogConfig | None, decoder: _Decoder) -> MiniCPMO45DuplexPlugin:
    plugin = MiniCPMO45DuplexPlugin(lambda *args: "pcm")
    plugin.data_plane.thinker_only = False
    plugin.data_plane.token_log = config
    plugin.data_plane.token_decode = decoder.plain
    return plugin


def _decide(
    plugin: MiniCPMO45DuplexPlugin,
    output: SimpleNamespace,
    *,
    stage_id: int = 0,
    final_stage_id: int = 2,
    segment_finished: bool = True,
    turn_id: int | None = 0,
):
    streaming_context = (
        SimpleNamespace(bridge_states={"duplex": {"model_turn_id": turn_id}}) if turn_id is not None else None
    )
    return plugin.decide_output(
        stage_id=stage_id,
        final_stage_id=final_stage_id,
        segment_finished=segment_finished,
        segment_token_ids=(),
        segment_output_metadata={},
        output=output,
        streaming_context=streaming_context,
    )


def test_speech_path_logs_each_listen_and_speaking_unit_once_from_cumulative_output(records: list[str]) -> None:
    decoder = _Decoder()
    plugin = _plugin(config=TokenLogConfig(max_ids=0), decoder=decoder)

    # Real Stage0 snapshots grow cumulatively across both listen and speaking units.
    listen_1 = _snapshot([LISTEN])
    decision_1 = _decide(plugin, listen_1, turn_id=0)
    assert decision_1 is not None
    # A direct listen decision also reaches project_output; it must not log a second time.
    _project(plugin.data_plane, listen_1)

    listen_2 = _snapshot([LISTEN, LISTEN])
    assert _decide(plugin, listen_2, turn_id=0) is not None

    # Speaking units return decision=None and hand off to Talker, bypassing project_output.
    speak_1 = _snapshot([LISTEN, LISTEN, SPEAK, TEXT, CHUNK_EOS])
    assert _decide(plugin, speak_1, turn_id=0) is None

    # A speaking unit closed by <|turn_eos|><|listen|> also hands off to Talker.
    speak_2 = _snapshot([LISTEN, LISTEN, SPEAK, TEXT, CHUNK_EOS, SPEAK, TEXT, TURN_EOS, LISTEN])
    assert _decide(plugin, speak_2, turn_id=0) is None

    # Downstream stage outputs (e.g. Talker stage_id=1) must not emit Stage0 token records.
    assert _decide(plugin, _snapshot([999, CHUNK_EOS]), stage_id=1, final_stage_id=2, turn_id=0) is None

    assert [_token_ids(line) for line in records] == [
        [LISTEN],
        [LISTEN],
        [SPEAK, TEXT, CHUNK_EOS],
        [SPEAK, TEXT, TURN_EOS, LISTEN],
    ]
    assert all("direction=output kind=unit" in line for line in records)
    assert all("session=session " in line and "stage=0 " in line and "turn=0 " in line for line in records)
    assert [line.split("offset=", 1)[1].split(" ", 1)[0] for line in records] == ["0", "1", "2", "5"]


# ---- disabled: no records and no decoding work ----


def test_disabled_logs_nothing_and_never_decodes(records: list[str]) -> None:
    decoder = _Decoder()
    runtime, state = _stage0(decoder, enabled=False)
    result = _append(runtime, state, seq=1)
    assert "carried_terminator_token_id" not in result and "units_built" not in result
    for thinker_only in (True, False):
        plane = _plane(thinker_only=thinker_only, config=None, decoder=decoder)
        _project(plane, _snapshot([SPEAK, TEXT, CHUNK_EOS], finished=True))
        _project(plane, _snapshot([LISTEN], finished=True))
    plugin = _plugin(config=None, decoder=decoder)
    _decide(plugin, _snapshot([LISTEN]))
    _decide(plugin, _snapshot([LISTEN, SPEAK, TEXT, CHUNK_EOS]))
    assert records == []
    assert decoder.calls == 0
