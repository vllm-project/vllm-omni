# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prefill and decode graphs must qualify against the reference path."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch

pytest.importorskip("vllm_ascend")

from vllm.config import CUDAGraphMode

from tests.helpers.mark import hardware_marks
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.resolver import resolve_omni_config
from vllm_omni.engine.startup_warmup import StartupWarmup, configure_startup_warmup
from vllm_omni.inputs.data import PreprocessedStagePrompt
from vllm_omni.platforms.npu.models import (
    minicpmo_prefill_graph as prefill_graph,
)
from vllm_omni.platforms.npu.models import (
    minicpmo_talker_batched_decode as talker_batched_decode,
)
from vllm_omni.platforms.npu.models import (
    minicpmo_talker_fused_decode as talker_fused_decode,
)
from vllm_omni.platforms.npu.models.minicpmo_runner import MiniCPMONPUARModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.omni, *hardware_marks(res={"npu": "A3"}, num_cards=1)]


@pytest.mark.parametrize(
    ("rope", "request_offsets", "native_request", "expected"),
    [
        (None, False, False, True),
        ({"rope_type": "default"}, False, False, True),
        ({"rope_type": "yarn"}, False, False, False),
        ({"rope_type": "yarn"}, True, False, False),
        ({"rope_type": "yarn"}, True, True, True),
    ],
)
def test_thinker_prefill_accepts_native_rope(rope, request_offsets, native_request, expected):
    request_id = "request"
    thinker = SimpleNamespace(
        llm=SimpleNamespace(config=SimpleNamespace(rope_parameters=rope)),
        rope_row_offsets=object() if request_offsets else None,
    )
    runner = SimpleNamespace(
        model=SimpleNamespace(thinker=thinker),
        _minicpmo_native_rope_reqs={request_id} if native_request else set(),
    )
    assert MiniCPMONPUARModelRunner._thinker_can_replay_prefill_rope(runner, request_id) is expected


@pytest.mark.parametrize("mismatch", [None, "hidden", "kv"])
@pytest.mark.parametrize("thinker", [False, True], ids=["talker", "thinker-ngram"])
def test_startup_prefill_qualifies_before_replay(tmp_path, monkeypatch, mismatch, thinker):
    marker = tmp_path / "prefill"
    lengths = prefill_graph.THINKER_STARTUP_LENGTHS if thinker else prefill_graph.TALKER_STARTUP_LENGTHS
    prefix = prefill_graph.THINKER_STARTUP_PREFIX if thinker else prefill_graph.TALKER_STARTUP_PREFIX
    length = lengths.start
    output = torch.ones(length, 4, dtype=torch.bfloat16)
    cache = torch.zeros_like(output)
    metadata = Mock(
        spec=["attn_state", "causal", "actual_seq_lengths_q", "num_actual_tokens", "slot_mapping", "attn_mask"],
        attn_state=prefill_graph.AscendAttentionState.PrefillNoCache,
        causal=True,
        actual_seq_lengths_q=[length],
        num_actual_tokens=length,
        slot_mapping=torch.arange(length),
        attn_mask=None,
    )

    def reference(**kwargs):
        cache.fill_(2 if mismatch == "kv" else 1)
        return output

    model = Mock(spec=["tts_model", "_flush_deferred_cleanup"], side_effect=reference)
    model.tts_model = model
    runner = Mock(
        spec=[
            "model",
            "lora_config",
            "model_config",
            "use_aux_hidden_state_outputs",
            "model_state",
            "vllm_config",
            "_thinker_prefill_target_attention",
        ],
        model=model,
        lora_config=None,
        model_config=Mock(enforce_eager=False),
        use_aux_hidden_state_outputs=False,
        model_state=Mock(attn_metadata={"layer": metadata}),
        _thinker_prefill_target_attention={"layer"},
    )
    batch = Mock(
        num_reqs=1,
        has_prefill=True,
        is_dummy=False,
        num_tokens=length,
        num_tokens_after_padding=length,
        req_ids=[f"{prefix}0"],
    )

    class Graph:
        skip_compiled = False

        def __init__(self, *args, **kwargs):
            self.hidden = output + (1 if mismatch == "hidden" else 0)
            self.kv = [("layer", cache)]
            self.metadata = {"layer": metadata}
            self.graph = Mock()
            self.graph.replay.side_effect = lambda: cache.fill_(1)
            self.replays = 0

        def bind(self, *args):
            pass

    monkeypatch.setattr(prefill_graph, "PrefillGraph", Graph)
    context = Mock(slot_mapping={}, attn_metadata={"layer": metadata}, skip_compiled=False)
    monkeypatch.setattr(prefill_graph, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.npu, "Stream", lambda: None)
    monkeypatch.setattr(torch.npu, "mem_get_info", lambda: (8 * 1024**3, 16 * 1024**3))
    inputs = {"model_intermediate_buffer": [{}], "inputs_embeds": output, "positions": torch.arange(length)}
    if thinker:
        inputs["input_ids"] = torch.arange(length)
    descriptor = Mock(cg_mode=CUDAGraphMode.NONE)
    assert prefill_graph.run_prefill(runner, inputs, batch, descriptor, startup_path=marker, thinker=thinker) is None
    marker.touch()
    first = prefill_graph.run_prefill(runner, inputs, batch, descriptor, startup_path=marker, thinker=thinker)
    assert first is output and model.call_count == 1
    marker.unlink()
    second = prefill_graph.run_prefill(runner, inputs, batch, descriptor, startup_path=marker, thinker=thinker)
    if mismatch:
        assert runner._exact_prefill_disabled and second is None
        assert not runner._exact_prefill_passed
    else:
        assert runner._exact_prefill_passed == {length}
        assert torch.equal(second, output) and second.data_ptr() != output.data_ptr()
        assert model.call_count == 1


def test_prefill_uses_no_graph_when_eager_is_enforced(tmp_path):
    runner = Mock(model_config=Mock(enforce_eager=True))
    batch = Mock(num_reqs=1, num_tokens=prefill_graph.TALKER_STARTUP_LENGTHS.start)
    marker = tmp_path / "prefill"
    marker.touch()
    assert prefill_graph.run_prefill(runner, {}, batch, None, startup_path=marker) is None


def test_thinker_prefill_shapes_share_the_worker_pool(monkeypatch):
    pool = object()
    warmup = Mock()
    runner = Mock(_prefill_graph_warmup_stream=warmup, spec=["_prefill_graph_warmup_stream"])
    pool_handle = Mock(return_value=pool)
    capture = Mock(side_effect=lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(torch.npu, "graph_pool_handle", pool_handle)
    monkeypatch.setattr(torch.npu, "NPUGraph", Mock)
    monkeypatch.setattr(torch.npu, "graph", capture)
    monkeypatch.setattr(torch.npu, "current_stream", Mock)
    monkeypatch.setattr(torch.npu, "stream", lambda _: nullcontext())
    monkeypatch.setattr(prefill_graph, "get_forward_context", lambda: Mock(attn_metadata={}, slot_mapping={}))
    monkeypatch.setattr(prefill_graph, "override_forward_context", lambda _: nullcontext())

    for length in (128, 160):
        positions = torch.arange(length)
        prefill_graph.PrefillGraph(runner, Mock(), torch.zeros(length, 4), positions, positions, {}, {}, thinker=True)

    pool_handle.assert_called_once_with()
    assert [call.kwargs for call in capture.call_args_list] == [{"pool": pool, "stream": warmup}] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deploy_name", "stage_overrides", "request_counts"),
    [
        ("minicpmo_4_5.yaml", {"1": {"enforce_eager": True}}, (36, 0)),
        ("minicpmo_4_5.yaml", {"0": {"enforce_eager": True}}, (0, 68)),
        ("minicpmo_4_5.yaml", {"0": {"enforce_eager": True}, "1": {"enforce_eager": True}}, (0, 0)),
        ("minicpmo_4_5_2gpu.yaml", {}, (36, 68)),
        (
            "minicpmo_4_5.yaml",
            {"0": {"additional_config": {"minicpmo_prefill_precapture": False}}},
            (0, 68),
        ),
        (
            "minicpmo_4_5.yaml",
            {"1": {"additional_config": {"minicpmo_prefill_precapture": False}}},
            (36, 0),
        ),
        ("minicpmo_4_5_turn.yaml", {"0": {"max_model_len": 128}}, (0, 68)),
        ("minicpmo_4_5_turn.yaml", {"0": {"max_model_len": 129}}, (2, 68)),
    ],
)
async def test_startup_prefill_honors_resolved_stage_settings(
    monkeypatch, tmp_path, deploy_name, stage_overrides, request_counts
):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    monkeypatch.setattr(StageConfigFactory, "try_infer_model_type", lambda **_: None)
    monkeypatch.setattr(StageConfigFactory, "get_hf_config", lambda **_: None)
    deploy_path = get_deploy_config_path(deploy_name)
    resolved = resolve_omni_config(
        "openbmb/MiniCPM-o-4_5",
        trust_remote_code=False,
        deploy_config_path=str(deploy_path),
        cli_overrides=None,
        stage_overrides=stage_overrides,
        strategy_config_path=None,
    )

    thinker_context = resolved.stage_by_id(0).scheduler_config.max_model_len or 40960

    async def generate(**kwargs):
        if kwargs["output_modalities"] == ["text"]:
            assert len(kwargs["prompt"]["prompt_token_ids"]) + kwargs["sampling_params"].max_tokens <= thinker_context
        else:
            assert isinstance(kwargs["prompt"], PreprocessedStagePrompt)
        yield None

    engine = SimpleNamespace(
        stage_configs=resolved.stage_configs,
        model_config=SimpleNamespace(
            architectures=["MiniCPMO45"],
            max_model_len=thinker_context,
            hf_config=SimpleNamespace(tts_config={"llm_dim": 4}),
        ),
        get_tokenizer=AsyncMock(return_value=Mock(encode=Mock(return_value=[1, 2, 3]))),
        default_sampling_params_list=[None, None, None],
        generate=Mock(side_effect=generate),
    )

    warmup = configure_startup_warmup(resolved.pipeline_config, resolved.stage_configs, lambda: str(tmp_path))
    if warmup is not None:
        await warmup.execute(engine)

    modalities = [call.kwargs["output_modalities"] for call in engine.generate.call_args_list]
    thinker_count, talker_count = request_counts
    assert modalities == [["text"]] * thinker_count + [["audio"]] * talker_count


@pytest.mark.asyncio
async def test_shared_prefill_startup_runs_once_and_waits_for_completion(tmp_path):
    entered = asyncio.Event()
    finish = asyncio.Event()
    calls = []

    paths = {0: tmp_path / "minicpmo-prefill-0"}

    async def warmup(engine, stage_paths):
        calls.append((engine, stage_paths))
        entered.set()
        await finish.wait()

    startup = StartupWarmup(paths, warmup)
    first = asyncio.create_task(startup.execute("first", shared_dir=str(tmp_path)))
    await asyncio.wait_for(entered.wait(), timeout=5)
    second = asyncio.create_task(startup.execute("second", shared_dir=str(tmp_path)))
    await asyncio.sleep(0)
    assert not second.done()
    finish.set()
    await asyncio.wait_for(asyncio.gather(first, second), timeout=5)
    assert calls == [("first", paths)]


@pytest.mark.parametrize("matches", [False, True])
def test_fused_decode_checks_shadow_before_commit(monkeypatch, matches):
    graph = Mock(spec=["layer_names", "kv", "bind", "run", "snapshot_kv", "restore_kv", "qualified"])
    graph.layer_names = ("layer",)
    graph.kv = [torch.zeros(2, 1)]
    graph.qualified = None
    graph.snapshot_kv.return_value = (torch.tensor([0]),)
    graph.run.return_value = (torch.ones(1), torch.ones(1))
    runner = Mock(spec=["model_config", "model", "vllm_config", "_run_kstep_frames"])
    runner.vllm_config = Mock(cache_config=Mock(block_size=128))
    runner.model_config = Mock(max_model_len=512)
    runner.model = Mock(spec=[])
    runner._run_kstep_frames.return_value = "reference"
    live = Mock(metadata={"layer": object()}, request_id="request")
    monkeypatch.setattr(talker_fused_decode, "prepare_step", lambda *args: live)
    monkeypatch.setattr(talker_fused_decode, "TalkerFusedGraph", lambda *args, **kwargs: graph)
    monkeypatch.setattr(talker_fused_decode, "summarize", lambda _: ([2], [False], False, 1))
    shadow_check = Mock(return_value=matches)
    monkeypatch.setattr(talker_fused_decode, "check_shadow", shadow_check)
    commit = Mock(return_value="optimized")
    monkeypatch.setattr(talker_fused_decode, "commit", commit)
    batch = Mock(spec=["num_reqs"], num_reqs=1)
    assert talker_fused_decode.run_fused_step(runner, None, {}, batch, None) == "reference"
    shadow_check.assert_called_once()
    commit.assert_not_called()
    assert talker_fused_decode.run_fused_step(runner, None, {}, batch, None) == (
        "optimized" if matches else "reference"
    )
    assert commit.call_count == int(matches)
    assert graph.run.call_count == (2 if matches else 1)


@pytest.mark.parametrize(
    ("rows", "wide_capacity", "mismatch"),
    [
        (2, 512, None),
        (12, 256, None),
        (16, 512, None),
        (12, 256, "hidden"),
        (16, 256, "kv"),
    ],
)
def test_compact_batch_checks_the_entire_kstep(monkeypatch, rows, wide_capacity, mismatch):
    monkeypatch.setattr(torch.npu, "Stream", lambda: None)
    monkeypatch.setattr(torch.npu, "graph_pool_handle", lambda: None)
    tokens = rows * 16
    wide = torch.arange(tokens * 2, dtype=torch.bfloat16).reshape(tokens, 2)
    kv = [torch.zeros(rows + 1, 3, dtype=torch.bfloat16) for _ in range(2)]
    metadata = Mock(
        seq_lens_device=torch.full((rows,), 32), block_tables=torch.zeros(rows, 4), slot_mapping=torch.arange(tokens)
    )
    runner = Mock(spec=["model_config", "model_state", "vllm_config"])
    runner.vllm_config = Mock(
        cache_config=Mock(block_size=128),
        additional_config={"minicpmo_talker_wide_graph_capacity": wide_capacity},
    )
    runner.model_config = Mock(max_model_len=512)
    runner.model_state = Mock(attn_metadata={"layer": metadata})
    runner.model_state._request_token_spans.return_value = [(i, i + 16) for i in range(0, tokens, 16)]
    batch = Mock(num_reqs=rows, has_prefill=False, seq_lens_np=np.full(rows, 32))
    inputs = {
        "model_intermediate_buffer": [{} for _ in range(rows)],
        "inputs_embeds": wide,
        "positions": torch.arange(tokens),
    }

    if rows == 12 and mismatch is None:
        batch.seq_lens_np.fill(wide_capacity + 1)
        assert talker_batched_decode.prepare(runner, None, inputs, batch, 16) is None
        batch.seq_lens_np.fill(32)

    class Graph:
        def __init__(self, *args, **kwargs):
            self.metadata = {"layer": metadata}
            self.slots = torch.arange(16 if rows > 8 else rows)
            self.kv = kv
            if rows > 8:
                assert args[-3:] == (16, wide_capacity, 256)

        def prepare_step(self, *args):
            pass

        def bind(self, first, embeds, positions, width, frame, active_rows):
            assert active_rows == rows
            self.frame = frame

        def replay(self):
            result = wide[self.frame : tokens : 16]
            if rows == 12:
                result = torch.cat((result, torch.zeros(4, 2, dtype=result.dtype)))
            if self.frame == 7 and mismatch == "kv":
                self.kv[-1][rows - 1].fill_(1)
            if self.frame == 7 and mismatch == "hidden":
                result = result + 2
            return result

    monkeypatch.setattr(talker_batched_decode, "CompactGraph", Graph)
    forward = talker_batched_decode.prepare(runner, None, inputs, batch, 16)
    assert forward is not None
    reference = Mock(return_value=wide)
    for frame in range(16):
        assert torch.equal(forward(frame, reference), wide[frame:tokens:16])
    assert reference.call_count == 16
    assert all(not cache.any() for cache in kv)
    if mismatch is None:
        assert len(runner._talker_compact_ready) == 1
        forward = talker_batched_decode.prepare(runner, None, inputs, batch, 16)
        assert torch.equal(forward(0, reference), wide[0:tokens:16])
        assert reference.call_count == 16
    else:
        assert not runner._talker_compact_ready and runner._talker_compact_rejected
