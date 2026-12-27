# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

from benchmarks.minicpmo_5_5.bench_stage_cudagraph import DEPLOY, compare, profile
from benchmarks.minicpmo_5_5.draft import DraftModel
from tests.helpers.mark import hardware_test

pytestmark = pytest.mark.core_model


@pytest.mark.cpu
@pytest.mark.parametrize("mode", ["FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE", "PIECEWISE"])
def test_thinker_rejects_graphs_that_skip_canvas(mode):
    pytest.importorskip("vllm.model_executor.models.minicpmo5_5")
    from vllm.config import CUDAGraphMode

    from vllm_omni.model_executor.models.minicpmo_5_5.thinker import MiniCPMO55OmniForConditionalGeneration

    compilation = SimpleNamespace(cudagraph_mode=CUDAGraphMode[mode], use_breakable_cudagraph=mode == "PIECEWISE")
    with pytest.raises(ValueError, match="Canvas"):
        MiniCPMO55OmniForConditionalGeneration(
            vllm_config=SimpleNamespace(model_config=None, compilation_config=compilation)
        )


@pytest.mark.cpu
@pytest.mark.parametrize("stage", range(3))
def test_one_stage_at_a_time(tmp_path, stage):
    pytest.importorskip("vllm")
    from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
    from vllm_omni.model_executor.models.minicpmo_5_5.pipeline import MINICPMO_5_5_AUDIO_PIPELINE

    def resolve(graph):
        path = tmp_path / "sweep.yaml"
        path.write_text(yaml.safe_dump(profile(stage, graph)))
        stages = merge_pipeline_deploy(MINICPMO_5_5_AUDIO_PIPELINE, load_deploy_config(path))
        return [s.yaml_engine_args for s in stages]

    eager = resolve(False)
    assert all(s["enforce_eager"] for s in eager)
    eager[stage]["enforce_eager"] = False
    assert resolve(True) == eager
    assert eager[0]["compilation_config"]["cudagraph_mode"] == "PIECEWISE"
    assert eager[2]["compilation_config"]["cudagraph_mode"] == "NONE"
    if stage == 1:
        assert eager[1]["speculative_config"]["num_speculative_tokens"] == 24
        assert eager[1]["hf_overrides"]["duplex_talker_nonterminal_graph"]
        assert eager[1]["hf_overrides"]["text_config"]["rope_parameters"]["mrope_section"] is None
    else:
        assert not eager[1].get("speculative_config")


@pytest.mark.cpu
@pytest.mark.parametrize("name", ["minicpmo_5_5.yaml", "minicpmo_5_5_audio.yaml"])
def test_eager_defaults(name):
    stages = yaml.safe_load((DEPLOY / name).read_text())["stages"]
    assert all(stage["enforce_eager"] for stage in stages)
    assert stages[0]["env"]["VLLM_USE_BREAKABLE_CUDAGRAPH"] == "0"
    assert stages[0]["compilation_config"]["cudagraph_mode"] == "PIECEWISE"


def _check_draft(stage, device):
    baseline = DraftModel(stage, False, device).run()
    model = DraftModel(stage, True, device)
    for _ in range(2):
        result = model.run()
        metrics = compare(result, baseline)
        assert metrics["canvas_positions_match"] and metrics["tool_calls_match"] and metrics["codec_tokens_match"]
        assert metrics["audio_length_match"] and metrics["audio_samples"] == 57 * 960
        assert metrics["last_chunk_samples"] == 7 * 960
        assert metrics["audio_max_abs_diff"] <= 1e-5
        assert metrics["audio_last_chunk_max_abs_diff"] <= 1e-5
        positions, calls, audio, tail, codes = result
        assert [unit[0][0] for unit in positions] == [0, 15, 32]
        assert all(spoken[0] == 1 and private[1] == 10 and private[-2] == 11 for spoken, private in calls)
        assert len(codes) == 57
        torch.testing.assert_close(audio[-1], baseline[2][-1], atol=1e-5, rtol=0)
    assert model.counter.graph_replays == (2 * [3, 3, 20][stage] if device == "cuda" else 0)
    assert model.counter.eager_fallbacks == 2 * ([0, 0, 10] if device == "cuda" else [3, 3, 30])[stage]


@pytest.mark.cpu
@pytest.mark.parametrize("stage", range(3))
def test_cpu_never_reports_replay(stage):
    _check_draft(stage, "cpu")


@hardware_test(res={"cuda": "H100"})
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("stage", range(3))
def test_cuda_replay(stage):
    _check_draft(stage, "cuda")


@pytest.mark.cpu
def test_vocoder_precision_cache_and_flush(monkeypatch, tmp_path):
    pytest.importorskip("vllm")
    from vllm_omni.model_executor.models.minicpmo_5_5.code2wav import CausalVocoder

    def decoder(path, *, float16, n_timesteps):
        assert float16 and n_timesteps == 10
        solver = SimpleNamespace(
            estimator=SimpleNamespace(blocks_forward_chunk=None),
            cnn_cache_buffer=torch.ones(10, 2),
            att_cache_buffer=torch.ones(10, 4),
        )
        return SimpleNamespace(
            flow=SimpleNamespace(decoder=solver, pre_lookahead_len=3), prefix_wave_notch=None, n_timesteps=10
        )

    monkeypatch.setitem(sys.modules, "stepaudio2", SimpleNamespace(Token2wav=decoder))
    vocoder = CausalVocoder(tmp_path, silence_prefix=False, enforce_eager=False, float16=True)
    backend = vocoder.decoder
    solver = backend.flow.decoder
    assert solver.estimator.blocks_forward_chunk is vocoder.flow_graph
    flags = []

    def stream(codes, *, last_chunk, return_waveform):
        flags.append((len(codes), last_chunk, vocoder.flow_graph.canonical_chunk))
        return torch.tensor(codes if last_chunk else codes[:-3])

    backend.stream = stream
    pending = list(range(57))
    wave = vocoder._render(backend, pending, flushed=False, final=True)
    assert flags == [(28, False, True), (28, False, True), (7, True, False)]
    assert not pending and wave.tolist() == list(range(57))
    cnn = solver.cnn_cache_buffer
    backend.stream_cache = {"estimator_cnn_cache": cnn, "estimator_att_cache": solver.att_cache_buffer[:, :2]}
    vocoder._isolate_flow_cache(backend)
    solver.cnn_cache_buffer.zero_()
    solver.att_cache_buffer.zero_()
    assert backend.stream_cache["estimator_cnn_cache"] is cnn
    assert all(v.eq(1).all() for v in backend.stream_cache.values())


@pytest.mark.cpu
def test_compiled_thinker_consumes_new_slices_without_recompile():
    pytest.importorskip("vllm.model_executor.models.minicpmo5_5")
    from vllm_omni.model_executor.models.minicpmo_5_5.thinker import MiniCPMO55OmniForConditionalGeneration

    compiled = []

    def backend(graph, example_inputs):
        compiled.append(graph)
        return graph.forward

    def language(*, positions, **kwargs):
        return positions * 2

    model = SimpleNamespace(thinker=torch.compile(language, backend=backend, fullgraph=True))
    positions = torch.full((3, 4), -1)
    for start in (0, 15, 32):
        block = torch.arange(9).reshape(3, 3) + start
        buffer = {"canvas_positions": block}
        out = MiniCPMO55OmniForConditionalGeneration.forward(
            model, None, positions, model_intermediate_buffer=[buffer], seq_token_counts=[3]
        )
        assert not buffer and torch.equal(out[:, :3], block * 2)
        assert out[:, 3].eq(-2).all()
    assert len(compiled) == 1


@pytest.mark.cpu
def test_checkpoint_probe_counts_only_completed_replays(monkeypatch):
    from vllm.compilation.cuda_graph import CUDAGraphWrapper

    from benchmarks.minicpmo_5_5.checkpoint import StageProbe

    graph = SimpleNamespace(replay=lambda: None)
    encoder = SimpleNamespace(replay=lambda: None)
    wrapper = SimpleNamespace(concrete_cudagraph_entries={1: SimpleNamespace(cudagraph=graph)})
    monkeypatch.setattr(CUDAGraphWrapper, "_all_instances", [wrapper])

    class Model(torch.nn.Module):
        thinker = SimpleNamespace(_duplex_audio_cuda_graph_encoder=SimpleNamespace(_graphs={1: (encoder, None)}))

        def forward(self, positions, seq_token_counts):
            if seq_token_counts == [2]:
                encoder.replay()
                graph.replay()
                graph.replay()

    model = Model()
    probe = StageProbe()
    probe.model_runner = SimpleNamespace(model=model, model_config=SimpleNamespace(enforce_eager=False))
    probe.start_stage_probe(0)
    positions = torch.arange(3).expand(3, -1).clone()
    model(positions=positions, seq_token_counts=[2])
    positions.add_(3)
    model(positions=positions, seq_token_counts=[1])
    counts, trace, encoder_replays = probe.read_stage_probe()
    assert counts == [2, 1] and encoder_replays == 1
    assert trace == [[[0, 1]] * 3, [[3]] * 3]


@pytest.mark.cpu
@pytest.mark.asyncio
async def test_checkpoint_turn_subscribes_before_append_and_waits_for_speech(monkeypatch):
    from benchmarks.minicpmo_5_5.checkpoint import _turn
    from vllm_omni.clients import inline_duplex

    class Client(inline_duplex.InlineDuplexClient):
        async def _open(self):
            pass

        async def _send_command(self, payload):
            if payload["type"] == "session.update":
                await self._dispatch(dict(type="session.created", session={}))
            elif payload["type"] == "session.close":
                await self._dispatch(dict(type="session.closed"))
            elif payload["type"] == "input_audio_buffer.append":
                first = payload["audio_end_ms"] == 1000
                await self._dispatch(dict(type="response.output_audio.delta", response_id="speech", delta="AgA="))
                await self._dispatch(
                    dict(type="response.done", response=dict(id="tool" if first else "speech", status="completed"))
                )
                await self._dispatch(dict(type="input_audio_buffer.processed", units=[dict(decision="speak")]))

    monkeypatch.setattr(inline_duplex, "InlineDuplexClient", Client)
    durations, calls, pcm, tail = await asyncio.wait_for(_turn(None, "test", ["AQID"]), 2)
    assert len(durations) == 2 and not calls and tail == 1
    assert pcm.tolist() == [2 / 32768] * 2
