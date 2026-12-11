# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Waveform ownership across graph replays and asynchronous output copies."""

import weakref
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.moss_tts.modeling_moss_tts_codec import MossTTSCodecDecoder
from vllm_omni.model_executor.output_snapshot import PackedOutputSnapshot

pytestmark = [pytest.mark.core_model]


class CausalCodec(nn.Module):
    downsample_rate = 1

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(()))
        self.channels = channels
        self.config = SimpleNamespace(codebook_size=1024)

    def initialize_decoder_state_pool(self, capacity, scratch, *, chunk_frames=0, packed=False):
        self.state = torch.zeros(capacity + scratch, device=self.weight.device)

    def reset_decoder_state_slots(self, slots):
        self.state[slots] = 0

    def decode_streaming_batch(self, codes, lengths, slots, valid_rows):
        audio = codes.sum(0).float().cumsum(-1) + self.state[slots, None]
        self.state[slots] = audio[:, -1]
        channels = torch.arange(1, self.channels + 1, device=audio.device)
        return SimpleNamespace(audio=audio[:, None] * channels[None, :, None], audio_lengths=lengths)


class ReplayGraph:
    """A real CUDA graph with deliberately reused output storage."""

    batch_sizes = [1]

    def __init__(self, codec):
        self.codes = torch.ones((2, 1, 3), device="cuda", dtype=torch.long)
        self.slots = torch.zeros(1, device="cuda", dtype=torch.long)
        self.lengths = torch.full((1,), 3, device="cuda", dtype=torch.long)
        self.valid = torch.ones(1, device="cuda", dtype=torch.bool)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                codec.decode_streaming_batch(self.codes, self.lengths, self.slots, self.valid)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = codec.decode_streaming_batch(self.codes, self.lengths, self.slots, self.valid)
        codec.state.zero_()

    def decode(self, codes, slots, *, allow_frame_padding):
        if codes.shape[1:] != (1, 3):
            return None
        self.codes.copy_(codes)
        self.slots.copy_(slots)
        self.graph.replay()
        return self.output.audio, self.output.audio_lengths, 1


def make_decoder(*, gpu_stream_output=True, channels=2, device="cpu", model_type="moss_tts_local", streaming=True):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(n_vq=2, model_type=model_type),
            async_chunk=streaming,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
    )
    if not gpu_stream_output:
        config.model_config.stage_connector_config = {"extra": {"codec_gpu_stream_output": 0}}
    decoder = MossTTSCodecDecoder(vllm_config=config)
    decoder._codec = CausalCodec(channels).to(device)
    decoder._n_channels = channels
    decoder._stream_max_step_frames = 3
    return decoder


@pytest.mark.cpu
@pytest.mark.parametrize("codec_version", [1, 2])
@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_loading_codec_releases_encoder_and_preserves_decode(mocker, codec_version, device_type):
    from tests.model_executor.models.moss_tts.test_audio_tokenizer_v1_streaming import _make_codec
    from tests.model_executor.models.moss_tts.test_codec_ring_headroom import tiny_codec
    from vllm_omni.model_executor.models.moss_tts import modeling_moss_tts_codec as codec_module

    codec = _make_codec() if codec_version == 1 else tiny_codec()
    codes = torch.tensor([[[1, 2, 3]], [[3, 2, 1]]])
    expected = codec.batch_decode([codes[:, 0]], num_quantizers=2).audio
    encoder_ref = weakref.ref(codec.encoder)
    expected_parameters = {f"_codec.{name}" for name, _ in codec.named_parameters() if not name.startswith("encoder.")}
    decoder = make_decoder(streaming=False)
    decoder.vllm_config.device_config = SimpleNamespace(device=mocker.Mock(spec=torch.device, type=device_type))
    decoder.vllm_config.load_config = object()
    decoder.vllm_config.model_config.enforce_eager = True
    load_codec_mock = mocker.patch.object(codec_module, "load_codec", return_value=(codec.config, codec))
    empty_cache = mocker.patch.object(codec_module.current_omni_platform, "empty_cache", create=True)

    loaded = decoder.load_weights(iter(()))

    assert load_codec_mock.call_args.kwargs["load_encoder"] is False

    if device_type == "cpu":
        empty_cache.assert_not_called()
    else:
        empty_cache.assert_called_once_with()
    assert encoder_ref() is None
    assert loaded == expected_parameters
    assert codec.encoder is None
    actual = decoder._codec.batch_decode([codes[:, 0]], num_quantizers=2).audio
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _write_tiny_codec_checkpoint(tmp_path, codec_version):
    import copy

    from safetensors.torch import save_file

    from tests.model_executor.models.moss_tts.test_codec_ring_headroom import tiny_codec
    from vllm_omni.model_executor.models.moss_tts.audio_tokenizer import (
        MossAudioTokenizerConfig as V1Config,
    )
    from vllm_omni.model_executor.models.moss_tts.audio_tokenizer import (
        MossAudioTokenizerModel as V1Model,
    )
    from vllm_omni.model_executor.models.moss_tts.audio_tokenizer_v2 import (
        MossAudioTokenizerModel as V2Model,
    )

    torch.manual_seed(0)
    cfg = copy.deepcopy(tiny_codec().config)
    if codec_version == 1:
        cfg = V1Config(**{**cfg.to_dict(), "number_channels": 1})
        model = V1Model(cfg).eval()
    else:
        cfg.number_channels = 2
        model = V2Model(cfg).eval()
    tensors = {k: torch.randn_like(v) * 0.25 for k, v in model.named_parameters()}
    cfg.save_pretrained(tmp_path)
    save_file(tensors, tmp_path / "model.safetensors")
    return tensors


@pytest.mark.cpu
@pytest.mark.parametrize("codec_version", [1, 2])
def test_load_codec_without_encoder_preserves_decode_and_guards_encode(tmp_path, codec_version):
    from vllm.config import LoadConfig

    from vllm_omni.model_executor.models.moss_tts.modeling_moss_tts_codec import load_codec

    _write_tiny_codec_checkpoint(tmp_path, codec_version)

    _, full = load_codec(str(tmp_path), device=torch.device("cpu"), load_config=LoadConfig(), num_quantizers=2)
    _, dec = load_codec(
        str(tmp_path), device=torch.device("cpu"), load_config=LoadConfig(), num_quantizers=2, load_encoder=False
    )

    assert full.encoder is not None and dec.encoder is None
    full_names = {n for n, _ in full.named_parameters()}
    assert any(n.startswith("encoder.") for n in full_names)
    assert {n for n, _ in dec.named_parameters()} == {n for n in full_names if not n.startswith("encoder.")}

    with pytest.raises(RuntimeError, match="encoder is not loaded"):
        dec.batch_encode([torch.zeros(1, 16)]) if codec_version == 1 else dec._encode_frame(torch.zeros(1, 2, 16))
    if codec_version == 2:
        with pytest.raises(RuntimeError, match="encoder is not loaded"):
            dec.encode(
                torch.zeros(1, 2, dec.downsample_rate * 2),
                chunk_duration=dec.downsample_rate / dec.sampling_rate,
            )

    codes = torch.tensor([[1, 3, 5, 7, 2, 4], [6, 4, 2, 0, 7, 1]], dtype=torch.long)
    torch.testing.assert_close(
        dec.batch_decode([codes], num_quantizers=2).audio,
        full.batch_decode([codes], num_quantizers=2).audio,
        rtol=0,
        atol=0,
    )
    full.initialize_decoder_state_pool(1, 0)
    dec.initialize_decoder_state_pool(1, 0)
    slot, valid = torch.tensor([0]), torch.tensor([True])
    for chunk in (codes[:, :3], codes[:, 3:]):
        lengths = torch.tensor([chunk.shape[1]])
        torch.testing.assert_close(
            dec.decode_streaming_batch(chunk.unsqueeze(1), lengths, slot, valid).audio,
            full.decode_streaming_batch(chunk.unsqueeze(1), lengths, slot, valid).audio,
            rtol=0,
            atol=0,
        )


@pytest.mark.cpu
@pytest.mark.parametrize("codec_version", [1, 2])
@pytest.mark.parametrize("mode", ["missing", "unexpected", "shape"])
def test_load_codec_without_encoder_keeps_strict_weight_validation(tmp_path, codec_version, mode):
    from safetensors.torch import save_file
    from vllm.config import LoadConfig

    from vllm_omni.model_executor.models.moss_tts.modeling_moss_tts_codec import load_codec

    tensors = _write_tiny_codec_checkpoint(tmp_path, codec_version)
    bad_key = next(k for k in tensors if k.startswith("decoder."))
    if mode == "missing":
        mutated = {k: v for k, v in tensors.items() if k != bad_key}
    elif mode == "unexpected":
        mutated = {**tensors, "rogue.weight": torch.zeros(1)}
    else:
        mutated = {**tensors, bad_key: torch.zeros(1)}
    save_file(mutated, tmp_path / "model.safetensors")

    with pytest.raises(RuntimeError):
        load_codec(
            str(tmp_path),
            device=torch.device("cpu"),
            load_config=LoadConfig(),
            num_quantizers=2,
            load_encoder=False,
        )


@pytest.mark.cpu
@pytest.mark.parametrize("ramp,frames", [(None, [1, 15]), ([1, 4, 8, 15], [1, 4, 8, 15]), ([1, 4, 4, 15], [1, 4, 15])])
def test_ramp_chunks_are_captured_at_exact_frame_counts(ramp, frames):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(n_vq=2, model_type="moss_tts_local"),
            async_chunk=True,
            stage_connector_config={
                "extra": {
                    "initial_codec_chunk_frames": 1,
                    "codec_chunk_frames": 15,
                    "codec_chunk_ramp": ramp,
                }
            },
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
    )
    decoder = MossTTSCodecDecoder(vllm_config=config)
    assert decoder._streaming_graph_frame_sizes == frames
    assert decoder._stream_max_step_frames == 15


@pytest.mark.cpu
@pytest.mark.parametrize(
    "gpu_stream_output,streaming,model_type",
    [
        (False, True, "moss_tts_local"),
        (True, False, "moss_tts_local"),
        (True, True, "moss_tts_realtime"),
        (True, True, "moss_tts_local"),
    ],
)
def test_gpu_output_requires_local_streaming_and_cuda(gpu_stream_output, streaming, model_type):
    decoder = make_decoder(gpu_stream_output=gpu_stream_output, streaming=streaming, model_type=model_type)
    assert decoder._gpu_stream_output == (gpu_stream_output and streaming and model_type == "moss_tts_local")
    assert decoder._stream_ring_headroom == (model_type == "moss_tts_local")
    session = decoder._ensure_stream_session()
    slot = session.acquire()
    assert session.step({slot: torch.ones(2, 3)})[slot].device.type == "cpu"


@pytest.mark.cpu
def test_whole_sequence_v2_does_not_use_v1_graph_api(mocker):
    from tests.model_executor.models.moss_tts.test_codec_ring_headroom import tiny_codec

    decoder = make_decoder(streaming=False)
    decoder.vllm_config.model_config.enforce_eager = False
    decoder._codec = tiny_codec()
    legacy_graph = mocker.patch.object(decoder, "_enable_non_streaming_decoder_cudagraph")
    decoder._configure_decoder_cudagraph(torch.device("cpu"))
    legacy_graph.assert_not_called()


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("gpu_stream_output", [False, True])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("graph", [False, True])
@torch.no_grad()
def test_replays_terminal_tails_and_slot_reuse_preserve_pending_waveforms(gpu_stream_output, channels, graph):
    from vllm_omni.outputs import OmniModelRunnerOutput
    from vllm_omni.worker_v2.omni_generation_model_runner import (
        OmniGenerationAsyncOutput,
        OmniGenerationModelRunner,
        _contains_cuda_tensor,
    )

    decoder = make_decoder(gpu_stream_output=gpu_stream_output, channels=channels, device="cuda")
    # Real Local-v1.5 weights replace the class's 24 kHz default at load time.
    decoder._sr_tensor = torch.tensor(48_000, dtype=torch.int32)
    session = decoder._ensure_stream_session()
    if graph:
        session._cudagraph_wrapper = ReplayGraph(decoder._codec)
    copy_stream = torch.cuda.Stream()
    pending = []
    # Do not materialize any output until later forwards have replayed the
    # graph, reset terminal/cancelled state, and reused those state slots.
    for round_index in range(4):
        value = round_index + 1
        codes = torch.cat(
            [
                torch.full((14,), value, device="cuda", dtype=torch.long),
                torch.full((6,), value + 10, device="cuda", dtype=torch.long),
            ]
        )
        info = [{"request_id": rid, "meta": {"finished": rid == "tail"}} for rid in ["tail", "empty", "live"]]
        output = decoder.forward(codes, runtime_additional_information=info, seq_token_counts=[14, 0, 6])
        # The runner may overwrite its input buffer before codec completion.
        codes.fill_(-100)
        payload = output.multimodal_outputs
        assert _contains_cuda_tensor(payload) == gpu_stream_output
        assert isinstance(payload, PackedOutputSnapshot) == gpu_stream_output
        if gpu_stream_output:
            # Exactly one waveform slab, regardless of request/chunk count.
            assert sum(slab.is_cuda for _, slab in payload._groups) == 1
            result = OmniModelRunnerOutput(
                req_ids=["tail", "empty", "live"],
                sampled_token_ids=[[], [], []],
            )
            pending.append(
                OmniGenerationAsyncOutput(
                    model_runner_output=result,
                    multimodal_outputs=payload,
                    num_reqs=3,
                    main_stream=torch.cuda.current_stream(),
                    copy_stream=copy_stream,
                )
            )
        else:
            pending.append(OmniGenerationModelRunner._build_pooler_output(output, 3))
        decoder.on_requests_finished(["live"])
        assert decoder._stream_req_slots == {}
        assert not session._leased_slots

    for round_index, item in enumerate(pending):
        rows = item.get_output().multimodal_outputs if gpu_stream_output else item
        for index, (frames, value) in enumerate([(7, round_index + 1), (0, 0), (3, round_index + 11)]):
            expected = 2 * value * torch.arange(1, frames + 1, dtype=torch.float32)
            if channels > 1:
                expected = expected[None] * torch.arange(1, channels + 1)[:, None]
            torch.testing.assert_close(rows[index]["model_outputs"], expected, rtol=0, atol=0)
            assert rows[index]["sr"].item() == 48_000


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@torch.no_grad()
def test_owned_input_copy_clamps_entire_ragged_batch():
    from vllm_omni.worker_v2.omni_ar_model_runner import _async_copy_mm

    decoder = make_decoder(device="cuda", channels=2)
    codes = torch.tensor([-1, 1024, 1, -10, 2, 1025, 5000, -2], device="cuda")
    output = decoder.forward(
        codes,
        runtime_additional_information=[{"request_id": name} for name in ("a", "empty", "b")],
        seq_token_counts=[6, 0, 2],
    )
    codes.fill_(-100)
    cpu = _async_copy_mm(output.multimodal_outputs, 0, pin_memory=True)
    torch.accelerator.synchronize()
    expected = torch.tensor([[0.0, 1025.0, 2049.0], [0.0, 2050.0, 4098.0]])
    torch.testing.assert_close(cpu["model_outputs"][0], expected, rtol=0, atol=0)
    assert cpu["model_outputs"][1].numel() == 0
    torch.testing.assert_close(cpu["model_outputs"][2], torch.tensor([[1023.0], [2046.0]]), rtol=0, atol=0)
    decoder.on_requests_finished(["a", "b"])


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@torch.no_grad()
def test_pinned_metadata_reuse_waits_for_dma_and_preserves_mixed_terminals():
    decoder = make_decoder(device="cuda")
    session = decoder._ensure_stream_session()
    # Force reuse every call, with an outstanding transfer on the first call.
    # This delay tests host-buffer ownership, never performance or overlap.
    session._metadata_ring = session._metadata_ring[:1]
    slots = [session.acquire() for _ in range(3)]
    pending = []
    for step in range(8):
        order = slots[step % 3 :] + slots[: step % 3]
        terminal = {order[1]}
        torch.cuda._sleep(2_000_000)
        ids, tails = session._stage_slot_ids(order, terminal)
        pending.append((ids.clone(), tails.clone(), order, list(terminal)))
    session.close()
    for ids, tails, expected_ids, expected_tails in pending:
        assert ids.cpu().tolist() == expected_ids
        assert tails.cpu().tolist() == expected_tails


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@torch.no_grad()
def test_mixed_terminal_reset_does_not_reset_live_slot():
    decoder = make_decoder(device="cuda", channels=1)
    session = decoder._ensure_stream_session()
    first, second = session.acquire(), session.acquire()
    codes = torch.ones(2, 3, device="cuda")
    initial = session.step({first: codes, second: 2 * codes}, terminal_slots={first})
    following = session.step({second: codes, first: codes})
    torch.testing.assert_close(initial[first].cpu(), torch.tensor([[2.0, 4.0, 6.0]]), rtol=0, atol=0)
    torch.testing.assert_close(following[first].cpu(), torch.tensor([[2.0, 4.0, 6.0]]), rtol=0, atol=0)
    torch.testing.assert_close(following[second].cpu(), torch.tensor([[14.0, 16.0, 18.0]]), rtol=0, atol=0)
    session.close()


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("explicit_copy_stream", [False, True])
@torch.no_grad()
def test_output_copy_waits_for_private_codec_stream(explicit_copy_stream):
    from vllm_omni.worker_v2.omni_ar_model_runner import _async_copy_mm

    decoder = make_decoder(device="cuda", channels=1)
    decoder._codec_stream = torch.cuda.Stream()
    with torch.cuda.stream(decoder._codec_stream):
        torch.cuda._sleep(20_000_000)
    codes = torch.ones(6, device="cuda", dtype=torch.long)
    output = decoder.forward(
        codes,
        runtime_additional_information=[{"request_id": "live"}],
        seq_token_counts=[6],
    )
    codes.fill_(-100)
    payload = output.multimodal_outputs
    assert isinstance(payload, PackedOutputSnapshot)
    assert payload.producer_event is not None
    # No explicit consumer wait here: the shared copier must honor readiness.
    copy_stream = torch.cuda.Stream()
    with torch.cuda.stream(copy_stream):
        cpu = _async_copy_mm(payload, 0, copy_stream=copy_stream if explicit_copy_stream else None, pin_memory=True)
    decoder.on_requests_finished(["live"])
    copy_stream.synchronize()
    torch.testing.assert_close(cpu["model_outputs"][0], torch.tensor([2.0, 4.0, 6.0]), rtol=0, atol=0)


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("channels", [1, 2])
@torch.no_grad()
def test_short_terminal_row_crops_each_channel_into_output_slab(channels):
    decoder = make_decoder(device="cuda", channels=channels)
    session = decoder._ensure_stream_session()
    short, live = session.acquire(), session.acquire()
    codes = {short: torch.ones(2, 2, device="cuda"), live: 3 * torch.ones(2, 5, device="cuda")}
    slab = torch.empty(channels * 7, device="cuda")
    buffers = {
        short: slab[: channels * 2].view(channels, 2),
        live: slab[channels * 2 :].view(channels, 5),
    }
    result = session.step(codes, terminal_slots={short}, output_buffers=buffers)
    for slot, frames, value in [(short, 2, 1), (live, 5, 3)]:
        expected = 2 * value * torch.arange(1, frames + 1, dtype=torch.float32)[None]
        expected = expected * torch.arange(1, channels + 1)[:, None]
        assert result[slot].data_ptr() == buffers[slot].data_ptr()
        torch.testing.assert_close(result[slot].cpu(), expected, rtol=0, atol=0)
    session.close()


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("layout", ["adjacent", "strided", "gapped"])
@torch.no_grad()
def test_batched_output_copy_preserves_rows_and_slab_ownership(channels, layout):
    decoder = make_decoder(device="cuda", channels=channels)
    session = decoder._ensure_stream_session()
    slots = [session.acquire() for _ in range(4)]
    slab = torch.full((6 if layout == "gapped" else 4, channels, 6), -1.0, device="cuda")
    if layout == "gapped":
        buffers = {slot: slab[row] for row, slot in zip([0, 1, 3, 4], slots, strict=True)}
        frames = 6
    elif layout == "adjacent":
        buffers = {slot: slab.reshape(4, channels * 6)[row].view(channels, 6) for row, slot in enumerate(slots)}
        frames = 6
    else:
        # Interleaved with other requests' output: the short views must not
        # overwrite the untouched part of another row/channel.
        buffers = {slot: slab[row, :, :3] for row, slot in enumerate(slots)}
        frames = 3
    codes = {slot: torch.full((2, frames), row + 1, device="cuda") for row, slot in enumerate(slots)}
    result = session.step(codes, output_buffers=buffers)
    for row, slot in enumerate(slots):
        expected = 2 * (row + 1) * torch.arange(1, frames + 1, dtype=torch.float32)[None]
        expected = expected * torch.arange(1, channels + 1)[:, None]
        assert result[slot].data_ptr() == buffers[slot].data_ptr()
        torch.testing.assert_close(result[slot].cpu(), expected, rtol=0, atol=0)
    if layout == "strided":
        assert torch.all(slab[:, :, 3:] == -1)
    elif layout == "gapped":
        assert torch.all(slab[[2, 5]] == -1)
    session.close()
