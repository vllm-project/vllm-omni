# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE, _VideoVAEPartProxy

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _stub_pipeline(monkeypatch, events, *, patch_release=True):
    class Stager:
        def __init__(self, name):
            self.name = name
            self.active = False

        def load(self):
            events.append(("load", self.name))
            self.active = True

        def offload(self):
            events.append(("offload", self.name))
            self.active = False

    class Audio(torch.nn.Module):
        def load_to_device(self):
            events.append(("load", "audio"))

        def offload_to_cpu(self):
            events.append(("offload", "audio"))

        def decode_latent(self, latent):
            return torch.zeros(1, 1, 8)

    class Session:
        def __init__(self, **kwargs):
            pass

        def start(self, **kwargs):
            pass

        def abort(self):
            events.append(("abort", "session"))

    vae = object.__new__(MiniMaxH3VideoVAE)
    torch.nn.Module.__init__(vae)
    vae._encoder_stager = Stager("encoder")
    vae._decoder_stager = Stager("decoder")
    vae._stager = None
    vae.decoder_component = _VideoVAEPartProxy(vae, "decoder")
    monkeypatch.setattr(MiniMaxH3VideoVAE, "is_distributed_enabled", lambda self: False)

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.video_vae = vae
    pipeline.audio_vae = Audio()
    pipeline.device = torch.device("cpu")
    pipeline.od_config = OmniDiffusionConfig(enable_distributed_layerwise_offload=True)
    if patch_release:
        monkeypatch.setattr(MiniMaxH3Pipeline, "_release_stage_cache", lambda self: events.append(("release", "stage")))
    return pipeline, vae, Session


@pytest.mark.parametrize("fail_decode", [False, True])
def test_streaming_decode_stages_only_decoder(monkeypatch, fail_decode):
    events = []
    pipeline, vae, Session = _stub_pipeline(monkeypatch, events)
    assert pipeline._uses_manual_component_offload(vae)

    def decode(video_vae, latent, **kwargs):
        assert video_vae is vae
        assert vae._decoder_stager.active
        if fail_decode:
            raise RuntimeError("decode failed")
        return [b"mp4"]

    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.ChunkedVideoMP4Session", Session)
    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.decode_to_mp4", decode)
    if fail_decode:
        with pytest.raises(RuntimeError, match="decode failed"):
            pipeline.decode_to_mp4(torch.zeros(1), torch.zeros(1), height=2, width=2)
        assert ("abort", "session") in events
    else:
        assert pipeline.decode_to_mp4(torch.zeros(1), torch.zeros(1), height=2, width=2) == b"mp4"
    assert ("load", "decoder") in events
    assert ("offload", "decoder") in events
    assert not vae._decoder_stager.active
    assert ("load", "encoder") not in events
    assert ("offload", "encoder") not in events


class _FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.mark.parametrize("writer_s", [0.0, 7.0])
def test_streaming_decode_profiles_the_video_vae_decode(monkeypatch, writer_s):
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_decoder import MiniMaxH3DecoderPipeline
    from vllm_omni.metrics.utils import extract_diffusion_vae_decode_ms

    events = []
    pipeline, vae, Session = _stub_pipeline(monkeypatch, events)
    clock = _FakeClock()

    class WriterSession(Session):
        # Only the MP4 writer's time varies between the parametrized cases.
        def push(self, chunk):
            clock.now += writer_s

        def finish(self):
            clock.now += writer_s
            return [b"mp4"]

        @property
        def frame_counts(self):
            return [2]

    def decode(video_vae, latent, *, session, frame_counts=None):
        assert video_vae is vae
        for _ in range(2):
            clock.now += 1.0  # VAE decode of one chunk
            session.push(torch.zeros(1, 3, 1, 2, 2))
        videos = session.finish()
        if frame_counts is not None:
            frame_counts.extend(session.frame_counts)
        events.append(("decoded", "chunks"))
        return videos

    monkeypatch.setattr(pipeline_module.time, "perf_counter", clock)
    monkeypatch.setattr(pipeline_module, "_sync_if_useful", lambda: None)
    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.ChunkedVideoMP4Session", WriterSession)
    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.decode_to_mp4", decode)
    monkeypatch.setattr("vllm_omni.diffusion.profiler.diffusion_pipeline_profiler._sync_if_useful", lambda: None)
    pipeline.setup_diffusion_pipeline_profiler(
        profiler_targets=["_decode_video_to_mp4", "video_vae.decode_latent", "audio_vae.decode_latent"],
        enable_diffusion_pipeline_profiler=True,
    )

    frame_counts = []
    assert (
        pipeline.decode_to_mp4(torch.zeros(1), torch.zeros(1), height=2, width=2, frame_counts=frame_counts) == b"mp4"
    )
    assert ("decoded", "chunks") in events
    assert frame_counts == [2]
    durations = pipeline.stage_durations
    # The combined span keeps the writer time under its own name ...
    assert durations["MiniMaxH3Pipeline._decode_video_to_mp4"] == pytest.approx(2.0 + 3 * writer_s)
    # ... while the VAE-only part, and so the VAE metric, does not move with it.
    assert durations["MiniMaxH3Pipeline.video_vae.decode_chunks"] == pytest.approx(2.0)
    assert "MiniMaxH3Pipeline.audio_vae.decode_latent" in durations
    assert "MiniMaxH3Pipeline.video_vae.decode_latent" not in durations
    assert extract_diffusion_vae_decode_ms(SimpleNamespace(stage_durations=durations)) == pytest.approx(2000.0)
    assert "_decode_video_to_mp4" in MiniMaxH3DecoderPipeline._PROFILER_TARGETS
    assert MiniMaxH3DecoderPipeline._decode_video_to_mp4 is MiniMaxH3Pipeline._decode_video_to_mp4


def test_streaming_decode_without_profiler_passes_the_session_through(monkeypatch):
    events = []
    pipeline, _vae, Session = _stub_pipeline(monkeypatch, events)
    sessions = []

    def decode(video_vae, latent, *, session, frame_counts=None):
        sessions.append(session)
        return [b"mp4"]

    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.ChunkedVideoMP4Session", Session)
    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.decode_to_mp4", decode)
    pipeline.setup_diffusion_pipeline_profiler(enable_diffusion_pipeline_profiler=False)

    assert pipeline.decode_to_mp4(torch.zeros(1), torch.zeros(1), height=2, width=2) == b"mp4"
    assert len(sessions) == 1 and type(sessions[0]) is Session


@pytest.mark.parametrize("fail_decode", [False, True])
def test_streaming_decode_releases_stage_cache_after_the_chunks(monkeypatch, fail_decode):
    events = []
    pipeline, _vae, Session = _stub_pipeline(monkeypatch, events)

    def decode(video_vae, latent, **kwargs):
        events.append(("decoded", "chunks"))
        if fail_decode:
            raise RuntimeError("decode failed")
        return [b"mp4"]

    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.ChunkedVideoMP4Session", Session)
    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.decode_to_mp4", decode)

    if fail_decode:
        with pytest.raises(RuntimeError, match="decode failed"):
            pipeline.decode_to_mp4(torch.zeros(1), torch.zeros(1), height=2, width=2)
    else:
        assert pipeline.decode_to_mp4(torch.zeros(1), torch.zeros(1), height=2, width=2) == b"mp4"
    order = [name for name, _ in events]
    assert order.count("release") == 1
    assert order.index("decoded") < order.index("release")
    if fail_decode:
        assert order.index("abort") < order.index("release")


def test_release_failure_does_not_mask_the_decode_error(monkeypatch):
    events = []
    pipeline, _vae, Session = _stub_pipeline(monkeypatch, events, patch_release=False)

    def decode(video_vae, latent, **kwargs):
        raise RuntimeError("decode failed")

    def fail_empty_cache():
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(pipeline_module.current_omni_platform, "empty_cache", fail_empty_cache)
    monkeypatch.setattr(
        pipeline_module.logger,
        "exception",
        lambda message, *args, **kwargs: events.append(("log", message)),
    )
    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.ChunkedVideoMP4Session", Session)
    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.decode_to_mp4", decode)

    with pytest.raises(RuntimeError, match="decode failed") as error:
        pipeline.decode_to_mp4(torch.zeros(1), torch.zeros(1), height=2, width=2)
    assert error.value.__context__ is None
    assert [name for name, _ in events].count("abort") == 1
    assert any(name == "log" and "stage cache" in message for name, message in events)


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt])
def test_stage_release_failure_reaches_the_caller_when_decode_succeeds(monkeypatch, exc_type):
    events = []
    pipeline, _vae, Session = _stub_pipeline(monkeypatch, events, patch_release=False)

    def decode(video_vae, latent, **kwargs):
        return [b"mp4"]

    def fail_empty_cache():
        raise exc_type("cleanup failed")

    monkeypatch.setattr(pipeline_module.current_omni_platform, "empty_cache", fail_empty_cache)
    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.ChunkedVideoMP4Session", Session)
    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.decode_to_mp4", decode)

    with pytest.raises(exc_type, match="cleanup failed"):
        pipeline.decode_to_mp4(torch.zeros(1), torch.zeros(1), height=2, width=2)
