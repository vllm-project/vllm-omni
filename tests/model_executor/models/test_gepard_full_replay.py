# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""GPU coverage for the talker under a real FULL CUDA graph replay.

``test_gepard_wiring.py`` drives the runner's step sequence eagerly. This one
does what Model Runner V2 does for real: capture ``forward`` as a FULL CUDA
graph over static input buffers, replay it once per decode step with refreshed
inputs, and run the per-request ``postprocess`` hook after each replay. It is
the unit-level counterpart of the E2E graph runs: if a talker change makes the
forward graph-unsafe (a host sync, a data-dependent shape) or breaks the
replay -> postprocess seam, this goes red without an engine.

The seam it pins, mirroring the runner contract
(``worker/model_states/omni_model_state.py`` and ``worker/omni_model_runner.py``):

* preprocess output embeds are written into the static buffer in place, so
  replay reads the step's own inputs (FULL replay requires a stable address);
* the replay output is sliced per scheduled row and handed to ``postprocess``
  keyed by ``req_id``, and off-bucket rows (captured at a larger batch than
  scheduled) produce no bookkeeping of their own;
* a finished request leaves the batch mid-generation without disturbing the
  survivors' bookkeeping.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.gepard.configuration_gepard import GepardConfig
from vllm_omni.model_executor.models.gepard.gepard_talker import (
    FIRST_CHUNK_FRAMES,
    GepardTalkerForConditionalGeneration,
)
from vllm_omni.model_executor.models.gepard.nanocodec import NanoCodec
from vllm_omni.model_executor.models.gepard.prompt import build_gepard_prompt_ids
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.skipif(not current_omni_platform.is_cuda(), reason="requires CUDA")]

HIDDEN = 64
NUM_HEADS = 32
SAMPLE_RATE = 22050
SAMPLES_PER_FRAME = 1024


class _TagCodec:
    """Device-aware variant of the wiring test's codec stand-in.

    Frames carry tag ``v`` -> samples ``v*SPF .. v*SPF+SPF-1``, wherever the
    frame sits; the tag rides channel 1 (channel 0 is head0, kept inside the
    real vocab). Outputs follow the input's device, so replay on GPU works.
    """

    def __init__(self) -> None:
        self.decode_calls = 0

    def decode_from_codes(self, codes: torch.Tensor, codes_len: torch.Tensor):
        assert codes.shape[0] == 1, "streaming decode is per-request"
        assert codes.shape[1] == NUM_HEADS, f"expected {NUM_HEADS} code channels"
        self.decode_calls += 1
        tags = codes[0, 1, :].to(torch.int64)  # (T,)
        offsets = torch.arange(SAMPLES_PER_FRAME, dtype=torch.int64, device=codes.device)
        audio = (tags.unsqueeze(1) * SAMPLES_PER_FRAME + offsets).reshape(1, -1)
        return audio.to(torch.float32), (codes_len * SAMPLES_PER_FRAME).to(codes.device)


class _LinearBackbone(nn.Module):
    """A capturable stand-in for the Qwen3.5 backbone.

    A real Linear (not zeros): the replay output must depend on the refreshed
    static inputs, otherwise this test could pass with a replay that returns
    stale activations.
    """

    def __init__(self, hidden: int, device: torch.device) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.fc = nn.Linear(hidden, hidden, device=device, dtype=torch.float32)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(int(input_ids.shape[0]), HIDDEN, device=input_ids.device)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert inputs_embeds is not None, "decode replay feeds the static embed buffer"
        return self.fc(inputs_embeds)


def _build_talker(device: torch.device) -> tuple[GepardTalkerForConditionalGeneration, _TagCodec]:
    """The real talker class with real sampling modules, sized for a GPU test."""
    cfg = GepardConfig()
    codec = NanoCodec(codec_id="test/fake-codec", sample_rate=SAMPLE_RATE)
    fake = _TagCodec()
    codec._codec = fake  # bypasses load(); NeMo is never imported
    assert codec.is_loaded

    talker = GepardTalkerForConditionalGeneration.__new__(GepardTalkerForConditionalGeneration)
    nn.Module.__init__(talker)
    talker.config = cfg
    talker.model = _LinearBackbone(HIDDEN, device).to(device)
    talker.null_prefix = nn.Parameter(torch.zeros(cfg.num_speaker_prefix, HIDDEN, device=device), requires_grad=False)
    talker._codec = codec
    talker._sample_rate = SAMPLE_RATE
    talker._max_model_len = 4096
    talker._active_states = {}
    talker._pending_requests = {}
    talker._results_queue = []
    talker._audio_queue = []
    talker._deferred_cleanup_ids = set()

    # The model's own sampling path, with fixed weights and greedy decoding:
    # greedy keeps every draw out of the captured region, so a replay cannot
    # reuse a frozen noise tensor and the trajectory stays deterministic.
    talker.vocab_sizes = list(cfg.audio_head_levels)
    talker.num_heads = cfg.num_audio_heads
    talker.head0_vocab = cfg.head0_vocab_size
    talker.stop_token = cfg.stop_token
    talker.stop_threshold = cfg.stop_threshold
    talker.temperature = cfg.temperature
    talker._greedy = True
    gather_idx, mask = GepardTalkerForConditionalGeneration._build_gather_mask(talker.vocab_sizes)
    talker._cb_gather_idx = gather_idx.to(device)
    talker._cb_mask = mask.to(device)
    torch.manual_seed(0)
    talker.fused_codebook_head = nn.Linear(HIDDEN, sum(talker.vocab_sizes), device=device)
    talker.stop_head = nn.Linear(HIDDEN, 1, device=device)
    # Never stop: requests end on their token budget, so frame counts are exact.
    torch.nn.init.constant_(talker.stop_head.bias, -20.0)
    audio_embed_dim = 8
    talker.audio_embeddings = nn.ModuleList(
        [nn.Embedding(v, audio_embed_dim, device=device) for v in talker.vocab_sizes]
    )
    talker.audio_embed_proj = nn.Sequential(
        nn.Linear(talker.num_heads * audio_embed_dim, HIDDEN, device=device),
        nn.GELU(),
        nn.Linear(HIDDEN, HIDDEN, device=device),
        nn.LayerNorm(HIDDEN, elementwise_affine=False, device=device),
    )
    talker.register_buffer("audio_embed_scale", torch.tensor(1.0, device=device))
    return talker, fake


class _GraphHarness:
    """Drives one talker the way MRv2 drives it under FULL graphs.

    Static input buffers + one captured decode graph per batch size. The
    prefill step runs eagerly (PIECEWISE covers it in production), then every
    decode step is: preprocess -> refresh static buffers -> replay ->
    per-request postprocess, exactly the runner's ordering.
    """

    def __init__(self, batch_size: int) -> None:
        self.device = torch.device("cuda")
        self.talker, self.codec = _build_talker(self.device)
        self.batch_size = batch_size
        self.static_embeds = torch.zeros(batch_size, HIDDEN, device=self.device)
        self.static_positions = torch.arange(batch_size, device=self.device)
        self.static_hidden: torch.Tensor | None = None
        self.graph: torch.cuda.CUDAGraph | None = None
        self.head0_per_step: list[int] = []
        self.committed: dict[str, int] = {}
        self.max_tokens: dict[str, int] = {}

    def capture(self) -> None:
        """Warm up on a side stream, then capture the decode graph."""
        filler = torch.randn(self.batch_size, HIDDEN, device=self.device)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.static_hidden = self.talker.forward(
                    input_ids=None, positions=self.static_positions, inputs_embeds=filler
                )
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.static_hidden = self.talker.forward(
                input_ids=None, positions=self.static_positions, inputs_embeds=self.static_embeds
            )
        self.graph = graph

    def _refresh_static_rows(self, rows: list[torch.Tensor]) -> None:
        """The runner refreshes active rows of the static embed buffer in place."""
        for i, embeds in enumerate(rows):
            self.static_embeds[i : i + 1].copy_(embeds.reshape(1, -1))

    def decode_step(self, live: list[str], *, finished_last: set[str] | None = None) -> None:
        """One decode engine step over the replay, for the scheduled rows only."""
        talker = self.talker
        if finished_last:
            talker.on_requests_finished(finished_last)
        rows = []
        for req_id in live:
            ids = torch.zeros(1, dtype=torch.long, device=self.device)
            _ids, embeds, _ = talker.preprocess(
                ids,
                None,
                req_id=req_id,
                _omni_is_prefill=False,
                _omni_prompt_len=5,
                _omni_num_computed_tokens=5,
                _omni_max_tokens=self.max_tokens[req_id],
            )
            rows.append(embeds)
        self._refresh_static_rows(rows)
        assert self.graph is not None and self.static_hidden is not None
        self.graph.replay()
        for i, req_id in enumerate(live):
            talker.postprocess(self.static_hidden[i : i + 1], req_id=req_id)
        assert talker._pending_requests == {}, "entries survive the step boundary after replay"
        for req_id in live:
            state = talker._active_states[req_id]
            self.committed[req_id] = state.frame_count
        head0s = [head0 for _rid, head0, _stop in talker._results_queue]
        self.head0_per_step.extend(head0s)
        talker._results_queue.clear()

    def prefill(self, req_id: str, *, max_tokens: int) -> None:
        """One eager prefill step (PIECEWISE in production) for one request."""
        talker = self.talker
        prompt = build_gepard_prompt_ids(list(range(10, 15)), config=talker.config)
        ids = torch.tensor(prompt, dtype=torch.long, device=self.device)
        _ids, embeds, _ = talker.preprocess(
            ids,
            None,
            req_id=req_id,
            _omni_is_prefill=True,
            _omni_prompt_len=len(prompt),
            _omni_num_computed_tokens=0,
            _omni_max_tokens=max_tokens,
        )
        hidden = talker.forward(
            input_ids=None, positions=torch.arange(int(ids.shape[0]), device=self.device), inputs_embeds=embeds
        )
        talker.postprocess(hidden, req_id=req_id)
        assert talker._pending_requests == {}
        talker._results_queue.clear()
        self.committed[req_id] = talker._active_states[req_id].frame_count
        self.max_tokens[req_id] = max_tokens


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_full_replay_commits_one_frame_per_step() -> None:
    """Replay steps must behave like eager steps: one frame each, distinct."""
    harness = _GraphHarness(batch_size=1)
    harness.prefill("req-a", max_tokens=200)
    assert harness.talker._active_states["req-a"].frame_count == 1, "the prefill step samples the first frame"
    harness.capture()

    steps = FIRST_CHUNK_FRAMES + 6
    for _ in range(steps):
        harness.decode_step(["req-a"])

    assert harness.committed["req-a"] == 1 + steps
    distinct = set(harness.head0_per_step)
    assert len(distinct) > 1, (
        "every replay step sampled the same code: the graph returned stale "
        "activations instead of reading the refreshed static inputs"
    )
    audio = [audio for _rid, audio in harness.talker._audio_queue]
    assert audio, "the first chunk was never emitted after replay steps"


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_replay_above_scheduled_batch_adds_no_phantom_rows() -> None:
    """A batch captured at 2 replayed with 1 scheduled row: no cross-talk.

    FULL buckets are captured at fixed batch sizes; the runner pads up to the
    bucket and schedules fewer rows. Off-bucket rows are garbage; postprocess
    must only ever see the scheduled ones.
    """
    harness = _GraphHarness(batch_size=2)
    harness.prefill("req-a", max_tokens=200)
    harness.prefill("req-b", max_tokens=2)
    assert (harness.committed["req-a"], harness.committed["req-b"]) == (1, 1)
    harness.capture()
    assert harness.codec.decode_calls == 0, "1 buffered frame is below the first-chunk threshold"

    # Both live: two postprocess calls on the 2-row replay output. req-b
    # reaches its 2-frame budget here, so this is its last scheduled step and
    # its tail flushes to the codec.
    harness.decode_step(["req-a", "req-b"])
    assert (harness.committed["req-a"], harness.committed["req-b"]) == (2, 2)
    assert harness.codec.decode_calls == 1, "req-b's final flush never reached the codec"

    # req-b has left; only req-a is scheduled, and the 2-row graph is replayed
    # with a garbage second row.
    harness.decode_step(["req-a"], finished_last={"req-b"})
    assert harness.committed["req-a"] == 3
    assert "req-b" not in harness.talker._active_states, "the finished request's state was not freed"

    # The survivor keeps committing on the padded replay, still under the
    # first-chunk threshold so no second decode can hide a routing bug.
    harness.decode_step(["req-a"])
    assert harness.committed["req-a"] == 4
    assert harness.codec.decode_calls == 1
