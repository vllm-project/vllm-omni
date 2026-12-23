# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Several codec frames inside one stage-1 ``execute_model``.

One MiniCPM-o Talker decode step is almost all vLLM host work wrapped around a
small device forward: a 190M-parameter model that emits exactly one codec
frame, but pays scheduler, metadata, sampling and IPC costs per step. Over the
~118 frames of a typical request that host work is the largest single term
after TTFT.

None of it is per *frame*. The scheduler step, input preparation, attention
metadata, sampling, output assembly and engine-core IPC are per *step*, and a
step could just as well carry K frames. This module runs them.

## How a frame advances without the host

The step is scheduled with K query positions per request (stage 1's
``speculative_config`` in the deploy YAML). vLLM prepares all K of them --
positions, KV slots, block table, sequence lengths -- and the captured graph is
a K-token uniform decode. What vLLM cannot do is fill in the *inputs*: frame
k+1's embedding is the codec token sampled at frame k, so the K positions are
sequential, not speculative.

So the loop replays the same captured K-token graph K times. Before replay k it
writes frame k's embedding into row k of the persistent ``inputs_embeds``
buffer the graph captured; after replay k it samples frame k from row k of the
hidden states. Rows above k still hold stale embeddings during replay k, and
their KV is stale too -- but the attention bias is causal, so row k never reads
them, and the next replay overwrites them with the real thing. After the K'th
replay every row and every KV entry is what a K-step decode would have written.

A replay of the 20-layer forward is 0.83 ms of device and microseconds of host,
so K replays cost what K frames cost and the per-step host work is paid once.

Nothing in the loop touches the host: the embedding lookup, the codec sample
(the captured codec-sampling step), the stop row and the emitted delta are all device
tensors enqueued in order on one stream, and the runner's existing coalesced
D2H carries them out at the end of the step.

## What makes it correct

* **Stop is still per frame.** ``make_omni_output`` evaluates the codec EOS and
  the frame ceiling on every frame exactly as it does today. A request that ends
  at frame j reports its stop row there; frames j+1..K-1 take the "already
  finished" early return, emit an empty delta and report a stop row too. vLLM's
  rejection sampler sees the first stop and truncates the request to j+1
  tokens, which is the same sequence a one-frame-per-step run would produce.
  The ceiling is not only the stage-resolved codec budget: the runner also
  passes each request's remaining output budget
  (``SamplingParams.max_tokens - num_output_tokens``) and the codec merge clamps
  it into ``state["max_tokens"]``, so a request limit that falls inside a
  K-frame step ends the loop where the engine stops accepting ids instead of
  emitting frames past it (PR #7929 review).
* **The emitted codes are unchanged.** The extra frames after a stop contribute
  nothing: their deltas are empty or the ``-1`` sentinel the connector already
  drops (``_codec_scalars``). So the audio is expected to be bit-identical, not
  merely close -- which is a far stronger check than the CER gate.

Off when stage 1's deploy config carries no speculative_config.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

import torch
from vllm.logger import init_logger

from vllm_omni.model_executor.models.interfaces import supports_multi_frame_decode

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.output_templates import OmniOutput


class NarrowStep(Protocol):
    spans: list[tuple[int, int]]

    def select(self, frame: int) -> None: ...


logger = init_logger(__name__)

_LOGGED_ENGAGE = False
_LOGGED_BLOCKS: set[str] = set()


def _log_block_once(reason: str) -> None:
    """Say each distinct blocking reason once; silence is the worse failure.

    A set, not a single slot: the blocking conditions and the per-step folds
    alternate at concurrency, and comparing against only the *last* reason
    logs on every alternation. The reason strings are a fixed set in this
    module, so the set stays bounded.
    """
    if reason in _LOGGED_BLOCKS:
        return
    _LOGGED_BLOCKS.add(reason)
    logger.info("[minicpmo] multi-frame Talker decode not engaged: %s", reason)


def applies(model: Any, model_kwargs_extra: dict[str, Any]) -> int:
    """Return the uniform query width for a Talker-only decode step.

    Prefill, mixed and uneven batches return zero. The caller must reject
    multi-token rows when the frame loop declines; sampling only the last
    row would corrupt codec output and scheduler accounting."""
    if not supports_multi_frame_decode(model):
        # Every other stage: not a refusal, just not this model.
        return 0
    spans = model_kwargs_extra.get("request_token_spans")
    infos = model_kwargs_extra.get("model_intermediate_buffer")
    if not spans or not infos or len(spans) != len(infos):
        return _block("no request_token_spans/model_intermediate_buffer for this step")
    frames = int(spans[0][1]) - int(spans[0][0])
    if frames <= 1:
        return 0
    for start, end in spans:
        if int(end) - int(start) != frames:
            # A mixed step (one request prefilling, another decoding) has no
            # single frame count, and the captured graph is not a uniform
            # decode either. Dump the spans so a real-world refusal can be
            # attributed to an exact scheduling state instead of guessed at.
            logger.info(
                "[minicpmo] refusing non-uniform spans: frames=%d spans=%s",
                frames,
                [(int(s), int(e)) for s, e in spans],
            )
            return _block("request token spans are not uniform")
    for info in infos:
        if not isinstance(info, dict):
            return _block("a request carries no intermediate buffer")
        if bool(info.get("_omni_is_prefill", False)):
            return 0
        state = info.get("audio_state")
        if not isinstance(state, dict):
            return _block("a request carries no audio_state")
        if int(state.get("step", 0)) <= 0:
            # The request has not sampled a codec token yet, so there is no
            # previous code for frame 0 to embed and this is not a decode.
            return _block("a request has not sampled a codec token yet")
    return frames


def _block(reason: str) -> int:
    _log_block_once(reason)
    return 0


def run(
    *,
    model: Any,
    run_model: Callable[[], Any],
    after_forward: Callable[[], None],
    inputs_embeds: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    frames: int,
    model_kwargs: dict[str, Any],
    model_kwargs_extra: dict[str, Any],
    narrow: NarrowStep | None = None,
    keep_cuda_narrow_on_decline: bool = False,
    frame_forward: Callable[[int, Callable[[], Any]], torch.Tensor] | None = None,
    skip_terminal_tail: bool = False,
) -> Any:
    """Run ``frames`` codec frames and return the merged step output.

    ``after_forward`` is the runner's post-forward graph bookkeeping. It is
    called after every replay because that is where it sits in the single-frame
    path; under static-shape decode it is two pointer comparisons, and the frames of
    one step share their sequence lengths so there is nothing for it to rebind.
    """
    global _LOGGED_ENGAGE
    spans = model_kwargs_extra["request_token_spans"]
    infos = model_kwargs_extra["model_intermediate_buffer"]

    from vllm_omni.worker.talker_cuda_graph import CUDANarrowStep, run_cuda_fused_step

    if isinstance(narrow, CUDANarrowStep) and narrow.inputs_embeds.is_cuda:
        fused = run_cuda_fused_step(
            narrow,
            model=model,
            model_kwargs={**model_kwargs, **model_kwargs_extra},
            intermediate_tensors=model_kwargs.get("intermediate_tensors"),
        )
        if fused is not None:
            output, stops = fused
            model.set_batch_stop_logits(stops.reshape(-1, stops.shape[-1]))
            after_forward()
            return output
        if not keep_cuda_narrow_on_decline:
            narrow.restore()
            narrow = None

    frame_outputs: list[OmniOutput] = []
    frame_stop_logits = []
    frame_hidden = []
    terminal_tail = None
    if skip_terminal_tail and narrow is None and inputs_embeds is not None and inputs_embeds.device.type == "npu":
        terminal_tail = getattr(model, "terminal_kstep_tail", None)
    for frame in range(frames):
        if frame > 0 and terminal_tail is not None:
            tail = terminal_tail(frame_outputs[-1].text_hidden_states, infos)
            if tail is not None:
                output, stops = tail
                frame_outputs.extend([output] * (frames - frame))
                frame_stop_logits.extend([stops] * (frames - frame))
                if frame_forward is not None:
                    frame_hidden.extend([output.text_hidden_states.clone()] * (frames - frame))
                logger.info_once("[minicpmo] MRv2 skips fully stopped Talker graph replays")
                break
        if narrow is not None:
            # Frame 0's embeddings are already in the buffer, but at the rows a
            # K-query step laid them out on: request r's is at row r*K, and the
            # one-query graph reads row r. r <= r*K, so compacting in request
            # order never overwrites a row it has still to read.
            narrow.select(frame)
            if frame == 0:
                if not getattr(narrow, "frame_zero_prepared", False):
                    _compact_frame_zero_embeddings(inputs_embeds, spans)
            else:
                target_embeds = getattr(narrow, "inputs_embeds", inputs_embeds)
                _write_frame_embeddings(model, target_embeds, input_ids, spans, infos, frame, narrow=narrow)
        elif frame > 0:
            _write_frame_embeddings(model, inputs_embeds, input_ids, spans, infos, frame)
        if frame_forward is not None:
            hidden = frame_forward(frame, run_model)
        elif narrow is not None and hasattr(narrow, "run_model"):
            hidden = narrow.run_model(run_model, capture=False)
        else:
            hidden = run_model()
        after_forward()
        frame_kwargs = dict(model_kwargs_extra)
        frame_kwargs["request_token_spans"] = (
            list(narrow.spans)
            if narrow is not None
            else [(int(start) + frame, int(start) + frame + 1) for start, _ in spans]
        )
        if frame_forward is not None:
            frame_kwargs["request_token_spans"] = [(i, i + 1) for i in range(len(spans))]
        if narrow is not None or frame_forward is not None:
            # The graph writes one row per request and the next frame overwrites
            # it, so this frame's hidden state has to be kept before the replay
            # that follows.
            frame_hidden.append(hidden.clone())
        output = model.make_omni_output(hidden, **model_kwargs, **frame_kwargs)
        stop_logits = model.take_batch_stop_logits()
        if stop_logits is None:
            raise RuntimeError("MiniCPM-o multi-frame decode expects stop rows from every frame")
        frame_outputs.append(output)
        frame_stop_logits.append(stop_logits)

    if not _LOGGED_ENGAGE:
        _LOGGED_ENGAGE = True
        logger.info("[minicpmo] multi-frame Talker decode engaged: %d codec frames per step", frames)
    merged = model.merge_frame_outputs(frame_outputs, frame_stop_logits)
    if frame_hidden:
        # (frames, rows, hidden) -> (rows * frames, hidden), request-major --
        # the layout `logits_indices` reads. OmniOutput is a NamedTuple.
        merged = merged._replace(
            text_hidden_states=torch.stack(frame_hidden, dim=1).reshape(-1, frame_hidden[0].shape[-1])
        )
    return merged


def _compact_frame_zero_embeddings(inputs_embeds: torch.Tensor | None, spans) -> None:
    """Move each request's frame-0 embedding to the row the narrow graph reads."""
    if inputs_embeds is None:
        raise RuntimeError("MiniCPM-o narrow Talker replay requires an inputs_embeds buffer")
    for row, (start, _) in enumerate(spans):
        if int(start) != row:
            inputs_embeds[row : row + 1].copy_(inputs_embeds[int(start) : int(start) + 1])


def _write_frame_embeddings(
    model: Any,
    inputs_embeds: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    spans: list[tuple[int, int]],
    infos: list[dict[str, Any]],
    frame: int,
    narrow: NarrowStep | None = None,
) -> None:
    """Put frame ``frame``'s decode embedding into the row the graph reads.

    ``model.preprocess`` is the same call the runner's ``_preprocess`` makes for
    frame 0; it reads the codec token the previous frame wrote into
    ``info["audio_codes"]["current"]`` and returns its embedding. Writing into
    ``inputs_embeds`` in place is what makes the next replay see it -- the
    buffer is the one the graph captured, and vLLM does not copy inputs into
    captured graphs (``cudagraph_copy_inputs`` is False).
    """
    if inputs_embeds is None:
        raise RuntimeError("MiniCPM-o multi-frame decode requires an inputs_embeds buffer")
    if narrow is None and input_ids is not None:
        write_batch = getattr(model, "write_kstep_frame_embeddings", None)
        if write_batch is not None and write_batch(inputs_embeds, spans, infos, frame):
            return
    for index, ((start, _), info) in enumerate(zip(spans, infos)):
        # The token to embed always sits at the step's own row; only where the
        # embedding goes changes when the narrow graph is the one replaying.
        source = int(start) + frame
        row = index if narrow is not None else source
        row_ids = input_ids[source : source + 1] if input_ids is not None else None
        if row_ids is None:
            raise RuntimeError("MiniCPM-o multi-frame decode requires input_ids for preprocess")
        _, embeds, _ = model.preprocess(input_ids=row_ids, input_embeds=None, **info)
        inputs_embeds[row : row + 1].copy_(embeds[:1])
