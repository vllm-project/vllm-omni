# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2025-2026 SGLang-Omni Team
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted for vLLM-Omni from inclusionAI/LLaDA3.0-Live@978590d, hf/llada_live_tts.
"""Incremental 12.5 Hz synthesis owned by the generation worker."""

from collections import OrderedDict, deque
from collections.abc import Iterable

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast

from vllm_omni.utils.device_copy import index_to_device

from .speech_weights import Checkpoint, waveform_states

_BATCH_SIZES = {1, 2, 3, 4}


def rotate_delta(key: torch.Tensor, delta: torch.Tensor, layout: str) -> torch.Tensor:
    dim = key.shape[-1]
    freq = 1.0 / (1000000.0 ** (torch.arange(0, dim, 2, device=key.device, dtype=torch.float32) / dim))
    angles = delta.to(torch.float32).reshape(1, 1, -1, 1) * freq.reshape(1, 1, 1, -1)
    c, s = angles.cos(), angles.sin()
    x = key.float()
    if layout == "half":
        a, b = x.chunk(2, dim=-1)
        out = torch.cat((a * c - b * s, b * c + a * s), dim=-1)
    elif layout == "interleaved":
        a, b = x[..., 0::2], x[..., 1::2]
        out = torch.stack((a * c - b * s, b * c + a * s), dim=-1).flatten(-2)
    else:
        raise ValueError(f"Unknown RoPE layout: {layout}")
    return out.to(key.dtype)


def _compact_kv(cache, indices, prefix_len, layout):
    """Keep the fixed prefix and recent KV pairs, rotating only shifted keys."""
    # The prefix includes the leading Talker sentinel, if present. It never
    # changes position. The retained suffix has one constant displacement.
    delta = torch.arange(prefix_len, indices.numel(), device=indices.device) - indices[prefix_len:]
    if cache[0].is_cuda:
        # Gather across layers in one launch. Do not hold the temporary stack
        # while rotating keys, or mutate the cached speaker prefix.
        slab = torch.stack(cache).index_select(3, indices)
        keys = slab[::2, :, :, prefix_len:, :]
        keys.copy_(rotate_delta(keys, delta, layout))
        return list(slab.unbind())

    # Separate layer buffers avoid an extra full-history copy on CPU.
    values = [x.index_select(2, indices) for x in cache]
    for key in values[::2]:
        view = key[:, :, prefix_len:]
        view.copy_(rotate_delta(view, delta, layout))
    return values


def sample_codec0_with_seg(
    logits: torch.Tensor,
    seen_mask: torch.Tensor | None,
    *,
    allow_eos: bool,
    allow_seg_eos: bool,
    vocab_size: int,
    eos_id: int,
    seg_eos_id: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    generator: torch.Generator | None,
    exponential: torch.Tensor | None = None,
) -> torch.Tensor:
    x = logits[0, 0].float() if exponential is None else logits[:, 0].float()
    if repetition_penalty != 1.0 and seen_mask is not None:
        penalized = torch.where(x < 0, x * repetition_penalty, x / repetition_penalty)
        x = torch.where(seen_mask, penalized, x)

    cols = torch.arange(x.shape[-1], device=x.device)
    allowed = cols < vocab_size
    if allow_eos:
        allowed = allowed | (cols == eos_id)
    if allow_seg_eos:
        allowed = allowed | (cols == seg_eos_id)
    x = x.masked_fill(~allowed, -torch.inf)
    x = x / max(temperature, 1e-5)

    if top_k > 0 and top_k < x.shape[-1]:
        vals, idx = torch.topk(x, top_k)
    else:
        vals, idx = torch.sort(x, descending=True)

    probs = torch.softmax(vals, dim=-1)
    if 0.0 < top_p < 1.0:
        cum = torch.cumsum(probs, dim=-1)
        keep = (cum - probs) <= top_p
        keep[..., 0] = True
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        probs = probs / probs.sum(-1, keepdim=True)

    if exponential is None:
        pick = torch.multinomial(probs, 1, generator=generator)
    else:
        # Single-sample multinomial uses an exponential race. Draw outside
        # capture so every row advances its own generator before the MTP draws.
        pick = (probs / exponential).argmax(-1, keepdim=True)
    return idx.gather(-1, pick).view(-1, 1)


def _pieces(text, offset, chinese):
    """Split on the same boundaries as live Chinese conditioning."""
    start = 0
    if chinese:
        for index, char in enumerate(text):
            offset += 1
            if (offset >= 100 and char in "。！？；\n、") or (offset >= 196 and char in "，,、：: ") or offset >= 292:
                yield text[start : index + 1], True, 0
                start = index + 1
                offset = 0
    if start < len(text):
        yield text[start:], False, offset


def _trim(cache, fixed, recent, layout):
    length = cache[0].shape[2]
    if fixed + recent >= length:
        return cache
    device = cache[0].device
    keep = torch.cat((torch.arange(fixed, device=device), torch.arange(length - recent, length, device=device)))
    return _compact_kv(cache, keep, fixed, layout)


class SpeechDecoder(nn.Module):
    """Read-only weights. Each stream owns its sampling, KV, convolution and overlap state."""

    def __init__(self, path, device, *, codec_config=None):
        super().__init__()
        checkpoint = Checkpoint(path)
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(checkpoint.tokenizer / "tokenizer.json"))
        self.paged = codec_config is not None
        with torch.device("cpu"):
            self.embedding, backbone, self.acoustic, conditioning = checkpoint.load(paged=self.paged)
        if self.paged:
            from .codec_backbone import PagedCodec

            self.backbone = PagedCodec(
                codec_config, checkpoint.talker, backbone, self.acoustic["model.codec_embedding.weight"], device
            )
        else:
            self.backbone = backbone
        for key, tensor in conditioning.items():
            self.register_buffer(key, tensor, persistent=False)
        self.register_buffer(
            "freq", 1.0 / (1e6 ** (torch.arange(0, 128, 2, dtype=torch.float32, device=device) / 128)), persistent=False
        )
        self.to(device)
        self.eval()
        self._prefixes = OrderedDict()
        self.capture_graphs = False
        self._graphs = {}
        self.slots = None

    def _run(self, module, *args):
        if not self.capture_graphs or (module is self.backbone and args[0].size(1) != 1):
            return module(*args)
        from .speech_graph import SpeechGraph

        key = (module, args[0].size(0))
        if key not in self._graphs:
            self._graphs[key] = SpeechGraph(module, args, codec=module is self.backbone)
        return self._graphs[key].replay(module, args)

    def warm_batches(self, limit):
        if not self.capture_graphs:
            return
        for module in (self.backbone, self.acoustic):
            args = self._graphs[module, 1].inputs
            for size in range(2, min(limit, max(_BATCH_SIZES)) + 1):
                self._run(module, *(torch.cat([x] * size) for x in args))

    def _backbone_args(self, values, cache):
        past = cache[0].size(2)
        length = values.size(1)
        positions = torch.arange(past - 1, past - 1 + length, device=values.device)
        angles = positions.float()[None, None, :, None] * self.freq
        angles = torch.cat((angles, angles), -1)
        mask = values.new_zeros((1, 1, length, past + length))
        mask[..., 0] = -1e4  # Leading sentinel stays masked through reindexing.
        return values, mask, angles.cos(), angles.sin(), *cache

    def _backbone(self, values, cache):
        hidden, logits, *updated = self._run(self.backbone, *self._backbone_args(values, cache))
        return hidden, logits, updated

    def _prefix(self, speaker, language, instruct):
        # Only conditioning goes into this per-worker LRU. Each decode appends
        # by concatenation and compacts into a fresh slab, never in place.
        key = (speaker.strip().lower(), language, instruct)
        if key not in self._prefixes:
            self._prefixes[key] = self._build_prefix(*key)
            if len(self._prefixes) > 8:
                self._prefixes.popitem(last=False)
        self._prefixes.move_to_end(key)
        return self._prefixes[key]

    def _build_prefix(self, speaker, language, instruct):
        key = f"header_{speaker.strip().lower()}_{language}"
        if key not in self._buffers:
            raise ValueError("Unknown Talker speaker or language")
        header = self._buffers[key]
        if instruct:
            ids = self.tokenizer(f"<|im_start|>user\n{instruct}<|im_end|>\n", return_tensors="pt").input_ids
            header = torch.cat((self.embedding(ids.to(header.device)), header), 1)
        if header.size(1) > 128:
            raise ValueError("Talker prefix exceeds 128 tokens")
        if self.paged:
            hidden, cache = self.backbone.prefill(header)
        else:
            empty = [header.new_zeros((1, 8, 1, 128))] * 56
            hidden, _, cache = self._backbone(header, empty)
        pos = torch.arange(header.size(1), device=header.device)[None]
        angle = pos.float()[..., None] * self.freq
        return cache, self.acoustic.prefill(hidden, pos, angle.cos(), angle.sin())

    def _embed_fragment(self, text, count):
        raw = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
        ids = self.tokenizer(raw, return_tensors="pt").input_ids[:, 3:-5]
        cut = 4 - count
        if 0 < cut <= ids.size(1):
            ids = torch.cat((ids[:, :cut], ids.new_full((1, 1), 151671), ids[:, cut:]), 1)
        if count + ids.size(1) > 4096:
            raise ValueError("Talker segment exceeds 4096 tokens")
        return self.embedding(ids.to(self.freq.device)).split(1, 1) if ids.numel() else ()

    def begin(self, language, instruct="", speaker="llada_female", seed=43):
        return SpeechStream(self, language, instruct, speaker, seed)

    def synthesize_stream(self, fragments: Iterable[str], *, language, instruct="", speaker="llada_female"):
        """Offline convenience API using the same frame step as Stage 1."""
        stream = self.begin(language, instruct, speaker)
        for text in fragments:
            stream.append(text, False)
            while (frame := stream.step()) is not None:
                yield frame.cpu().numpy()
        stream.append("", True)
        while (frame := stream.step()) is not None:
            yield frame.cpu().numpy()


class SpeechStream:
    """One utterance. None means the worker can park until another text append."""

    @torch.inference_mode()
    def __init__(self, model, language, instruct, speaker, seed):
        self.model = model
        self.chinese = language == "chinese"
        self.cache, self.mtp = model._prefix(speaker, language, instruct)
        self.prefix = self.cache[0].size(2) - 1
        self.anchor = self.prefix + 64
        self.slot = model.slots.acquire(self) if getattr(model, "slots", None) is not None else None
        self.wave = [] if self.slot is not None else [model.freq.new_zeros(shape) for _, shape in waveform_states()]
        self.detail = model.freq.new_zeros((1, 1, 2048))
        self.feedback = model.codec_bos
        self.generator = torch.Generator(device=model.freq.device).manual_seed(seed)
        self.frames = 0
        self.values = deque()
        self.fragments = deque()
        self.characters = 0
        self.boundary = False
        self.final = False
        self.finished = False
        self._reset_segment()

    def _reset_segment(self):
        self.count = 0
        self.space = ""
        self.seen = deque(maxlen=128)
        self.silence = 0
        self.tail = False
        self.segment_frame = 0
        self.segment_start = self.cache[0].size(2) - 1

    def append(self, text, end):
        if self.final or self.finished:
            raise RuntimeError("Talker stream already ended")
        for piece, boundary, offset in _pieces(text, self.characters, self.chinese):
            if self.boundary and not self.fragments and not piece.strip():
                continue
            self.fragments.append((piece, boundary))
            self.characters = offset
        self.final = end

    def _next_input(self):
        if self.tail:
            return self.model.pad
        while not self.values:
            if self.boundary or not self.fragments:
                if not self.fragments and not self.final:
                    return None
                if not self.segment_frame:
                    self.finished = True
                    return None
                self.tail = True
                if self.fragments:
                    return self.model.embedding(torch.tensor([[151690]], device=self.feedback.device))
                return self.model.eos
            piece, self.boundary = self.fragments.popleft()
            text = self.space + piece.replace("#3", "，").replace("#4", "。")
            stripped = text.rstrip(" ")
            self.space = text[len(stripped) :]
            if stripped:
                values = self.model._embed_fragment(stripped, self.count)
                self.count += len(values)
                self.values.extend(values)
        return self.values.popleft()

    def _compact(self, recent):
        self.cache = _trim(self.cache, self.anchor + 1, recent, "half")
        self.mtp = _trim(self.mtp, self.prefix, 32, "interleaved")
        if self.slot is not None:
            self.model.slots.install(self.slot, self.cache, self.mtp)

    def _advance(self):
        if not self.fragments:
            self.finished = True
            return
        length = self.cache[0].size(2) - 1
        if self.segment_start == self.prefix:
            self.anchor = min(self.anchor, length)
        elif max(self.segment_start, length - 256) > self.anchor:
            self._compact(min(256, length - self.segment_start))
        self.feedback = self.model.segment
        self.boundary = False
        self._reset_segment()

    def step(self):
        return step_batch([self])[0]

    def _sample(self, logits):
        allow = self.tail and self.segment_frame >= 2
        mask = torch.zeros_like(logits[0, 0], dtype=torch.bool)
        if self.seen:
            mask[index_to_device(list(self.seen), logits.device)] = True
        return sample_codec0_with_seg(
            logits,
            mask if self.seen else None,
            allow_eos=allow and not self.fragments,
            allow_seg_eos=allow and bool(self.fragments),
            vocab_size=2048,
            eos_id=2150,
            seg_eos_id=2158,
            temperature=0.7,
            top_k=30,
            top_p=0.9,
            repetition_penalty=1.05,
            generator=self.generator,
        )

    def _accept(self, result):
        _, self.feedback, self.detail, wav, *state = result
        if self.slot is None:
            self.mtp, self.wave = state[:38], state[38:]
        else:
            pool = self.model.slots
            self.mtp = pool.view(pool.mtp, self.slot, self.mtp[0].size(2) + 1)
        pcm = wav[0].float()
        self.frames += 1
        self.segment_frame += 1
        length = self.cache[0].size(2) - 1
        if length >= self.anchor + 256 + 48:
            self._compact(256)
            self.segment_start = max(self.anchor, self.segment_start - (length - self.anchor - 256))
        if self.tail:
            self.silence = self.silence + 1 if pcm.square().mean().item() < 0.003**2 else 0
            if self.silence >= 38:
                self._advance()
        return pcm

    def _acoustic_args(self, hidden, code):
        size = self.mtp[0].size(2)
        noise = hidden.new_empty((1, 15, 50)).uniform_(1e-6, 1 - 1e-6, generator=self.generator)
        pos = index_to_device([size], hidden.device).view(1, 1)
        angle = pos.float()[..., None] * self.model.freq
        previous = torch.arange(size, device=hidden.device)[None]
        bias = hidden.new_zeros((1, 1, 1, 72))
        bias[..., : max(0, 71 - self.frames)] = -1e4
        return (
            hidden,
            code,
            self.detail,
            hidden.new_full((1, 1), 1 / 0.7),
            -torch.log(-torch.log(noise)),
            pos,
            previous,
            torch.ones_like(previous, dtype=torch.bool),
            hidden.new_full((1, 1), self.frames),
            bias,
            angle.cos(),
            angle.sin(),
            *self.mtp,
            *self.wave,
        )


def _run_rows(model, module, rows):
    """Left-pad only history. Rotary positions and waveform state remain per row."""
    if len(rows) == 1:
        return [model._run(module, *rows[0])]
    codec = module is model.backbone
    first, count, output = (4, 56, 2) if codec else (12, 38, 4)
    lengths = [row[first].size(2) for row in rows]
    width = max(lengths)
    packed = []
    for row, length in zip(rows, lengths, strict=True):
        pad = width - length
        if pad:
            row = list(row)
            if codec:
                row[1] = F.pad(row[1], (pad, 0), value=-1e4)
            else:
                row[6] = F.pad(row[6], (pad, 0))
                row[7] = F.pad(row[7], (pad, 0), value=False)
            for i in range(first, first + count):
                row[i] = F.pad(row[i], (0, 0, pad, 0))
        packed.append(row)
    results = model._run(module, *(torch.cat(col) for col in zip(*packed, strict=True)))
    # Drop padding before compaction or the next append, including after rows
    # change order or leave the batch. New KV is always the rightmost entry.
    return [
        [
            x[r : r + 1, :, width - length :] if output <= i < output + count else x[r : r + 1]
            for i, x in enumerate(results)
        ]
        for r, length in enumerate(lengths)
    ]


@torch.inference_mode()
def step_batch(streams):
    """Advance each ready stream by at most one frame, preserving input order."""
    if not streams:
        return []
    # Fixed slots capture every active width, including ragged subsets.
    if len(streams) > 1 and not all(s.slot is not None for s in streams):
        from vllm_omni.model_executor.models.qwen3_tts.segmented_graph_wrapper import CUDAGraphDecoderWrapper

        ranges = CUDAGraphDecoderWrapper._split_for_graph_buckets(len(streams), _BATCH_SIZES)
        return [pcm for lo, hi in ranges for pcm in _step_group(streams[lo:hi])]
    return _step_group(streams)


def _slot_rows(model, streams, args, *, codec):
    pool = model.slots
    device = model.freq.device
    slots = index_to_device([s.slot for s in streams], device)
    if codec:
        lengths = [s.cache[0].size(2) for s in streams]
        inputs = (torch.cat(args), slots, index_to_device(lengths, device), model.freq)
        hidden, logits = pool.run(pool.backbone, model.backbone, inputs)
        return [
            (hidden[r : r + 1], logits[r : r + 1], *pool.view(pool.codec, s.slot, lengths[r] + 1))
            for r, s in enumerate(streams)
        ]
    lengths = [s.mtp[0].size(2) for s in streams]
    frames = [s.frames for s in streams]
    inputs = (
        *(torch.cat(col) for col in zip(*args, strict=True)),
        slots,
        index_to_device(lengths, device),
        index_to_device(frames, device),
        model.freq,
    )
    outputs = pool.run(pool.acoustic, model.acoustic, inputs)
    return list(zip(*(x.split(1) for x in outputs), strict=True))


def _slot_frame(model, streams, inputs):
    pool = model.slots
    device = model.freq.device
    lengths = [s.cache[0].size(2) for s in streams]
    seen = [list(s.seen) + [2048] * (128 - len(s.seen)) for s in streams]
    args = (
        torch.cat(inputs),
        torch.cat([s.detail for s in streams]),
        index_to_device([s.slot for s in streams], device),
        index_to_device(lengths, device),
        index_to_device([s.mtp[0].size(2) for s in streams], device),
        index_to_device([s.frames for s in streams], device),
        index_to_device([i for row in seen for i in row], device).view(len(streams), 128),
        torch.cat([model.freq.new_empty((1, 30)).exponential_(generator=s.generator) for s in streams]),
        torch.cat([model.freq.new_empty((1, 15, 50)).uniform_(1e-6, 1 - 1e-6, generator=s.generator) for s in streams]),
    )
    outputs = pool.run(pool.frame, model, args)
    selected = outputs[0][:, 0, 0].tolist()
    for i, s in enumerate(streams):
        s.cache = pool.view(pool.codec, s.slot, lengths[i] + 1)
        s.seen.append(selected[i])
        yield s._accept([x[i : i + 1] for x in outputs])


def _step_group(streams):
    model = streams[0].model
    slotted = streams[0].slot is not None
    if any((s.slot is not None) != slotted for s in streams):
        return [_step_group([s])[0] for s in streams]
    frames = [None] * len(streams)
    active = list(range(len(streams)))
    while active:
        ready, inputs = [], []
        for i in active:
            s = streams[i]
            if s.finished:
                continue
            if s.frames >= (18000 if s.chinese else 22000):
                raise ValueError("Talker frame budget exhausted")
            value = s._next_input()
            if value is not None:
                ready.append(i)
                inputs.append(s.feedback + value if slotted else model._backbone_args(s.feedback + value, s.cache))
        if not ready:
            break
        # Only tail rows may sample segment EOS. Keep those batches split
        # so EOS consumes neither residual RNG nor acoustic state.
        if slotted and not any(streams[i].tail for i in ready):
            pcm = _slot_frame(model, [streams[i] for i in ready], inputs)
            for i, frame in zip(ready, pcm, strict=True):
                frames[i] = frame
            break
        if slotted:
            outputs = _slot_rows(model, [streams[i] for i in ready], inputs, codec=True)
        else:
            outputs = _run_rows(model, model.backbone, inputs)
        active, emitting, acoustic = [], [], []
        codes = [streams[i]._sample(row[1]) for i, row in zip(ready, outputs, strict=True)]
        # Synchronize EOS decisions once per group, keeping RNGs independent.
        selections = torch.cat(codes).flatten().tolist() if len(codes) > 1 else [codes[0].item()]
        for i, (hidden, _, *cache), code, selected in zip(ready, outputs, codes, selections, strict=True):
            s = streams[i]
            s.cache = cache
            if selected in (2150, 2158):
                s._advance()
                active.append(i)
            else:
                s.seen.append(selected)
                emitting.append(i)
                if slotted:
                    uniforms = hidden.new_empty((1, 15, 50)).uniform_(1e-6, 1 - 1e-6, generator=s.generator)
                    acoustic.append((hidden, code, s.detail, uniforms))
                else:
                    acoustic.append(s._acoustic_args(hidden, code))
        if emitting:
            if slotted:
                results = _slot_rows(model, [streams[i] for i in emitting], acoustic, codec=False)
            else:
                results = _run_rows(model, model.acoustic, acoustic)
            for i, result in zip(emitting, results, strict=True):
                frames[i] = streams[i]._accept(result)
    return frames
