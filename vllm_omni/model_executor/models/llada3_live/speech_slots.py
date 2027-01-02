# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fixed-address Stage 1 state. Batch rows select slots, never own them."""

from weakref import WeakValueDictionary

import torch

from .speech_weights import waveform_states

# Maximum conditioning + anchor frames + retained frames + compaction interval
# plus the backbone sentinel. MTP never advances on segment EOS.
CAPACITY = 128 + 64 + 256 + 48 + 1


class SlotBatch:
    """One single-query attention pass, in layer order."""

    def __init__(self, storage, slots, positions, *, sentinel=False, ring=False, fused=False):
        self.fused = fused
        self.storage = storage
        self.slots = slots
        self.positions = positions
        self.ring = ring
        self.start = int(sentinel)
        self.write = positions % storage.size(2) if ring else positions
        self.layer = 0

    def attention(self, q, k, v):
        keys, values = self.storage[self.layer], self.storage[self.layer + 1]
        self.layer += 2
        keys[self.slots, self.write] = k[:, :, 0]
        values[self.slots, self.write] = v[:, :, 0]
        if q.is_cuda:
            from .speech_kernels import attend_slots

            return attend_slots(q, keys, values, self.slots, self.positions, self.start, self.ring)
        # Reference path for state-layout tests. Mask before the reduction,
        # including V, so a recycled slot may contain NaNs in the unused tail.
        t = torch.arange(keys.size(1), device=q.device)
        valid = ((t >= self.start) & (t <= self.positions[:, None]))[:, None, :, None]

        def read(x):
            rows = x[self.slots].transpose(1, 2)
            return torch.where(valid, rows, 0).repeat_interleave(q.size(1) // rows.size(1), 1)

        out = torch.nn.functional.scaled_dot_product_attention(q, read(keys), read(values), valid.transpose(2, 3))
        return out.reshape(len(q), 1, -1)


class SpeechSlots:
    """Time-major KV per layer, ping-pong convolution and overlap per request."""

    def __init__(self, freq, count, *, fused_mtp=False, streaming_wave=None, paged=None):
        self.freq = freq
        self.paged = paged is not None
        self.fused_mtp = fused_mtp
        self.streaming_wave = streaming_wave
        self.count = count
        self.owners = WeakValueDictionary()
        self.codec = paged.bind(count) if self.paged else freq.new_empty((56, count, CAPACITY, 8, 128))
        self.mtp = freq.new_empty((38, count, CAPACITY, 8, 128))
        self.wave = freq.new_empty((16, count, 72, 16, 64)) if streaming_wave is None else None
        self.history = (
            [freq.new_zeros((2, count, *shape[1:])) for _, shape in waveform_states()[16:]]
            if streaming_wave is None
            else []
        )
        self.graphs = {}
        self.sizes = ()

    def acquire(self, stream):
        slot = next((i for i in range(self.count) if i not in self.owners), None)
        if slot is None:
            if self.paged:
                raise RuntimeError("No free paged codec slots")
            return None
        self.owners[slot] = stream
        for x in self.history:
            x[0, slot].zero_()
        self.install(slot, stream.cache, stream.mtp)
        return slot

    def install(self, slot, codec, mtp):
        for storage, cache in ((self.codec, codec), (self.mtp, mtp)):
            packed = torch.stack(cache).squeeze(1).transpose(1, 2)
            if self.paged and storage is self.codec:
                packed = torch.cat((packed[::2], packed[1::2]), -1)
            storage[:, slot, : cache[0].size(2)].copy_(packed)

    def view(self, storage, slot, length):
        rows = storage[:, slot : slot + 1, :length].transpose(2, 3)
        if self.paged and storage is self.codec:
            return tuple(x for layer in rows for x in layer.chunk(2, -1))
        return rows.unbind()

    def backbone(self, module, inputs, slots, past):
        if self.paged:
            return module(inputs, slots, past)
        positions = (past - 1).float()
        angles = positions[:, None, None, None] * self.freq
        angles = torch.cat((angles, angles), -1)
        batch = SlotBatch(self.codec, slots, past, sentinel=True)
        return module(inputs, None, angles.cos(), angles.sin(), slots=batch)[:2]

    def acoustic(self, module, hidden, code, detail, uniforms, slots, past, frames):
        angles = past[:, None, None].float() * self.freq
        parity = frames % 2
        history = [x[parity, slots] for x in self.history]
        result = module(
            hidden,
            code,
            detail,
            None,
            uniforms,
            None,
            None,
            None,
            frames[:, None].float(),
            None,
            angles.cos(),
            angles.sin(),
            *history,
            slots=SlotBatch(self.mtp, slots, past, fused=self.fused_mtp),
            wave_slots=SlotBatch(self.wave, slots, frames, ring=True) if self.wave is not None else None,
        )
        if self.streaming_wave is not None:
            pcm = self.streaming_wave(result[0], slots.int(), frames.int())
            return *result, pcm
        for x, value in zip(self.history, result[4:], strict=True):
            x[1 - parity, slots] = value
        return result[:4]

    def frame(self, model, inputs, detail, slots, past, mtp_past, frames, seen, exponential, uniforms):
        from .speech_decode import sample_codec0_with_seg

        hidden, logits = self.backbone(model.backbone, inputs, slots, past)
        mask = torch.zeros_like(logits[:, 0], dtype=torch.bool).scatter_(1, seen, True)
        code = sample_codec0_with_seg(
            logits,
            mask,
            allow_eos=False,
            allow_seg_eos=False,
            vocab_size=2048,
            eos_id=2150,
            seg_eos_id=2158,
            temperature=0.7,
            top_k=30,
            top_p=0.9,
            repetition_penalty=1.05,
            generator=None,
            exponential=exponential,
        )
        return self.acoustic(model.acoustic, hidden, code, detail, uniforms, slots, mtp_past, frames)

    def run(self, fn, module, args):
        n = len(args[0])
        if not self.graphs or n < self.sizes[0]:
            return fn(module, *args)
        graph = self.graphs.get((fn.__name__, n))
        if graph is not None:
            return self._replay(graph, args)

        # All inputs are row-major, including the caller's slot IDs and RNG
        # samples. Never replay a padded row against a live stream's state.
        parts = []
        start = 0
        for width in reversed(self.sizes):
            while n - start >= width:
                rows = tuple(x[start : start + width] for x in args)
                parts.append(self._replay(self.graphs[fn.__name__, width], rows))
                start += width
        if start < n:
            parts.append(fn(module, *(x[start:] for x in args)))
        return tuple(torch.cat(col) for col in zip(*parts, strict=True))

    @staticmethod
    def _replay(graph, args):
        capture, inputs, outputs = graph
        for dst, src in zip(inputs, args, strict=True):
            dst.copy_(src)
        capture.replay()
        return tuple(x.clone() for x in outputs)

    def capture(self, model, sizes):
        self.sizes = sizes
        # Only before admitting live streams. Capture never mutates a caller's state.
        stream = torch.cuda.Stream(device=model.freq.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.codec.zero_()
            self.mtp.zero_()
            for n in sizes:
                ids = torch.arange(n, device=model.freq.device)
                pos = torch.ones_like(ids)
                x = model.freq.new_zeros((n, 1, 2048))
                noise = model.freq.new_full((n, 15, 50), 0.5)
                for fn, module, args in (
                    (
                        self.frame,
                        model,
                        (
                            x,
                            x.clone(),
                            ids,
                            pos,
                            pos.clone(),
                            torch.zeros_like(ids),
                            ids.new_full((n, 128), 2048),
                            x.new_ones((n, 30)),
                            noise,
                        ),
                    ),
                    (self.backbone, model.backbone, (x, ids, pos)),
                    (
                        self.acoustic,
                        model.acoustic,
                        (
                            x,
                            pos[:, None].clone(),
                            x.clone(),
                            noise,
                            ids,
                            pos.clone(),
                            ids.clone().zero_(),
                        ),
                    ),
                ):
                    fn(module, *args)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        outputs = fn(module, *args)
                    self.graphs[fn.__name__, n] = graph, args, outputs
        torch.cuda.current_stream().wait_stream(stream)
