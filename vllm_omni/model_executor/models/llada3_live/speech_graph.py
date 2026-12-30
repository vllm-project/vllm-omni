# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-worker Talker graphs with eager variable-length KV attention."""

import torch


class SpeechGraph:
    """Own fixed buffers for one module and replay only its fixed-shape work.

    During capture each attention boundary ends a graph and restarts after
    the variable-length KV append and reduction. On replay the real cache
    stays with SpeechStream. Sampling and EOS decisions remain eager.
    """

    def __init__(self, module, args, *, codec):
        self.parts = []
        self.codec = codec
        stream = torch.cuda.Stream(device=args[0].device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.inputs = [x.clone() for x in args]
            module(*self.inputs)
            self._start()
            try:
                self.outputs = module(*self.inputs, capture=self)
            finally:
                if self.recording:
                    self.graph.capture_end()
                    self.recording = False
        torch.cuda.current_stream().wait_stream(stream)

    def _start(self):
        self.graph = torch.cuda.CUDAGraph()
        self.graph.capture_begin()
        self.recording = True

    def pause(self, q, k, v):
        self.recording = False
        self.graph.capture_end()
        self.graph.replay()
        self.qkv = q, k, v

    def resume(self, output):
        self.parts.append((self.graph, self.qkv, output))
        self._start()

    def replay(self, module, args):
        if self.codec:
            # Single query, so the backbone's additional causal mask is zero.
            mask = args[1]
            past = args[4:]
            fixed = (0, 2, 3)
        else:
            # Keep history positions and validity outside the graph. The
            # waveform decoder state following the 19 KV pairs is fixed-size.
            mask = module.visible_mask(*args[5:8])
            past = args[12:]
            fixed = (0, 1, 2, 3, 4, 5, 8, 9, 10, 11, *range(50, len(args)))
        for i in fixed:
            self.inputs[i].copy_(args[i])
        cache = []
        for i, (graph, (q, k, v), out) in enumerate(self.parts):
            graph.replay()
            k = torch.cat((past[2 * i], k), 2)
            v = torch.cat((past[2 * i + 1], v), 2)
            cache.extend((k, v))
            out.copy_(module.attention(q, k, v, mask, 128, 2))
        self.graph.replay()
        if self.codec:
            return *self.outputs[:2], *cache
        # Do not expose graph-owned state across steps or turns.
        codes, feedback, detail, wav = self.outputs[:4]
        state = [x.clone() for x in self.outputs[42:]]
        return codes.clone(), feedback.clone(), detail.clone(), wav.clone(), *cache, *state
