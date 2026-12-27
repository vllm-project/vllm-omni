# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Seeded tensor substitutes for the three stages, runnable without vLLM or a checkpoint."""

import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vllm_omni/model_executor/models/minicpmo_5_5"))
try:
    from duplex.canvas import Canvas, apply_canvas_positions
    from duplex.config import DuplexOptions
    from duplex.sampling import UnitSampler
    from duplex.tool_sampling import SlotDecoder
    from duplex.units import parse_unit
    from flow_graph import FlowGraph
finally:
    sys.path.pop(0)


class _Piece:
    """One fixed tensor-only subgraph. Host decisions and changing state stay outside."""

    def __init__(self, forward, enabled):
        self.forward = forward
        self.enabled = enabled
        self.graph = None
        self.graph_replays = self.eager_fallbacks = 0

    def __call__(self, *args):
        if not self.enabled or not args[0].is_cuda:
            self.eager_fallbacks += int(self.enabled)
            return self.forward(*args)
        if self.graph is None:
            self.static = [v.clone() for v in args]
            self.graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.forward(*self.static)
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = self.forward(*self.static)
            torch.cuda.current_stream().wait_stream(stream)
        for dest, src in zip(self.static, args, strict=True):
            dest.copy_(src)
        self.graph.replay()
        self.graph_replays += 1
        return self.output


class DraftModel:
    """Three image/audio units, 25 codec frames per full unit and a seven-code flush."""

    def __init__(self, stage: int, graph: bool, device: str):
        torch.manual_seed(55)
        self.device = device
        with torch.device(device):
            self.embedding = nn.Embedding(32, 12)
            self.head = nn.Linear(12, 16)
            self.codec = nn.Linear(12, 32)
            self.dit = nn.Linear(12, 12)
            self.hift = nn.Linear(12, 480)
            self.cnn_out = torch.empty(2, 12, 1)
            self.att_out = torch.empty_like(self.cnn_out)
            self.times = torch.arange(10).view(10, 1, 1, 1) / 10
        self.thinker = _Piece(self._language, graph and stage == 0)
        self.talker = _Piece(self._frames, graph and stage == 1)
        self.flow = FlowGraph(self._blocks) if graph and stage == 2 else self._blocks
        self.counter = (self.thinker, self.talker, self.flow)[stage] if graph else None

    def _language(self, ids, positions):
        x = self.embedding(ids)
        angle = positions.T.float().repeat_interleave(2, -1)
        a, b = x.chunk(2, -1)
        q = torch.cat((a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin()), -1)
        return nn.functional.scaled_dot_product_attention(q[None], q[None], x[None], is_causal=True)[0]

    def _frames(self, condition):
        frames = []
        state = condition
        for _ in range(25):
            code = self.codec(state).argmax(-1)
            frames.append(code)
            state = (self.embedding(code) + condition).tanh()
        return torch.stack(frames)

    def _blocks(self, x, t, mask, cnn, att, cnn_out, att_out):
        y = self.dit(x.transpose(1, 2)).transpose(1, 2)
        y = (y + t + cnn + att).tanh()
        cnn_out.copy_(y[..., -1:])
        att_out.copy_(y.mean(-1, keepdim=True))
        return y

    def _wave(self, codes, final, cache):
        if isinstance(self.flow, FlowGraph):
            self.flow.canonical_chunk = not final and len(codes) == 28
        x = self.embedding(codes).T.repeat_interleave(2, -1)
        if not final:
            x = x[:, :-6] + x[:, 6:] * 0.1
        x = x.repeat(2, 1, 1)
        for i, t in enumerate(self.times):
            velocity = self.flow(x, t, None, *cache[i], self.cnn_out, self.att_out)
            x = x + velocity * 0.1
            cache[i][0].copy_(self.cnn_out)
            cache[i][1].copy_(self.att_out)
        return self.hift(x[0].T).tanh().flatten()

    @torch.inference_mode()
    def run(self):
        sampler = UnitSampler(0, 1, 2, 3, (), frozenset(range(4)), (10, 11))
        slots = SlotDecoder(4, 5, 6, 7, frozenset({8}), 9)
        opts = DuplexOptions(temperature=0)
        positions = torch.empty(3, 8, dtype=torch.long, device=self.device)
        start = delta = 0
        traces, calls, frames = [], [], []
        for i, grid in enumerate([(8, 8), (4, 16), (16, 4)]):
            ids = [20, 12, 13, 14, 15, 21, 22 + i, 25 + i]
            canvas = Canvas.build(start, delta, ids, [grid], 20, 21)
            apply_canvas_positions(positions, [{"canvas_positions": canvas.slice(start, 8)}], [8])
            hidden = self.thinker(torch.tensor(ids, device=self.device), positions)
            logits = self.head(hidden)
            text, argument = (logits[[6, 7], 12:].argmax(-1) + 12).tolist()
            generated = [sampler.speak]
            for token in (text, 2, 4, 5, 10, argument, 11, 8, 6):
                scores = torch.full_like(logits[0], -10)
                scores[token] = 10
                generated.append(slots.sample(scores, generated, sampler, opts, None))
            unit = parse_unit(generated, spoken_end=4, stop=6, listen=0)
            assert unit is not None
            calls.append((generated[unit.spoken], generated[unit.non_spoken]))
            source = self.thinker.static[1] if self.thinker.graph is not None else positions
            traces.append(source.tolist())
            start, delta = start + len(ids) + len(generated), canvas.delta
            frames.append(self.talker(hidden[-1]).clone())
        codes = torch.cat([*frames[:-1], frames[-1][:7]])
        cache = self.cnn_out.new_zeros(10, 2, *self.cnn_out.shape)
        waves = [self._wave(codes[i : i + 28], False, cache) for i in (0, 25)]
        waves.append(self._wave(codes[50:], True, cache))
        return traces, calls, torch.cat(waves).cpu(), len(waves[-1]), codes.cpu()
