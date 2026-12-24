"""Two TP4 groups cooperate on the last Pro Euler evaluation (experimental)."""
from __future__ import annotations

import math
import os
import torch
import torch.distributed as dist

from .moe_backbone import AvatarSpatialHistory, AvatarWindow


class Received(tuple):
    def wait_ready(self):
        if self.work is not None:
            self.work.wait()
            self.wire.record_stream(torch.npu.current_stream(self.wire.device))
            if getattr(self, "restore", None) is not None:
                self.restore()
                self.restore = None
            self.work = self.wire = None


def unpack(wire, shapes):
    return tuple(t.view(shape) for t, shape in zip(wire.split([math.prod(s) for s in shapes]), shapes, strict=True))


class EulerTail:
    def __init__(self, groups, peer, producer, device, windows, cut=16):
        self.forward, self.reverse, self.control = groups
        self.peer, self.producer, self.device, self.windows, self.cut = peer, producer, device, windows, cut
        self.side = torch.npu.Stream(device=device)
        self.active = False
        self.caption = None
        self.history_batch = 2 if os.environ.get("VIDU_PRO_PAIR_HISTORY") == "1" else 1
        self.queue = []
        self.spatial_wire = os.environ.get("VIDU_PRO_SPATIAL_WIRE") == "1"
        self.remaining = 0
        self.events = [] if os.environ.get("VIDU_PRO_WINDOW_EVENTS") == "1" and dist.get_rank() in (0, 4) else None
        self.delta_meta = os.environ.get("VIDU_PRO_DELTA_WIRE_META") == "1"
        self.cached_meta = None
        self.meta_flag = torch.empty(1, dtype=torch.int32, device="cpu") if self.delta_meta else None

    def mark(self, chunk, label):
        if self.events is not None:
            e = torch.npu.Event(enable_timing=True)
            e.record()
            self.events.append((chunk, label, e))

    def finish_events(self):
        if self.events:
            self.events[-1][2].synchronize()
            origin = self.events[0][2]
            print("VIDU_WINDOW_EVENTS", dist.get_rank(), " ".join(
                f"{i}:{label}:{origin.elapsed_time(e):.3f}" for i, label, e in self.events), flush=True)

    def exchange_meta(self, meta, src):
        if self.delta_meta:
            if self.producer:
                self.meta_flag.fill_(int(meta != self.cached_meta))
            dist.broadcast(self.meta_flag, src=src, group=self.control)
            if not self.meta_flag.item():
                return self.cached_meta
        payload = [meta]
        dist.broadcast_object_list(payload, src=src, group=self.control)
        self.cached_meta = payload[0]
        return payload[0]

    def send(self, model, video, x, workspace, caption, prefix):
        chunk = model.chunk_index
        old = model.history[self.cut:]
        sample = old[0][-1]
        shapes = tuple(tuple(t.shape) for t in sample[:5])
        initial = chunk == 2
        changed = self.caption is not caption
        self.caption = caption
        audio = [layer["audio"] for layer in workspace.layers[self.cut:]]
        fields = [video.contiguous().view(torch.bfloat16), x, *(t for entry in audio for t in entry)]
        if changed:
            fields.extend(t for entry in caption[self.cut:] for t in entry)
        assert all(t.dtype == torch.bfloat16 for t in fields)
        body = torch.cat([t.flatten() for t in fields])
        self.mark(chunk, "ready")
        initial_info = [(tuple(tuple(t.shape) for t in c[:5]), c.video_start) for c in old[0]] if initial else []
        meta = (initial_info, changed, tuple(video.shape), [tuple(t.shape) for t in fields])
        self.exchange_meta(meta, dist.get_rank())
        if initial:
            for layer in old:
                for c in layer:
                    dist.send(torch.cat([t.flatten() for t in c[:5]]), dst=self.peer, group=self.forward)
        dist.isend(body, dst=self.peer, group=self.forward).wait()
        self.mark(chunk, "sent")
        counts = [len(c.key) // (video.shape[-1]*video.shape[-2]) for c in old[0]]
        total = sum(counts) + 3
        start, keep = 0, []
        for j, count in enumerate((*counts, 3)):
            if total > model.cache_frames and start >= model.sink_frames:
                total -= count
            else:
                keep.append(j)
            start += count
        pending = [tuple(h[j] for j in keep) for h in prefix]
        if chunk == self.windows:
            return tuple(pending)  # No subsequent decode in this request.
        wire_shapes = (((*shapes[0][:-1], 96), *shapes[1:]) if self.spatial_wire else shapes)
        elements = sum(math.prod(s) for s in wire_shapes)
        for offset in range(0, len(old), self.history_batch):
            layers = old[offset:offset+self.history_batch]
            with torch.npu.stream(self.side):
                wire = sample.key.new_empty(elements * len(layers))
                work = dist.irecv(wire, src=self.peer, group=self.reverse)
            for j, (layer, part) in enumerate(zip(layers, wire.split(elements), strict=True)):
                key, val, ak, av, temporal = unpack(part, wire_shapes)
                restore = None
                if self.spatial_wire:
                    from vllm_omni.platforms.npu.models.vidu_s3_rotary import write_history_time
                    spatial = key
                    key = key.new_empty(shapes[0])
                    phases = workspace.positions.video
                    identity = model.vidu_blocks[self.cut+offset+j].self_attention.r_embed.weight[0]
                    def restore(key=key, spatial=spatial, temporal=temporal, phases=phases, identity=identity):
                        key[..., 32:].copy_(spatial)
                        write_history_time(key, temporal, phases.cos, phases.sin, identity)
                latest = AvatarSpatialHistory(key, val, ak, av, temporal, sum(len(c.key) for c in layer))
                history = Received((*layer, latest)[j] for j in keep)
                history.restore = restore
                history.work, history.wire = work, wire
                pending.append(history)
        return tuple(pending)

    def publish(self, current):
        if not self.active:
            return
        self.queue.append((current.key[..., 32:], *current[1:5]) if self.spatial_wire else current[:5])
        self.remaining -= 1
        if len(self.queue) < self.history_batch and self.remaining:
            return
        self.side.wait_stream(torch.npu.current_stream(self.device))
        with torch.npu.stream(self.side):
            fields = [t for entry in self.queue for t in entry]
            for t in fields:
                t.record_stream(self.side)
            wire = torch.cat([t.flatten() for t in fields])
            dist.isend(wire, dst=self.peer, group=self.reverse).wait()
        self.queue.clear()

    def receive(self, model, chunk, audio):
        self.mark(chunk, "enter")
        early_meta = (os.getenv("VIDU_PRO_EARLY_HANDOFF_META") == "1"
                      and os.getenv("VIDU_PRO_FEEDBACK_SIDE") == "1" and chunk > 2)
        # CPU-only shape exchange can run while the previous main-stream
        # work is draining. Keep the device fence before posting the receive.
        meta = self.exchange_meta(None, self.peer) if early_meta else None
        if os.getenv("VIDU_PRO_FEEDBACK_SIDE") == "1":
            main = torch.npu.current_stream(self.device)
            main.wait_stream(self.side)
            if os.getenv("VIDU_PRO_DEVICE_HANDOFF_FENCE") != "1" or chunk <= 2 or chunk % 4 == 0:
                main.synchronize()
        elif model.compact_tail:
            # The current stream carries the causal tail-frame re-encode.
            # The separate media stream only reads already-produced tiles.
            torch.npu.current_stream(self.device).synchronize()
        else:
            torch.npu.synchronize(self.device)
        self.mark(chunk, "synced")
        init, changed, video_shape, shapes = meta if early_meta else self.exchange_meta(None, self.peer)
        def receive(elements):
            wire = torch.empty(elements, device=self.device, dtype=torch.bfloat16)
            dist.irecv(wire, src=self.peer, group=self.forward).wait()
            return wire
        if init:
            model.history = tuple(tuple(AvatarSpatialHistory(
                *unpack(receive(sum(math.prod(s) for s in specs)), specs), start
            ) for specs, start in init) for _ in model.vidu_blocks)
            model.chunk_index = chunk
        assert model.chunk_index == chunk
        fields = iter(unpack(receive(sum(math.prod(s) for s in shapes)), shapes))
        self.mark(chunk, "input")
        video = next(fields).view(torch.float32).view(video_shape)
        model.split_boundary = next(fields)
        workspace = AvatarWindow(None, [{"audio": (next(fields), next(fields), next(fields))} for _ in model.vidu_blocks])
        if changed:
            self.caption = [(next(fields), next(fields)) for _ in model.vidu_blocks]
        assert next(fields, None) is None and self.caption
        self.active = chunk < self.windows
        self.remaining = len(model.vidu_blocks)
        try:
            # Only len(prompt) is read when complete per-layer caption KV is supplied.
            velocity = model.forward_with_context(video, self.caption[0][0], .75, audio=audio, source=None,
                references=(), commit=True, caption_cache=self.caption, avatar_window=workspace)
        finally:
            model.split_boundary = None
            self.active = False
        result = (video + (-.75)*velocity).contiguous()
        self.mark(chunk, "tail")
        return result
