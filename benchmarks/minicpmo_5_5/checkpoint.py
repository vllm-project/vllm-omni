# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checkpoint benchmark using the duplex engine and worker-local counters."""

import asyncio
import time
from contextlib import suppress
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


class StageProbe:
    """One benchmark engine per mode. Observe only warm work on each worker."""

    def start_stage_probe(self, stage):
        self.probe_stage = stage
        self.probe_positions = []
        self.probe_replays = self.probe_eager = self.encoder_replays = 0
        if stage == 0:
            from vllm.compilation.cuda_graph import CUDAGraphWrapper

            def replay(original):
                original()
                self.probe_replays += 1

            for wrapper in list(CUDAGraphWrapper._all_instances):
                for entry in wrapper.concrete_cudagraph_entries.values():
                    if entry.cudagraph is not None:
                        entry.cudagraph.replay = partial(replay, entry.cudagraph.replay)

            def replay_encoder(original):
                original()
                self.encoder_replays += 1

            encoder = getattr(self.model_runner.model.thinker, "_duplex_audio_cuda_graph_encoder", None)
            if encoder is not None:
                for graph, _ in encoder._graphs.values():
                    graph.replay = partial(replay_encoder, graph.replay)

            def observe(module, args, kwargs, output):
                n = sum(kwargs["seq_token_counts"])
                self.probe_positions.append(kwargs["positions"][..., :n].clone())
                if self.probe_replays == self.probe_previous:
                    self.probe_eager += 1
                self.probe_previous = self.probe_replays

            self.probe_previous = 0
            self.model_runner.model.register_forward_hook(observe, with_kwargs=True)
        self.probe_before = self._stage_counts()
        return True

    def _stage_counts(self):
        if self.probe_stage == 0:
            return self.probe_replays, self.probe_eager
        if self.probe_stage == 1:
            from vllm_omni.worker.talker_cuda_graph import NARROW_STATS

            return NARROW_STATS["graph_replays"], NARROW_STATS["eager_fallbacks"]
        graph = self.model_runner.model.backend.flow_graph
        return (graph.graph_replays, graph.eager_fallbacks) if graph else (0, 0)

    def read_stage_probe(self):
        counts = [a - b for a, b in zip(self._stage_counts(), self.probe_before, strict=True)]
        if self.model_runner.model_config.enforce_eager:
            counts[1] = 0
        return counts, [v.tolist() for v in self.probe_positions], self.encoder_replays


async def _turn(engine, model, frames):
    from vllm_omni.clients.duplex import AUDIO_DELTA_TYPES
    from vllm_omni.clients.inline_duplex import InlineDuplexClient
    from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config

    tool = {"type": "function", "name": "color", "parameters": {"type": "object", "properties": {}}}
    config = create_duplex_session_config(
        temperature=0.0,
        instructions="Call color once and describe the frames aloud in one short sentence.",
        extra_body={"clock": "input", "force_listen_count": 2, "ls_speak_threshold": 0.0, "realtime_tools": [tool]},
    )
    durations, calls, chunks = [], [], []
    async with InlineDuplexClient(engine, model=model, config=config) as client:
        events = client.events()
        speech_id = None
        finished = False
        for i in range(16):
            start = time.perf_counter()
            event, _ = await asyncio.gather(
                anext(events), client.append_audio(bytes(32000), video_frames=[frames[i % len(frames)]])
            )
            while True:
                raw = event.raw
                kind = raw["type"]
                if kind == "error":
                    raise RuntimeError(raw["error"])
                if kind == "response.output_item.done" and raw["item"]["type"] == "function_call":
                    call = raw["item"]
                    calls.append((call["name"], call["arguments"]))
                    await client.send_function_call_output(call["call_id"], "{}")
                if kind in AUDIO_DELTA_TYPES and (pcm := event.audio):
                    speech_id = event.response_id
                    chunks.append(pcm)
                if kind == "response.done" and chunks and event.response_id == speech_id:
                    if raw["response"]["status"] != "completed":
                        raise RuntimeError(raw["response"]["status"])
                    finished = True
                if kind == "input_audio_buffer.processed":
                    failed = {"cancelled", "aborted", "timed_out", "dropped"}
                    if raw.get("decision") == "rejected" or any(unit["decision"] in failed for unit in raw["units"]):
                        raise RuntimeError(raw)
                    durations.append(1000 * (time.perf_counter() - start))
                    break
                event = await anext(events)
            if finished:
                pcm = torch.frombuffer(bytearray(b"".join(chunks)), dtype=torch.int16).float() / 32768
                return durations, calls, pcm, len(chunks[-1]) // 2
    raise RuntimeError("No completed speech response through the final flush in 16 input units")


async def checkpoint_run(model, config, stage, iterations):
    from PIL import Image
    from vllm.utils.system_utils import set_env_var

    from vllm_omni.clients.duplex import image_data_url
    from vllm_omni.entrypoints.duplex_omni import DuplexOmni
    from vllm_omni.transformers_utils.repo_utils import hf_api

    if not Path(model).is_dir():
        model = hf_api().snapshot_download(model)
    frames = []
    for size, color in [((224, 224), "red"), ((320, 180), "green"), ((180, 320), "blue")]:
        with BytesIO() as image:
            Image.new("RGB", size, color).save(image, "JPEG")
            frames.append(image_data_url(image.getvalue()))
    peak = {"0": 0.0, "1": 0.0}

    async def sample_memory():
        while True:
            for gpu in peak:
                peak[gpu] = max(peak[gpu], torch.cuda.device_memory_used(int(gpu)) / 2**20)
            await asyncio.sleep(0.01)

    with set_env_var("VLLM_USE_BREAKABLE_CUDAGRAPH", "0"), TemporaryDirectory() as temp:
        path = Path(temp) / "sweep.yaml"
        path.write_text(config)
        engine = DuplexOmni(
            model=model,
            deploy_config=str(path),
            trust_remote_code=True,
            stage_init_timeout=1800,
            init_timeout=1800,
            worker_extension_cls=f"{__name__}.StageProbe",
        )
        try:
            await asyncio.wait_for(_turn(engine, model, frames), 300)
            for idx in {0, stage}:
                await engine.collective_rpc("start_stage_probe", args=(idx,), stage_ids=[idx])
            monitor = asyncio.create_task(sample_memory())
            timings, calls, waves = [], [], []
            try:
                for _ in range(iterations):
                    elapsed, tools, audio, tail = await asyncio.wait_for(_turn(engine, model, frames), 300)
                    timings.extend(elapsed)
                    calls.append(tools)
                    waves.append(audio)
            finally:
                monitor.cancel()
                with suppress(asyncio.CancelledError):
                    await monitor
            rank_zero = (await engine.collective_rpc("read_stage_probe", stage_ids=[0]))[0][0]
            counts, positions, encoder_replays = rank_zero
            if stage:
                counts = (await engine.collective_rpc("read_stage_probe", stage_ids=[stage]))[0][0][0]
            return (
                timings,
                peak,
                (*counts, encoder_replays),
                (positions, calls if any(calls) else [], torch.cat(waves), tail, None),
            )
        finally:
            await engine.aclose()
