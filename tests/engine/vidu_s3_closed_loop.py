# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A Vidu S3 duplex session wired to a real diffusion stage, for robustness tests.

The orchestrator, plugin, step scheduler, AR runner and pipeline are the real
ones; only the networks are fake. Every input carries its own identity, so a
test can tell exactly which speech, frame, prompt and image reached the model:

* sample ``n`` of the client's speech has the value ``n / 2**24``;
* camera frame and image ``n`` is one flat color, see :func:`color_of`;
* prompt ``n`` is embedded as the number ``n``.

Nothing runs on its own. The test decides when the stage steps, how many
interactions it takes first and when a prompt finishes encoding, so any
interleaving can be replayed from a seed.
"""

from __future__ import annotations

import asyncio
import io
from concurrent.futures import Future

import numpy as np
import pybase64 as base64
import torch
from PIL import Image

from tests.diffusion.models.vidu_s3.test_vidu_s3_unit_stream import _pipeline, _Stage
from tests.engine.test_duplex_orchestrator import _drain_events
from tests.engine.test_orchestrator import FakeStageClient
from tests.helpers.stage_metadata import stage_metadata_for_client
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.diffusion.data import DIFFUSION_REQUEST_LIFECYCLE_KEY, DIFFUSION_REQUEST_STARTED, DiffusionOutput
from vllm_omni.diffusion.models.vidu_s3 import pipeline_vidu_s3 as vidu
from vllm_omni.diffusion.models.vidu_s3 import unit_stream
from vllm_omni.diffusion.models.vidu_s3.rollout import UNIT_KEY
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched import step_scheduler
from vllm_omni.diffusion.stage_diffusion_client import OmniMsgpackDecoder, OmniMsgpackEncoder
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.messages import (
    CloseDuplexSessionMessage,
    DuplexSessionCommandMessage,
    OpenDuplexSessionMessage,
)
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator
from vllm_omni.engine.messages import ErrorMessage
from vllm_omni.engine.stage_pool import StagePool
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.vidu_s3.duplex.plugin import ViduS3AvatarDuplexPlugin, ViduS3EditingDuplexPlugin
from vllm_omni.outputs import OmniRequestOutput

SAMPLE_SCALE = 2.0**24
UNIT_SAMPLES = 24000
#: Images from this number on decode fine, but the fake VAE refuses them.
UNUSABLE = 60000


def color_of(number: int) -> tuple[int, int, int]:
    return number % 256, number // 256, 77


def number_of(pixels: torch.Tensor) -> int:
    """The image number of a flat ``[3, ...]`` tensor in ``[-1, 1]``."""
    red, green = ((pixels[channel].mean().item() + 1) * 127.5 for channel in (0, 1))
    return round(red) + 256 * round(green)


def png(number: int, size: tuple[int, int] = (16, 16)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", size, color_of(number)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def broken_png() -> str:
    """A PNG with a good header and no pixels."""
    return base64.b64encode(base64.b64decode(png(1))[:-30]).decode("ascii")


def prompt_number(text: str) -> int:
    return int(text.rsplit(" ", 1)[1])


class _Encoder:
    """The prompt encoder thread of one rollout. The test finishes its jobs."""

    def __init__(self, **_options) -> None:
        self.jobs: list[tuple[Future, str]] = []
        #: Prompts whose last encode failed.
        self.failed: set[int] = set()

    def submit(self, encode, text: str) -> Future:
        job: Future = Future()
        self.jobs.append((job, text))
        return job

    def shutdown(self, *, wait: bool, cancel_futures: bool) -> None:
        assert wait and cancel_futures
        for job, _ in self.jobs:
            job.cancel()
        self.jobs.clear()

    def finish(self, *, fail: bool = False) -> bool:
        """Finish the oldest job the stage still waits for."""
        while self.jobs:
            job, text = self.jobs.pop(0)
            if not job.set_running_or_notify_cancel():
                continue
            number = prompt_number(text)
            if fail:
                self.failed.add(number)
                job.set_exception(ValueError("the encoder failed"))
            else:
                self.failed.discard(number)
                job.set_result(embed([text]))
            return True
        return False


def embed(texts: list[str]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    prompts = [torch.full((1, 2, 4), float(prompt_number(text))) for text in texts]
    return prompts, [torch.ones(1, 2, dtype=torch.bool) for _ in texts]


class _Clock:
    """The scheduler's clock. It moves only with the stage."""

    now = 0.0

    def monotonic(self) -> float:
        return self.now


class StageClient(FakeStageClient):
    """One stage replica. It works only inside :meth:`tick`."""

    def __init__(self, tmp_path, monkeypatch, task: str, clock: _Clock) -> None:
        super().__init__(stage_type="diffusion", final_output=True)
        self.default_sampling_params = OmniDiffusionSamplingParams(
            seed=0, num_inference_steps=1, extra_args={"backbone_resolution": "384"}
        )
        self.task = task
        self.clock = clock
        tmp_path.mkdir()
        self.pipe, _ = _pipeline(tmp_path, monkeypatch, task)
        monkeypatch.setattr(unit_stream, "ThreadPoolExecutor", _Encoder)
        monkeypatch.setattr(self.pipe, "_encode_text", lambda texts, _: embed(texts))
        monkeypatch.setattr(self.pipe, "_encode_update", lambda text: embed([text]))
        self._watch_model()
        self.stage = _Stage(self.pipe)
        self.free_pages = self.stage.free_pages
        self.rpcs: list[tuple[str, dict, asyncio.Future]] = []
        self.started: set[str] = set()
        #: What the model holds: the prompt and images it last rendered with.
        self.prompt: int | None = None
        self.images: list[int] = []
        #: Camera frame numbers of every unit the model consumed: ``(request_id, frames)``.
        self.sources: list[tuple[str, list[int]]] = []
        #: Makes the next step fail like a model error.
        self.fail_next_step = False
        #: Makes the stage refuse interactions.
        self.refuse_interactions = False

    @property
    def encoder(self) -> _Encoder:
        if self.pipe._condition_executor is None:
            self.pipe._condition_executor = _Encoder()
        return self.pipe._condition_executor

    def _watch_model(self) -> None:
        codec = self.pipe.vae
        encode_chunk = codec.encode_chunk
        infer = self.pipe.backbone.infer

        def encode(pixels, *, image=False):
            number = number_of(pixels[0])
            if number >= UNUSABLE:
                raise ValueError("the VAE cannot take this image")
            return torch.full((1, 48, 1, pixels.size(-2) // 16, pixels.size(-1) // 16), float(number))

        def encode_source(pixels):
            frames = [number_of(pixels[0, :, index]) for index in range(pixels.size(2))]
            self.sources.append((self.pipe._active_session, frames))
            return encode_chunk(pixels)

        def watched_infer(request, *, ar_kv):
            if self.fail_next_step:
                self.fail_next_step = False
                raise RuntimeError("the model failed")
            if request.prompt is not None:
                self.prompt = int(request.prompt.flatten()[0])
            if self.task == "avatar":
                self.images = [int(request.cond_video_latent.flatten()[0])]
            elif request.mode == "prefill":
                self.images = [int(latent.flatten()[0]) for latent in request.reference_latents]
            return infer(request, ar_kv=ar_kv)

        codec.encode = encode
        codec.encode_chunk = encode_source
        self.pipe.backbone.infer = watched_infer

    async def add_request_async(self, *args, **kwargs) -> None:
        await super().add_request_async(*args, **kwargs)
        request_id, prompt, params = args[:3]
        self.stage.scheduler.add_request(
            OmniDiffusionRequest(prompt=prompt, request_id=request_id, sampling_params=params)
        )

    async def submit_interaction_async(self, request_id: str, interaction: dict) -> None:
        answer = asyncio.get_running_loop().create_future()
        self.rpcs.append((request_id, interaction, answer))
        await answer

    async def abort_requests_async(self, request_ids: list[str]) -> None:
        await super().abort_requests_async(request_ids)
        for request_id in request_ids:
            self.stage.abort(request_id)

    def _take_interaction(self) -> None:
        request_id, interaction, answer = self.rpcs.pop(0)
        error: Exception | None = None
        try:
            if self.refuse_interactions:
                raise RuntimeError("the stage refused the interaction")
            if self.stage.scheduler.get_request_state(request_id) is None:
                raise ValueError(f"No active request state for interaction: {request_id!r}")
            message = OmniMsgpackDecoder().decode(OmniMsgpackEncoder().encode(interaction))
            self.stage.runner.submit_interaction(request_id, message)
            self.stage.scheduler.notify_interaction(request_id)
        except (RuntimeError, ValueError) as exc:
            error = exc
        if answer.done():
            return
        if error is None:
            answer.set_result(None)
        else:
            answer.set_exception(error)

    def tick(self, *, interactions: int = 1) -> list[OmniRequestOutput]:
        """Take up to ``interactions`` queued interactions, then run one scheduler step."""
        for _ in range(min(interactions, len(self.rpcs))):
            self._take_interaction()
        self.clock.now += 0.03
        scheduled = self.stage.scheduler.schedule()
        if scheduled.is_empty and not scheduled.finished_req_ids:
            return []
        outputs = []
        for request_id in scheduled.scheduled_request_ids:
            if request_id not in self.started:
                self.started.add(request_id)
                outputs.append(_notice(request_id, {DIFFUSION_REQUEST_LIFECYCLE_KEY: DIFFUSION_REQUEST_STARTED}))
        try:
            output = self.stage.runner.execute_stepwise(scheduled)
        except RuntimeError as exc:
            # What the engine loop does with a failed step.
            output = BatchRunnerOutput.from_list(
                [
                    RunnerOutput(request_id=request_id, finished=True, result=DiffusionOutput.from_exception(exc))
                    for request_id in scheduled.scheduled_request_ids
                ]
            )
        self.stage.scheduler.update_from_output(scheduled, output)
        for request_id in scheduled.scheduled_request_ids:
            result = output.get_request_output(request_id).result
            if result.error:
                failed = _notice(request_id, {}, finished=True)
                failed.error = result.error
                outputs.append(failed)
            elif result.output is None:
                outputs.append(_notice(request_id, result.custom_output or {}))
            else:
                payload = vidu.vidu_s3_post_process(result.output)["payload"]
                media: dict[str, object] = {"metadata": result.output["metadata"]}
                if "audio" in payload:
                    media["audio"] = payload["audio"]
                outputs.append(
                    OmniRequestOutput.from_diffusion(
                        request_id=request_id,
                        images=[payload["video"]],
                        multimodal_output=media,
                        final_output_type="video",
                        finished=False,
                    )
                )
        return outputs


def _notice(request_id: str, custom: dict, *, finished: bool = False) -> OmniRequestOutput:
    output = OmniRequestOutput.from_diffusion(request_id=request_id, images=[], finished=finished)
    output.custom_output = custom
    return output


class Client:
    """One client session: what it sent, and every event it got back."""

    def __init__(self, loop: ClosedLoop, session_id: str, first_input: int) -> None:
        self.loop = loop
        self.session_id = session_id
        self.buffer = DuplexOutputBuffer(max_bytes=64 * 1024 * 1024, max_events=4096)
        self.events: list[dict] = []
        self.first_input = first_input
        self.samples = first_input
        self.frames = first_input
        self.appends = 0
        self.items = 0
        #: Where a cancel or clear dropped the input that was not rendered yet: ``(position, input kept before it)``.
        self.cuts: list[tuple[int, int]] = []

    @property
    def alive(self) -> bool:
        return self.loop.orchestrator.session_manager.get(self.session_id) is not None

    @property
    def runner(self):
        return self.loop.orchestrator.session_manager.runners[self.session_id]

    async def send(self, command: commands.DuplexCommand) -> None:
        """Hand over one command without waiting for the session to act on it."""
        message = DuplexSessionCommandMessage(session_id=self.session_id, command=command)
        assert await self.loop.orchestrator._dispatch_message(message)

    async def prompt(self, number: int) -> None:
        await self.send(commands.UpdateSession(patch={"instructions": f"prompt {number}"}))

    async def image(self, *numbers: int, data: str | None = None) -> None:
        images = [data] if data is not None else [png(number) for number in numbers]
        content = [{"type": "input_image", "image_url": f"data:image/png;base64,{image}"} for image in images]
        self.items += 1
        item = {"id": f"image-{self.items}", "type": "message", "role": "user", "content": content}
        await self.send(commands.CreateItem(item=item))

    async def speech(self, samples: int) -> None:
        numbers = np.arange(self.samples + 1, self.samples + samples + 1, dtype=np.float64)
        self.samples += samples
        self.appends += 1
        audio = (numbers / SAMPLE_SCALE).astype("<f4").tobytes()
        await self.send(commands.AppendAudio(audio=audio, format="pcm_f32le", sample_rate_hz=48000, is_speech=True))

    async def camera(self, count: int) -> None:
        frames = tuple(png(self.frames + index + 1) for index in range(count))
        self.frames += count
        self.appends += 1
        await self.send(commands.AppendAudio(video_frames=frames, format="pcm_f32le"))

    async def media(self, units: int = 1) -> None:
        """Enough input for at least ``units`` chunks."""
        if self.loop.task == "avatar":
            await self.speech(units * UNIT_SAMPLES)
        else:
            await self.camera(units * 4)

    async def cancel(self, command: commands.DuplexCommand | None = None) -> None:
        # Avatar keeps the speech that does not fill a unit yet; Editing starts over.
        self.cuts.append((self.position, UNIT_SAMPLES - 1 if self.loop.task == "avatar" else 0))
        await self.send(command or commands.CancelResponse())

    async def clear(self) -> None:
        self.cuts.append((self.position, 0))
        await self.send(commands.ClearInput())

    @property
    def position(self) -> int:
        return self.samples if self.loop.task == "avatar" else self.frames

    async def collect(self) -> list[dict]:
        """Read what the server sent since the last call."""
        new = []
        for event in await _drain_events(self.buffer, self.loop.output_q):
            if isinstance(event, ErrorMessage):
                event = {"type": "engine.error", "message": event.error}
            new.append(event if isinstance(event, dict) else event.to_realtime())
        self.events.extend(new)
        return new

    def of_type(self, kind: str) -> list[dict]:
        return [event for event in self.events if event["type"] == kind]

    @property
    def deltas(self) -> list[dict]:
        return self.of_type("response.output_audio.delta")

    @property
    def error_codes(self) -> list[str]:
        return [event["error"]["code"] for event in self.of_type("error")]

    @property
    def outcomes(self) -> list[dict]:
        return [update for delta in self.deltas for update in delta["video"].get("updates", ())]


class ClosedLoop:
    """The orchestrator and its stage replicas; the test turns the crank."""

    def __init__(self, tmp_path, monkeypatch, task: str, *, replicas: int = 1) -> None:
        self.task = task
        self.waves: list[np.ndarray] = []
        plugin_cls = ViduS3AvatarDuplexPlugin if task == "avatar" else ViduS3EditingDuplexPlugin
        clock = _Clock()
        monkeypatch.setattr(step_scheduler, "time", clock)
        self.stages = [StageClient(tmp_path / str(index), monkeypatch, task, clock) for index in range(replicas)]
        self.rpc_q: asyncio.Queue = asyncio.Queue()
        self.output_q: asyncio.Queue = asyncio.Queue()
        pool = StagePool(0, self.stages)
        placement = {}
        if replicas > 1:
            placement = {"max_sessions": replicas, "replica_policy": "least_sessions", "max_sessions_per_replica": 1}
        self.plugin = plugin_cls(self._encode_audio)
        self.orchestrator = DuplexOrchestrator(
            request_async_queue=asyncio.Queue(),
            output_async_queue=self.output_q,
            rpc_async_queue=self.rpc_q,
            stage_pools=[pool],
            stage_metadata=[stage_metadata_for_client(0, pool.stage_client)],
            plugin=self.plugin,
            duplex_session_config=DuplexSessionRuntimeConfig(
                reaper_interval_s=0.01, max_pending_output_bytes_per_session=64 * 1024 * 1024, **placement
            ),
            model_config=None,
        )

    def _encode_audio(self, wave, sample_rate, response_format, speed) -> str:
        del sample_rate, response_format, speed
        self.waves.append(np.array(wave))
        return f"wave {len(self.waves) - 1}"

    def wave_of(self, delta: dict) -> np.ndarray:
        """The client's sample numbers that play under a chunk; 0 is silence."""
        wave = self.waves[int(delta["delta"].split()[1])].astype(np.float64)
        return np.rint(wave * SAMPLE_SCALE).astype(np.int64)

    async def open(
        self, session_id: str = "vidu", *, prompt: int = 1, image: int | None = 1, first_input: int = 0, **extra
    ) -> Client:
        client = Client(self, session_id, first_input)
        config = DuplexSessionConfig(
            model="vidu-s3",
            modalities=["audio"],
            instructions=f"prompt {prompt}",
            response_format="pcm",
            extra_body={"clock": "input", **extra},
        )
        message = OpenDuplexSessionMessage(
            control_id=f"open-{session_id}", session_id=session_id, output_buffer=client.buffer, session_config=config
        )
        await self.orchestrator._dispatch_message(message)
        result = await asyncio.wait_for(self.rpc_q.get(), timeout=2.0)
        assert client.alive, result
        if image is not None:
            await client.image(image)
        return client

    def replica_of(self, client: Client) -> int:
        """The stage replica that serves a session."""
        replica = self.orchestrator.replica_placement.route(client.session_id, 0)
        assert replica is not None
        return replica

    async def yield_to_session(self, turns: int) -> None:
        for _ in range(turns):
            await asyncio.sleep(0)

    async def settle(self) -> None:
        """Let every session finish what it can do without the stage."""
        manager = self.orchestrator.session_manager
        quiet = 0
        while quiet < 4:
            busy = any(not task.done() for task in manager._dispatched_control_tasks)
            for runner in manager.runners.values():
                tasks = [*runner.tasks.append_tasks, *runner._background_tasks]
                busy = busy or not runner._mailbox.empty() or any(not task.done() for task in tasks)
            quiet = 0 if busy else quiet + 1
            await asyncio.sleep(0.0005)

    async def tick(self, replica: int = 0, *, interactions: int = 1) -> bool:
        """Run one stage step and route what it produced."""
        outputs = self.stages[replica].tick(interactions=interactions)
        if outputs:
            await self.orchestrator._handle_processed_outputs(0, replica, outputs)
        return bool(outputs)

    async def run(self, *, max_ticks: int = 5000) -> None:
        """Finish every prompt encode and step the stages until nothing is left to do."""
        idle = 0
        for _ in range(max_ticks):
            progressed = False
            for replica, stage in enumerate(self.stages):
                progressed |= stage.encoder.finish()
                progressed |= bool(stage.rpcs)
                progressed |= await self.tick(replica)
            await self.settle()
            idle = 0 if progressed else idle + 1
            if idle == 3:
                return
        raise AssertionError("the stage never became idle")

    async def close(self, client: Client) -> None:
        message = CloseDuplexSessionMessage(control_id="close", session_id=client.session_id, reason="test")
        await self.orchestrator._dispatch_message(message)

    def assert_nothing_left(self) -> None:
        """Every session is gone, and so is everything it held here and on the stage."""
        orchestrator = self.orchestrator
        assert not orchestrator.session_manager.runners
        assert not orchestrator._diffusion_streams.open_request_ids
        assert not orchestrator.request_states
        assert not self.plugin._pending_conditions
        assert not self.plugin.data_plane._requests
        for stage in self.stages:
            assert stage.stage.free_pages == stage.free_pages
            assert not stage.stage.runner.state_cache
            assert stage.pipe._active_session is None

    async def shutdown(self) -> None:
        await self.orchestrator.session_manager.shutdown()


__all__ = ["UNIT_KEY", "UNIT_SAMPLES", "UNUSABLE", "Client", "ClosedLoop", "broken_png", "png"]
