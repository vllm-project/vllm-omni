# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Realtime transport and composition root for the single-model gateway."""

import argparse
import asyncio
import json
import os
import uuid
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientSession, ClientTimeout, web

from apps.vlive.core.audio.pcm import SAMPLE_RATE, UNIT_MS
from apps.vlive.core.audio.speech import CLIENT_VAD

from .adapters.base import load_adapter
from .session.audio_input import silero_factory
from .session.journal import Journal, private_root, trace_mode
from .session.runtime import AgentSession


async def chat_completion(http: ClientSession, url: str, model: str, body: dict, journal: Journal) -> dict:
    """The shared HTTP callback supplied to adapters by the gateway."""
    request_id = uuid.uuid4().hex

    raw = json.dumps(dict(body, model=model))
    parts = [
        part.get("type")
        for message in body.get("messages", [])
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"]
        if isinstance(part, dict)
    ]
    journal.record(
        "model_request",
        request_id=request_id,
        body=raw,
        audio_parts=parts.count("input_audio"),
        image_parts=parts.count("image_url"),
    )
    try:
        async with http.post(
            url + "/v1/chat/completions", data=raw.encode(), headers={"Content-Type": "application/json"}
        ) as response:
            text = await response.text()
            journal.record("model_response", request_id=request_id, status=response.status, body=text)
            response.raise_for_status()
            return (await response.json())["choices"][0]
    except (Exception, asyncio.CancelledError) as exc:
        journal.record("model_error", request_id=request_id, error=type(exc).__name__)
        raise


def create_session(send, infer, tools, *, adapter=None, **kwargs):
    factory = load_adapter("") if adapter is None else adapter
    return AgentSession(send, factory(infer), tools, **kwargs)


def session_options(update: dict) -> dict:
    from vllm_omni.protocol.duplex import (
        RealtimeInputDefaults,
        RealtimeProtocolCapabilities,
        RealtimeProtocolError,
        validate_session_payload,
    )

    if (
        not isinstance(update, dict)
        or update.get("type") != "session.update"
        or not isinstance(update.get("session"), dict)
    ):
        raise RealtimeProtocolError("Expected session.update")
    options = update["session"]
    capabilities = RealtimeProtocolCapabilities(
        input_audio_formats=frozenset({"pcm16"}),
        output_audio_formats=frozenset(),
        validate_turn_detection=lambda payload: (
            "Only automatic segmentation is supported" if payload.get("turn_detection") is not None else None
        ),
    )
    rejection = validate_session_payload(options, capabilities=capabilities)
    if rejection:
        raise RealtimeProtocolError(rejection.message, code=rejection.code, event_id=update.get("event_id"))
    defaults = RealtimeInputDefaults().with_session_payload(options)
    if defaults.input_sample_rate_hz != SAMPLE_RATE or options.get("input_sample_rate_hz", SAMPLE_RATE) != SAMPLE_RATE:
        raise RealtimeProtocolError("Expected 16 kHz input", code="unsupported_audio_format")
    if options.get("output_modalities", ["text"]) != ["text"]:
        raise RealtimeProtocolError("This gateway produces text and tool calls")
    tools = options.get("tools", [])
    if (
        not isinstance(tools, list)
        or not all(
            isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("name"), str) and t["name"]
            for t in tools
        )
        or len({t["name"] for t in tools}) != len(tools)
    ):
        raise RealtimeProtocolError("Expected unique function declarations")
    return options


def validate_append(event: dict) -> None:
    from vllm_omni.protocol.duplex import (
        RealtimeProtocolError,
        parse_realtime_audio_format,
        validate_realtime_video_frames,
    )

    fmt, rate = parse_realtime_audio_format(event.get("format", "pcm16"))
    if fmt != "pcm16" or rate not in (None, SAMPLE_RATE) or event.get("sample_rate_hz", SAMPLE_RATE) != SAMPLE_RATE:
        raise RealtimeProtocolError("Expected mono PCM16 at 16 kHz", code="unsupported_audio_format")
    frames = event.get("video_frames")
    if frames is not None:
        reason = validate_realtime_video_frames(frames, event.get("max_slice_nums"))
        if reason or len(frames) != 1 or not frames[0]:
            raise RealtimeProtocolError(reason or "Expected one frame", code="invalid_video_frames")


def wire_event(event: dict) -> dict:
    """Render gateway output at the transport boundary, including runner deliveries."""
    from vllm_omni.protocol.duplex.events import (
        ErrorEvent,
        InputTranscriptionCompleted,
        ResponseCreated,
        ResponseDone,
        TextDelta,
    )

    kind = event["type"]
    if kind == ResponseCreated.wire_type:
        rid = event["response_id"]
        response = dict(id=rid, object="realtime.response", status="in_progress", output=[], modalities=["text"])
        wire = ResponseCreated(response_id=rid, response=response).to_realtime()

        wire.update(frame_id=event["frame_id"], voice_packet=event["voice_packet"])
        return wire
    if kind == TextDelta.wire_type:
        return TextDelta(response_id=event["response_id"], delta=event["delta"]).to_realtime()
    if kind == ResponseDone.wire_type:
        response = event["response"]
        return ResponseDone(response_id=response["id"], response=response).to_realtime()
    if kind == InputTranscriptionCompleted.wire_type:
        wire = InputTranscriptionCompleted(
            item_id=event["item_id"], content_index=event["content_index"], transcript=event["transcript"]
        ).to_realtime()
        wire.update(voice_packet=event["voice_packet"], input_kind=event["input_kind"])
        return wire
    if kind == ErrorEvent.wire_type:
        code = event["error"]["code"]
        wire = ErrorEvent(code=code, message=code.replace("_", " ")).to_realtime()
        if type(event.get("voice_packet")) is int:
            wire["voice_packet"] = event["voice_packet"]
        return wire
    return event


async def realtime(request: web.Request) -> web.WebSocketResponse:
    from vllm_omni.protocol.duplex import (
        RealtimeProtocolError,
        input_audio_transcription_config,
        realtime_audio_format_object,
    )
    from vllm_omni.protocol.duplex.events import ErrorEvent, SessionClosed, SessionCreated

    from .agent.tools import DesktopTools
    from .session.memory import OmniTaskContext
    from .session.resume import STORE, Checkpoint

    ws = web.WebSocketResponse(max_msg_size=1 << 20)
    await ws.prepare(request)
    async with ClientSession(timeout=ClientTimeout(total=20)) as http:

        async def infer(body: dict) -> dict:
            try:
                return await chat_completion(http, request.app["url"], request.app["model"], body, journal)
            except ClientError as exc:
                raise ConnectionError("Model transport failed") from exc

        async def send(event: dict) -> None:
            wire = wire_event(event)
            if event["type"] != "solo.preview":
                journal.record("outbound", payload=wire)
            try:
                await ws.send_json(wire)
            except ClientError as exc:
                raise ConnectionError("Realtime socket send failed") from exc

        make_vad = request.app.get("make_vad")
        store = request.app.get(STORE)
        update = None
        generation = None
        credentials = {}
        ended = False
        try:
            update = await ws.receive_json(timeout=10)
            if store and isinstance(update, dict) and update.get("type") == "session.resume":
                state, generation = await store.resume(update, ws)
            else:
                options = session_options(update)
                requested = options.get("vlive_vad")
                if requested not in (None, CLIENT_VAD) or (request.app.get("client_only") and not requested):
                    raise RealtimeProtocolError("Unsupported VAD source")
                tools = [
                    {"type": "function", "function": {k: v for k, v in spec.items() if k != "type"}}
                    for spec in options.get("tools", [])
                ]
                caps = dict(
                    implementation_level="vlive_prefix",
                    vlive_vad=requested or ("silero" if make_vad else "energy"),
                    optional_input_modalities=["audio", "video"],
                    supports_independent_io_streams=True,
                    supported_output_modalities=["text"],
                    chunk_period_ms=UNIT_MS,
                    tool_mode="declared",
                    function_call_output_continuation="automatic",
                )
                info = dict(
                    id=uuid.uuid4().hex,
                    capabilities=caps,
                    output_modalities=["text"],
                    audio=dict(input=dict(format=realtime_audio_format_object("pcm16", sample_rate_hz=SAMPLE_RATE))),
                )
                transcribe = input_audio_transcription_config(options) == {"model": "vlive-solo"}
                restored = options.get("task_memory")
                memory = OmniTaskContext(restored) if transcribe and isinstance(restored, list) else None
                state = Checkpoint(info, tools, transcribe, memory)
                if store and options.get("context_resume") is True:
                    caps["context_resume"] = True
                    created = await store.registry.create(info["id"], send=ws.send_json, close=lambda _: ws.close())
                    generation = created.attachment_generation
                    credentials = dict(resume_token=created.resume_token.plaintext, attachment_generation=generation)
        except (ValueError, TypeError, TimeoutError, OverflowError) as exc:
            code = exc.code if isinstance(exc, RealtimeProtocolError) else "bad_event"
            message = str(exc) if isinstance(exc, RealtimeProtocolError) else "Invalid session.update"
            await ws.send_json(
                ErrorEvent(
                    code=code,
                    message=message,
                    related_event_id=update.get("event_id") if isinstance(update, dict) else None,
                ).to_realtime()
            )
            return ws
        journal = Journal(state.info["id"], generation)
        try:
            if update["type"] == "session.update":
                await ws.send_json(
                    SessionCreated(session_id=state.info["id"], session=state.info, **credentials).to_realtime()
                )
            client_vad = state.info["capabilities"]["vlive_vad"] == CLIENT_VAD
            async with DesktopTools(state.tools, send) as desktop:
                session = create_session(
                    send,
                    infer,
                    state.tools,
                    desktop=desktop,
                    journal=journal,
                    adapter=request.app["adapter"],
                    client_vad=client_vad,
                    vad=make_vad() if make_vad and not client_vad else None,
                    transcribe=state.transcribe,
                    task_memory=state.memory,
                )
                session.packet, session.frame_index = state.packet, state.frame_index
                try:
                    async for msg in ws:
                        event = None
                        try:
                            event = msg.json()
                            if not isinstance(event, dict):
                                raise RealtimeProtocolError("Expected a Realtime event")
                            if event["type"] == "session.close":
                                ended = True
                                await session.close(drain=True)
                                await ws.send_json(SessionClosed(session_id=state.info["id"]).to_realtime())
                                break
                            if event["type"] == "input_audio_buffer.append":
                                validate_append(event)
                            elif event["type"] not in (
                                "input.clear",
                                "conversation.item.create",
                                "function_call.cancel",
                            ):
                                raise RealtimeProtocolError("Unsupported Realtime event")
                            if event["type"] != "input_audio_buffer.append":
                                journal.record("inbound", payload=event, waiting=session.waiting)
                            await session.receive(event)
                        except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
                            await session.clear_input()
                            code = exc.code if isinstance(exc, RealtimeProtocolError) else "bad_event"
                            related = event.get("event_id") if isinstance(event, dict) else None
                            await ws.send_json(
                                ErrorEvent(
                                    code=code, message="Invalid input event", related_event_id=related
                                ).to_realtime()
                            )
                finally:
                    await session.close()
                    state.packet, state.frame_index = session.packet, session.frame_index
        finally:
            journal.record("disconnected", clean=ended)
            await journal.close()
            if store and generation is not None:
                if ended:
                    await store.registry.close(state.info["id"])
                else:
                    await store.detach(state, generation)
    return ws


async def health(request: web.Request) -> web.Response:
    async with ClientSession(timeout=ClientTimeout(total=4)) as http, http.get(request.app["url"] + "/health") as r:
        return web.Response(status=r.status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=os.environ.get("VLIVE_GATEWAY_PORT", "18602"))
    parser.add_argument("--adapter", default=os.environ.get("VLIVE_ADAPTER", ""), help="trusted package.module:Adapter")
    parser.add_argument("--upstream", default=os.environ.get("VLIVE_UPSTREAM", "http://127.0.0.1:18601"))
    parser.add_argument("--model", default=os.environ.get("VLIVE_MODEL_NAME", "vlive-solo"))
    parser.add_argument("--vad", choices=("client", "silero", "energy"), default=os.environ.get("VLIVE_VAD", "silero"))
    parser.add_argument(
        "--vad-model-path", default=os.environ.get("VLIVE_VAD_MODEL_PATH"), help="pinned Silero ONNX file"
    )
    args = parser.parse_args()
    if args.vad not in ("client", "silero", "energy"):
        parser.error("VLIVE_VAD must be client, silero or energy")
    try:
        adapter = load_adapter(args.adapter)
        url = urlsplit(args.upstream)
        valid_url = (
            url.scheme in ("http", "https")
            and url.hostname
            and not url.username
            and not url.password
            and not url.query
            and not url.fragment
            and url.port != 0
        )
    except (ValueError, AttributeError, ImportError) as exc:
        parser.error(str(exc))
    if not 1 <= args.port <= 65535 or not args.model.strip() or not valid_url:
        parser.error("invalid port, model name or upstream URL")

    import vllm_omni.clients.tool_calls  # noqa: F401

    from .session.resume import STORE, ResumeStore

    if os.getenv("VLIVE_TRACE_DIR"):
        private_root(os.environ["VLIVE_TRACE_DIR"])
        trace_mode()
    app = web.Application()
    app[STORE] = ResumeStore()
    app.on_cleanup.append(app[STORE].shutdown)
    app["url"] = args.upstream.rstrip("/")
    app["model"] = args.model
    app["adapter"] = adapter
    app["client_only"] = args.vad == "client"
    if args.vad == "silero":
        from vllm_omni.engine.duplex.vad import ServerVADUnavailableError

        try:
            app["make_vad"] = silero_factory(args.vad_model_path)
        except ServerVADUnavailableError as exc:
            parser.error(str(exc))
    app.router.add_get("/health", health)
    app.router.add_get("/v1/realtime", realtime)
    web.run_app(app, host="127.0.0.1", port=args.port)
