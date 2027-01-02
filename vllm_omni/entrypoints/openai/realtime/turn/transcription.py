# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import json
from typing import Any

from openai.types import realtime as types
from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.entrypoints.openai.realtime.audio import BYTES_PER_SAMPLE_PCM16, SAMPLE_RATE_HZ
from vllm_omni.entrypoints.openai.realtime.turn.conversation import (
    TurnConversation,
)
from vllm_omni.entrypoints.openai.realtime.turn.session import (
    _gen_id,
)

logger = init_logger(__name__)


class TranscriptionMixin(TurnConversation):
    """Apply transcription updates and drain committed turns in order."""

    def _absorb_transcription_session(self, text: str) -> str:
        """Normalize the #11074 transcription-session fields, then re-validate.

        ``session.type: "transcription"`` switches the session to
        transcription-only, but the client-event adapter rejects it — the
        session's ``type`` is a ``Literal["realtime"]``.
        Validate the update with the SDK's transcription-session model, then
        re-emit it as the realtime session shape the adapter accepts. The flat
        ``input_audio_transcription`` key that #11194 also accepts is folded
        onto the SDK's ``audio.input.transcription`` field, so the session
        config stays the single source of truth. The parsed mode is staged and
        committed only when the update is accepted, so a rejected update — at
        the adapter or at session-level validation — never changes the live
        mode.
        """
        try:
            raw = json.loads(text)
        except (ValueError, TypeError):
            return text
        if not isinstance(raw, dict) or raw.get("type") != "session.update":
            return text
        session = raw.get("session")
        if not isinstance(session, dict):
            return text
        session_type = session.get("type")
        if session_type != "transcription":
            self._pending_transcription_mode = False if isinstance(session_type, str) else None
            return text

        transcription_session = types.RealtimeTranscriptionSessionCreateRequest.model_validate(session)
        flat = (transcription_session.model_extra or {}).pop("input_audio_transcription", None)
        if flat is not None:
            audio = transcription_session.audio or types.RealtimeTranscriptionSessionAudio()
            audio.input = audio.input or types.RealtimeTranscriptionSessionAudioInput()
            audio.input.transcription = types.AudioTranscription.model_validate(flat)
            transcription_session.audio = audio
        # Keep only fields the client set, including explicit nulls such as
        # ``turn_detection: null``; the merge applies them over the current
        # session config.
        normalized = transcription_session.model_dump(exclude_unset=True)
        normalized["type"] = "realtime"
        raw["session"] = normalized
        self._pending_transcription_mode = True
        return json.dumps(raw)

    def _commit_transcription_session(self) -> None:
        """Apply the staged transcription mode of an accepted update."""
        mode = self._pending_transcription_mode
        self._pending_transcription_mode = None
        if mode is not None:
            self._transcription_mode = mode

    def _maybe_enqueue_transcription(self, item: types.RealtimeConversationItemUserMessage) -> None:
        """Transcribe a committed turn when the session requested it."""
        audio = self.session.config.audio
        audio_input = audio.input if audio is not None else None
        transcription = audio_input.transcription if audio_input is not None else None
        if self._transcription_mode or transcription is not None:
            self._enqueue_transcription(
                item,
                transcription.language if transcription is not None else None,
                transcription.prompt if transcription is not None else None,
            )

    def _enqueue_transcription(
        self,
        item: types.RealtimeConversationItemUserMessage,
        language: str | None,
        prompt: str | None,
    ) -> None:
        """Queue one committed turn for ASR and make sure the worker runs.

        The transcription runs off the read loop so the connection keeps
        receiving frames while a turn transcribes; the single worker drains
        the queue in order, so turns serialize and item order is preserved.
        The effective ASR options are snapshotted with the item: a
        ``session.update`` accepted after the commit must not change how an
        already-committed turn transcribes.
        """
        self._transcription_queue.put_nowait((item, language, prompt))
        if self._transcription_task is None or self._transcription_task.done():
            self._transcription_task = asyncio.create_task(self._transcription_worker())

    async def _transcription_worker(self) -> None:
        while True:
            item, language, prompt = await self._transcription_queue.get()
            try:
                await self._run_transcription(item, language, prompt)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("[realtime] transcription worker failed")
            finally:
                self._transcription_queue.task_done()

    async def _run_transcription(
        self,
        item: types.RealtimeConversationItemUserMessage,
        language: str | None,
        prompt: str | None,
    ) -> None:
        """Transcribe one committed audio turn (#11074).

        The committed item's audio is the only model input: no conversation
        history, no audio output. The text streams back as
        ``conversation.item.input_audio_transcription.delta`` chunks and a
        final ``conversation.item.input_audio_transcription.completed``. The
        ``language`` / ``prompt`` options are the ones snapshotted when the
        turn was committed, not the connection's current values.
        """
        audio_content = next(
            (part for part in item.content if getattr(part, "type", None) == "input_audio"),
            None,
        )
        # The SDK coerces content parts to models (``.type`` / ``.audio``);
        # tolerate raw dicts from other construction paths too.
        if isinstance(audio_content, dict):
            audio = audio_content.get("audio")
        else:
            audio = getattr(audio_content, "audio", None)
        if not audio:
            return

        # Base64 stores three bytes per four characters; derive the duration
        # without decoding the payload a second time.
        padding = 2 if audio.endswith("==") else int(audio.endswith("="))
        audio_size = len(audio) // 4 * 3 - padding
        usage = {
            "type": "duration",
            "seconds": audio_size / (BYTES_PER_SAMPLE_PCM16 * SAMPLE_RATE_HZ),
        }

        # Build the transcription system prompt from the snapshotted knobs.
        parts = ["Transcribe the spoken audio exactly."]
        if language:
            parts.append(f"The language is {language}.")
        if prompt:
            parts.append(f"Context: {prompt}")
        parts.append("Output only the transcript text, with no commentary.")
        instructions = " ".join(parts)

        item_id = item.id or _gen_id("item")

        # Single-turn engine input: system prompt + the committed audio. The
        # item is already announced and turns run asynchronously, so any
        # preparation failure must be a per-item terminal event — otherwise
        # the client cannot tell which committed item failed.
        try:
            engine_input = await self._await_cached_render(
                self._build_full_prompt(instructions=instructions, items=[item])
            )
        except Exception as exc:
            logger.warning("[realtime] transcription prompt preparation failed for %s: %s", item_id, exc)
            await self._send_event(
                {
                    "type": "conversation.item.input_audio_transcription.failed",
                    "event_id": _gen_id("evt"),
                    "item_id": item_id,
                    "content_index": 0,
                    "error": {"code": "transcription_error", "message": str(exc)},
                }
            )
            return

        request_id = _gen_id("transcription")
        self._active_transcription_request_id = request_id
        submitted, invalidate_unsent = self._track_mm_submission(engine_input)
        self._transcription_submitted = submitted
        try:
            full_transcript = ""
            # Same parameter plumbing as a plain response: one entry per stage
            # from the engine defaults, delta outputs, and greedy decoding on the
            # thinker — the transcript is deterministic ASR output.
            sampling_params_list = [
                sp.clone() if isinstance(sp, SamplingParams) else sp for sp in self.engine.default_sampling_params_list
            ]
            thinker_params_configured = False
            for sp in sampling_params_list:
                if isinstance(sp, SamplingParams):
                    sp.output_kind = RequestOutputKind.DELTA
                    if not thinker_params_configured:
                        sp.temperature = 0.0
                        sp.max_tokens = 4096
                        thinker_params_configured = True
            opt_kwargs: dict[str, Any] = {"submitted": submitted} if submitted is not None else {}
            gen = self.engine.generate(
                prompt=engine_input,
                request_id=request_id,
                sampling_params_list=sampling_params_list,
                output_modalities=["text"],
                **opt_kwargs,
            )
            async for output in gen:
                outputs = getattr(output, "outputs", None) or ()
                delta = (outputs[0].text or "") if outputs else ""
                if delta:
                    full_transcript += delta
                    await self._send_event(
                        {
                            "type": "conversation.item.input_audio_transcription.delta",
                            "event_id": _gen_id("evt"),
                            "item_id": item_id,
                            "content_index": 0,
                            "delta": delta,
                        }
                    )
        except Exception as exc:
            logger.warning("[realtime] transcription failed for %s: %s", item_id, exc)
            await self._send_event(
                {
                    "type": "conversation.item.input_audio_transcription.failed",
                    "event_id": _gen_id("evt"),
                    "item_id": item_id,
                    "content_index": 0,
                    "error": {"code": "transcription_error", "message": str(exc)},
                }
            )
            return
        finally:
            if self._active_transcription_request_id == request_id:
                self._active_transcription_request_id = None
                self._transcription_submitted = None
            invalidate_unsent()

        await self._send_event(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "event_id": _gen_id("evt"),
                "item_id": item_id,
                "content_index": 0,
                "transcript": full_transcript,
                "usage": usage,
            }
        )

    async def _cancel_active_transcription(self) -> None:
        """Abort the in-flight ASR request and stop the transcription worker.

        Same contract as ``_cancel_active_response``: ``engine.abort()``
        tears down the request's bookkeeping, and cancelling the worker is
        what unblocks its ``async for`` output stream. The queue is dropped
        with it — a disconnecting client will not read the transcripts.
        """
        request_id = self._active_transcription_request_id
        if self._transcription_submitted is not None:
            self._transcription_submitted.cancel()
        if request_id is not None:
            try:
                await self.engine.abort(request_id)
            except Exception:
                logger.exception("Failed to abort transcription request %s", request_id)
        if self._transcription_task is not None:
            task, self._transcription_task = self._transcription_task, None
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
