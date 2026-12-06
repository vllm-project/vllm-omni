# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replay frozen video events over the public duplex WebSocket interface."""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hashlib
import json
import re
import time
import wave
from pathlib import Path

from benchmarks.qwen3_omni.history_policy.analysis import service_throughput
from benchmarks.qwen3_omni.history_policy.data import MANIFEST_VERSION, digest, write_json

INSTRUCTIONS = (
    "You are a real-time video assistant. The timestamp beside a frame is its source video time. "
    "Answer each multiple-choice question using only video already observed and the conversation. "
    "Begin with exactly one capital option letter, then give one short sentence explaining your answer. "
    "Do not repeat the question or list multiple alternatives."
)


def question_text(question: dict) -> str:
    options = "\n".join(f"{chr(65 + index)}. {value}" for index, value in enumerate(question["options"]))
    return f"{question['question']}\n{options}"


def parse_answer(text: str, options: int) -> str | None:
    """Accept one leading answer; reject contradictory or multiple letters."""
    match = re.match(r"^\s*(?:(?:Answer|答案)\s*[:：]\s*)?\(?([A-H])\)?(?=$|[\s.,:：。)\-])", text)
    if not match or match[1] not in "ABCDEFGH"[:options]:
        return None
    # Only the leading declaration chooses an option. Ordinary explanation
    # text can contain an article ("A towel") or initials ("Fan Z.D.").
    # Reject an explicit list/alternative in that declaration, not those words.
    remainder = text[match.end() :]
    if re.match(r"^\s*(?:[,/&]|or\b|and\b|或|和)\s*\(?[A-H]\)?(?=$|[\s.,:：。)])", remainder):
        return None
    return match[1]


class Records:
    def __init__(self, path: Path):
        if path.exists():
            raise ValueError("Result files are append-only per attempt; choose a new run directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("x", buffering=1)

    def emit(self, event: str, **values: object) -> None:
        self.file.write(json.dumps({"event": event, "mono": time.monotonic(), **values}, ensure_ascii=False) + "\n")


async def pause_until(deadline: float) -> None:
    await asyncio.sleep(max(0.0, deadline - time.monotonic()))


def conversation_window(case, args):
    horizon = min(case["horizon_s"], args.horizon)
    if args.prefixes:
        horizon = min(horizon, json.loads(args.prefixes.read_text())[case["id"]]["horizon_s"])
    questions = [q for q in case["questions"] if q["time_s"] < horizon]
    if args.max_questions:
        questions = questions[: args.max_questions]
        if questions:
            horizon = min(horizon, questions[-1]["time_s"] + 0.000001)
    return horizon, questions, [f for f in case["frames"] if f["time_s"] < horizon]


@contextlib.asynccontextmanager
async def admitted_client(client_class, args, config, records, video_id):
    from vllm_omni.clients.duplex import DuplexProtocolError

    deadline = time.monotonic() + 10
    while True:
        client = client_class(args.url, model=args.model, config=config, reconnect=None, handshake_timeout_s=60)
        try:
            await client.__aenter__()
            break
        except DuplexProtocolError as error:
            await client.close(timeout_s=3)
            if error.code != "duplex_session_capacity_exhausted" or time.monotonic() >= deadline:
                raise
            records.emit("admission_retry", video_id=video_id, code=error.code)
            await asyncio.sleep(0.25)
    try:
        yield client
    finally:
        await client.__aexit__(None, None, None)


async def conversation(case: dict, args, records: Records) -> dict:
    from vllm_omni.clients.duplex import AudioDelta, DuplexClient, ErrorEvent, SessionConfig, TextDelta, TranscriptDelta

    started, session_id = time.monotonic(), None
    timings, errors = {}, []
    frames_sent, frames_accepted, turns_done = 0, 0, 0
    max_frame_lateness_ms, max_frame_ack_lateness_ms = 0.0, 0.0
    pending_frames = {}
    frame_credits = asyncio.Semaphore(4)
    status, detail = "completed", None
    observer, frame_task = None, None
    current_question = None
    active_question_started = None
    origin = None
    config = SessionConfig(
        auto_response=False,
        turn_detection=None,
        temperature=0.0,
        max_output_tokens=args.max_output_tokens,
        instructions=INSTRUCTIONS,
        playback_commit_policy="ack_only",
        idle_timeout_s=1800,
    )
    horizon, questions, frames = conversation_window(case, args)
    audio = {}
    if args.modality == "speech":
        if not args.speech_manifest:
            raise ValueError("Speech mode requires a frozen speech manifest")
        speech = json.loads(args.speech_manifest.read_text())
        for question in questions:
            value = speech["questions"][f"{case['id']}/{question['id']}"]
            if not value.get("verified"):
                raise ValueError("Spoken question has not passed the frozen ASR content audit")
            if value["transcript"] != question_text(question):
                raise ValueError("Spoken question differs from the frozen text input")
            path = args.speech_manifest.parent / value["path"]
            if digest(path) != value["sha256"]:
                raise ValueError("Spoken-question recording changed")
            with wave.open(str(path), "rb") as source:
                if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 16000):
                    raise ValueError("Speech input must be mono PCM16 at 16 kHz")
                pcm = source.readframes(source.getnframes())
            audio[question["id"]] = pcm
    try:
        async with admitted_client(DuplexClient, args, config, records, case["id"]) as client:
            session_id = client.session_id
            records.emit("session", video_id=case["id"], session_id=session_id, subset=case["subset"])

            async def watch():
                nonlocal frames_accepted, max_frame_ack_lateness_ms
                async for event in client.events():
                    if isinstance(event, ErrorEvent):
                        errors.append(event.raw)
                        for _ in pending_frames:
                            frame_credits.release()
                        pending_frames.clear()
                    if event.type == "conversation.item.created":
                        item_id = event.raw.get("item", {}).get("id")
                        accepted = pending_frames.pop(item_id, None)
                        if accepted is not None:
                            frames_accepted += 1
                            frame_credits.release()
                            lateness = (
                                max(0.0, 1000 * (time.monotonic() - origin - accepted))
                                if args.clock == "realtime"
                                else None
                            )
                            if lateness is not None:
                                max_frame_ack_lateness_ms = max(max_frame_ack_lateness_ms, lateness)
                            records.emit(
                                "frame_accepted",
                                video_id=case["id"],
                                session_id=session_id,
                                item_id=item_id,
                                time_s=accepted,
                                lateness_ms=lateness,
                            )
                    if event.response_id:
                        timing = timings.setdefault(event.response_id, {})
                        if "auxiliary-" in event.response_id:
                            raise RuntimeError("Private history output leaked into the public response stream")
                        if isinstance(event, (TextDelta, TranscriptDelta)):
                            timing.setdefault("text", time.monotonic())
                        if isinstance(event, AudioDelta):
                            timing.setdefault("audio", time.monotonic())

            observer = asyncio.create_task(watch())
            await asyncio.sleep(0)
            # A spoken first question may begin before video time zero. This
            # pre-roll is measured separately; its final sample aligns with q_t.
            pre_roll = max((len(audio.get(q["id"], b"")) / 32000 - q["time_s"] for q in questions), default=0.0)
            origin = time.monotonic() + max(0.0, pre_roll) + 0.1
            records.emit(
                "stream_start", video_id=case["id"], session_id=session_id, origin=origin, pre_roll_s=max(0.0, pre_roll)
            )

            async def send_frame(frame: dict, index: int):
                nonlocal frames_sent, max_frame_lateness_ms
                await asyncio.wait_for(frame_credits.acquire(), timeout=15)
                if errors:
                    raise RuntimeError(json.dumps(errors[0]))
                if observer.done():
                    observer.result()
                path = args.data_root / frame["path"]
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != frame["sha256"]:
                    raise ValueError("Video frame changed after dataset freeze")
                pending_frames[f"frame_{index}"] = frame["time_s"]
                await client.send(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "id": f"frame_{index}",
                            "type": "message",
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": f"<{frame['time_s']:.6f} seconds>"},
                                {
                                    "type": "input_image",
                                    "image_url": "data:image/jpeg;base64," + base64.b64encode(raw).decode(),
                                },
                            ],
                        },
                    }
                )
                frames_sent += 1
                if args.clock == "realtime":
                    max_frame_lateness_ms = max(
                        max_frame_lateness_ms, 1000 * (time.monotonic() - origin - frame["time_s"])
                    )
                records.emit(
                    "frame",
                    video_id=case["id"],
                    session_id=session_id,
                    index=index,
                    time_s=frame["time_s"],
                    lateness_ms=max(0.0, 1000 * (time.monotonic() - origin - frame["time_s"]))
                    if args.clock == "realtime"
                    else None,
                )

            async def stream_frames():
                for index, frame in enumerate(frames):
                    await pause_until(origin + frame["time_s"])
                    await send_frame(frame, index)

            if args.clock == "realtime":
                frame_task = asyncio.create_task(stream_frames())
            frame_index = 0
            responses = client.responses()
            for question in questions:
                current_question = question
                pcm = audio.get(question["id"])
                speech_duration = len(pcm) / 32000 if pcm is not None else 0.0
                if args.clock == "realtime":
                    await pause_until(origin + question["time_s"] - speech_duration)
                else:
                    while frame_index < len(frames) and frames[frame_index]["time_s"] <= question["time_s"]:
                        await send_frame(frames[frame_index], frame_index)
                        frame_index += 1
                submitted = time.monotonic()
                if pcm is None:
                    await client.send(
                        {
                            "type": "conversation.item.create",
                            "item": {
                                "id": f"question_{question['id']}",
                                "type": "message",
                                "role": "user",
                                "content": [{"type": "input_text", "text": question_text(question)}],
                            },
                        }
                    )
                else:
                    for offset in range(0, len(pcm), 6400):
                        if args.clock == "realtime":
                            await pause_until(submitted + offset / 32000)
                        await client.send(
                            {
                                "type": "input_audio_buffer.append",
                                "audio": base64.b64encode(pcm[offset : offset + 6400]).decode(),
                            }
                        )
                    if args.clock == "realtime":
                        await pause_until(submitted + speech_duration)
                    await client.send({"type": "input_audio_buffer.commit"})
                ready = time.monotonic()
                active_question_started = ready
                await client.send({"type": "response.create"})

                async def consume():
                    while True:
                        handle = await anext(responses)
                        if handle.decision == "listen" and handle.finished:
                            continue
                        async for _ in handle.audio():
                            await client.ack_playback(handle.played_ms, response_id=handle.response_id)
                        await handle.wait()
                        if handle.played_ms > 0:
                            await client.ack_playback(handle.played_ms, response_id=handle.response_id)
                        return handle

                handle = await asyncio.wait_for(consume(), timeout=args.response_timeout)
                ended = time.monotonic()
                timing = timings.get(handle.response_id, {})
                prediction = handle.text or handle.transcript
                if observer.done():
                    observer.result()
                if errors:
                    raise RuntimeError(json.dumps(errors[0]))
                if not prediction or "audio" not in timing or handle.played_ms <= 0:
                    raise RuntimeError("Response did not complete both text and audio output")
                records.emit(
                    "turn",
                    video_id=case["id"],
                    session_id=session_id,
                    question_id=question["id"],
                    subset=case["subset"],
                    ability=question["ability"],
                    time_s=question["time_s"],
                    pred=prediction,
                    question_sha256=hashlib.sha256(question_text(question).encode()).hexdigest(),
                    parsed=parse_answer(prediction, len(question["options"])),
                    answer=question["answer"],
                    response_id=handle.response_id,
                    input_started=submitted,
                    started=ready,
                    ended=ended,
                    ttft_ms=1000 * (timing["text"] - ready) if "text" in timing else None,
                    ttfp_ms=1000 * (timing["audio"] - ready) if "audio" in timing else None,
                    e2e_ms=1000 * (ended - ready),
                    played_ms=handle.played_ms,
                    question_lateness_ms=max(0.0, 1000 * (ready - origin - question["time_s"]))
                    if args.clock == "realtime"
                    else None,
                )
                turns_done += 1
                active_question_started = None
                # This mailbox round trip commits the final playback ACK. It
                # does not wait for an auxiliary summary or an idle model slot.
                stats = await client.get_session_stats(timeout_s=15)
                records.emit("session_stats", video_id=case["id"], question_id=question["id"], stats=stats)
                if observer.done():
                    observer.result()
                if errors:
                    raise RuntimeError(json.dumps(errors[-1]))
            if frame_task is not None:
                await frame_task
                await pause_until(origin + horizon)
            elif not args.max_questions:
                while frame_index < len(frames):
                    await send_frame(frames[frame_index], frame_index)
                    frame_index += 1
            final_stats = await client.get_session_stats(timeout_s=15)
            records.emit("final_session_stats", video_id=case["id"], session_id=session_id, stats=final_stats)
            deadline = time.monotonic() + 15
            while pending_frames and not errors and time.monotonic() < deadline:
                await asyncio.sleep(0.001)
            if errors:
                raise RuntimeError(json.dumps(errors[-1]))
            if frames_accepted != frames_sent:
                raise RuntimeError("Not all submitted video frames were acknowledged")
    except Exception as error:
        detail = {"type": type(error).__name__, "message": str(error)[:1000], "events": errors}
        evidence = (str(error) + " " + json.dumps(errors)).lower()
        capacity = (
            "capacity" in evidence or ("stage input prompt" in evidence and "max_model_len=65536" in evidence)
        ) and "session_capacity" not in evidence
        status = "capacity" if capacity else "failed"
        records.emit(
            "failure",
            video_id=case["id"],
            session_id=session_id,
            status=status,
            question_id=current_question["id"] if current_question else None,
            time_s=current_question["time_s"] if current_question else None,
            started=active_question_started,
            ended=time.monotonic(),
            detail=detail,
        )
    finally:
        for task in (observer, frame_task):
            if task is not None:
                task.cancel()
        await asyncio.gather(*(task for task in (observer, frame_task) if task is not None), return_exceptions=True)
    ended = time.monotonic()
    result = dict(
        video_id=case["id"],
        session_id=session_id,
        status=status,
        detail=detail,
        started=started,
        ended=ended,
        origin=origin,
        frames=frames_sent,
        accepted_frames=frames_accepted,
        max_frame_lateness_ms=max_frame_lateness_ms,
        max_frame_ack_lateness_ms=max_frame_ack_lateness_ms,
        turns=turns_done,
        planned_turns=len(questions),
        horizon_s=horizon,
    )
    records.emit("session_end", **result)
    return result


async def run(args) -> None:
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("version") != MANIFEST_VERSION or "source_identity" not in manifest:
        raise ValueError("Cohort predates the content/source audit; prepare a new frozen split")
    cases = [case for case in manifest["cases"] if not args.videos or case["id"] in args.videos.split(",")]
    if args.prefixes:
        prefixes = json.loads(args.prefixes.read_text())
        cases = [case for case in cases if prefixes[case["id"]]["question_ids"]]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        raise ValueError("No selected cases")
    args.output.mkdir(parents=True, exist_ok=True)
    records = Records(args.output / "results.jsonl")
    write_json(
        args.output / "client-settings.json",
        {
            **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "manifest_sha256": digest(args.manifest),
            "prefixes_sha256": digest(args.prefixes) if args.prefixes else None,
            "speech_manifest_sha256": digest(args.speech_manifest) if args.speech_manifest else None,
            "instructions": INSTRUCTIONS,
        },
    )
    semaphore = asyncio.Semaphore(args.concurrency)

    async def limited(case):
        async with semaphore:
            result = await conversation(case, args, records)
            # Closing sessions count against admission until teardown settles.
            # Keep retries outside measured questions and bounded to connection
            # admission in the public client; never replace a failed attempt.
            return result

    started = time.monotonic()
    try:
        results = await asyncio.gather(*(limited(case) for case in cases))
    finally:
        records.file.close()
    wall = time.monotonic() - started
    write_json(
        args.output / "cohort.json",
        {
            "wall_s": wall,
            "videos": len(cases),
            "sessions": results,
            **service_throughput({"sessions": results}),
            "passed": all(result["status"] == "completed" for result in results),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="ws://127.0.0.1:18981/v1/realtime?duplex=1")
    parser.add_argument("--model", default="qwen-history")
    parser.add_argument("--clock", choices=("replay", "realtime"), default="realtime")
    parser.add_argument("--modality", choices=("text", "speech"), default="text")
    parser.add_argument("--speech-manifest", type=Path)
    parser.add_argument("--prefixes", type=Path)
    parser.add_argument("--concurrency", type=int, choices=(1, 8), default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--videos", default="")
    parser.add_argument("--horizon", type=float, default=600)
    parser.add_argument("--max-questions", type=int, default=0)
    parser.add_argument("--max-output-tokens", type=int, default=128)
    parser.add_argument("--response-timeout", type=float, default=120)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
