# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""WebSocket client for streaming text-input TTS.

Connects to the /v1/audio/speech/stream endpoint, sends text incrementally
(simulating real-time STT output), and saves per-sentence audio files.

Usage:
    # Send full text at once
    python streaming_speech_client.py --text "Hello world. How are you? I am fine."

    # Several utterances over one connection: input.done flushes each of them
    # and the connection stays open, so only the first pays the handshake
    python streaming_speech_client.py \
        --text "First utterance." \
        --text "Second utterance, same connection."

    # Pick a built-in speaker for CustomVoice models
    python streaming_speech_client.py \
        --text "打开电子枪，关闭扫描，切换到低倍模式。" \
        --speaker "Serena" \
        --language "Chinese"

    # Simulate STT: send text word-by-word with delay
    python streaming_speech_client.py \
        --text "Hello world. How are you? I am fine." \
        --simulate-stt --stt-delay 0.1

    # Opt into per-sentence synthesis (Indic danda, CJK, Latin)
    python streaming_speech_client.py \
        --text "नमस्ते। कैसे हो?" \
        --split-granularity sentence

    # Stream WAV output; binary frames form one continuous WAV byte stream
    python streaming_speech_client.py \
        --text "Hello world. How are you?" \
        --stream-audio \
        --response-format wav

    # Receive JSON sidecar chunks with word-level timestamps
    python streaming_speech_client.py \
        --text "Hello world. How are you?" \
        --stream-audio \
        --response-format pcm \
        --word-timestamps

    # Also save every received audio.chunk frame as individual PCM/WAV files
    python streaming_speech_client.py \
        --text "Hello world. How are you?" \
        --stream-audio \
        --response-format pcm \
        --word-timestamps \
        --save-chunks

    # VoiceDesign task
    python streaming_speech_client.py \
        --text "Today is a great day. The weather is nice." \
        --task-type VoiceDesign \
        --instructions "A cheerful young female voice"

    # Base task (voice cloning)
    python streaming_speech_client.py \
        --text "Hello world. How are you?" \
        --task-type Base \
        --ref-audio /path/to/reference.wav \
        --ref-text "Transcript of reference audio"

Requirements:
    pip install websockets regex
"""

import argparse
import asyncio
import base64
import io
import json
import os
import wave

try:
    import regex
except ImportError:
    print("Please install regex: pip install regex")
    raise SystemExit(1)

try:
    import websockets
except ImportError:
    print("Please install websockets: pip install websockets")
    raise SystemExit(1)


# One character of any CJK script, matched by Unicode script property.
#
# A code-point range such as "一" <= c <= "鿿" covers only the BMP CJK Unified
# Ideographs block. That silently misses kana and hangul -- Japanese and Korean
# text then falls through to the space-splitting branch and is sent as a single
# message, which is the very degradation --simulate-stt exists to avoid -- and
# it also misses the CJK extensions outside the BMP.
_CJK_RE = regex.compile(r"[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]")
_DEFAULT_PCM_SAMPLE_RATE = 24000


def frame_basename(msg: dict) -> str:
    """Name a file after the utterance and sentence a frame belongs to.

    Every utterance uses `sentence_index` for units inside that flush.
    With default `split_granularity=none` that index stays 0; sentence mode
    uses 0, 1, ... so files from one connection do not overwrite each other.
    """
    return f"utterance_{msg['utterance_index']:03d}_sentence_{msg['sentence_index']:03d}"


def save_audio_file(
    output_dir: str,
    basename: str,
    response_format: str,
    chunks: list[bytes],
    *,
    sample_rate: int = _DEFAULT_PCM_SAMPLE_RATE,
    channels: int = 1,
) -> str:
    audio_bytes = b"".join(chunks)
    if response_format == "pcm":
        raw_path = os.path.join(output_dir, f"{basename}.pcm")
        with open(raw_path, "wb") as f:
            f.write(audio_bytes)

        wav_path = os.path.join(output_dir, f"{basename}.wav")
        save_pcm_wav(wav_path, audio_bytes, sample_rate, channels)
        return wav_path

    if response_format == "wav":
        audio_bytes = finalize_streaming_wav(audio_bytes)

    filename = os.path.join(output_dir, f"{basename}.{response_format}")
    with open(filename, "wb") as f:
        f.write(audio_bytes)
    return filename


def finalize_streaming_wav(audio_bytes: bytes) -> bytes:
    """Rewrite a streamed WAV header with the final RIFF and data sizes."""
    try:
        source = wave.open(io.BytesIO(audio_bytes), "rb")
    except (wave.Error, EOFError):
        return audio_bytes

    output = io.BytesIO()
    with source, wave.open(output, "wb") as target:
        target.setnchannels(source.getnchannels())
        target.setsampwidth(source.getsampwidth())
        target.setframerate(source.getframerate())
        while frames := source.readframes(4096):
            target.writeframes(frames)
    return output.getvalue()


def save_pcm_wav(path: str, audio_bytes: bytes, sample_rate: int = _DEFAULT_PCM_SAMPLE_RATE, channels: int = 1) -> None:
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_bytes)


def timestamp_words_text(timestamps: list[dict] | None) -> str:
    if not timestamps:
        return ""
    return " ".join(str(item.get("word", "")) for item in timestamps if item.get("word"))


def simulate_stt_units(text: str) -> list[str]:
    """Split text into token-sized pieces for ``--simulate-stt``.

    Space-delimited text is split into words, which is roughly one LLM token
    each. Text containing CJK cannot use that rule because CJK is not written
    with spaces, so each CJK character becomes its own piece (also roughly one
    token) while runs of other characters are kept together.

    "CJK" means any Han, Hiragana, Katakana or Hangul character, matched by
    Unicode script property (see ``_CJK_RE``) rather than by code-point block.
    """
    if not _CJK_RE.search(text):
        words = text.split(" ")
        # Keep the separating space on all but the last word so that
        # "".join(units) reproduces the original text.
        return [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]

    units: list[str] = []
    pending = ""
    for c in text:
        if _CJK_RE.match(c):
            if pending:
                units.append(pending)
                pending = ""
            units.append(c)
        else:
            pending += c
    if pending:
        units.append(pending)
    return units


async def send_utterance(ws, text: str, simulate_stt: bool, stt_delay: float) -> None:
    """Send one utterance's text, then input.done to flush it."""
    if simulate_stt:
        # Feed the text in token-sized pieces and let the server's
        # split_granularity do the segmentation. Splitting on punctuation here
        # would duplicate the server's job and make it impossible to tell which
        # layer is responsible for the boundaries.
        for chunk in simulate_stt_units(text):
            await ws.send(
                json.dumps(
                    {
                        "type": "input.text",
                        "text": chunk,
                    }
                )
            )
            print(f"  Sent: {chunk!r}")
            await asyncio.sleep(stt_delay)
    else:
        await ws.send(
            json.dumps(
                {
                    "type": "input.text",
                    "text": text,
                }
            )
        )
        print(f"Sent full text: {text!r}")

    await ws.send(json.dumps({"type": "input.done"}))
    print("Sent input.done")


async def receive_utterance(
    ws,
    output_dir: str,
    response_format: str,
    word_timestamps: bool,
    save_chunks: bool,
) -> None:
    """Consume frames until session.done marks the flushed utterance complete."""
    current_label = "utterance 0"
    current_sentence_text = ""
    current_chunks: list[bytes] = []
    current_timestamps: list[dict] = []
    sample_rate = _DEFAULT_PCM_SAMPLE_RATE
    channels = 1
    # Distinguish `null` (aligner failed) from `[]` (silence / no tokens):
    # the sentence is a failure only if no frame ever carried timestamps.
    alignment_frame_seen = False

    while True:
        message = await ws.recv()

        if isinstance(message, bytes):
            current_chunks.append(message)
            print(f"  Received audio chunk for {current_label}: {len(message)} bytes")
        else:
            # JSON frame
            msg = json.loads(message)
            msg_type = msg.get("type")

            if msg_type == "audio.start":
                current_label = f"utterance {msg['utterance_index']}"
                current_sentence_text = msg.get("sentence_text", "")
                sample_rate = int(msg.get("sample_rate", _DEFAULT_PCM_SAMPLE_RATE))
                channels = int(msg.get("channels", 1))
                current_chunks = []
                current_timestamps = []
                alignment_frame_seen = False
                print(f"  [{current_label}] Generating: {current_sentence_text!r}")
            elif msg_type == "audio.chunk":
                audio = base64.b64decode(msg["audio_b64"])
                if audio:
                    sample_rate = int(msg.get("sample_rate", sample_rate))
                    channels = int(msg.get("channels", channels))
                current_chunks.append(audio)
                chunk_timestamps = msg.get("timestamps")
                # Sentence-level alignment sends a trailing timestamp-only
                # frame with empty audio; don't write an empty chunk file.
                if save_chunks and audio:
                    chunk_base = os.path.join(
                        output_dir,
                        f"{frame_basename(msg)}_chunk_{msg['chunk_id']:03d}",
                    )
                    chunk_pcm = f"{chunk_base}.pcm"
                    chunk_wav = f"{chunk_base}.wav"
                    chunk_json = f"{chunk_base}_timestamps.json"
                    with open(chunk_pcm, "wb") as f:
                        f.write(audio)
                    save_pcm_wav(chunk_wav, audio, sample_rate, channels)
                    with open(chunk_json, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "utterance_index": msg["utterance_index"],
                                "sentence_index": msg["sentence_index"],
                                "chunk_id": msg["chunk_id"],
                                "chunk_start_ms": msg.get("chunk_start_ms"),
                                "chunk_end_ms": msg.get("chunk_end_ms"),
                                "sentence_text": current_sentence_text,
                                "covered_text": timestamp_words_text(chunk_timestamps),
                                "timestamps": chunk_timestamps,
                            },
                            f,
                            ensure_ascii=False,
                            indent=2,
                        )
                if chunk_timestamps is None:
                    print(f"  [{current_label}] chunk {msg['chunk_id']}: {len(audio)} bytes, timestamps unavailable")
                else:
                    alignment_frame_seen = True
                    current_timestamps.extend(chunk_timestamps)
                    print(
                        f"  [{current_label}] chunk {msg['chunk_id']}: "
                        f"{len(audio)} bytes, {len(chunk_timestamps)} timestamp(s)"
                    )
                if save_chunks and audio:
                    print(f"    saved chunk -> {chunk_wav}")
            elif msg_type == "audio.done":
                filename = save_audio_file(
                    output_dir,
                    frame_basename(msg),
                    response_format,
                    current_chunks,
                    sample_rate=sample_rate,
                    channels=channels,
                )
                if word_timestamps:
                    # `null` on failure, else the accumulated list (`[]` for silence).
                    sentence_timestamps = current_timestamps if alignment_frame_seen else None
                    ts_filename = os.path.join(
                        output_dir,
                        f"{frame_basename(msg)}_timestamps.json",
                    )
                    with open(ts_filename, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "utterance_index": msg["utterance_index"],
                                "sentence_index": msg["sentence_index"],
                                "sentence_text": current_sentence_text,
                                "covered_text": timestamp_words_text(sentence_timestamps),
                                "timestamps": sentence_timestamps,
                            },
                            f,
                            ensure_ascii=False,
                            indent=2,
                        )
                print(
                    f"  [{current_label}] Done"
                    f" bytes={msg.get('total_bytes', len(b''.join(current_chunks)))}"
                    f" error={msg.get('error', False)}"
                    f" -> {filename}"
                )
                if word_timestamps:
                    print(f"  [{current_label}] Timestamps -> {ts_filename}")
                current_chunks = []
                current_timestamps = []
                alignment_frame_seen = False
            elif msg_type == "session.done":
                print(f"\nUtterance {msg['utterance_index']} complete: {msg['total_sentences']} sentence(s) generated")
                return
            elif msg_type == "error":
                print(f"  ERROR: {msg['message']}")
            else:
                print(f"  Unknown message: {msg}")


async def stream_tts(
    url: str,
    texts: list[str],
    config: dict,
    output_dir: str,
    simulate_stt: bool = False,
    stt_delay: float = 0.1,
    save_chunks: bool = False,
) -> None:
    """Connect to the streaming TTS endpoint and process audio responses.

    Every text is synthesized over the same connection: input.done flushes an
    utterance without closing, so only the first one pays the handshake.
    """
    os.makedirs(output_dir, exist_ok=True)
    response_format = config.get("response_format", "wav")
    word_timestamps = bool(config.get("word_timestamps", False))

    async with websockets.connect(url) as ws:
        # 1. Send session config; it stays in effect for every utterance below.
        config_msg = {"type": "session.config", **config}
        await ws.send(json.dumps(config_msg))
        print(f"Sent session config: {config}")

        for text in texts:
            # 2. Send text (either all at once or word-by-word), then flush.
            sender_task = asyncio.create_task(send_utterance(ws, text, simulate_stt, stt_delay))
            try:
                await receive_utterance(
                    ws,
                    output_dir=output_dir,
                    response_format=response_format,
                    word_timestamps=word_timestamps,
                    save_chunks=save_chunks,
                )
            finally:
                sender_task.cancel()
                try:
                    await sender_task
                except asyncio.CancelledError:
                    pass  # Task cancellation is expected during shutdown

        # 3. Release the connection once there is nothing left to say.
        await ws.send(json.dumps({"type": "session.close"}))
        print("Sent session.close")

    print(f"\nAudio files saved to: {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Streaming text-input TTS client")
    parser.add_argument(
        "--url",
        default="ws://localhost:8000/v1/audio/speech/stream",
        help="WebSocket endpoint URL",
    )
    parser.add_argument(
        "--text",
        required=True,
        action="append",
        help="Text to synthesize; repeat to send several utterances over one connection",
    )
    parser.add_argument(
        "--output-dir",
        default="streaming_tts_output",
        help="Directory to save audio files (default: streaming_tts_output)",
    )

    # Session config options
    parser.add_argument("--model", default=None, help="Model name")
    parser.add_argument("--speaker", default="Vivian", help="Speaker name")
    parser.add_argument(
        "--task-type",
        default="CustomVoice",
        choices=["CustomVoice", "VoiceDesign", "Base"],
        help="TTS task type",
    )
    parser.add_argument("--language", default="Auto", help="Language")
    parser.add_argument("--instructions", default=None, help="Voice style instructions")
    parser.add_argument(
        "--response-format",
        default="wav",
        choices=["wav", "pcm", "flac", "mp3", "aac", "opus"],
        help="Audio format",
    )
    parser.add_argument(
        "--stream-audio",
        action="store_true",
        help="Receive one or more audio chunks per sentence (requires --response-format pcm or wav)",
    )
    parser.add_argument(
        "--word-timestamps",
        action="store_true",
        help="Receive JSON sidecar chunks with word-level timestamps (requires --stream-audio --response-format pcm)",
    )
    parser.add_argument(
        "--save-chunks",
        action="store_true",
        help="Save each audio.chunk frame as sentence_XXX_chunk_YYY.{pcm,wav,json}",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed (0.25-4.0)")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Max tokens")
    parser.add_argument("--seed", type=int, default=None, help="Sampling seed forwarded to the server")
    parser.add_argument(
        "--split-granularity",
        default=None,
        choices=["none", "sentence", "clause"],
        help="Text split mode (default: server none = one request per input.done)",
    )

    # Base task options
    parser.add_argument("--ref-audio", default=None, help="Reference audio")
    parser.add_argument("--ref-text", default=None, help="Reference text")
    parser.add_argument(
        "--x-vector-only-mode",
        action="store_true",
        default=False,
        help="Speaker embedding only mode",
    )

    # STT simulation
    parser.add_argument(
        "--simulate-stt",
        action="store_true",
        help=(
            "Simulate STT by sending text in token-sized pieces: one word at a time for"
            " space-delimited text, one character at a time for CJK"
        ),
    )
    parser.add_argument(
        "--stt-delay",
        type=float,
        default=0.1,
        help="Delay between pieces in STT simulation (seconds)",
    )

    args = parser.parse_args()

    # Build session config (only include non-None values).
    # Server canonical field is `voice`; `speaker` is accepted as an alias
    # (see StreamingSpeechSessionConfig.voice in protocol/audio.py).
    config = {}
    for key in [
        "model",
        "speaker",
        "task_type",
        "language",
        "instructions",
        "response_format",
        "speed",
        "max_new_tokens",
        "ref_audio",
        "ref_text",
        "seed",
        "split_granularity",
    ]:
        val = getattr(args, key.replace("-", "_"), None)
        if val is not None:
            config[key] = val
    if args.stream_audio:
        config["stream_audio"] = True
    if args.word_timestamps:
        config["word_timestamps"] = True
        config["stream_audio"] = True
        config["response_format"] = "pcm"
    if args.x_vector_only_mode:
        config["x_vector_only_mode"] = True

    asyncio.run(
        stream_tts(
            url=args.url,
            texts=args.text,
            config=config,
            output_dir=args.output_dir,
            simulate_stt=args.simulate_stt,
            stt_delay=args.stt_delay,
            save_chunks=args.save_chunks,
        )
    )


if __name__ == "__main__":
    main()
