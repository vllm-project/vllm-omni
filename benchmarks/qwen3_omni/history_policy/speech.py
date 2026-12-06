# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generate frozen spoken questions and check them with an unhinted ASR."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import html
import json
import re
import subprocess
import wave
from pathlib import Path

import requests

from benchmarks.qwen3_omni.history_policy.data import digest, write_json
from benchmarks.qwen3_omni.history_policy.runner import question_text

CRITICAL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty "
    "sixty seventy eighty ninety hundred thousand point first second third fourth fifth "
    "last previous before after current now earlier later beginning not no never without except only"
).split()
PHONETIC = dict(
    zip(
        "abcdefghijklmnopqrstuvwxyz",
        (
            "alfa bravo charlie delta echo foxtrot golf hotel india juliett kilo lima mike november "
            "oscar papa quebec romeo sierra tango uniform victor whiskey x-ray yankee zulu"
        ).split(),
    )
)


def spelling_targets(question: dict) -> set[str]:
    if question["question"].lower().startswith("who "):
        return {word for option in question["options"] for word in words(option) if word not in CRITICAL}
    targets = {
        part.lower()
        for option in question["options"]
        for code in re.findall(r"\b[A-Z][A-Z0-9]*\b", option)
        for part in re.findall(r"[A-Z]+", code)
        if part not in ("A", "I") and part.lower() not in CRITICAL
    }
    if question["question"].lower().startswith("what action "):
        targets.update(words(option)[0] for option in question["options"] if words(option))
    return targets


def speech_words(question: dict, value: str) -> list[str]:
    """Normalize literal letter spelling and explicit option labels only."""
    source = words(value)
    targets = spelling_targets(question)
    stripped, index = [], 0
    while index < len(source):
        word = source[index]
        following = source[index + 1] if index + 1 < len(source) else ""
        if word in ("option", "letter"):
            symbol = None
            for letter, code in PHONETIC.items():
                alternatives = [words(code)]
                alternatives += {"a": [["alpha"]], "j": [["juliet"]], "w": [["whisky"]], "x": [["xray"]]}.get(
                    letter, []
                )
                match = next((v for v in alternatives if source[index + 1 : index + 1 + len(v)] == v), None)
                if match:
                    symbol = letter
                    index += 1 + len(match)
                    break
            if symbol:
                stripped.append(symbol)
                continue
        if (word == "option" and following in "abcdefgh" and len(following) == 1) or (
            word == "letter" and len(following) == 1 and following.isalpha()
        ):
            index += 1
            continue
        # Standard British number reading adds "and" after a scale word.
        if word == "and" and index and source[index - 1] in ("hundred", "thousand") and following in CRITICAL[:28]:
            index += 1
            continue
        stripped.append(word)
        index += 1
    result, index = [], 0
    candidates = sorted((word for word in targets if len(word) > 1 and word.isalpha()), key=len, reverse=True)
    while index < len(stripped):
        matched = next((word for word in candidates if stripped[index : index + len(word)] == list(word)), None)
        if matched:
            result.append(matched)
            index += len(matched)
        else:
            result.append(stripped[index])
            index += 1
    return result


def speech_markup(question: dict, *, phonetic=False) -> str:
    targets = spelling_targets(question)

    def spell(text):
        parts = re.split(r"([A-Za-z]+|[0-9]+)", text)
        return " ".join(
            " ".join(
                f'letter {PHONETIC[c.lower()]}<break time="80ms"/>'
                if phonetic
                else f'letter <say-as interpret-as="characters">{c}</say-as><break time="80ms"/>'
                for c in part
            )
            if part.lower() in targets and part.isalpha()
            else html.escape(part)
            for part in parts
        )

    options = []
    for index, option in enumerate(question["options"]):
        # Separate the label from an initial article (e.g. A. A pickaxe).
        rendered = spell(option.rstrip("."))
        if not targets:
            rendered = re.sub(r"^(\w+)(\s+)", r'\1<break time="250ms"/>\2', rendered)
        label = (
            PHONETIC[chr(97 + index)] if phonetic else f'<say-as interpret-as="characters">{chr(65 + index)}</say-as>'
        )
        options.append(f'Option {label}<break time="250ms"/>{rendered}<break time="400ms"/>')
    return "<speak>" + html.escape(question["question"]) + '<break time="400ms"/>' + "".join(options) + "</speak>"


def words(value: str) -> list[str]:
    small = (
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen"
    ).split()
    tens = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()

    def number(value: int) -> list[str]:
        if value < 20:
            return [small[value]]
        if value < 100:
            return [tens[value // 10], *([] if value % 10 == 0 else number(value % 10))]
        if value < 1000:
            return [*number(value // 100), "hundred", *([] if value % 100 == 0 else number(value % 100))]
        if value < 10000:
            return [*number(value // 1000), "thousand", *([] if value % 1000 == 0 else number(value % 1000))]
        return [str(value)]

    result = []
    for token in re.findall(r"[a-z]+|[0-9]+(?:\.[0-9]+)?", value.lower().replace(",", "")):
        if re.fullmatch(r"[0-9]+\.[0-9]+", token):
            integer, fraction = token.split(".")
            result.extend([*number(int(integer)), "point", *(small[int(digit)] for digit in fraction)])
        else:
            result.extend(number(int(token)) if token.isdigit() else [token])
    return result


def word_error_rate(reference: str, hypothesis: str) -> float:
    return token_error_rate(words(reference), words(hypothesis))


def token_error_rate(expected: list[str], actual: list[str]) -> float:
    previous = list(range(len(actual) + 1))
    for index, word in enumerate(expected, 1):
        current = [index]
        for other, token in enumerate(actual, 1):
            current.append(min(previous[other] + 1, current[-1] + 1, previous[other - 1] + (word != token)))
        previous = current
    return previous[-1] / max(1, len(expected))


def content_audit(question: dict, recognized: str) -> dict:
    """Do not let a small overall WER hide changed alternatives or time cues."""
    transcript = question_text(question)
    actual = speech_words(question, recognized)
    cursor, aligned = 0, []
    for index, option in enumerate(question["options"]):
        expected = [chr(97 + index), *speech_words(question, option)]
        matches = [
            i for i in range(cursor, len(actual) - len(expected) + 1) if actual[i : i + len(expected)] == expected
        ]
        aligned.append(bool(matches))
        if matches:
            cursor = matches[0] + len(expected)
    expected = speech_words(question, transcript)
    cues_equal = [w for w in expected if w in CRITICAL] == [w for w in actual if w in CRITICAL]
    wer = token_error_rate(expected, actual)
    return {
        "word_error_rate": wer,
        "options_aligned": aligned,
        "critical_cues_equal": cues_equal,
        "content_consistent": wer <= 0.15 and all(aligned) and cues_equal,
    }


def speech_timeline(manifest: dict, output: Path) -> dict:
    """Inspect actual WAV intervals ending at each annotated question time."""
    cached = json.loads((output / "manifest.json").read_text())["questions"]
    intervals, conflicts = [], []
    for case in manifest["cases"]:
        previous_end = None
        for question in case["questions"]:
            record = cached[f"{case['id']}/{question['id']}"]
            with wave.open(str(output / record["path"]), "rb") as audio:
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                    raise ValueError("Frozen speech must use mono PCM16 at 16 kHz")
                duration = audio.getnframes() / audio.getframerate()
            end = question["time_s"]
            start = end - duration
            slack = start - previous_end if previous_end is not None else None
            row = {
                "video_id": case["id"],
                "question_id": question["id"],
                "start_s": start,
                "end_s": end,
                "duration_s": duration,
                "answer_slack_s": slack,
            }
            intervals.append(row)
            if slack is not None and slack < 0:
                conflicts.append(row)
            previous_end = end
    return {
        "passed": not conflicts,
        "questions": len(intervals),
        "conflicts": conflicts,
        "minimum_answer_slack_s": min(
            (r["answer_slack_s"] for r in intervals if r["answer_slack_s"] is not None), default=None
        ),
        "intervals": intervals,
    }


def verified_recordings(manifest: dict, output: Path) -> bool:
    """Recheck frozen input/evidence before reusing a completed speech audit."""
    path = output / "manifest.json"
    if not path.exists():
        return False
    cached = json.loads(path.read_text())
    for case in manifest["cases"]:
        for question in case["questions"]:
            record = cached["questions"].get(f"{case['id']}/{question['id']}")
            if record is None or not record.get("verified"):
                return False
            if record["transcript"] != question_text(question) or digest(output / record["path"]) != record["sha256"]:
                raise ValueError("Frozen spoken-question content changed")
            if not content_audit(question, record.get("asr_text", ""))["content_consistent"]:
                raise ValueError("Frozen speech audit is inconsistent with the expected question")
    if manifest["cases"] and not speech_timeline(manifest, output)["passed"]:
        raise ValueError("Frozen speech question input intervals overlap")
    return bool(manifest["cases"])


def synthesize(transcript: str, path: Path, voice: str, rate: int, *, markup=False) -> None:
    original = path.with_suffix(".source.wav")
    subprocess.run(
        [
            "espeak-ng",
            *(["-m", "-g", "6"] if markup else []),
            "-v",
            voice,
            "-s",
            str(rate),
            "-w",
            str(original),
            "--stdin",
        ],
        input=transcript,
        text=True,
        check=True,
        timeout=60,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(original),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
        timeout=60,
    )
    original.unlink()


def prepare(
    manifest: dict, output: Path, *, asr_url: str | None, asr_model: str, videos: set[str] | None = None
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "manifest.json"
    existing = json.loads(destination.read_text()) if destination.exists() else {"questions": {}}
    expected = [
        (case, q) for case in manifest["cases"] if videos is None or case["id"] in videos for q in case["questions"]
    ]

    def generate(case, question):
        identity = f"{case['id']}/{question['id']}"
        transcript = question_text(question)
        cached = existing["questions"].get(identity)
        if cached is not None:
            if cached["transcript"] != transcript or digest(output / cached["path"]) != cached["sha256"]:
                raise ValueError("Frozen spoken-question content changed")
            if cached.get("verified") and content_audit(question, cached.get("asr_text", ""))["content_consistent"]:
                return identity, cached
            if asr_url is None:
                return identity, cached
        previous = {a["path"]: a for a in (cached or {}).get("audit_attempts", [])}
        attempts = []
        # Keep all failed synthesis/audit attempts. Only the speech rendering
        # changes here, never the question, alternatives, or reference answer.
        for index, (voice, rate, markup, phonetic) in enumerate(
            (
                ("en-us", 160, False, False),
                ("en-gb", 150, False, False),
                ("en-us", 145, True, False),
                ("en-gb", 135, True, False),
                ("en-us", 145, True, True),
                ("en-gb", 135, True, True),
            )
        ):
            relative = f"{case['id']}-{question['id']}-{index}.wav"
            path = output / relative
            if relative in previous and "asr_text" in previous[relative]:
                old = previous[relative]
                if digest(path) != old["sha256"]:
                    raise ValueError("A failed speech attempt changed")
                audit = {**old, **content_audit(question, old["asr_text"])}
                attempts.append(audit)
                if audit["content_consistent"]:
                    break
                continue
            synthesis_text = speech_markup(question, phonetic=phonetic) if markup else transcript
            if not path.exists():
                synthesize(synthesis_text, path, voice, rate, markup=markup)
            with wave.open(str(path), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
            audit = {"voice": voice, "rate": rate, "path": relative, "sha256": digest(path), "duration_s": duration}
            audit.update(synthesis_text=synthesis_text, markup=markup, phonetic=phonetic)
            if asr_url is not None:
                with path.open("rb") as audio:
                    response = requests.post(
                        asr_url, data={"model": asr_model}, files={"file": (path.name, audio, "audio/wav")}, timeout=120
                    )
                response.raise_for_status()
                recognized = response.json()["text"]
                audit.update(asr_text=recognized, **content_audit(question, recognized))
            attempts.append(audit)
            if asr_url is None or audit["content_consistent"]:
                break
        chosen = min(
            attempts,
            key=lambda value: (not value.get("content_consistent", False), value.get("word_error_rate", float("inf"))),
        )
        record = {
            **chosen,
            "transcript": transcript,
            "transcript_sha256": hashlib.sha256(transcript.encode()).hexdigest(),
            "verified": asr_url is not None and chosen["content_consistent"],
            "audit_attempts": attempts,
        }
        return identity, record

    result = dict(existing["questions"])
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(generate, case, question) for case, question in expected]
        for future in concurrent.futures.as_completed(futures):
            identity, value = future.result()
            result[identity] = value
            write_json(
                destination,
                {
                    "engine": "espeak-ng",
                    "asr_model": asr_model if asr_url else None,
                    "word_error_rate_limit": 0.15,
                    "audit_protocol": "literal-spelling-phonetic-options-negation-v3",
                    "questions": result,
                    "all_verified": all(value.get("verified", False) for value in result.values()),
                },
            )
    return json.loads(destination.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--asr-url")
    parser.add_argument("--asr-model", default="history-asr")
    parser.add_argument("--videos", default="")
    args = parser.parse_args()
    result = prepare(
        json.loads(args.manifest.read_text()),
        args.output,
        asr_url=args.asr_url,
        asr_model=args.asr_model,
        videos=set(args.videos.split(",")) if args.videos else None,
    )
    print(json.dumps({"recordings": len(result["questions"]), "all_verified": result["all_verified"]}))


if __name__ == "__main__":
    main()
