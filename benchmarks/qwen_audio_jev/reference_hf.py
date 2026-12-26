# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run Qwen-Audio-3.1-Jev-Tiny with its native Hugging Face checkpoint code."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel, AutoTokenizer, WhisperFeatureExtractor
from transformers.audio_utils import mel_filter_bank

SAMPLE_RATE = 16000
N_FFT = 400
N_MELS = 128
WINDOW_SIZE = 6000
DOWNSAMPLE_RATE = 16
SYSTEM_PROMPT = "You are an audio decision model. Base each answer on the supplied audio."
NOUL_DEFAULT_CRITERIA = {
    "true": "The proposition in the question is true.",
    "false": "The proposition in the question is false.",
}
DEFAULT_QUESTIONS: dict[str, dict[str, Any]] = {
    "speech_present": {
        "type": "noul",
        "instructions": "Does the audio contain human speech?",
        "criteria": NOUL_DEFAULT_CRITERIA,
    },
    "top_sound": {
        "type": "choice",
        "instructions": "Is the main sound in audio_0 human speech or music?",
        "criteria": {"speech": "spoken language", "music": "music"},
    },
    "clarity": {
        "type": "score",
        "instructions": "Rate the clarity of the speech in audio_0.",
        "criteria": ["unintelligible", "partly intelligible", "clearly intelligible"],
    },
}


def load_waveform(path: Path) -> np.ndarray:
    waveform, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        import torchaudio.functional as audio_functional

        waveform = audio_functional.resample(torch.from_numpy(waveform), sample_rate, SAMPLE_RATE).numpy()
    return np.asarray(waveform, dtype=np.float32)


def audio_token_count(frames: int) -> int:
    windows, tail = divmod(int(frames), WINDOW_SIZE)
    stride = (WINDOW_SIZE + DOWNSAMPLE_RATE - 1) // DOWNSAMPLE_RATE
    return windows * stride + (tail + DOWNSAMPLE_RATE - 1) // DOWNSAMPLE_RATE


def audio_roles(num_clips: int) -> list[str]:
    return ["input"] * num_clips


def build_prompt(
    tokenizer: Any, question_id: str, question: dict[str, Any], audio_tokens: list[int]
) -> tuple[list[int], list[int]]:
    criteria = question.get("criteria")
    if question["type"] == "noul" and criteria is None:
        criteria = NOUL_DEFAULT_CRITERIA
    payload = {
        "state": {
            "audio": [
                {"id": f"audio_{index}", "role": role} for index, role in enumerate(audio_roles(len(audio_tokens)))
            ]
        },
        "model": "qwen-audio-jev",
        "questions": {
            question_id: {
                "type": question["type"],
                "instructions": question["instructions"],
                "criteria": criteria,
            }
        },
    }
    request_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    encode = tokenizer.encode
    token_ids = list(encode(f"<|im_start|>system\n{SYSTEM_PROMPT}\n\n{request_text}<|im_end|>\n"))
    token_ids.extend(encode("<|im_start|>user\n"))
    audio_start = list(encode("<|audio_start|>"))
    audio_end = list(encode("<|audio_end|>"))
    feature_begs: list[int] = []
    for count in audio_tokens:
        token_ids.extend(audio_start)
        feature_begs.append(len(token_ids))
        token_ids.extend([0] * count)
        token_ids.extend(audio_end)
    token_ids.extend(encode("<decide>"))
    return token_ids, feature_begs


def decode_answer(task: str, question: dict[str, Any], output: Any) -> dict[str, Any]:
    if task == "noul":
        probability = float(output.noul_logits[0].float().sigmoid().item())
        return {"type": "noul", "noul": probability}
    if task == "choice":
        names = list(question["criteria"])
        count = len(names)
        logits = output.choice_logits[0, :count].float()
        probabilities = logits.softmax(-1)
        top = int(probabilities.argmax().item())
        return {
            "type": "choice",
            "choice": names[top],
            "probabilities": dict(zip(names, probabilities.tolist())),
            "logits": logits.tolist(),
        }
    count = len(question["criteria"])
    logits = output.score_logits[0, :count].float()
    probabilities = logits.softmax(-1)
    return {
        "type": "score",
        "score": float(sum(index * probability for index, probability in enumerate(probabilities.tolist()))),
        "probabilities": {str(index): probability for index, probability in enumerate(probabilities.tolist())},
        "logits": logits.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--audio", action="append", required=True, help="audio clip path; repeat for two clips")
    parser.add_argument("--questions", help="JSON mapping of question id to question spec")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if len(args.audio) > 2:
        parser.error("Qwen-Audio-3.1-Jev-Tiny accepts one or two audio clips")

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8")) if args.questions else DEFAULT_QUESTIONS
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    feature_extractor = WhisperFeatureExtractor(
        feature_size=N_MELS,
        sampling_rate=SAMPLE_RATE,
        padding_value=0.0,
        return_attention_mask=True,
    )
    feature_extractor.mel_filters = mel_filter_bank(
        num_frequency_bins=N_FFT // 2 + 1,
        num_mel_filters=N_MELS,
        min_frequency=0.0,
        max_frequency=SAMPLE_RATE / 2,
        sampling_rate=SAMPLE_RATE,
        mel_scale="slaney",
        norm="slaney",
        dtype="float32",
    )
    model = AutoModel.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    clip_records: list[dict[str, Any]] = []
    speeches: list[torch.Tensor] = []
    audio_tokens: list[int] = []
    for audio_path in args.audio:
        waveform = load_waveform(Path(audio_path))
        mel = feature_extractor(
            waveform,
            sampling_rate=SAMPLE_RATE,
            padding=False,
            truncation=False,
            return_attention_mask=False,
            return_tensors="np",
        ).input_features[0]
        speech = torch.from_numpy(np.ascontiguousarray(mel.T)).float()
        frames = int(speech.shape[0])
        tokens = audio_token_count(frames)
        speeches.append(speech)
        audio_tokens.append(tokens)
        clip_records.append({"path": audio_path, "frames": frames, "audio_tokens": tokens})
    inputs: dict[str, Any] = {}
    for question_id, question in questions.items():
        token_ids, feature_begs = build_prompt(tokenizer, question_id, question, audio_tokens)
        inputs[question_id] = {
            "input_ids": torch.tensor([token_ids], dtype=torch.long, device="cuda:0"),
            "speech": speeches,
            "feature_beg": feature_begs,
            "fake_token_len": audio_tokens,
            "decision_position": len(token_ids) - 1,
            "tokens": len(token_ids),
        }

    answers: dict[str, dict[str, Any]] = {}
    timings: list[list[float]] = [[] for _ in questions]
    with torch.inference_mode():
        for _ in range(args.warmup):
            for question_id, question in questions.items():
                item = inputs[question_id]
                model(
                    input_ids=item["input_ids"],
                    speech=item["speech"],
                    feature_beg=item["feature_beg"],
                    fake_token_len=item["fake_token_len"],
                    decision_position=item["decision_position"],
                )
        for _ in range(args.repeat):
            for index, (question_id, question) in enumerate(questions.items()):
                item = inputs[question_id]
                torch.accelerator.synchronize()
                start = time.perf_counter()
                output = model(
                    input_ids=item["input_ids"],
                    speech=item["speech"],
                    feature_beg=item["feature_beg"],
                    fake_token_len=item["fake_token_len"],
                    decision_position=item["decision_position"],
                )
                torch.accelerator.synchronize()
                timings[index].append(time.perf_counter() - start)
                answers[question_id] = decode_answer(question["type"], question, output)

    print(
        json.dumps(
            {
                "clips": clip_records,
                "state_roles": audio_roles(len(audio_tokens)),
                "prompt_tokens": {question_id: item["tokens"] for question_id, item in inputs.items()},
                "warmup": args.warmup,
                "repeat": args.repeat,
                "median_s": {
                    question_id: statistics.median(values)
                    for (question_id, _), values in zip(questions.items(), timings, strict=True)
                },
                "min_s": {
                    question_id: min(values)
                    for (question_id, _), values in zip(questions.items(), timings, strict=True)
                },
                "max_s": {
                    question_id: max(values)
                    for (question_id, _), values in zip(questions.items(), timings, strict=True)
                },
                "live_gpu_gib": torch.accelerator.memory_allocated() / (1024**3),
                "peak_gpu_gib": torch.accelerator.max_memory_allocated() / (1024**3),
                "answers": answers,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
