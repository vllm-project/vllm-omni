# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""WildSongBench request sampling for ``vllm bench serve``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import regex
from vllm.benchmarks.datasets import BenchmarkDataset, SampleRequest
from vllm.tokenizers import TokenizerLike

DATASET = "m-a-p/WildSongBench"
SECTION_TAG = regex.compile(r"\[[^\]\n]+\]")
HAN = regex.compile(r"\p{Script=Han}")


@dataclass
class WildSongSampleRequest(SampleRequest):
    prompt_id: int = 0
    candidate_index: int = 0
    language: str = "en"
    audio_path: str = ""
    candidates_per_prompt: int = 1
    asr_repeats: int = 1
    asr_url: str | None = None
    per_eval: bool = False
    asr_timeout: float | None = None
    output_dir: str = ""
    workload_metadata: dict[str, Any] | None = None


def _load_rows(dataset_path: str | None, revision: str | None) -> list[dict[str, Any]]:
    if dataset_path:
        path = Path(dataset_path)
        source = path.read_text(encoding="utf-8")
        return (
            [json.loads(line) for line in source.splitlines() if line.strip()]
            if path.suffix == ".jsonl"
            else json.loads(source)
        )

    from datasets import load_dataset

    return list(load_dataset(DATASET, revision=revision, split="test"))


class WildSongBenchDataset(BenchmarkDataset):
    """Load WildSongBench prompts and expand each prompt into candidates."""

    DEFAULT_OUTPUT_LEN = 0

    def __init__(
        self,
        dataset_path: str | None = None,
        dataset_revision: str | None = None,
        candidates_per_prompt: int = 1,
        asr_repeats: int = 1,
        asr_url: str | None = None,
        asr_timeout: float | None = None,
        per_eval: bool = False,
        workload_metadata: dict[str, Any] | None = None,
        output_dir: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(dataset_path=dataset_path, disable_shuffle=True, **kwargs)
        if candidates_per_prompt < 1:
            raise ValueError("--candidates-per-prompt must be at least 1")
        if asr_repeats < 1:
            raise ValueError("--asr-repeats must be at least 1")
        if asr_repeats != 1 and not per_eval:
            raise ValueError("--asr-repeats requires --per-eval")
        if per_eval and output_dir is None:
            raise ValueError("--per-eval requires --result-dir")
        self.dataset_revision = dataset_revision
        self.candidates_per_prompt = candidates_per_prompt
        self.asr_repeats = asr_repeats
        self.asr_url = asr_url
        self.asr_timeout = asr_timeout
        self.per_eval = per_eval
        self.workload_metadata = dict(workload_metadata or {})
        self.output_dir = Path(output_dir) if output_dir else None
        self.rows = [_parse_row(index, row) for index, row in enumerate(_load_rows(dataset_path, dataset_revision))]
        if not self.rows:
            raise ValueError("WildSongBench input is empty")

    def sample(
        self,
        tokenizer: TokenizerLike,
        num_requests: int,
        request_id_prefix: str = "",
        no_oversample: bool = False,
        **kwargs: Any,
    ) -> list[SampleRequest]:
        del tokenizer, kwargs
        prompts = self.rows if num_requests <= 0 else self.rows[:num_requests]
        requests: list[SampleRequest] = []
        for row in prompts:
            for candidate_index in range(self.candidates_per_prompt):
                request_id = row["id"] * self.candidates_per_prompt + candidate_index
                audio_path = str(self.output_dir / f"{request_id:04d}.wav") if self.output_dir is not None else ""
                requests.append(
                    WildSongSampleRequest(
                        prompt=row["input"],
                        prompt_len=0,
                        request_id=f"{request_id_prefix}{request_id}",
                        request_overrides={
                            "instructions": row["instructions"],
                            "stream": False,
                            "response_format": "wav",
                        },
                        expected_output_len=0,
                        prompt_id=row["id"],
                        candidate_index=candidate_index,
                        language=row["language"],
                        audio_path=audio_path,
                        candidates_per_prompt=self.candidates_per_prompt,
                        asr_repeats=self.asr_repeats,
                        asr_url=self.asr_url,
                        asr_timeout=self.asr_timeout,
                        per_eval=self.per_eval,
                        output_dir=str(self.output_dir) if self.output_dir else "",
                        workload_metadata=self.workload_metadata,
                    )
                )
        if not requests and no_oversample:
            raise ValueError("No WildSongBench requests were selected")
        return requests


def _parse_row(index: int, row: dict[str, Any]) -> dict[str, Any]:
    _, tags, body = row["prompt"].partition("[Tags]")
    style, separator, lyrics = body.partition("[start_of_user_prompt]")
    lyrics = lyrics.strip().removesuffix("[end_of_user_prompt]").strip()
    if not tags or not separator or not style.strip() or not lyrics:
        raise ValueError(f"Malformed WildSongBench prompt at row {index}")
    clean_lyrics = SECTION_TAG.sub("", lyrics)
    return {
        "id": index,
        "input": lyrics,
        "instructions": style.strip(),
        "language": "zh" if HAN.search(clean_lyrics) else "en",
    }
