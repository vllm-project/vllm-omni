# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SenseVoiceSmall whole-utterance transcription.

Adapted from SGLang-Omni's Apache-2.0 SenseVoice frontend and SAN-M encoder.
The inference layers here follow the native model.pt parameter names.
"""

from __future__ import annotations

import math
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sentencepiece import SentencePieceProcessor
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torchaudio.compliance.kaldi import fbank

LANGUAGE_IDS = {"auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12}
FIRST_TAG_ID = 24884
VOCAB_SIZE = 25055
TOKENIZER_FILE = "chn_jpn_yue_eng_ko_spectok.bpe.model"


def validate_audio(audio: np.ndarray, language: str | None) -> None:
    """Check an individual request before admitting it to a batch."""
    if language is not None and language not in LANGUAGE_IDS:
        raise ValueError("SenseVoiceSmall language must be auto, zh, en, yue, ja or ko")
    if audio.ndim != 1 or not 400 <= audio.size <= 480000:
        raise ValueError("SenseVoiceSmall expects 25 ms to 30 s of mono 16 kHz audio")
    if not (audio.min() >= -32768 and audio.max() <= 32768):
        raise ValueError("SenseVoiceSmall requires finite audio samples within the PCM range")


def _load_cmvn(path: Path) -> torch.Tensor:
    vectors = [
        [float(value) for value in line.split("[", 1)[1].split("]", 1)[0].split()]
        for line in path.read_text().splitlines()
        if line.strip().startswith("<LearnRateCoef>") and "[" in line and "]" in line
    ]
    params = torch.tensor(vectors, dtype=torch.float32, device="cpu")
    if params.shape != (2, 560) or not params.isfinite().all():
        raise ValueError(f"Expected two finite 560-element CMVN vectors in {path}")
    return params


def _features(audio: np.ndarray, cmvn: torch.Tensor) -> torch.Tensor:
    pcm = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0) * 32768.0
    frames = fbank(pcm, num_mel_bins=80, window_type="hamming", dither=0.0)
    windows = F.pad(frames.T, (3, 3), mode="replicate").unfold(1, 7, 6)
    return (windows.permute(1, 2, 0).flatten(1) + cmvn[0]) * cmvn[1]


class _Attention(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.linear_q_k_v = nn.Linear(input_size, 3 * 512)
        self.linear_out = nn.Linear(512, 512)
        self.fsmn_block = nn.Conv1d(512, 512, 11, padding=5, groups=512, bias=False)

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        batch, time, _ = x.shape
        q, k, v = self.linear_q_k_v(x).chunk(3, dim=-1)
        values = v if valid is None else v * valid.unsqueeze(-1)
        memory = self.fsmn_block(values.transpose(1, 2)).transpose(1, 2) + values
        heads = [t.view(batch, time, 4, 128).transpose(1, 2) for t in (q, k, v)]
        context = F.scaled_dot_product_attention(*heads, attn_mask=None if valid is None else valid[:, None, None, :])
        return self.linear_out(context.transpose(1, 2).reshape(batch, time, 512)) + memory


class _Layer(nn.Module):
    def __init__(self, input_size: int = 512):
        super().__init__()
        self.norm1 = nn.LayerNorm(input_size)
        self.self_attn = _Attention(input_size)
        self.norm2 = nn.LayerNorm(512)
        self.feed_forward = nn.ModuleDict({"w_1": nn.Linear(512, 2048), "w_2": nn.Linear(2048, 512)})

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        hidden = self.self_attn(self.norm1(x), valid)
        if x.shape[-1] == hidden.shape[-1]:
            hidden = hidden + x
        ff = self.feed_forward
        hidden = hidden + ff["w_2"](F.relu(ff["w_1"](self.norm2(hidden))))
        return hidden if valid is None else hidden * valid.unsqueeze(-1)


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoders0 = nn.ModuleList([_Layer(560)])
        self.encoders = nn.ModuleList(_Layer() for _ in range(49))
        self.after_norm = nn.LayerNorm(512)
        self.tp_encoders = nn.ModuleList(_Layer() for _ in range(20))
        self.tp_norm = nn.LayerNorm(512)

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        positions = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype)
        frequencies = torch.arange(280, device=x.device, dtype=x.dtype) * (-math.log(10000.0) / 279)
        angles = positions[:, None] * frequencies.exp()
        x = x * math.sqrt(512) + torch.cat((angles.sin(), angles.cos()), dim=-1)
        x = self.encoders0[0](x, valid)
        for layer in self.encoders:
            x = layer(x, valid)
        x = self.after_norm(x)
        for layer in self.tp_encoders:
            x = layer(x, valid)
        return self.tp_norm(x)


class _SenseVoiceSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 560)
        self.encoder = _Encoder()
        self.ctc = nn.ModuleDict({"ctc_lo": nn.Linear(512, VOCAB_SIZE)})

    def forward(self, features: list[torch.Tensor], languages: list[int]) -> list[list[int]]:
        lengths = [len(row) for row in features]
        longest = max(lengths)
        padded = len(features) * longest
        if padded - sum(lengths) >= 1024:
            order = sorted(range(len(features)), key=lengths.__getitem__)
            saving, cut = max(((longest - lengths[i]) * k, k) for k, i in enumerate(order, 1))
            if saving >= 1024 and saving * 3 >= padded:
                result: list[list[int]] = [[] for _ in features]
                for group in (order[:cut], order[cut:]):
                    rows = self._encode([features[i] for i in group], [languages[i] for i in group])
                    for i, row in zip(group, rows, strict=True):
                        result[i] = row
                return result
        return self._encode(features, languages)

    def _encode(self, features: list[torch.Tensor], languages: list[int]) -> list[list[int]]:
        device = self.embed.weight.device
        queries = torch.tensor([[lang, 1, 2, 14] for lang in languages], device=device)
        frames = pad_sequence(features, batch_first=True).to(device)
        inputs = torch.cat((self.embed(queries), frames), dim=1)
        lengths = [len(row) + queries.shape[1] for row in features]
        valid = None
        if min(lengths) != max(lengths):
            valid = torch.arange(inputs.shape[1], device=device) < torch.tensor(lengths, device=device)[:, None]
        hidden = self.encoder(inputs, valid)
        packed = torch.cat([row[:n] for row, n in zip(hidden, lengths, strict=True)])
        ids = self.ctc["ctc_lo"](packed).argmax(-1).cpu()
        return [row.tolist() for row in ids.split(lengths)]


class SenseVoiceASR:
    def __init__(self, model: _SenseVoiceSmall, tokenizer: SentencePieceProcessor, cmvn: torch.Tensor):
        self.model = model
        self.tokenizer = tokenizer
        self.cmvn = cmvn

    @classmethod
    def from_pretrained(cls, model: str, device: torch.device, revision: str | None = None) -> SenseVoiceASR:
        path = Path(model)
        if not path.is_dir():
            from vllm_omni.transformers_utils.repo_utils import hf_api

            path = Path(
                hf_api().snapshot_download(
                    model, revision=revision, allow_patterns=["model.pt", "am.mvn", TOKENIZER_FILE]
                )
            )
        cmvn = _load_cmvn(path / "am.mvn")
        tokenizer = SentencePieceProcessor(model_file=str(path / TOKENIZER_FILE))
        if tokenizer.vocab_size() != VOCAB_SIZE or tokenizer.id_to_piece(FIRST_TAG_ID) != "<|zh|>":
            raise ValueError("Expected the SenseVoiceSmall vocabulary and control tags")
        state = torch.load(path / "model.pt", map_location="cpu", weights_only=True, mmap=True)
        with torch.device("meta"):
            network = _SenseVoiceSmall()
        network.load_state_dict(state, strict=True, assign=True)
        network.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
        return cls(network, tokenizer, cmvn)

    @torch.inference_mode()
    def transcribe_batch(self, audio: list[np.ndarray], languages: list[str | None]) -> list[str]:
        """Decode mono 16 kHz clips in input order, returning plain text without control tags."""
        texts = [""] * len(audio)
        indices, features, language_ids = [], [], []
        for index, (clip, language) in enumerate(zip(audio, languages, strict=True)):
            validate_audio(clip, language)
            if not clip.any():
                continue
            indices.append(index)
            features.append(_features(clip, self.cmvn))
            language_ids.append(LANGUAGE_IDS[language or "auto"])
        if indices:
            for index, frames in zip(indices, self.model(features, language_ids), strict=True):
                ids = [token for token, _ in groupby(frames) if 0 < token < FIRST_TAG_ID]
                texts[index] = self.tokenizer.decode(ids) if ids else ""
        return texts
