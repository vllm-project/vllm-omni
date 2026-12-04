# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reasoning router for SOV-Omni-1-Mini.

Classifies each spoken user turn from its EmbeddingGemma-2 audio embedding
through the logistic-regression head shipped in ``router/head.safetensors`` to
decide whether ``enable_thinking`` should be enabled for that turn.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

from vllm_omni.transformers_utils.repo_utils import hf_api

SAMPLE_RATE = 16000


class SovOmniReasoningRouter:
    """Fast GPU/CPU reasoning router for SOV-Omni-1-Mini turns."""

    def __init__(
        self,
        head_path: str | Path,
        config: Mapping[str, object],
        device: str | None = None,
        threshold: float | None = None,
        embedding_model_path: str | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        head = load_file(str(head_path))
        self.weight = head["weight"].astype(np.float32)
        self.bias = float(head["bias"][0])
        self.config = dict(config)
        self.threshold = float(threshold if threshold is not None else self.config.get("threshold", 0.5129))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        model_ref = embedding_model_path or str(self.config["embedding_model"])
        model_kwargs: dict[str, object] = {
            "torch_dtype": torch.bfloat16 if self.device.startswith("cuda") else torch.float32,
        }
        st_kwargs: dict[str, object] = {
            "device": self.device,
            "model_kwargs": model_kwargs,
            "config_kwargs": {"vision_config": None},
        }
        if embedding_model_path is None and self.config.get("embedding_revision"):
            st_kwargs["revision"] = self.config["embedding_revision"]

        self.embedder = SentenceTransformer(model_ref, **st_kwargs)

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str | Path,
        subfolder: str = "router",
        *,
        device: str | None = None,
        threshold: float | None = None,
        embedding_model_path: str | None = None,
    ) -> SovOmniReasoningRouter:
        path = Path(repo_or_dir)
        if path.is_dir():
            base = path / subfolder if (path / subfolder).is_dir() else path
            head_path = base / "head.safetensors"
            cfg_path = base / "config.json"
        else:
            api = hf_api()
            head_path = Path(api.hf_hub_download(str(repo_or_dir), "head.safetensors", subfolder=subfolder))
            cfg_path = Path(api.hf_hub_download(str(repo_or_dir), "config.json", subfolder=subfolder))
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        return cls(
            head_path,
            cfg,
            device=device,
            threshold=threshold,
            embedding_model_path=embedding_model_path,
        )

    @staticmethod
    def _load_audio(audio: str | Path | np.ndarray) -> np.ndarray:
        if isinstance(audio, (str, Path)):
            import soundfile as sf

            wav, sr = sf.read(str(audio), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1)
            if sr != SAMPLE_RATE:
                try:
                    import soxr

                    wav = soxr.resample(wav, sr, SAMPLE_RATE, quality="HQ").astype(np.float32)
                except ImportError:
                    from math import gcd

                    from scipy.signal import resample_poly

                    g = gcd(int(sr), SAMPLE_RATE)
                    wav = resample_poly(wav, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
            return wav
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        return arr

    def probabilities(self, audios: list[str | Path | np.ndarray]) -> list[float]:
        items = [{"audio": self._load_audio(a)} for a in audios]
        embs = self.embedder.encode(
            items,
            normalize_embeddings=bool(self.config.get("normalize_embeddings", True)),
            show_progress_bar=False,
        )
        logits = embs.astype(np.float32) @ self.weight + self.bias
        probs = 1.0 / (1.0 + np.exp(-logits))
        return [float(p) for p in probs]

    def probability(self, audio: str | Path | np.ndarray) -> float:
        return self.probabilities([audio])[0]

    def needs_reasoning(self, audio: str | Path | np.ndarray) -> bool:
        return self.probability(audio) > self.threshold

    def chat_template_kwargs(self, audio: str | Path | np.ndarray) -> dict[str, bool]:
        return {"enable_thinking": self.needs_reasoning(audio)}
