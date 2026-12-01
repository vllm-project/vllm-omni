# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Config of a converted pyannote/speaker-diarization-3.1 checkpoint.

The pyannote repositories ship Lightning checkpoints and a pipeline
``config.yaml``, not a HuggingFace ``config.json``; ``convert_checkpoint``
writes both files this config reads. The stage holds no vLLM attention
layers, so the generic transformer fields stay at their defaults.
"""

from __future__ import annotations

from typing import Any

from transformers.configuration_utils import PretrainedConfig

# speaker-diarization-3.1 pipeline config.yaml, params.clustering.
DEFAULT_CLUSTERING_THRESHOLD = 0.7045654963945799
DEFAULT_MIN_CLUSTER_SIZE = 12


class PyannoteDiarizationConfig(PretrainedConfig):
    model_type = "pyannote_diarization"

    def __init__(
        self,
        sample_rate: int = 16000,
        window_seconds: float = 10.0,
        step_seconds: float = 1.0,
        clustering_threshold: float = DEFAULT_CLUSTERING_THRESHOLD,
        min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("architectures", ["PyannoteDiarizationModel"])
        super().__init__(**kwargs)
        self.sample_rate = int(sample_rate)
        self.window_seconds = float(window_seconds)
        self.step_seconds = float(step_seconds)
        self.clustering_threshold = float(clustering_threshold)
        self.min_cluster_size = int(min_cluster_size)
