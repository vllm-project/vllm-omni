# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SenseNova-Vision task aliases and immutable checkpoint defaults."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class SenseNovaVisionGenParams:
    """SenseNovaVision per-mode generation parameters (BASE_PARAMS equivalents)."""

    num_timesteps: int = 50
    timestep_shift: float = 3.0
    cfg_text_scale: float = 4.0
    cfg_img_scale: float = 1.0
    cfg_interval: tuple[float, float] = (0.4, 1.0)
    cfg_renorm_min: float = 1.0
    cfg_renorm_type: str = "global"
    # SenseNovaVision-specific additive flags (not consumed by the BAGEL core).
    think: bool = False
    understanding_output: bool = False
    max_think_token_n: int = 1000
    do_sample: bool = False
    text_temperature: float = 0.3

    @classmethod
    def from_base_params(cls, mode: str) -> SenseNovaVisionGenParams:
        return _MODES.get(mode, _GENERATE)

    @property
    def decodes_text(self) -> bool:
        return self.understanding_output or self.think


# BASE_PARAMS from SenseNova-Vision/inference/sensenova_vision.py. The local
# max_think_token_n is independent of the two-stage deployment's AR budget.
_GENERATE = SenseNovaVisionGenParams()
_DENSE = SenseNovaVisionGenParams(cfg_interval=(0.0, 1.0), timestep_shift=4.0, cfg_renorm_type="text_channel")
_UNDERSTAND = SenseNovaVisionGenParams(understanding_output=True, max_think_token_n=8192)
_MODES = {
    "generate": _GENERATE,
    "think_generate": replace(_GENERATE, think=True),
    "caption_generate": SenseNovaVisionGenParams(
        think=True, max_think_token_n=8192, cfg_interval=(0.0, 1.0), timestep_shift=4.0
    ),
    "dense_perception": _DENSE,
    "edit": replace(_DENSE, cfg_img_scale=2.0),
    "think_edit": SenseNovaVisionGenParams(
        think=True, cfg_img_scale=2.0, cfg_renorm_min=0.0, cfg_renorm_type="text_channel"
    ),
    "understanding": _UNDERSTAND,
    "think_understanding": replace(_UNDERSTAND, think=True),
    "dense_detection": _UNDERSTAND,
    "dense_OCR": replace(_UNDERSTAND, max_think_token_n=20000),
    "recon3d": replace(_DENSE, cfg_text_scale=1.0),
}
THINK_TEXT_MODES = frozenset(mode for mode, defaults in _MODES.items() if defaults.think)


@dataclass(frozen=True)
class Task:
    mode: str
    min_images: int = 0

    @property
    def defaults(self) -> SenseNovaVisionGenParams:
        return _MODES[self.mode]


TASKS = {
    "text2text": Task("understanding"),
    "img2text": Task("understanding", 1),
    "dense_detection": Task("dense_detection", 1),
    "dense_OCR": Task("dense_OCR", 1),
    "text2img": Task("generate"),
    "img2img": Task("edit", 1),
    "img2dense": Task("dense_perception", 1),
    "multi-img2text": Task("understanding", 2),
    "recon3d": Task("recon3d", 2),
    "mixed": Task("caption_generate", 1),
    "think-text2text": Task("think_understanding"),
    "think-text2img": Task("think_generate"),
    "think-img2img": Task("think_edit", 1),
}
