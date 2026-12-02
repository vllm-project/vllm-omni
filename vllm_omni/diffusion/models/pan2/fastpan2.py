# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FastPAN2: the 8-forward Parallel Decoding Distillation (PDD) student of PAN 2.

A FastPAN2 export is a PAN 2 checkpoint with a widened ``proj_out`` (one head per interval of a 32-interval fine
grid, ``transformer/config.json`` ``pdd_steps``), a VSA compression gate per block, and a
``fastvideo_inference.json`` (schema ``pan2-pdd-inference-contract-v1``) that fixes its sampler and its sparse
attention. The PAN 2 pipeline switches to the student path when that file is present; this module reads and
validates it against FastVideo's contract (``fastvideo/configs/pipelines/pan2.py``), refusing any value this
implementation does not run, and holds the sampler's arithmetic.

The sampler is FastVideo's ``PAN2PDDDenoisingStage``: the fp32 state starts at the first node's noise level; each
forward fuses its block of heads into their integration-weighted mean velocity (``MiniMaxH3PDDOutput``, shared with
FastH3 Omni, whose grid is the same) and advances the state by the block's total sigma increment, without guidance.
The trained partition is eight blocks of four intervals; a request may ask for 1 to 32 forwards, which run on
FastVideo's balanced partition of the same grid (``pdd_partition``), as FastVideo's validation samples other step
counts. The attention is VSA2 at sparsity 0.9 on 128-token tiles (``vllm_omni/diffusion/attention/ops/vsa2.py``).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

import torch
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

from vllm_omni.diffusion.models.minimax_h3.pdd import (
    PDD_INDICES,
    PDD_MAX_T,
    PDD_STEPS,
    pdd_block_increment,
    pdd_node_sigmas,
    pdd_partition,
)

FASTPAN2_INFERENCE_FILE = "fastvideo_inference.json"
FASTPAN2_SCHEMA = "pan2-pdd-inference-contract-v1"
FASTPAN2_SPARSE_BACKEND = "VIDEO_SPARSE_ATTN_H3"
FASTPAN2_STEPS = len(PDD_INDICES) - 1

_REQUIRED_FIELDS = frozenset(
    {
        "schema",
        "model_type",
        "transformer_component",
        "conditioning",
        "pdd_steps",
        "pdd_step_indices",
        "num_inference_steps",
        "transformer_forwards",
        "grid_max_t",
        "video_scheduler_shift",
        "guidance_scale",
        "precision_decoding",
        "attention_backend",
        "vsa_sparsity",
        "vsa_tile_size",
        "vsa_tile_policy",
        "vsa_compress_text_keys",
    }
)
_OPTIONAL_FIELDS: dict[str, Any] = {"vsa_variant": "vsa", "vsa_dense_layers": []}
_SUPPORTED_VALUES: dict[str, Any] = {
    "schema": FASTPAN2_SCHEMA,
    "model_type": "pan2",
    "transformer_component": "transformer",
    "conditioning": "first_latent_frame",
    "guidance_scale": 1.0,
    "precision_decoding": "float32",
    "pdd_steps": PDD_STEPS,
    "pdd_step_indices": list(PDD_INDICES),
    "num_inference_steps": FASTPAN2_STEPS,
    "transformer_forwards": FASTPAN2_STEPS,
    "grid_max_t": PDD_MAX_T,
    "attention_backend": FASTPAN2_SPARSE_BACKEND,
    "vsa_tile_size": 128,
    "vsa_compress_text_keys": True,
    "vsa_variant": "vsa2",
    "vsa_dense_layers": [],
}
_TIME_TILE_POLICIES = ("first", "last")


@dataclass(frozen=True)
class FastPAN2Contract:
    """The validated sampler and sparse-attention settings of one FastPAN2 export."""

    shift: float
    sparsity: float
    first_time_tile: bool

    @property
    def initial_sigma(self) -> float:
        """The fp32 noise level of the first fused-block boundary, which scales the initial noise."""
        return float(pdd_node_sigmas(self.shift)[0].float())

    def partition(self, num_steps: int | None) -> tuple[int, ...]:
        """Fine-grid nodes of a ``num_steps``-forward run; ``None`` is the trained eight-block partition."""
        return PDD_INDICES if num_steps is None else pdd_partition(num_steps)

    def timestep(self, partition: tuple[int, ...], step: int) -> float:
        """The fp32 transformer timestep of block ``step`` of ``partition``.

        FastVideo's ``pan2_pdd_transformer_timestep``, step for step: the start node's base time goes through the
        training method's ``u * 1000`` clock and back before the shift, and the shifted sigma is scaled by 1000 in
        float64 and rounded to fp32 once.
        """
        base = torch.linspace(PDD_MAX_T, 0.0, PDD_STEPS + 1, dtype=torch.float64)[partition[step]]
        unit = (base * 1000 / 1000).clamp(0.0, PDD_MAX_T)
        sigma = self.shift * unit * PDD_MAX_T / (unit * (self.shift - 1.0) + PDD_MAX_T)
        return float((sigma * 1000).float())

    def increment(self, partition: tuple[int, ...], step: int) -> float:
        """The fp32 sigma increment block ``step`` of ``partition`` advances the state by."""
        start, end = partition[step : step + 2]
        return float(torch.tensor(pdd_block_increment(self.shift, start, end), dtype=torch.float64).float())


def _is_real(value: Any) -> bool:
    """Whether ``value`` is a finite int or float, not a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_fastpan2_contract(
    inference_file: Any, *, transformer_pdd_steps: Any, scheduler_shift: Any, source: str
) -> FastPAN2Contract:
    """Validate a ``fastvideo_inference.json`` and the checkpoint files it must agree with.

    Every field must be one of the contract's; values FastVideo accepts but this implementation does not run (another
    grid, dense VSA layers, the ``vsa`` variant, CFG) are refused.
    """
    if not isinstance(inference_file, dict) or inference_file.get("schema") != FASTPAN2_SCHEMA:
        raise ValueError(f"{source} is not a PAN 2 PDD inference file (schema {FASTPAN2_SCHEMA}).")
    missing = sorted(_REQUIRED_FIELDS - inference_file.keys())
    unknown = sorted(inference_file.keys() - _REQUIRED_FIELDS - _OPTIONAL_FIELDS.keys())
    if missing or unknown:
        raise ValueError(f"{source} must carry exactly the PAN 2 PDD fields; missing {missing}, unknown {unknown}.")
    fields = {**_OPTIONAL_FIELDS, **inference_file}
    for key, expected in _SUPPORTED_VALUES.items():
        value = fields[key]
        if (type(value) is bool) != (type(expected) is bool) or value != expected:
            raise ValueError(f"{source} {key}={value!r} is unsupported; vLLM-Omni runs FastPAN2 with {expected!r}.")
    shift = fields["video_scheduler_shift"]
    if not _is_real(shift) or shift <= 0:
        raise ValueError(f"{source} video_scheduler_shift={shift!r} must be positive and finite.")
    sparsity = fields["vsa_sparsity"]
    if not _is_real(sparsity) or not 0.0 <= sparsity < 1.0:
        raise ValueError(f"{source} vsa_sparsity={sparsity!r} must be in [0, 1).")
    policy = fields["vsa_tile_policy"]
    if (
        not isinstance(policy, list)
        or len(policy) != 3
        or policy[0] not in _TIME_TILE_POLICIES
        or policy[1:]
        != [
            "last",
            "last",
        ]
    ):
        raise ValueError(
            f"{source} vsa_tile_policy={policy!r} is unsupported; VSA2 runs 'first' or 'last' along time and "
            "'last' along height and width."
        )
    if transformer_pdd_steps != fields["pdd_steps"]:
        raise ValueError(
            f"{source} pdd_steps={fields['pdd_steps']!r} disagrees with transformer/config.json "
            f"pdd_steps={transformer_pdd_steps!r}."
        )
    if scheduler_shift != shift:
        raise ValueError(
            f"{source} video_scheduler_shift={shift!r} disagrees with scheduler/scheduler_config.json "
            f"shift={scheduler_shift!r}."
        )
    return FastPAN2Contract(shift=float(shift), sparsity=float(sparsity), first_time_tile=policy[0] == "first")


@functools.lru_cache(maxsize=8)
def load_fastpan2_contract(model: str, revision: str | None) -> FastPAN2Contract | None:
    """The FastPAN2 contract of ``model``, or None for a checkpoint without ``fastvideo_inference.json``.

    A transformer that declares ``pdd_steps`` without the file is refused: its widened head samples only with the
    trained partition the file records.
    """
    inference_file = get_hf_file_to_dict(FASTPAN2_INFERENCE_FILE, model, revision=revision)
    transformer_config = get_hf_file_to_dict("transformer/config.json", model, revision=revision) or {}
    if inference_file is None:
        if transformer_config.get("pdd_steps") is not None:
            raise ValueError(
                f"{model} transformer/config.json sets pdd_steps, but the checkpoint has no "
                f"{FASTPAN2_INFERENCE_FILE}; a PDD student samples only with its trained partition."
            )
        return None
    scheduler_config = get_hf_file_to_dict("scheduler/scheduler_config.json", model, revision=revision) or {}
    return parse_fastpan2_contract(
        inference_file,
        transformer_pdd_steps=transformer_config.get("pdd_steps"),
        scheduler_shift=scheduler_config.get("shift"),
        source=f"{model}/{FASTPAN2_INFERENCE_FILE}",
    )
