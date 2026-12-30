# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Serving recipe shared by the MiniMax-H3 official-reference accuracy cases.

Kept in one place so a variant recipe differs from the baseline only by the
arguments it appends, not by a copied argument list that can drift.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

MODEL_REPO_ID = "MiniMaxAI/MiniMax-H3"
# The previously pinned revision was removed from the Hugging Face repository.
MODEL_REVISION = "main"
MODEL_ENV_VAR = "VLLM_TEST_MINIMAX_H3_FL2VA_MODEL"
# A cold MI325 FL2VA load reached 11/13 shards before the previous 30-minute
# deadline (AMD Buildkite #14272). Keep startup bounded while allowing the
# retained four-GPU accuracy workload to finish loading.
ENGINE_INIT_TIMEOUT_SECONDS = 60 * 60
SERVER_STARTUP_TIMEOUT_SECONDS = 65 * 60


def model_name(model_env_var: str = MODEL_ENV_VAR, component: str = "FL2VA") -> str:
    configured = os.environ.get(model_env_var)
    if configured:
        return configured

    snapshot_root = snapshot_download(
        repo_id=MODEL_REPO_ID,
        revision=MODEL_REVISION,
        allow_patterns=[f"{component}/**"],
    )
    return str(Path(snapshot_root) / component)


def server_args(extra: Sequence[str] = ()) -> list[str]:
    """Baseline serving arguments, with ``extra`` appended for a variant recipe."""
    args = [
        "--trust-remote-code",
        # Both official-reference requests use fixed shapes. Keep regional
        # compilation static so cold Inductor codegen is stable across CI nodes.
        "--no-diffusion-compile-dynamic",
        "--num-gpus",
        "4",
        "--usp",
        "4",
        "--ring",
        "1",
    ]
    if torch.version.hip is None:
        # Preserve the CUDA configuration qualified by build #17716. H100 needs
        # the four-way HSDP shard to leave enough memory for generation.
        args.extend(["--use-hsdp", "--hsdp-shard-size", "4"])
    else:
        # The FL2VA checkpoint is about 62 GiB, which fits on each MI325 GPU.
        # Loading directly onto the accelerators avoids the full CPU-resident
        # model copy held by every HSDP worker. Sequential reads also bound the
        # remaining per-rank safetensors staging memory in the shared pod.
        args.append("--disable-multithread-weight-load")
    args.extend(
        [
            "--text-encoder-tp-size",
            "4",
            "--vae-patch-parallel-size",
            "4",
            "--vae-parallel-mode",
            "tile",
            "--vae-use-tiling",
            "--stage-init-timeout",
            str(ENGINE_INIT_TIMEOUT_SECONDS),
            "--init-timeout",
            str(ENGINE_INIT_TIMEOUT_SECONDS),
        ]
    )
    return [*args, *extra]
