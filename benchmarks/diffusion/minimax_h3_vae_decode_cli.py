# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device-free CLI and FIA validation helpers for the MiniMax-H3 VAE benchmark."""

import argparse
import json
import os
from pathlib import Path

import torch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--formals", type=int, default=3)
    parser.add_argument("--precision", action="store_true")
    parser.add_argument(
        "--allowed-fia-fallbacks",
        type=int,
        default=0,
        help="Maximum FIA fallbacks per formal iteration when FIA is explicitly enabled",
    )
    parser.add_argument("--model", type=Path, required=True, help="Task partition containing video_vae and audio_vae")
    parser.add_argument("--inputs", type=Path, required=True, help="torch.save((video_latent, audio_latent))")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--additional-config", type=json.loads, help="JSON object with MiniMax-H3 Video VAE options")
    return parser


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, dict[str, bool]]:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.warmups < 0:
        parser.error("--warmups must be >= 0")
    if args.formals < 1:
        parser.error("--formals must be >= 1; at least one formal sample is required")
    if args.allowed_fia_fallbacks < 0:
        parser.error("--allowed-fia-fallbacks must be >= 0")
    video_options: dict[str, bool] = {}
    if args.additional_config is not None:
        if not isinstance(args.additional_config, dict):
            parser.error("--additional-config must be a JSON object")
        from vllm_omni.diffusion.models.minimax_h3.vae_npu_fia import resolve_video_vae_fused_infer_attention

        video_options["use_fused_infer_attention"] = resolve_video_vae_fused_infer_attention(args.additional_config)
    return args, video_options


def resolve_ranks(env: dict[str, str] | None = None) -> tuple[int, int, int]:
    """Return global rank, node-local rank and world size.

    Torchrun exposes the node-local device through ``LOCAL_RANK``. The global
    ``RANK`` still identifies output files and the rank-0 writer.
    """
    values = os.environ if env is None else env
    rank = int(values.get("RANK", "0"))
    world = int(values.get("WORLD_SIZE", "1"))
    local_rank = int(values.get("LOCAL_RANK", str(rank)))
    if rank < 0 or local_rank < 0 or world < 1:
        raise ValueError(f"invalid rank environment: RANK={rank} LOCAL_RANK={local_rank} WORLD_SIZE={world}")
    return rank, local_rank, world


def fia_counts(stats: dict[str, int] | None) -> tuple[int, int] | None:
    if stats is None:
        return None
    return stats.get("calls", 0), stats.get("fallbacks", 0)


def fia_round_error(
    expected: bool,
    before: tuple[int, int] | None,
    after: tuple[int, int] | None,
    allowed_fallbacks: int,
) -> str | None:
    """Validate one formal iteration's FIA deltas, or return why it failed."""
    if not expected:
        return None
    if before is None or after is None:
        return "FIA was expected but the decoder did not expose FIA statistics"
    calls = after[0] - before[0]
    fallbacks = after[1] - before[1]
    if calls <= 0:
        return f"FIA was expected but this formal iteration executed no FIA calls (fallbacks={fallbacks})"
    if fallbacks > allowed_fallbacks:
        return f"FIA fallbacks exceeded the allowed {allowed_fallbacks}: {fallbacks}"
    return None


def all_rank_failure(local_failure: bool, device: torch.device, world: int) -> bool:
    """Reduce the failure flag so every rank stops at the same point."""
    import torch.distributed as dist

    flag = torch.tensor([int(local_failure)], device=device)
    if world > 1:
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())
