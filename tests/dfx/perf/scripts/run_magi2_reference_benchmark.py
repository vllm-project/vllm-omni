# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Benchmark MAGI-2 visual and reference encoding on eight local GPUs.

Use one manifest from magi2_reference_cases.py for every launch. Compare
the default serial sizes with explicit parallel degrees on the new branch.
Each phase reports the largest rank-local wall time in seconds and the
largest event interval around _shared_conditions in encode_s. Validation,
hashing, logging and optional file writes are outside the measured interval.
Ranks in startup.json report memory after loading. The first measurement's
before field reports memory after warmup and release of the warmup outputs.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

_STEPS = 16
_RANKS = 8


def _workload(root: Path, selected: list[str] | None) -> tuple[list[dict], str]:
    manifest = (root / "manifest.json").read_bytes()
    hashes = json.loads(manifest)["sha256"]
    for name, digest in hashes.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed benchmark input: {name}")
    cases = json.loads((root / "cases.json").read_bytes())
    by_id = {case["id"]: case for case in cases}
    ids = selected or list(by_id)
    if len(by_id) != len(cases) or not ids or len(ids) != len(set(ids)) or not set(ids) <= by_id.keys():
        raise ValueError("Expected distinct case IDs present in cases.json")
    for cid in ids:
        case = by_id[cid]
        files = [file for paths in case["multi_modal_data"].values() for file in paths]
        if not cid.isalnum() or not {"cases.json", case["prompt_file"], *files} <= hashes.keys():
            raise ValueError(f"Missing manifest entries or invalid ID for {cid}")
    return [by_id[cid] for cid in ids], hashlib.sha256(manifest).hexdigest()


def _request(root: Path, case: dict, steps: int):
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    media = {kind: [str(root / path) for path in paths] for kind, paths in case["multi_modal_data"].items()}
    text = (root / case["prompt_file"]).read_text(encoding="utf-8").strip()
    sampling = OmniDiffusionSamplingParams(
        seed=case["seed"],
        width=case["width"],
        height=case["height"],
        frame_rate=25,
        num_inference_steps=steps or _STEPS,
        extra_args={**case["extra_params"], "seconds": case["seconds"]},
    )
    item = OmniDiffusionRequest(
        prompt={"prompt": text, "multi_modal_data": media}, sampling_params=sampling, request_id=case["id"]
    )
    return DiffusionRequestBatch([item])


def _memory() -> dict[str, float]:
    return {
        "allocated_gib": torch.accelerator.memory_allocated() / 2**30,
        "reserved_gib": torch.accelerator.memory_reserved() / 2**30,
        "peak_gib": torch.accelerator.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.accelerator.max_memory_reserved() / 2**30,
    }


def _all_ranks(device: torch.device, **metrics: float) -> list[dict[str, float]]:
    row = torch.tensor([list(metrics.values())], dtype=torch.float64, device=device)
    gathered = row.new_empty((_RANKS, row.numel()))
    dist.all_gather_into_tensor(gathered, row)
    return [dict(zip(metrics, values)) for values in gathered.tolist()]


def _verify(case: dict, captured: dict, result, save: Path | None) -> dict:
    """Hash model tensors as contiguous FP32 and preserve raw output dtypes."""
    conditions = captured["conditions"]
    parents = conditions["audio_parents"]
    if parents != case["expected_audio_parents"] or len(conditions["ref_audios"]) != len(parents):
        raise ValueError(f"Unexpected audio ownership for {case['id']}: {parents}")
    media = case["multi_modal_data"]
    image_count = len(conditions["ref_images"]) + int(conditions["first_frame"] is not None)
    if image_count != len(media.get("image", ())) or len(conditions["ref_videos"]) != len(media.get("video", ())):
        raise ValueError(f"Missing or duplicated visual references for {case['id']}")
    arrays = {}
    for key, values in conditions.items():
        for i, value in enumerate(values if isinstance(values, list) else [values]):
            if isinstance(value, torch.Tensor):
                arrays[f"{key}{i}"] = value.detach().float().cpu().numpy()
    if result is not None:
        payload = result.output["payload"]
        video, audio = payload["video"], payload["audio"]
        if video.dtype != np.uint8 or video.shape != (case["frames"], case["height"], case["width"], 3):
            raise ValueError(f"Unexpected RGB output for {case['id']}")
        if (
            not np.array_equal(video[-1], video[-2])
            or audio.dtype != np.float32
            or audio.shape != (case["samples_per_channel"], 2)
        ):
            raise ValueError(f"Unexpected final frame or stereo output for {case['id']}")
        zv, za = captured["latents"]
        arrays.update(video=video, audio=audio, zv=zv.float().cpu().numpy(), za=za.float().cpu().numpy())
    if save is not None:
        save.mkdir(parents=True)
    hashes = {}
    for key, array in arrays.items():
        if array.dtype != np.uint8 and not np.isfinite(array).all():
            raise ValueError(f"Non-finite {key} for {case['id']}")
        hashes[key] = hashlib.sha256(np.ascontiguousarray(array)).hexdigest()
        if save is not None:
            np.save(save / f"{key}.npy", array)
    return dict(hashes=hashes, shapes={k: v.shape for k, v in arrays.items()}, parents=parents)


def _host_stage(name: str):
    from vllm_omni.diffusion.distributed.parallel_state import get_world_group
    from vllm_omni.diffusion.distributed.utils import sync_stage_errors

    return sync_stage_errors(name, get_world_group().cpu_group, torch.empty((), dtype=torch.int32, device="cpu"))


def _measure(model, args, device, case, phase, index, steps):
    with _host_stage("MAGI-2 read request"):
        batch = _request(args.inputs, case, steps)
    captured = {}
    encode = model._shared_conditions
    decode = model._decode_outputs
    start = torch.Event(device=device, enable_timing=True)
    end = torch.Event(device=device, enable_timing=True)

    def timed(*a, **kw):
        start.record()
        conditions = encode(*a, **kw)
        end.record()
        captured["conditions"] = conditions
        return conditions

    def capture(video, audio, *args, **kwargs):
        captured["latents"] = (video, audio)
        return decode(video, audio, *args, **kwargs)

    gc.collect()
    torch.accelerator.synchronize()
    before = _all_ranks(device, **_memory())
    with (
        torch.inference_mode(),
        patch.object(model, "_shared_conditions", timed),
        patch.object(model, "_decode_outputs", capture),
    ):
        dist.barrier(device_ids=[device.index])
        torch.accelerator.reset_peak_memory_stats()
        t = time.perf_counter()
        result = None
        if steps:
            result = model(batch)
        else:
            req = model._resolve_request(batch.prompts[0], batch.sampling_params)
            model._shared_conditions(req.prompt, req.media, req.width, req.height)
        torch.accelerator.synchronize()
        seconds = time.perf_counter() - t
    ranks = _all_ranks(device, seconds=seconds, encode_s=start.elapsed_time(end) / 1000, **_memory())
    with _host_stage("MAGI-2 output verification"):
        if dist.get_rank() == 0:
            summary = {key: max(r[key] for r in ranks) for key in ("seconds", "encode_s", "peak_gib")}
            save = args.output / case["id"] / phase if args.save and index == 1 else None
            data = _verify(case, captured, result, save)
            record = dict(case=case["id"], phase=phase, iteration=index, steps=steps, **summary)
            print(json.dumps(record), flush=True)
            with (args.output / "measurements.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(**record, **data, before=before, ranks=ranks)) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True, help="Directory containing cases.json and manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--cases", nargs="+", help="Distinct case IDs, default all in manifest order")
    parser.add_argument("--reference-size", type=int, default=1)
    parser.add_argument("--vae-encoder-size", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--encode-repeats", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=1, help="Full 16-step runs per case, 0 for encode timing only")
    parser.add_argument("--save", action="store_true", help="Dump arrays from first measured run of each phase")
    args = parser.parse_args()
    if min(args.repeat, args.encode_repeats, args.warmup_steps) < 0 or args.repeat + args.encode_repeats == 0:
        parser.error("Use nonnegative counts with at least one measurement")
    rp, ve = args.reference_size, args.vae_encoder_size
    if min(rp, ve) < 1 or rp * ve > _RANKS or _RANKS % ve:
        parser.error("Use positive RP and VE sizes, RP × VE <= 8 and VE dividing 8")
    if any(int(os.environ.get(key, 0)) != _RANKS for key in ("WORLD_SIZE", "LOCAL_WORLD_SIZE")):
        parser.error("Use torchrun --standalone --nproc-per-node=8")

    from vllm.config import LoadConfig, set_current_vllm_config

    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
    from vllm_omni.platforms import current_omni_platform

    cases, digest = _workload(args.inputs, args.cases)
    rank = int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    options = dict(
        magi2_keep_encoder=True,
        magi2_keep_codecs=True,
        magi2_reference_parallel_size=rp,
        magi2_vae_encoder_parallel_size=ve,
    )
    parallel = DiffusionParallelConfig(
        sequence_parallel_size=_RANKS,
        ulysses_degree=_RANKS,
        vae_patch_parallel_size=_RANKS,
        ulysses_a2a_backend="copy_engine",
    )
    config = OmniDiffusionConfig(
        model=str(args.model.resolve()),
        model_class_name="Magi2VideoPipeline",
        num_gpus=_RANKS,
        dtype=torch.bfloat16,
        enforce_eager=True,
        parallel_config=parallel,
        custom_pipeline_args=options,
    )
    vc = create_diffusion_vllm_config(device, config)
    current_omni_platform.init_diffusion_worker_vllm_config(vc)
    with set_forward_context(vllm_config=vc, omni_diffusion_config=config), set_current_vllm_config(vc):
        init_distributed_environment(
            world_size=_RANKS, rank=rank, local_rank=rank, distributed_init_method="env://", backend="nccl"
        )
        try:
            with _host_stage("MAGI-2 output directory"):
                if rank == 0:
                    args.output.mkdir(parents=True, exist_ok=False)
            initialize_model_parallel(data_parallel_size=1, sequence_parallel_size=_RANKS, ulysses_degree=_RANKS)
            torch.accelerator.reset_peak_memory_stats()
            model = DiffusersPipelineLoader(LoadConfig(), config).load_model(load_device=str(device), device=device)
            if (getattr(model, "_reference_degree", 1), getattr(model, "_encoder_degree", 1)) != (rp, ve):
                raise ValueError("Loaded pipeline does not implement the requested encoder degrees")
            torch.accelerator.synchronize()
            startup = _all_ranks(device, **_memory())
            with _host_stage("MAGI-2 record configuration"):
                if rank == 0:
                    info = dict(
                        options=options,
                        manifest_sha256=digest,
                        torch=torch.__version__,
                        cases=[case["id"] for case in cases],
                        warmup_steps=args.warmup_steps,
                        encode_repeats=args.encode_repeats,
                        repeat=args.repeat,
                        ranks=startup,
                    )
                    (args.output / "startup.json").write_text(json.dumps(info, indent=2) + "\n")
            for case in cases:
                if args.warmup_steps:
                    _measure(model, args, device, case, "warmup", 0, args.warmup_steps)
                for i in range(1, args.encode_repeats + 1):
                    _measure(model, args, device, case, "encode", i, 0)
                for i in range(1, args.repeat + 1):
                    _measure(model, args, device, case, "generate", i, _STEPS)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
