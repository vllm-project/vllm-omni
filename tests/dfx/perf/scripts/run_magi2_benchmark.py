# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fixed-work MAGI-2 benchmark.

Run unchanged on both code revisions. Times include the complete pipeline
through raw RGB and stereo output. Hashing and file writes are untimed.

See the B300 guide for setup instructions.
https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-B300.md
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
from vllm.config import LoadConfig, set_current_vllm_config

from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.offloader import enable_offload_backend
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.platforms import current_omni_platform

_SHORT = {"A16": (5, 126, 223232), "A17": (4, 102, 180224), "A18": (3, 78, 138240)}
_PAIR = (
    "Blend the environment of ref_1 with the palette of ref_2. "
    "A light moves slowly across the foreground. Soft footsteps and ambient wind."
)
_MIXED = (
    "Use the visual style of ref_1, the movement and soundtrack of ref_2, and the separate sound of ref_3. "
    "A small light travels across the scene."
)


def request(assets: Path, case: str, steps: int) -> DiffusionRequestBatch:
    extra: dict[str, object] = {"seconds": 10, "aspect_ratio": "16:9"}
    media: dict[str, list[str]] = {}
    if case in _SHORT:
        extra["seconds"] = _SHORT[case][0]
    if case in ("A01", "A16", "A17"):
        if case == "A17":
            media["image"] = [str(assets / "sample_000.jpeg")]
        text = (assets / "sample_000.txt").read_text(encoding="utf-8").strip()
    elif case == "A18":
        text = _PAIR
        media["image"] = [str(assets / f"sample_{i:03d}.jpeg") for i in range(2)]
        extra["reference_groups"] = [{"image": 0}, {"image": 1}]
    else:
        text = _MIXED
        locked = case == "A08"
        media = {
            "image": [str(assets / f"sample_{i:03d}.jpeg") for i in range(2 if locked else 1)],
            "video": [str(assets / "motion.mp4")],
            "audio": [str(assets / "tones.wav")],
        }
        extra["reference_groups"] = [{"image": int(locked)}, {"video": 0, "audio": "track"}, {"audio": 0}]
        if locked:
            extra["first_frame"] = 0
    sampling = OmniDiffusionSamplingParams(
        seed=42, width=1280, height=720, frame_rate=25, num_inference_steps=steps, extra_args=extra
    )
    item = OmniDiffusionRequest(
        request_id=case, prompt={"prompt": text, "multi_modal_data": media}, sampling_params=sampling
    )
    return DiffusionRequestBatch([item])


def _memory() -> dict[str, float]:
    return dict(
        allocated_gib=torch.accelerator.memory_allocated() / 2**30,
        reserved_gib=torch.accelerator.memory_reserved() / 2**30,
        peak_gib=torch.accelerator.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.accelerator.max_memory_reserved() / 2**30,
    )


def _ranks(device: torch.device, **values: float) -> list[dict[str, float]]:
    local = torch.tensor([list(values.values())], device=device, dtype=torch.float64)
    all_values = local.new_empty((dist.get_world_size(), len(values)))
    dist.all_gather_into_tensor(all_values, local)
    return [dict(zip(values, row)) for row in all_values.tolist()]


def measure(model: torch.nn.Module, args: argparse.Namespace, case: str, index: int, device: torch.device) -> None:
    steps = 2 if index == 0 else 16
    batch = request(args.assets, case, steps)
    gc.collect()
    torch.accelerator.synchronize()
    before = _ranks(device, **_memory())
    stamps = [torch.Event(device=device, enable_timing=True) for _ in range(6)]
    captured = {}

    def timed(method, i):
        def invoke(*a, **kw):
            stamps[i].record()
            value = method(*a, **kw)
            stamps[i + 1].record()
            if i == 0:
                captured["text"] = value["text"]
                if args.dlo:
                    captured["audio_parents"] = value["audio_parents"]
                    for key, field in value.items():
                        if key == "text":
                            continue
                        for n, tensor in enumerate(field if isinstance(field, list) else [field]):
                            if torch.is_tensor(tensor):
                                captured[f"{key}{n}"] = tensor
            if i == 2:
                captured["zv"], captured["za"] = value
            return value

        return invoke

    with (
        torch.inference_mode(),
        patch.object(model, "_shared_conditions", timed(model._shared_conditions, 0)),
        patch.object(model, "_denoise", timed(model._denoise, 2)),
        patch.object(model, "_decode_outputs", timed(model._decode_outputs, 4)),
    ):
        dist.barrier(device_ids=[device.index])
        torch.accelerator.reset_peak_memory_stats()
        start_ns = time.time_ns()
        start = time.perf_counter()
        result = model(batch)
        torch.accelerator.synchronize()
        elapsed = time.perf_counter() - start
        end_ns = time.time_ns()
    times = [stamps[i].elapsed_time(stamps[i + 1]) / 1000 for i in (0, 2, 4)]
    stats = _ranks(device, seconds=elapsed, encode_s=times[0], denoise_s=times[1], decode_s=times[2], **_memory())
    if dist.get_rank() == 0:
        payload = result.output["payload"]
        video, audio = payload["video"], payload["audio"]
        _, frames, samples = _SHORT.get(case, (10, 250, 441344))
        if video.shape != (frames, 720, 1280, 3) or video.dtype != np.uint8 or not np.array_equal(video[-2], video[-1]):
            raise ValueError(f"{case} returned unexpected video frames")
        if audio.shape != (samples, 2) or audio.dtype != np.float32 or not np.isfinite(audio).all():
            raise ValueError(f"{case} returned invalid audio")
        record = dict(
            case=case,
            start_ns=start_ns,
            end_ns=end_ns,
            iteration=index,
            steps=steps,
            seconds=max(x["seconds"] for x in stats),
            peak_gib=max(x["peak_gib"] for x in stats),
            before=before,
            ranks=stats,
        )
        if args.dlo:
            record["audio_parents"] = captured.pop("audio_parents")
        arrays = {"video": video, "audio": audio}
        for key, tensor in captured.items():
            arrays[key] = tensor.detach().float().cpu().numpy()
        for name, data in arrays.items():
            if data.dtype != np.uint8 and not np.isfinite(data).all():
                raise ValueError(f"{case} returned nonfinite {name}")
            record[name + "_sha256"] = hashlib.sha256(np.ascontiguousarray(data)).hexdigest()
            if args.save and index:
                np.save(args.output / f"{case}-{index}-{name}.npy", data)
        line = json.dumps(record)
        print(case, index, record["seconds"], record["peak_gib"], flush=True)
        with (args.output / "measurements.jsonl").open("a", encoding="utf-8") as output:
            output.write(line + "\n")
    dist.barrier(device_ids=[device.index])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--cases", nargs="+", choices=["A01", "A07", "A08", *_SHORT], default=["A01", "A07", "A08"])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--diffusion-attention-config", type=json.loads, help="JSON attention config as in vllm serve")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--copy-engine", action="store_true")
    parser.add_argument("--keep-encoder", action="store_true")
    parser.add_argument("--keep-codecs", action="store_true")
    parser.add_argument("--vae-size", type=int, default=1)
    parser.add_argument("--text-encoder-tp-size", choices=(1, 2, 4, 8), type=int, default=1)
    parser.add_argument("--tp-size", choices=(1, 2, 4, 8), type=int, default=1)
    parser.add_argument("--dlo", action="store_true", help="Four-rank CPU-backed distributed layerwise offload")
    parser.add_argument("--dlo-resident-layers", type=int, default=0)
    parser.add_argument("--dlo-retain-resident", action="store_true")
    parser.add_argument("--dlo-striped", action="store_true")
    parser.add_argument("--dlo-cache-gib", type=int, default=0)
    args = parser.parse_args()
    if args.dlo_striped and not args.dlo_retain_resident:
        parser.error("--dlo-striped requires --dlo-retain-resident")
    if args.dlo_retain_resident and not args.dlo_resident_layers:
        parser.error("Retention requires a positive resident count")
    if args.dlo_cache_gib < 0 or (args.dlo_cache_gib and not args.dlo):
        parser.error("A host cache requires --dlo and a positive GiB budget")
    world = 4 if args.dlo else 8
    if args.dlo and (args.tp_size != 1 or args.text_encoder_tp_size > world):
        parser.error("This benchmark uses four Ulysses ranks with DiT TP 1.")
    if not args.dlo and args.dlo_resident_layers:
        parser.error("--dlo-resident-layers requires --dlo")
    if args.repeat < 1 or len(set(args.cases)) != len(args.cases):
        parser.error("Use a positive repeat count and distinct case names.")
    if int(os.environ.get("WORLD_SIZE", 0)) != world or int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != world:
        parser.error(f"Run with torchrun --standalone --nproc-per-node={world}")
    rank = int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    parallel = DiffusionParallelConfig(
        tensor_parallel_size=args.tp_size,
        sequence_parallel_size=world // args.tp_size,
        ulysses_degree=world // args.tp_size,
        text_encoder_tp_size=args.text_encoder_tp_size,
        vae_patch_parallel_size=args.vae_size,
        ulysses_a2a_backend="copy_engine" if args.copy_engine else "auto",
    )
    config = OmniDiffusionConfig(
        model=str(args.model.resolve()),
        model_class_name="Magi2VideoPipeline",
        num_gpus=world,
        enable_distributed_layerwise_offload=args.dlo,
        dlo_use_allgather=False,
        dlo_resident_layers=args.dlo_resident_layers,
        pin_cpu_memory=True,
        dtype=torch.bfloat16,
        enforce_eager=True,
        parallel_config=parallel,
        diffusion_attention_config=args.diffusion_attention_config,
        custom_pipeline_args={
            "magi2_dlo_retain_resident": args.dlo_retain_resident,
            "magi2_dlo_striped": args.dlo_striped,
            "magi2_dlo_cache_gib": args.dlo_cache_gib,
            **({"magi2_keep_encoder": True} if args.keep_encoder else {}),
            **({"magi2_keep_codecs": True} if args.keep_codecs else {}),
        },
    )
    vllm_config = create_diffusion_vllm_config(device, config)
    current_omni_platform.init_diffusion_worker_vllm_config(vllm_config)
    with (
        set_forward_context(vllm_config=vllm_config, omni_diffusion_config=config),
        set_current_vllm_config(vllm_config),
    ):
        init_distributed_environment(
            world_size=world, rank=rank, local_rank=rank, distributed_init_method="env://", backend="nccl"
        )
        backend = None
        try:
            if rank == 0:
                args.output.mkdir(parents=True, exist_ok=False)
            dist.barrier(device_ids=[rank])
            initialize_model_parallel(
                data_parallel_size=1,
                sequence_parallel_size=world // args.tp_size,
                tensor_parallel_size=args.tp_size,
                ulysses_degree=world // args.tp_size,
            )
            torch.accelerator.reset_peak_memory_stats()
            loading_ns = time.time_ns()
            load_device = "cpu" if args.dlo else str(device)
            model = DiffusersPipelineLoader(LoadConfig(), config).load_model(load_device=load_device, device=device)
            if args.dlo:
                model, backend = enable_offload_backend(config, model, device=device)
                if backend is None or not backend.enabled:
                    raise RuntimeError("Distributed layerwise offload was not installed")
            torch.accelerator.synchronize()
            loaded = _ranks(device, **_memory())
            staging = []
            if backend is not None:
                hooks = [hook for ring in backend._all_hook_groups for hook in ring]
                staging = _ranks(
                    device,
                    resident=len(backend._resident_blocks),
                    streamed=len(hooks),
                    cached=sum(bool(hook.cpu_shards) for hook in hooks if hook.rank_local_mmap),
                    cached_gib=sum(
                        weight.nbytes for hook in hooks if hook.rank_local_mmap for weight in hook.cpu_shards.values()
                    )
                    / 2**30,
                )
            if rank == 0:
                metadata = dict(
                    staging=staging,
                    loading_ns=loading_ns,
                    loaded_ns=time.time_ns(),
                    ranks=loaded,
                    world_size=world,
                    backend=type(backend).__name__ if backend is not None else None,
                    deterministic=model.deterministic,
                    copy_engine=model.transformer.layout.copy_engine,
                    text_tp=parallel.text_encoder_tp_size,
                    vae_size=parallel.vae_patch_parallel_size,
                    torch=torch.__version__,
                    options=vars(args),
                )
                (args.output / "startup.json").write_text(json.dumps(metadata, default=str, indent=2))
            for case in args.cases:
                for index in range(args.repeat + 1):
                    measure(model, args, case, index, device)
        finally:
            try:
                if backend is not None:
                    backend.shutdown()
            finally:
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
