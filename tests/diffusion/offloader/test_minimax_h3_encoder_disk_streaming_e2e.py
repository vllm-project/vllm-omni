# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Single-GPU acceptance: the MiniMax-H3 text encoder streams from disk.

This is an opt-in, real-checkpoint test. It is skipped unless
``VLLM_TEST_MINIMAX_H3_FL2VA_MODEL`` points at an authorized FL2VA partition,
because it reads the 63 GiB text encoder from disk and needs a CUDA device.

It asserts the PR3 acceptance contract through the standalone entry the
pipeline exposes (``encode_prompt``): the loader produces a checkpoint-mmap
plan that includes the text encoder (with fused ``qkv_proj``/``gate_up_proj``
bindings), the backend streams it in bounded staging slots, and one
standalone encode returns ``[seq, 5120]`` BF16 finite states plus token tags.

Set ``VLLM_TEST_MINIMAX_H3_BENCHMARK_CONDITIONING`` to a saved
``text_conditioning.pt`` (``hidden_states`` + ``token_tags`` for the fixed
benchmark prompt) to pin the model-specific fused source mapping: equal
shapes and finite states still pass if K/V slices are swapped, but the saved
reference does not.
"""

import gc
import os

import pytest
import torch

from tests.helpers.mark import hardware_test

pytestmark = [
    pytest.mark.local_model,
    pytest.mark.diffusion,
    pytest.mark.parallel,
]

MODEL_ENV = "VLLM_TEST_MINIMAX_H3_FL2VA_MODEL"
BENCHMARK_ENV = "VLLM_TEST_MINIMAX_H3_BENCHMARK_CONDITIONING"
PORT = "29514"

# Matches docs/dev-flow/minimax-h3-conditioning-cache/benchmark-case.md §1.
BENCHMARK_PROMPT = "A tiny orange robot walks across a sunlit wooden table, stops, and waves at the camera."


@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.skipif(
    not os.environ.get(MODEL_ENV),
    reason=f"set {MODEL_ENV} to an authorized FL2VA checkpoint path",
)
def test_text_encoder_streams_from_disk() -> None:
    from vllm.config import set_current_vllm_config
    from vllm.config.load import LoadConfig

    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.diffusion.model_loader.host_weight_plan import FusedTensorBinding
    from vllm_omni.diffusion.offloader import enable_offload_backend
    from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.minimax_h3.encoder_processing import prepare_encoder_inputs

    if not torch.cuda.is_available():
        pytest.skip("MiniMax H3 encoder streaming requires a CUDA device")
    if model_parallel_is_initialized():
        pytest.skip("requires a process that has not initialized model parallel groups")

    device = torch.device("cuda:0")
    od_config = OmniDiffusionConfig(
        model=os.environ[MODEL_ENV],
        model_class_name="MiniMaxH3Pipeline",
        dtype=torch.bfloat16,
        parallel_config=DiffusionParallelConfig(ulysses_degree=1),
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit", "text_encoder"],
            "layer_options": {"dit": {"resident_layers": 1}},
        },
        enforce_eager=True,
        trust_remote_code=True,
    )
    vllm_config = create_diffusion_vllm_config(device, od_config)
    with (
        set_forward_context(vllm_config=vllm_config, omni_diffusion_config=od_config),
        set_current_vllm_config(vllm_config),
    ):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{PORT}",
        )
        initialize_model_parallel(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            sequence_parallel_size=1,
            ulysses_degree=1,
            ring_degree=1,
        )
        loader = DiffusersPipelineLoader(LoadConfig(), od_config=od_config)
        pipeline = loader.load_model(load_device="cpu", device=device)
        pipeline, backend = enable_offload_backend(od_config, pipeline, device=device)
        plan = loader.host_weight_plan
        assert plan is not None, "loader did not produce a checkpoint-mmap plan"
        encoder_bindings = {
            name: binding for name, binding in plan.bindings.items() if name.startswith("text_encoder.")
        }
        assert encoder_bindings, "text encoder was not added to the mmap plan"
        qkv = encoder_bindings["text_encoder.text_model.layers.0.self_attn.qkv_proj.weight"]
        assert isinstance(qkv, FusedTensorBinding)
        assert len(qkv.checkpoint_keys) == 3

        # The VAE is not part of the acceptance; release every reference to it
        # so the staging ring has room on a 19 GiB machine.
        pipeline.video_vae = None
        pipeline.audio_vae = None
        pipeline.vae = None
        pipeline._vae_modules = []
        pipeline._model_cpu_offload_modules = []
        backend._staged_components.clear()
        gc.collect()
        torch.accelerator.empty_cache()

        prepared = prepare_encoder_inputs(
            {"prompt": BENCHMARK_PROMPT},
            OmniDiffusionSamplingParams(height=768, width=1344, extra_args={"task": "t2va", "aspect_ratio": "16:9"}),
            task="t2va",
        )

        import threading
        import time

        samples: list[float] = []
        stop = threading.Event()

        def sample_rss() -> None:
            while not stop.is_set():
                samples.append(_current_rss_gib())
                time.sleep(0.02)

        sampler = threading.Thread(target=sample_rss, daemon=True)
        sampler.start()
        try:
            with torch.no_grad():
                hidden, tags = pipeline.encode_prompt(prepared)
            torch.accelerator.synchronize()
        finally:
            stop.set()
            sampler.join()

        assert tuple(hidden.shape) == (int(tags.numel()), 5120)
        assert hidden.dtype is torch.bfloat16
        assert torch.isfinite(hidden).all()
        # Bounded staging: the forward must not materialize the 48 GiB encoder.
        host_delta = max(samples) - samples[0]
        assert host_delta < 4.0, f"encoder forward grew host RSS by {host_delta:.2f} GiB"

        # The golden comparison pins the fused source mapping: equal shapes and
        # finite states still pass if K/V slices are swapped, but the ordinary
        # loader's conditioning for the benchmark prompt does not.
        benchmark_path = os.environ.get(BENCHMARK_ENV)
        if benchmark_path:
            reference = torch.load(benchmark_path, map_location="cpu", weights_only=False)
            ref_hidden = reference["hidden_states"].to(hidden.device)
            ref_tags = reference["token_tags"].to(tags.device)
            assert ref_hidden.shape == hidden.shape, (
                f"benchmark shape {tuple(ref_hidden.shape)} != encoder output {tuple(hidden.shape)}"
            )
            assert torch.equal(hidden, ref_hidden), "encoder output diverged from the benchmark hidden_states"
            assert torch.equal(tags, ref_tags), "encoder token_tags diverged from the benchmark token_tags"

        # Release the offloader's mappings and host registration while the
        # objects that own them are still reachable.
        backend.shutdown()
        del pipeline, backend, loader
        gc.collect()
        torch.accelerator.empty_cache()


def _current_rss_gib() -> float:
    with open("/proc/self/status", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024 / 1024
    raise RuntimeError("VmRSS is unavailable")
