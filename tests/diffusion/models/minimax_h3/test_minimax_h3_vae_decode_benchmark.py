# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise benchmark CLI boundaries without allocating an accelerator."""

import runpy
import sys
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.utils.chunked_video import quantize_chunk

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]
SCRIPT = Path(__file__).resolve().parents[4] / "benchmarks/diffusion/minimax_h3_vae_decode.py"


@pytest.fixture
def benchmark(monkeypatch, tmp_path):
    """Run the complete CLI with CPU decoder stand-ins and observable device calls."""
    devices: list[int] = []
    rgb_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    audio_entry: list[bool] = []
    fake_torch = cast(Any, ModuleType("torch"))
    fake_torch.__path__ = torch.__path__
    fake_torch.__getattr__ = lambda name: getattr(torch, name)
    fake_torch.device = lambda *args: torch.device("cpu")
    fake_torch.npu = SimpleNamespace(
        set_device=devices.append,
        synchronize=lambda: None,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
        max_memory_reserved=lambda: 0,
    )
    distributed = cast(Any, ModuleType("torch.distributed"))
    distributed.init_process_group = lambda *args, **kwargs: None
    distributed.barrier = distributed.destroy_process_group = lambda: None
    distributed.all_reduce = lambda *args, **kwargs: None
    distributed.ReduceOp = SimpleNamespace(MAX=None)
    distributed.group = SimpleNamespace(WORLD=None)
    fake_torch.distributed = distributed
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", distributed)
    monkeypatch.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))

    class Video:
        """Produce complete small CPU frames through the benchmark's real control flow."""

        def __init__(self, *args, **kwargs):
            """Supply the observable decoder fields used by the CLI."""
            self.model = SimpleNamespace(decoder=nn.Identity())
            self.decode_dtype = torch.float16

        def set_parallel_size(self, *args, **kwargs):
            """Keep distributed setup within the CPU stand-in boundary."""

        def _load_part_to_device(self, *args):
            """Keep the stand-in resident on the CPU."""

        def offload_to_cpu(self):
            """Complete the CPU-only placement lifecycle."""

        def decode_latent(self, latent):
            """Produce complete, finite frames for serialization."""
            return torch.full((1, 3, 2, 2, 2), 0.5)

        def decode_with_chunks(self, latent, *, on_chunk):
            """Publish the complete frame block to the precision consumer."""
            on_chunk(self.decode_latent(latent))

    class Audio:
        """Check saved video storage ownership before the audio stage begins."""

        def __init__(self, *args, **kwargs):
            """Observe formal RGB release before constructing the audio decoder."""
            audio_entry.append(not rgb_refs or rgb_refs[0]() is None)
            self.model = SimpleNamespace(decoder=nn.Identity())

        def load_to_device(self):
            """Keep the audio stand-in on the CPU."""

        def offload_to_cpu(self):
            """Complete audio cleanup without accelerator access."""

        def decode_latent(self, latent):
            """Produce a nonempty waveform for the real CLI result loop."""
            return torch.ones(1, 1, 8)

    adapters = cast(Any, ModuleType("vllm_omni.diffusion.models.minimax_h3.vae"))
    adapters.MiniMaxH3VideoVAE, adapters.MiniMaxH3AudioVAE = Video, Audio
    monkeypatch.setitem(sys.modules, adapters.__name__, adapters)
    platforms = cast(Any, ModuleType("vllm_omni.platforms"))
    platforms.current_omni_platform = SimpleNamespace(create_autocast_context=lambda **kwargs: nullcontext())
    monkeypatch.setitem(sys.modules, platforms.__name__, platforms)

    def capture_rgb(*args):
        """Observe the real quantizer's result without retaining its storage."""
        rgb = quantize_chunk(*args)
        rgb_refs.append(weakref.ref(rgb))
        return rgb

    pixels = cast(Any, ModuleType("vllm_omni.diffusion.utils.chunked_video"))
    pixels.quantize_chunk = capture_rgb
    monkeypatch.setitem(sys.modules, pixels.__name__, pixels)
    inputs = tmp_path / "inputs.pt"
    torch.save((torch.zeros(1, 1, 2, 2, 2), torch.zeros(1, 1, 8)), inputs)
    output = tmp_path / "results"

    def run(*extra):
        """Invoke user-facing CLI parsing, execution, serialization and summary writing."""
        monkeypatch.setattr(
            sys,
            "argv",
            [
                str(SCRIPT),
                "--arm",
                "cpu-regression",
                "--model",
                str(tmp_path),
                "--inputs",
                str(inputs),
                "--output-dir",
                str(output),
                "--warmups",
                "0",
                "--formals",
                "1",
                *extra,
            ],
        )
        return runpy.run_path(str(SCRIPT), run_name="__main__")

    return SimpleNamespace(run=run, devices=devices, audio_entry=audio_entry, output=output)


def test_benchmark_uses_local_rank_and_keeps_global_output_identity(monkeypatch, benchmark):
    """A second-node global rank must use its first local card."""
    monkeypatch.setenv("RANK", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "16")
    benchmark.output.mkdir()
    benchmark.run()
    assert benchmark.devices == [0]
    assert (benchmark.output / "video-0-rank8.json").is_file()
    assert not (benchmark.output / "summary.json").exists()


@pytest.mark.parametrize("precision", [False, True])
def test_benchmark_releases_saved_rgb_before_audio(monkeypatch, benchmark, precision):
    """Saving video output must not carry its formal RGB tensor into audio measurement."""
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    benchmark.run(*(["--precision"] if precision else []))
    rgb = torch.load(benchmark.output / "video-plain-rgb.pt", weights_only=True)
    assert rgb.shape == (1, 2, 2, 2, 3) and rgb.dtype == torch.uint8
    assert benchmark.audio_entry == [True]


@pytest.mark.parametrize("arguments", [("--formals", "0"), ("--formals", "-1"), ("--warmups", "-1")])
def test_benchmark_rejects_missing_samples_before_device_initialization(monkeypatch, benchmark, arguments):
    """Invalid sample budgets must fail before device setup or result publication."""
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    with pytest.raises(SystemExit) as error:
        benchmark.run(*arguments)
    assert error.value.code == 2
    assert benchmark.devices == [] and not benchmark.output.exists()
