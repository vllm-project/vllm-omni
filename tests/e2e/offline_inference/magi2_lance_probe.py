# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.observability import WeightMemoryReport

    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

_CHUNK = 4 << 20


class WeightParityProbe:
    rank: int
    model_runner: DiffusionModelRunner
    weight_memory_report: Callable[[], WeightMemoryReport | None]
    _decoder_inputs: dict[str, list[tuple[list[int], str, str]]]
    _decoder_hooks: list[torch.utils.hooks.RemovableHandle]
    _audio_latent: torch.Tensor

    def _capture_latent(self, name, module, args):
        from tests.diffusion.weight_management.baseline.snapshot import _hash

        latent = args[0].detach()
        self._decoder_inputs.setdefault(name, []).append((list(latent.shape), str(latent.dtype), _hash(latent, _CHUNK)))
        if name == "audio":
            self._audio_latent = latent

    def observe_decoders(self, directory: str, backend: str, request: int, *, finish: bool = False) -> bool:
        pipeline = self.model_runner.pipeline
        assert pipeline is not None
        if self.rank != 0 and not getattr(pipeline, "_distributed_video_decode", False):
            return True
        if finish:
            for hook in self._decoder_hooks:
                hook.remove()
            suffix = f"-rank{self.rank}" if self.rank else ""
            path = Path(directory) / f"{backend}-{request}{suffix}.latents.json"
            path.write_text(json.dumps(self._decoder_inputs))
            return True

        self._decoder_inputs = {}
        if hasattr(pipeline, "audio_decoder"):
            targets = {"video": pipeline.video_decoder.module.decoder}
            if self.rank == 0:
                if request:
                    assert all(p.numel() == 0 for p in pipeline.audio_decoder.parameters())
                targets["audio"] = pipeline.audio_decoder.module.decoder
        else:
            targets = {"wan": pipeline.vae.model.conv2}
        self._decoder_hooks = [
            module.register_forward_pre_hook(partial(self._capture_latent, name)) for name, module in targets.items()
        ]
        return True

    def fail_audio_decode(self) -> bool:
        if self.rank != 0:
            return True
        handle = self.model_runner.weight_runtime
        assert handle is not None and handle.runtime is not None and handle.model is not None
        with handle.runtime.grad_mode():
            handle.model.audio_decoder(self._audio_latent.transpose(1, 2))
        raise AssertionError("Stable Audio accepted an invalid channel count")

    @torch.inference_mode()
    def record_weight_state(self, directory: str, backend: str, phase: str, snapshot: bool) -> bool:
        from benchmarks.host_weight_runtime.h3_sharing.observer import proc_memory

        from tests.diffusion.weight_management.baseline.snapshot import _hash, snapshot_model

        base = Path(directory) / f"{backend}-{self.rank}"
        memory = {key: value for key, value in proc_memory().items() if key.endswith("_bytes")}
        memory["peak_allocated"] = torch.accelerator.max_memory_allocated()
        memory["peak_reserved"] = torch.accelerator.max_memory_reserved()
        report = self.weight_memory_report()
        if report is not None:
            memory["weights"] = report.to_dict()
            handle = self.model_runner.weight_runtime
            assert handle is not None and handle.catalog is not None
            memory["components"] = sorted(handle.catalog.entries)
        base.with_suffix(f".{phase}.json").write_text(json.dumps(memory))
        if not snapshot:
            return True

        pipeline = self.model_runner.pipeline
        assert pipeline is not None
        state = snapshot_model(pipeline, chunk_elements=_CHUNK)
        for path, module in pipeline.named_modules():
            if not path.endswith(".moe_mlp") or not hasattr(module, "W13"):
                continue
            assert module._get_bf16_packed_w13() is module.W13
            assert module._owned_w13 is None and module._bf16_packed_w13 is None
            assert module.W13.is_contiguous()
            for name, view in zip(("W_gate", "W_up"), module._gate_up_views(), strict=True):
                assert view.untyped_storage().data_ptr() == module.W13.untyped_storage().data_ptr()
                state.setdefault("logical", {})[f"{path}.{name}"] = {
                    "kind": state["tensors"][f"{path}.W13"]["kind"],
                    "shape": list(view.shape),
                    "dtype": str(view.dtype),
                    "stride": list(view.stride()),
                    "storage_offset": view.storage_offset(),
                    "device_class": view.device.type,
                    "sha256": _hash(view, _CHUNK),
                }
        base.with_suffix(".weights.json").write_text(json.dumps(state))
        return True
