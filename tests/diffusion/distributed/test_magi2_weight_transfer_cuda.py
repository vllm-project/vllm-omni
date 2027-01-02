# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import gc
import socket
import traceback
from pathlib import Path
from typing import Any

import msgspec
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from vllm.config import set_current_vllm_config
from vllm.distributed.weight_transfer.factory import WeightTransferTrainerFactory

from tests.diffusion.models.magi2.test_magi2_model import (
    _checkpoint_dir,
    _inputs,
    _is_expert_bank,
    _oracle,
    _tiny_config,
)
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig, OmniSleepTask
from vllm_omni.diffusion.model_loader.weight_reload import prepare_model_for_weight_reload
from vllm_omni.diffusion.models.magi2.lora import Magi2MergedProjection
from vllm_omni.diffusion.models.magi2.modeling import Magi2Transformer
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.pipeline import Magi2VideoPipeline, _Magi2StagedComponent
from vllm_omni.diffusion.models.magi2.weight_loading import build_base_transformer, validate_base_weights
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, _get_mem_allocator_instance
from vllm_omni.lora.weight_transfer import (
    LoRAAdapterWeightSource,
    MergedLoRAIPCTrainerInitInfo,
    MergedLoRAIPCWeightTransferEngine,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]

_STAGED_AUX_ATTRS = ("text_encoder", "image_vae", "video_decoder", "audio_vae")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_adapter_bundle(
    base_state: dict[str, torch.Tensor],
    target_names: list[str],
    *,
    seed: int,
    rank: int,
    alpha: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    scale = float(alpha) / float(rank)
    tensors: dict[str, torch.Tensor] = {}
    updated_state = {k: v.detach().clone() for k, v in base_state.items()}
    suffixes = sorted({name.rsplit(".", 1)[-1] for name in target_names})
    for name in target_names:
        weight_key = f"{name}.weight"
        base_weight = base_state[weight_key]
        lora_a = torch.randn(rank, base_weight.shape[1], generator=gen, dtype=torch.float32) * 0.1
        lora_b = torch.randn(base_weight.shape[0], rank, generator=gen, dtype=torch.float32) * 0.1
        tensors[f"base_model.model.transformer.{name}.lora_A.weight"] = lora_a
        tensors[f"base_model.model.transformer.{name}.lora_B.weight"] = lora_b
        updated_state[weight_key] = (base_weight.float() + scale * (lora_b @ lora_a)).bfloat16()
    peft_config = {"r": rank, "lora_alpha": alpha, "target_modules": suffixes}
    return tensors, updated_state, peft_config


def _inputs_on_device(device: torch.device) -> tuple[Any, ...]:
    x, text, coords, modality, time_features, valid = _inputs()
    return (
        x.to(device),
        text.to(device),
        coords.to(device),
        modality.to(device),
        time_features.to(device),
        valid,
    )


def _reference_tp_model(
    state: dict[str, torch.Tensor],
    parallel_config: DiffusionParallelConfig,
    device: torch.device,
) -> Magi2Transformer:
    ref = Magi2Transformer(_tiny_config(), parallel_config=parallel_config).to(device=device).eval()
    ref.load_weights(state.items())
    return ref


def _assert_invariants(
    model: Magi2Transformer,
    pipeline: Magi2VideoPipeline,
    expert_snapshot: dict[str, torch.Tensor],
    fp32_snapshot: dict[str, torch.Tensor],
    aux_snapshot: dict[str, torch.Tensor],
) -> None:
    state = model.state_dict()
    for key, expected in expert_snapshot.items():
        assert torch.equal(state[key], expected), f"expert bank mutated: {key}"
    for key, expected in fp32_snapshot.items():
        assert torch.equal(state[key], expected), f"fp32 parameter mutated: {key}"
    for attr, expected in aux_snapshot.items():
        staged = getattr(pipeline, attr)
        for param in staged.module.parameters():
            assert param.device.type == "cpu", f"auxiliary {attr} moved off CPU"
        assert torch.equal(staged.module.weight, expected), f"auxiliary {attr} mutated"


def _worker_proc(
    rank: int,
    worker_port: int,
    checkpoint_dir: str,
    cmd_queue: Any,
    ack_queue: Any,
) -> None:
    worker: DiffusionWorker | None = None
    pipeline: Magi2VideoPipeline | None = None
    model: Magi2Transformer | None = None
    try:
        current_omni_platform.set_device(rank)
        device = torch.device("cuda", rank)
        parallel = DiffusionParallelConfig(tensor_parallel_size=2, data_parallel_size=1)
        od_config = OmniDiffusionConfig(
            model=checkpoint_dir,
            dtype=torch.bfloat16,
            parallel_config=parallel,
            lora_application="merged",
            weight_transfer_config={"backend": "omni_lora_ipc"},
            cache_backend="none",
            enable_sleep_mode=True,
            max_cpu_loras=2,
            num_gpus=2,
        )
        validate_base_weights(od_config)

        worker = DiffusionWorker(
            local_rank=rank,
            rank=rank,
            od_config=od_config,
            skip_load_model=True,
            distributed_init_method=f"tcp://127.0.0.1:{worker_port}",
            set_proc_title=False,
        )
        assert worker.device == device
        assert worker.model_runner is not None
        assert worker.vllm_config is not None

        oracle = _oracle()
        base_state = oracle.state_dict()
        dense_items = [(f"transformer.{k}", v) for k, v in base_state.items() if not _is_expert_bank(k)]

        with (
            set_current_vllm_config(worker.vllm_config),
            worker._maybe_get_memory_pool_context("weights"),
        ):
            model = build_base_transformer(_tiny_config(), od_config).to(device=device).eval()
            pipeline = Magi2VideoPipeline.__new__(Magi2VideoPipeline)
            nn.Module.__init__(pipeline)
            pipeline.transformer = model
            pipeline.od_config = od_config
            pipeline.checkpoint_root = checkpoint_dir
            pipeline._parallel_group = Magi2ParallelGroup(None, 1, 0)
            loaded = pipeline.load_weights(dense_items)
            assert loaded == {f"transformer.{k}" for k in base_state}
            assert pipeline._initial_weights_loaded is True

        for idx, attr in enumerate(_STAGED_AUX_ATTRS):
            aux_linear = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                aux_linear.weight.fill_(float(idx + 1) * 0.25)
            setattr(pipeline, attr, _Magi2StagedComponent(aux_linear, str(device), pin_memory=False))

        prepare_model_for_weight_reload(pipeline, od_config, device)
        worker.model_runner.pipeline = pipeline
        worker._init_weight_transfer_engine()

        assert isinstance(worker.weight_transfer_engine, MergedLoRAIPCWeightTransferEngine)
        assert worker.lora_manager is not None
        assert worker.weight_transfer_engine.cpu_group is not None
        assert _get_mem_allocator_instance().get_current_usage() > 0

        merged_targets = [
            (name, layer) for name, layer in model.named_modules() if isinstance(layer, Magi2MergedProjection)
        ]
        assert merged_targets
        target_names = [name for name, _ in merged_targets]
        base_merged = {name: layer.weight.detach().clone() for name, layer in merged_targets}
        base_ptrs = {name: layer.weight.data_ptr() for name, layer in merged_targets}
        expert_snapshot = {k: v.detach().clone() for k, v in model.state_dict().items() if _is_expert_bank(k)}
        fp32_snapshot = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if v.dtype == torch.float32 and not _is_expert_bank(k)
        }
        aux_snapshot = {attr: getattr(pipeline, attr).module.weight.detach().clone() for attr in _STAGED_AUX_ATTRS}
        assert expert_snapshot and fp32_snapshot

        inputs_cuda = _inputs_on_device(device)
        with torch.no_grad():
            base_out = model(*inputs_cuda).detach().clone()
            base_ref = _reference_tp_model(base_state, parallel, device)
            assert torch.equal(base_out, base_ref(*inputs_cuda))
            del base_ref

        _, state_a, _ = _make_adapter_bundle(base_state, target_names, seed=11, rank=2, alpha=4)
        _, state_b, _ = _make_adapter_bundle(base_state, target_names, seed=29, rank=2, alpha=2)
        adapter_a_out: torch.Tensor | None = None
        adapter_b_out: torch.Tensor | None = None

        ack_queue.put(("ready", rank, target_names))

        while True:
            cmd, payload = cmd_queue.get()
            if cmd == "init_wte":
                worker.init_weight_transfer_engine(msgspec.msgpack.decode(payload))
                ack_queue.put(("ok", rank))
            elif cmd == "start":
                worker.start_weight_update(update_id=payload)
                ack_queue.put(("ok", rank))
            elif cmd == "update":
                worker.update_weights(msgspec.msgpack.decode(payload))
                ack_queue.put(("ok", rank))
            elif cmd == "finish":
                if payload is not None:
                    worker.finish_weight_update_with_id(payload)
                else:
                    worker.finish_weight_update()
                ack_queue.put(("ok", rank))
            elif cmd == "verify_adapter":
                label = payload["label"]
                expected_id = payload["adapter_id"]
                expected_state = state_a if label == "A" else state_b
                assert worker.list_loras() == [expected_id]
                assert all(tensor.device.type == "cpu" for tensor in worker.lora_manager._merged_bank._base.values())
                ref_model = _reference_tp_model(expected_state, parallel, device)
                ref_state = ref_model.state_dict()
                for name, layer in merged_targets:
                    assert layer.weight.data_ptr() == base_ptrs[name], name
                    assert torch.equal(layer.weight, ref_state[f"{name}.weight"]), name
                with torch.no_grad():
                    out = model(*inputs_cuda).detach().clone()
                    ref_out = ref_model(*inputs_cuda)
                assert torch.equal(out, ref_out)
                assert not torch.equal(out, base_out)
                if label == "A":
                    adapter_a_out = out
                else:
                    assert adapter_a_out is not None
                    assert not torch.equal(out, adapter_a_out)
                    adapter_b_out = out
                del ref_model
                _assert_invariants(model, pipeline, expert_snapshot, fp32_snapshot, aux_snapshot)
                ack_queue.put(("ok", rank))
            elif cmd == "verify_dense_rejection":
                assert adapter_a_out is not None
                worker.start_weight_update()
                dense_payload = {
                    "names": [],
                    "dtype_names": [],
                    "shapes": [],
                    "ipc_handles": [],
                    "peft_config": None,
                }
                with pytest.raises(NotImplementedError, match="post-init dense weight reload"):
                    worker.update_weights(dense_payload)
                assert worker._weight_update_active is False
                assert worker.list_loras() == [1]
                with torch.no_grad():
                    assert torch.equal(model(*inputs_cuda), adapter_a_out)
                _assert_invariants(model, pipeline, expert_snapshot, fp32_snapshot, aux_snapshot)
                ack_queue.put(("ok", rank))
            elif cmd == "verify_sleep_wake":
                assert adapter_b_out is not None
                with pytest.raises(ValueError, match="sleep\\(level=2\\)"):
                    worker.sleep(level=2)
                sleep2_ack = worker.handle_sleep_task(OmniSleepTask(task_id="sleep-2", level=2))
                if rank == 0:
                    assert sleep2_ack is not None and sleep2_ack.status == "ERROR"

                allocator = _get_mem_allocator_instance()
                usage_before = allocator.get_current_usage()
                assert usage_before > 0
                pre_sleep_weights = {name: layer.weight.detach().clone() for name, layer in merged_targets}

                sleep1_ack = worker.handle_sleep_task(OmniSleepTask(task_id="sleep-1", level=1))
                if rank == 0:
                    assert sleep1_ack is not None and sleep1_ack.status == "SUCCESS"
                dist.barrier()

                assert worker.wake_up(tags=["weights"]) is True
                dist.barrier()

                for name, layer in merged_targets:
                    assert layer.weight.data_ptr() == base_ptrs[name], name
                    assert torch.equal(layer.weight, pre_sleep_weights[name]), name
                with torch.no_grad():
                    assert torch.equal(model(*inputs_cuda), adapter_b_out)
                _assert_invariants(model, pipeline, expert_snapshot, fp32_snapshot, aux_snapshot)
                ack_queue.put(("ok", rank))
            elif cmd == "verify_rollback":
                assert worker.remove_lora(2) is True
                assert worker.list_loras() == []
                for name, layer in merged_targets:
                    assert layer.weight.data_ptr() == base_ptrs[name], name
                    assert torch.equal(layer.weight, base_merged[name]), name
                with torch.no_grad():
                    assert torch.equal(model(*inputs_cuda), base_out)
                _assert_invariants(model, pipeline, expert_snapshot, fp32_snapshot, aux_snapshot)
                ack_queue.put(("ok", rank))
            elif cmd == "shutdown":
                worker.weight_transfer_engine.shutdown()
                ack_queue.put(("ok", rank))
                break
            else:
                raise ValueError(f"Unknown worker command: {cmd!r}")
    except BaseException:
        ack_queue.put(("error", rank, traceback.format_exc()))
        raise
    finally:
        pipeline = None
        model = None
        gc.collect()
        if worker is not None:
            try:
                worker.shutdown()
            except Exception:
                pass


class _MultiProcessMsgpackSyncClient:
    def __init__(self, cmd_queues: list[Any], ack_queues: list[Any]) -> None:
        self._cmd_queues = cmd_queues
        self._ack_queues = ack_queues

    def _broadcast(self, cmd: str, payload: Any = None) -> None:
        for queue in self._cmd_queues:
            queue.put((cmd, payload))
        for queue in self._ack_queues:
            reply = queue.get(timeout=180)
            if reply[0] != "ok":
                raise RuntimeError(f"Worker rank {reply[1]} failed on {cmd!r}:\n{reply[2]}")

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        self._broadcast("init_wte", msgspec.msgpack.encode(init_info))

    def start_weight_update(self, update_id: str | None = None) -> None:
        self._broadcast("start", update_id)

    def update_weights(self, update_info: dict[str, Any]) -> None:
        self._broadcast("update", msgspec.msgpack.encode(update_info))

    def finish_weight_update(self, weight_version: str | None = None, *, update_id: str | None = None) -> None:
        del weight_version
        self._broadcast("finish", update_id)


def _trainer_proc(
    rank: int,
    trainer_port: int,
    target_names: list[str],
    cmd_queues: list[Any],
    ack_queues: list[Any],
    result_queue: Any,
) -> None:
    current_omni_platform.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{trainer_port}",
        rank=rank,
        world_size=2,
    )
    try:
        base_state = _oracle().state_dict()
        tensors_a, _, peft_a = _make_adapter_bundle(base_state, target_names, seed=11, rank=2, alpha=4)
        tensors_b, _, peft_b = _make_adapter_bundle(base_state, target_names, seed=29, rank=2, alpha=2)

        client = _MultiProcessMsgpackSyncClient(cmd_queues, ack_queues)
        source = LoRAAdapterWeightSource(tensors_a, peft_config=peft_a, lora_int_id=1)
        trainer = WeightTransferTrainerFactory.trainer_init(
            MergedLoRAIPCTrainerInitInfo(
                rank=rank,
                device=rank,
                encode_handles=True,
                lora_int_id=1,
            ),
            client=client,
            source=source,
        )

        trainer.send_weights()
        if rank == 0:
            client._broadcast("verify_adapter", {"label": "A", "adapter_id": 1})
            client._broadcast("verify_dense_rejection")
        dist.barrier()

        source.update(tensors_b, peft_config=peft_b, lora_int_id=2)
        trainer.send_weights()
        if rank == 0:
            client._broadcast("verify_adapter", {"label": "B", "adapter_id": 2})
            client._broadcast("verify_sleep_wake")
            client._broadcast("verify_rollback")
            client._broadcast("shutdown")
        dist.barrier()
        result_queue.put(("ok", rank))
    except BaseException:
        result_queue.put(("error", rank, traceback.format_exc()))
        raise
    finally:
        dist.destroy_process_group()


@hardware_test(res={"cuda": "L4"}, num_cards=2)
def test_magi2_two_rank_cuda_ipc_weight_transfer_and_sleep_wake(tmp_path: Path) -> None:
    if not current_omni_platform.is_cuda() or current_omni_platform.get_device_count() < 2:
        pytest.skip("Need at least 2 CUDA GPUs")

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    _checkpoint_dir(_oracle(), str(base_dir))

    ctx = mp.get_context("spawn")
    cmd_queues = [ctx.Queue() for _ in range(2)]
    ack_queues = [ctx.Queue() for _ in range(2)]
    trainer_results = ctx.Queue()

    worker_port = _free_port()
    trainer_port = _free_port()
    workers = [
        ctx.Process(
            target=_worker_proc,
            args=(rank, worker_port, str(tmp_path), cmd_queues[rank], ack_queues[rank]),
        )
        for rank in range(2)
    ]
    for proc in workers:
        proc.start()

    trainers: list[Any] = []
    try:
        target_names: list[str] | None = None
        for rank in range(2):
            ready = ack_queues[rank].get(timeout=180)
            if ready[0] != "ready":
                raise RuntimeError(f"Worker rank {ready[1]} failed during init:\n{ready[2]}")
            if target_names is None:
                target_names = ready[2]
            else:
                assert target_names == ready[2]
        assert target_names

        trainers = [
            ctx.Process(
                target=_trainer_proc,
                args=(rank, trainer_port, target_names, cmd_queues, ack_queues, trainer_results),
            )
            for rank in range(2)
        ]
        for proc in trainers:
            proc.start()

        for _ in range(2):
            outcome = trainer_results.get(timeout=240)
            if outcome[0] != "ok":
                raise RuntimeError(f"Trainer rank {outcome[1]} failed:\n{outcome[2]}")

        for proc in trainers:
            proc.join(timeout=60)
            assert proc.exitcode == 0, f"Trainer exited with code {proc.exitcode}"
        for proc in workers:
            proc.join(timeout=60)
            assert proc.exitcode == 0, f"Worker exited with code {proc.exitcode}"
    finally:
        for proc in (*trainers, *workers):
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
