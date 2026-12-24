# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import ast
import inspect
import json
import os
import time
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_OBJECT_COLLECTIVE_NAMES = frozenset(
    {
        "all_gather_object",
        "broadcast_object_list",
        "gather_object",
        "recv_object_list",
        "scatter_object_list",
        "send_object_list",
    }
)


def _collective_worker(rank, rendezvous, backend):
    from vllm_omni.diffusion.cache.prompt_embed_cache import (
        install_prompt_embed_cache,
        new_prompt_embed_cache_stats,
        track_prompt_embed_cache_stats,
    )
    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module
    from vllm_omni.errors import OmniClientError
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderMediaInput
    from vllm_omni.platforms import current_omni_platform

    torch.set_num_threads(1)
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if backend == "nccl":
        current_omni_platform.set_device(device)
    dist.init_process_group(
        backend, init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        world = parallel_state.init_world_group([0, 1], rank, backend)
        parallel_state._WORLD = world

        class VisualCodec:
            fail = False

            def is_distributed_enabled(self):
                return True

            def collective(self):
                value = torch.ones(1, device=device)
                dist.all_reduce(value)
                assert value.item() == 2

            def encode_image(self, image):
                self.collective()
                assert image.size == (32, 32)
                return torch.ones(1, 96)

            def encode_video(self, frames):
                self.collective()
                assert frames.shape == (4, 32, 32, 3)
                self.received = frames
                if self.fail and rank == 1:
                    raise ValueError("codec failed on rank 1")
                return torch.full((1, 96), 2.0), (1, 2, 2)

        class AudioCodec:
            decode_only = False

            def encode_waveform(self, waveform, sample_rate):
                assert rank == 0
                assert sample_rate == 32000
                assert waveform.shape == (64000,)
                return torch.full((160, 32), 3.0), 80

        model = object.__new__(module.MiniMaxH3Pipeline)
        torch.nn.Module.__init__(model)
        model.device = device
        model.od_config = SimpleNamespace(diffusion_offload_config=None, enable_layerwise_offload=False)
        model.video_vae = VisualCodec()
        model.audio_vae = AudioCodec()
        model.partition = "combined"
        model.supported_tasks = frozenset({"t2va", "fl2va", "ref2va"})
        model.text_encoder_tp_size = 2
        model.text_encoder_group = SimpleNamespace(
            world_size=2, ranks=[0, 1], rank_in_group=rank, device_group=dist.group.WORLD
        )
        model.processor = SimpleNamespace(image_processor=SimpleNamespace(merge_size=2))
        model.tokenizer = lambda text, **kwargs: {"input_ids": [1, 2, 3]}

        encoder_calls = 0

        def encode_text(ids, kwargs):
            nonlocal encoder_calls
            encoder_calls += 1
            assert ids.tolist() == [1, 2, 3]
            assert not kwargs
            hidden = torch.ones(3, 5120, device=device, dtype=torch.bfloat16)
            dist.all_reduce(hidden)
            return hidden

        model._encode_text_hidden = encode_text
        sampling = OmniDiffusionSamplingParams(
            height=32, width=32, num_frames=96, extra_args={"task": "t2va", "aspect_ratio": "1:1"}
        )
        cache = install_prompt_embed_cache(model)
        assert cache is not None
        bypass_cache = False
        model._text_encoder_uses_distributed_layerwise_offload = lambda: bypass_cache
        for expected in ("misses", "hits", "hits", "bypassed"):
            bypass_cache = expected == "bypassed"
            stats = new_prompt_embed_cache_stats()
            with track_prompt_embed_cache_stats(stats):
                text_conditioning, window_text = model._prepare_local_conditioning({"prompt": "test"}, sampling)
            assert window_text is None
            torch.testing.assert_close(
                text_conditioning.hidden_states, torch.full_like(text_conditioning.hidden_states, 2)
            )
            assert text_conditioning.visual_condition is None
            assert stats == {name: int(rank == 0 and name == expected) for name in stats}
        assert encoder_calls == 2
        assert cache.stats()["size"] == int(rank == 0)

        def fail_tokenizer(*args, **kwargs):
            raise OmniClientError("tokenizer failed on rank 0")

        bypass_cache = False
        model.tokenizer = fail_tokenizer
        with pytest.raises(OmniClientError, match="tokenizer failed on rank 0"):
            model._prepare_local_conditioning({"prompt": "new prompt"}, sampling)
        assert encoder_calls == 2

        media = (
            MiniMaxH3EncoderMediaInput(
                task="ref2va",
                height=32,
                width=32,
                num_frames=107,
                latent_t=32,
                audio_t=178,
                images=(torch.zeros(32, 32, 3, dtype=torch.uint8),),
                videos=(torch.zeros(4, 32, 32, 3, dtype=torch.uint8),),
                video_audios=(None,),
                audios=((torch.zeros(64000), 32000),),
            )
            if rank == 0
            else None
        )
        conditioning = model._encode_local_media(media)
        assert [block["kind"] for block in conditioning.ref_blocks] == ["image", "video", "audio"]
        torch.testing.assert_close(
            conditioning.visual_condition.cpu(), torch.cat([torch.ones(1, 96), torch.full((1, 96), 2.0)])
        )
        torch.testing.assert_close(conditioning.audio_condition.cpu(), torch.full((160, 32), 3.0))
        assert conditioning.audio_condition_lengths == (80,)
        on_device = rank == 1 and backend == "nccl"
        assert isinstance(model.video_vae.received, torch.Tensor if on_device else np.ndarray)

        model.video_vae.fail = True
        with pytest.raises(OmniClientError, match="codec failed on rank 1"):
            model._encode_local_media(media)
        with pytest.raises(OmniClientError, match="non-empty prompt"):
            model._prepare_local_conditioning({"prompt": ""}, sampling)
        model.video_vae.fail = False
        assert model._encode_local_media(media).visual_condition_shapes == ((1, 2, 2), (1, 2, 2))
        _check_rank_local_dp(rank, world, Path(rendezvous).parent, device)
    finally:
        dist.destroy_process_group()


def _check_rank_local_dp(rank, world, model_path, device):
    """Exercise actual H3 conditioning, sampling and error recovery without a checkpoint."""
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker import diffusion_model_runner as runner_module
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderMediaInput
    from vllm_omni.model_executor.models.minimax_h3.encoder_processing import PreparedEncoderInputs

    config = OmniDiffusionConfig(
        model=str(model_path),
        model_class_name="MiniMaxH3Pipeline",
        task_type="ref2va",
        parallel_config=DiffusionParallelConfig(data_parallel_size=2),
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=True,
    )

    class DiT(torch.nn.Module):
        calls = 0
        fail = False

        def forward(self, *, x, audio_x, img_pos_info, audio_pos_info, **kwargs):
            # Every evaluation must reach the same weight collective on both ranks.
            dist.all_reduce(torch.ones(1, device=device), group=world.device_group)
            self.calls += 1
            velocity = float("nan") if self.fail else 0
            return torch.full_like(x[0][img_pos_info["position_ids"]], velocity), torch.zeros_like(
                audio_x[0][audio_pos_info["position_ids"]]
            )

    class VideoCodec(torch.nn.Module):
        def is_distributed_enabled(self):
            return False

        def predict_video_latent_shape(self, frames):
            return (1, 2, 2)

        def encode_video(self, frames):
            return torch.full((1, 96), float(frames[0, 0, 0, 0])), self.predict_video_latent_shape(frames)

    class TextEncoder(torch.nn.Module):
        def encode_ids(self, ids, **kwargs):
            return ids.reshape(-1, 1).to(torch.bfloat16).repeat(1, 5120)

    def prepare_inputs(prompt, sampling, *, task, **kwargs):
        media = MiniMaxH3EncoderMediaInput(
            task=task,
            height=32,
            width=32,
            num_frames=22,
            latent_t=7,
            audio_t=37,
            videos=(prompt["multi_modal_data"]["video"],),
            video_audios=(None,),
        )
        return PreparedEncoderInputs(prompt["prompt"], media, [], [], [], [])

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(h3, "get_local_device", lambda: device)
        patch.setattr(h3, "MiniMaxH3DiTModel", lambda *args, **kwargs: DiT())
        patch.setattr(h3, "MiniMaxH3VideoVAE", lambda *args, **kwargs: VideoCodec())
        patch.setattr(h3, "MiniMaxH3AudioVAE", lambda *args, **kwargs: SimpleNamespace(decode_only=True))
        patch.setattr(h3, "MiniMaxH3Qwen3VLEncoder", lambda *args, **kwargs: TextEncoder())
        patch.setattr(h3, "_register_dlo_component_cache", lambda *args: None)
        patch.setattr(h3.Qwen2TokenizerFast, "from_pretrained", lambda *args, **kwargs: None)
        processor = SimpleNamespace(image_processor=SimpleNamespace(merge_size=2))
        patch.setattr(h3.Qwen3VLProcessor, "from_pretrained", lambda *args, **kwargs: processor)
        patch.setattr(h3, "prepare_encoder_inputs", prepare_inputs)
        patch.setattr(
            h3,
            "build_minimax_h3_presentation",
            lambda tokenizer, *, prompt, **kwargs: (torch.tensor([int(prompt)]), torch.tensor([0])),
        )
        model = h3.MiniMaxH3Pipeline(od_config=config)
        assert any(source.prefix == "text_encoder." for source in model.weights_sources)
        model._component_on_device = nullcontext
        model.decode = lambda *args, **kwargs: (torch.zeros(1, 3, 1, 32, 32), torch.zeros(2, 1))
        model.progress_bar = lambda **kwargs: nullcontext(SimpleNamespace(update=lambda: None))
        video = torch.full((4, 32, 32, 3), 11 + rank, dtype=torch.uint8)
        prompt = {"prompt": str(rank + 1), "multi_modal_data": {"video": video}}
        sampling = OmniDiffusionSamplingParams(seed=0, num_inference_steps=4, extra_args={"task": "ref2va"})
        conditioning, _ = model._prepare_local_conditioning(prompt, sampling)
        got = (conditioning.hidden_states[0, 0].item(), conditioning.visual_condition[0, 0].item())
        values = [None, None]
        dist.all_gather_object(values, got, group=world.cpu_group)
        assert values == [(1, 11), (2, 12)], values

        patch.setattr(runner_module.current_omni_platform, "reset_peak_memory_stats", lambda: None)
        runner = object.__new__(runner_module.DiffusionModelRunner)
        runner.pipeline = model
        runner.device = device
        runner.od_config = config
        runner.vllm_config = runner.kv_transfer_manager = runner.cache_backend = None

        def run(name, text=prompt["prompt"], outputs=1, **extra):
            params = OmniDiffusionSamplingParams(
                seed=0, num_inference_steps=4, num_outputs_per_prompt=outputs, extra_args={"task": "ref2va", **extra}
            )
            return runner.execute_model(OmniDiffusionRequest({**prompt, "prompt": text}, params, f"{name}-{rank}"))

        invalid = run("invalid", text="" if rank else "1")
        assert invalid.error_status_code == (400 if rank else None)
        assert ("non-empty prompt" if rank else "Retry this request") in invalid.error, invalid.error
        for owner, rows, expected in (
            (1, 1, "text conditioning must be finite"),
            (0, 0, "at least one text token"),
            (1, 0, "at least one text token"),
        ):
            if rank == owner:
                prompt["additional_information"] = {
                    "encoder_output": {
                        "hidden_states": torch.full((rows, 5120), float("nan"), dtype=torch.bfloat16),
                        "token_tags": torch.zeros(rows, dtype=torch.long),
                    }
                }
            supplied = run(f"bad-text-{owner}-{rows}")
            assert supplied.error_status_code == (400 if rank == owner else None), supplied.error
            assert (expected if rank == owner else "Retry this request") in supplied.error, supplied.error
            prompt.pop("additional_information", None)
        assert "incompatible plans" in run("outputs", outputs=rank + 1).error
        assert "incompatible plans" in run("mismatch", flow_shift=12 + rank).error
        assert model.transformer.calls == 0

        model.transformer.fail = rank == 1
        failed = run("nonfinite", sampler="heun")
        assert ("v must be finite" if rank else "Retry this request") in failed.error, failed.error
        assert model.transformer.calls == 1

        model.transformer.fail = False

        def fail_decode(*args, **kwargs):
            raise ValueError("cannot decode")

        with patch.context() as decode_patch:
            if rank == 1:
                decode_patch.setattr(model, "decode", fail_decode)
            decoded = run("decode")
            assert ("cannot decode" if rank else "Retry this request") in decoded.error, decoded.error
        assert model.transformer.calls == 5

        recovered = run("valid", outputs=2)
        assert recovered.error is None
        assert recovered.output[0].shape[0] == 2
        assert model.transformer.calls == 13


def _run_collectives(tmp_path, backend):
    partition = tmp_path / "Ref2VA"
    partition.mkdir()
    (partition / "model_index.json").write_text(
        json.dumps({"_minimax_h3": {"partition": "ref2va", "tasks": ["ref2va"]}}), encoding="utf-8"
    )
    context = mp.spawn(_collective_worker, args=(str(tmp_path / "rendezvous"), backend), nprocs=2, join=False)
    deadline = time.monotonic() + 150
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("MiniMax H3 collectives did not finish within 150 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


@pytest.mark.cpu
def test_two_rank_conditioning_and_errors_gloo(tmp_path):
    _run_collectives(tmp_path, "gloo")


@pytest.mark.cpu
def test_prompt_embed_cache_key_covers_reference_contents():
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    image = Image.new("RGB", (32, 32), "red")
    frames = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    media = module.MiniMaxH3EncoderMediaInput(
        task="ref2va", height=32, width=32, num_frames=107, latent_t=32, audio_t=178
    )
    prepared = module.PreparedEncoderInputs(
        prompt="test",
        media=media,
        images=[image],
        qwen_videos=[(frames, {})],
        video_timestamps=[[1.0]],
        condition_labels=[("image", 1), ("video", 1)],
    )
    key = module.MiniMaxH3Pipeline._prompt_embed_cache_key
    assert key(prepared) == key(replace(prepared, images=[image.copy()], qwen_videos=[(frames.copy(), {})]))
    assert key(prepared) != key(replace(prepared, prompt="other"))
    assert key(prepared) != key(replace(prepared, media=replace(media, task="fl2va")))
    assert key(prepared) != key(replace(prepared, images=[Image.new("RGB", image.size, "blue")]))
    assert key(prepared) != key(replace(prepared, qwen_videos=[(np.ones_like(frames), {})]))
    assert key(prepared) != key(replace(prepared, video_timestamps=[[1.5]]))
    assert key(prepared) != key(replace(prepared, condition_labels=list(reversed(prepared.condition_labels))))


@pytest.mark.cpu
def test_object_collectives_use_the_cpu_group_and_tensor_collectives_keep_the_device_group(monkeypatch):
    """Object collectives must not run on the device (HCCL) group.

    ``broadcast_object_list`` and ``all_gather_object`` serialize the payload
    and run collectives over Python objects. On a device group they allocate
    device buffers and drive the device backend, which is what fails with
    ``EI0006 Communication_Error_Get_Socket`` on ``HcclBroadcast`` when the
    device backend has to cross an interconnect domain (issue #10645). The
    payload has to travel host-side over the gloo group instead.

    The tensor broadcasts are the opposite case: they move device tensors and
    have to stay on the device group. Both directions are pinned here, so a
    later change cannot swap them.

    Every object-collective site of the pipeline is driven, so a later partial
    revert of one of them is caught: the rank-0 failure broadcast, the media
    input distribution, the media conditioning broadcast, the local-media
    error-status gather and the local-conditioning header broadcast.
    """
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    device_group = object()
    cpu_group = object()
    world = SimpleNamespace(device_group=device_group, cpu_group=cpu_group)
    monkeypatch.setattr(module, "get_world_group", lambda: world)

    object_groups: list[object] = []
    tensor_groups: list[object] = []
    rank = 0

    class _StopAtObjectCollectiveError(Exception):
        """Stops a driven method right after its object collective."""

    def fake_broadcast_object_list(obj_list, src=0, group=None, **kwargs):
        object_groups.append(group)
        raise _StopAtObjectCollectiveError

    def fake_all_gather_object(output_list, obj, group=None, **kwargs):
        object_groups.append(group)
        raise _StopAtObjectCollectiveError

    def fake_broadcast(tensor, src=0, group=None, **kwargs):
        tensor_groups.append(group)

    monkeypatch.setattr(module.dist, "broadcast_object_list", fake_broadcast_object_list)
    monkeypatch.setattr(module.dist, "all_gather_object", fake_all_gather_object)
    monkeypatch.setattr(module.dist, "broadcast", fake_broadcast)
    monkeypatch.setattr(module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(module.dist, "get_rank", lambda group: rank)
    monkeypatch.setattr(module.dist, "get_world_size", lambda group: 2)

    model = object.__new__(module.MiniMaxH3Pipeline)
    torch.nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.video_vae = SimpleNamespace(is_distributed_enabled=lambda: False)
    model.audio_vae = SimpleNamespace()
    model._broadcast_media_conditioning = lambda conditioning: conditioning
    monkeypatch.setattr(module, "encode_media", lambda media, **kwargs: SimpleNamespace())

    def drive(call):
        with pytest.raises(_StopAtObjectCollectiveError):
            call()

    drive(lambda: module._broadcast_rank0_result(None, None))
    # The media input distribution.
    media = SimpleNamespace(to_mm_tensors=lambda: [], to_metadata=lambda: {})
    drive(lambda: model._distribute_media_inputs(media))
    # The media conditioning broadcast.
    conditioning = module.MiniMaxH3EncoderMediaConditioning(
        task="t2va", height=1, width=1, num_frames=1, latent_t=1, audio_t=1
    )
    drive(lambda: module.MiniMaxH3Pipeline._broadcast_media_conditioning(model, conditioning))
    # The local-media error-status gather.
    drive(lambda: model._encode_local_media(object()))
    rank = 1
    sampling = SimpleNamespace(extra_args={})
    drive(lambda: model._prepare_local_conditioning(None, sampling))
    rank = 0

    # The tensor broadcasts move device tensors and stay on the device group.
    module._broadcast_tensor(torch.ones(2, 3), dtype=torch.float32, device=torch.device("cpu"))

    assert object_groups == [cpu_group] * 5
    assert tensor_groups == [device_group, device_group]
    assert device_group not in object_groups
    assert cpu_group not in tensor_groups


def _is_object_collective(node: ast.Call) -> bool:
    """Whether ``node`` calls a ``torch.distributed`` object collective."""
    func = node.func
    if not isinstance(func, ast.Attribute) or func.attr not in _OBJECT_COLLECTIVE_NAMES:
        return False
    owner = func.value
    if isinstance(owner, ast.Name):
        return owner.id == "dist"
    return (
        isinstance(owner, ast.Attribute)
        and owner.attr == "distributed"
        and isinstance(owner.value, ast.Name)
        and owner.value.id == "torch"
    )


def _object_collective_calls(source: str) -> list[tuple[ast.AST, ast.Call]]:
    """Pair every object-collective call of ``source`` with its enclosing scope."""
    calls: list[tuple[ast.AST, ast.Call]] = []
    scope: list[ast.AST] = []

    class _Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            scope.append(node)
            self.generic_visit(node)
            scope.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            scope.append(node)
            self.generic_visit(node)
            scope.pop()

        def visit_Call(self, node: ast.Call) -> None:
            if _is_object_collective(node):
                calls.append((scope[-1] if scope else node, node))
            self.generic_visit(node)

    _Visitor().visit(ast.parse(source))
    return calls


def _group_names_bound_by(function: ast.AST, helper: str) -> set[str]:
    """Return the names that ``function`` binds from the ``helper`` group view."""
    names: set[str] = set()
    for node in ast.walk(function):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        value = node.value
        if not (isinstance(value.func, ast.Name) and value.func.id == helper):
            continue
        for target in node.targets:
            elements = target.elts if isinstance(target, ast.Tuple) else [target]
            for element in elements:
                if isinstance(element, ast.Name):
                    names.add(element.id)
    return names


@pytest.mark.cpu
def test_every_object_collective_of_the_pipeline_takes_the_cpu_group():
    """No object collective of the pipeline may run on the device group.

    The behavioural case above drives the five object collectives that exist
    today, so a later partial revert of one of them is caught. It cannot
    catch a *new* object collective, because a new site is not driven by that
    case. This case reads the module source instead: every object-collective
    call has to take its group from ``_dit_cpu_rank_world()``, so a new site
    on the device group fails the case until it is routed host-side. Both
    spellings of the call are covered: ``dist.<name>`` and
    ``torch.distributed.<name>``.
    """
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    calls = _object_collective_calls(inspect.getsource(module))
    assert calls, "the pipeline has no object collective to check"
    for scope, call in calls:
        name = getattr(scope, "name", "<module>")
        group = next((keyword.value for keyword in call.keywords if keyword.arg == "group"), None)
        assert isinstance(group, ast.Name), (
            f"{name}: the object collective has to pass a group name that is bound in this scope"
        )
        cpu_names = _group_names_bound_by(scope, "_dit_cpu_rank_world")
        device_names = _group_names_bound_by(scope, "_dit_rank_world")
        assert group.id in cpu_names, f"{name}: {group.id} does not come from the CPU group view"
        assert group.id not in device_names, f"{name}: {group.id} also comes from the device group view"


@hardware_test(res={"cuda": "L4"}, num_cards=2)
@pytest.mark.parallel
@pytest.mark.skipif(
    os.environ.get("VLLM_TEST_MINIMAX_H3_COLLECTIVES") != "1",
    reason="set VLLM_TEST_MINIMAX_H3_COLLECTIVES=1 with two reserved GPUs",
)
def test_two_rank_conditioning_and_errors_nccl(tmp_path):
    if torch.accelerator.device_count() < 2:
        pytest.skip("requires two GPUs")
    _run_collectives(tmp_path, "nccl")
