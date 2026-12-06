# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import ast
import inspect
import json
import os
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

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


def _collective_worker(rank, rendezvous, backend, rank_local_model):
    from vllm_omni.diffusion.distributed.parallel_state import init_world_group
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
        world = init_world_group([0, 1], rank, backend)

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
                if self.fail and rank == 1:
                    raise ValueError("codec failed on rank 1")
                return torch.full((1, 96), 2.0), (1, 2, 2)

        class AudioCodec:
            def encode_waveform(self, waveform, sample_rate):
                assert rank == 0
                assert sample_rate == 32000
                assert waveform.shape == (64000,)
                return torch.full((160, 32), 3.0), 80

        model = object.__new__(module.MiniMaxH3Pipeline)
        torch.nn.Module.__init__(model)
        model.device = device
        model._conditioning_group = world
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

        def encode_text(ids, kwargs):
            assert ids.tolist() == [1, 2, 3]
            assert not kwargs
            hidden = torch.ones(3, 5120, device=device, dtype=torch.bfloat16)
            dist.all_reduce(hidden)
            return hidden

        model._encode_text_hidden = encode_text
        sampling = OmniDiffusionSamplingParams(
            height=32, width=32, num_frames=96, extra_args={"task": "t2va", "aspect_ratio": "1:1"}
        )
        text_conditioning, window_text = model._prepare_local_conditioning({"prompt": "test"}, sampling)
        assert window_text is None
        torch.testing.assert_close(text_conditioning.hidden_states, torch.full_like(text_conditioning.hidden_states, 2))
        assert text_conditioning.visual_condition is None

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

        model.video_vae.fail = True
        with pytest.raises(OmniClientError, match="codec failed on rank 1"):
            model._encode_local_media(media)
        with pytest.raises(OmniClientError, match="non-empty prompt"):
            model._prepare_local_conditioning({"prompt": ""}, sampling)
        model.video_vae.fail = False
        assert model._encode_local_media(media).visual_condition_shapes == ((1, 2, 2), (1, 2, 2))
        _check_rank_local_dp(rank, backend, world, rank_local_model, device)
    finally:
        dist.destroy_process_group()


def _check_rank_local_dp(rank, backend, world, model_path, device):
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker import diffusion_model_runner as runner_module
    from vllm_omni.errors import OmniClientError
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderMediaInput
    from vllm_omni.model_executor.models.minimax_h3.encoder_processing import PreparedEncoderInputs

    config = OmniDiffusionConfig(
        model=model_path,
        model_class_name="MiniMaxH3Pipeline",
        task_type="ref2va",
        parallel_config=DiffusionParallelConfig(data_parallel_size=2),
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=True,
    )

    class DiT(torch.nn.Module):
        create_reference_kv_state = MiniMaxH3DiTModel.create_reference_kv_state

        def __init__(self, *args, **kwargs):
            super().__init__()
            self.attention_backend = "TORCH_SDPA"
            self.calls = 0
            self.nonfinite_prediction = False
            attention = SimpleNamespace(
                _get_active_parallel_strategy=lambda: SimpleNamespace(name="none"),
                attn_backend=SimpleNamespace(get_name=lambda: self.attention_backend),
            )
            self.blocks = [SimpleNamespace(attn=SimpleNamespace(attention=attention))]

        def forward(self, *, x, audio_x, img_pos_info, audio_pos_info, **kwargs):
            value = torch.ones(1, device=device)
            dist.all_reduce(value, group=world.device_group)
            assert value.item() == 2
            self.calls += 1
            velocity = float("nan") if self.nonfinite_prediction else 0
            return torch.full_like(x[0][img_pos_info["position_ids"]], velocity), torch.zeros_like(
                audio_x[0][audio_pos_info["position_ids"]]
            )

    class LocalVideoCodec(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def is_distributed_enabled(self):
            return False

        def encode_video(self, frames):
            return torch.full((1, 96), float(frames[0, 0, 0, 0])), (1, 2, 2)

    class TextEncoder(torch.nn.Module):
        def __init__(self, *args, load_model, **kwargs):
            super().__init__()
            assert load_model

        def encode_ids(self, ids, **kwargs):
            return ids.reshape(-1, 1).to(torch.bfloat16).repeat(1, 5120)

    def prepare_encoder_inputs(raw_prompt, sampling, *, task, **kwargs):
        token = int(raw_prompt["prompt"])
        assert task == "ref2va"
        media = MiniMaxH3EncoderMediaInput(
            task=task,
            height=32,
            width=32,
            num_frames=22,
            latent_t=5,
            audio_t=10,
            videos=(torch.full((4, 32, 32, 3), token, dtype=torch.uint8),),
            video_audios=(None,),
        )
        return PreparedEncoderInputs(str(token), media, [], [], [], [])

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(parallel_state, "_WORLD", world)
        monkeypatch.setattr(module, "get_local_device", lambda: device)
        monkeypatch.setattr(module, "MiniMaxH3DiTModel", DiT)
        monkeypatch.setattr(module, "MiniMaxH3VideoVAE", LocalVideoCodec)
        monkeypatch.setattr(module, "MiniMaxH3AudioVAE", lambda *args, **kwargs: torch.nn.Identity())
        monkeypatch.setattr(module, "MiniMaxH3Qwen3VLEncoder", TextEncoder)
        monkeypatch.setattr(module, "_register_dlo_component_cache", lambda *args: None)
        monkeypatch.setattr(module.Qwen2TokenizerFast, "from_pretrained", lambda *args, **kwargs: None)
        processor = SimpleNamespace(image_processor=SimpleNamespace(merge_size=2))
        monkeypatch.setattr(module.Qwen3VLProcessor, "from_pretrained", lambda *args, **kwargs: processor)
        monkeypatch.setattr(module, "prepare_encoder_inputs", prepare_encoder_inputs)
        monkeypatch.setattr(
            module,
            "build_minimax_h3_presentation",
            lambda tokenizer, *, prompt, **kwargs: (torch.tensor([int(prompt)]), torch.tensor([0])),
        )
        model = module.MiniMaxH3Pipeline(od_config=config)
        with pytest.raises(OmniClientError, match="shared request conditioning"):
            model._quality_policy.resolve(quality="high", num_inference_steps=12)
        model.transformer.od_config = config
        assert any(source.prefix == "text_encoder." for source in model.weights_sources)
        model._component_on_device = nullcontext
        token = rank + 1
        prompt = {"prompt": str(token), "multi_modal_data": {"video": ["ref.mp4"]}}
        sampling = OmniDiffusionSamplingParams(seed=0, extra_args={"task": "ref2va"})
        conditioning, _ = model._prepare_local_conditioning(prompt, sampling)
        torch.testing.assert_close(conditioning.hidden_states, torch.full_like(conditioning.hidden_states, token))
        torch.testing.assert_close(conditioning.visual_condition.cpu(), torch.full((1, 96), float(token)))
        invalid_prompt = {
            **prompt,
            "additional_information": {
                "text_encoder_output": {
                    "hidden_states": torch.full_like(conditioning.hidden_states, float("nan")),
                    "token_tags": conditioning.token_tags,
                }
            },
        }
        with pytest.raises(OmniClientError, match="text conditioning must be finite"):
            model._prepare_request_inputs(invalid_prompt, sampling)

        gather_object = dist.all_gather_object
        vote_groups = []

        def track_vote(outputs, value, *, group):
            vote_groups.append(group)
            return gather_object(outputs, value, group=group)

        monkeypatch.setattr(dist, "all_gather_object", track_vote)
        monkeypatch.setattr(runner_module.current_omni_platform, "reset_peak_memory_stats", lambda: None)
        runner = object.__new__(runner_module.DiffusionModelRunner)
        runner.pipeline = model
        runner.device = device
        runner.od_config = config
        runner.vllm_config = None
        runner.kv_transfer_manager = None
        runner.cache_backend = None
        model.progress_bar = lambda **kwargs: nullcontext(SimpleNamespace(update=lambda: None))
        model.decode = lambda *args, **kwargs: (torch.zeros(1, 3, 1, 32, 32), torch.zeros(2, 1))

        def prepare_request(raw_prompt, params):
            mode = raw_prompt["mode"]
            if mode == "invalid-reference" and rank == 1:
                module.load_minimax_h3_images(Path(model_path) / "bad.png")
            text_len = 130 if mode == "short-pin" and rank == 1 else 4
            context = {
                **dict.fromkeys(module._MINIMAX_H3_DENOISE_INPUT_KEYS),
                "task": "ref2va",
                "text_embeddings": torch.zeros((text_len, 5120), dtype=torch.bfloat16),
                "text_tags": torch.ones(text_len, dtype=torch.long),
                "seed": params.seed,
                "latent_t": 5,
                "latent_h": 2,
                "latent_w": 2,
                "audio_t": 10,
                "num_frames": 22,
                "num_steps": 4,
                "video_shift": 12.0,
                "audio_shift": 3.0,
                "ref_blocks": [{"kind": "video", "ref_audio_t": 0, "latent_t": 1, "latent_h": 2, "latent_w": 2}],
                "visual_condition": conditioning.visual_condition.to(device),
                "visual_condition_shapes": [(1, 2, 2)],
                "pad_seq_len": 128,
                "num_outputs": 1,
                "height": 32,
                "width": 32,
                "preencode_mp4": False,
                "sampler": "heun" if mode == "nonfinite-prediction" else "euler",
            }
            if mode == "different-denoise-schedule" and rank == 1:
                context["video_shift"] = 18.0
            if mode == "locked-audio":
                rows = torch.zeros(2 * context["audio_t"], 32)
                if rank == 1:
                    rows[0, 0] = float("nan")
                context["locked_audio_rows"] = rows
            if mode == "continuation-pin":
                later_text_len = 130 if rank == 1 else text_len
                context.update(
                    num_frames=39,
                    latent_t=12,
                    audio_t=65,
                    continuation=(22, 5),
                    continuation_text_conditioning=[
                        (context["text_embeddings"], context["text_tags"]),
                        (
                            torch.zeros((later_text_len, 5120), dtype=torch.bfloat16),
                            torch.ones(later_text_len, dtype=torch.long),
                        ),
                    ],
                )
            if mode == "kv-isolate-edit" and rank == 1:
                context.update(
                    video_edit_clean_rows=torch.zeros(5, 96),
                    video_edit_mask_rows=torch.full((5,), 0.5),
                    video_edit_restore_mask_rows=torch.full((5,), 0.5),
                )
            if mode == "reference-kv-backend":
                context.update(
                    task="fl2va" if rank == 1 else "t2va",
                    ref_blocks=None,
                    visual_condition=context["visual_condition"] if rank == 1 else None,
                    visual_condition_shapes=[(1, 2, 2)] if rank == 1 else None,
                    keyframe_frame_indices=[0] if rank == 1 else None,
                )
            if mode == "valid":
                context.update(
                    latent_t=7,
                    audio_t=37,
                    continuation=(277 if rank == 0 else 141, 22),
                    latent_cache_key=f"valid-{rank}",
                )
            return context

        model._prepare_request_inputs = prepare_request
        for mode, expected, expected_steps in (
            ("invalid-reference", "reference image", 0),
            ("different-denoise-schedule", "incompatible plans at denoise preparation", 0),
            ("short-pin", "seq_len 128 < used rows", 0),
            ("continuation-pin", "seq_len 128 < used rows", 4),
            ("kv-isolate-edit", "--kv-isolate does not support latent editing", 0),
            ("reference-kv-backend", "pure Ulysses", 0),
            ("locked-audio", "driving audio rows must be finite", 0),
            ("nonfinite-prediction", "v must be finite", 1),
        ):
            config.kv_isolate = mode in ("kv-isolate-edit", "reference-kv-backend")
            model.transformer.attention_backend = "FASTVIDEO_VSA" if mode == "reference-kv-backend" else "TORCH_SDPA"
            model.transformer.nonfinite_prediction = mode == "nonfinite-prediction" and rank == 1
            request = OmniDiffusionRequest({**prompt, "mode": mode}, sampling, f"{mode}-{rank}")
            steps_before = model.transformer.calls
            output = runner.execute_model(request)
            assert model.transformer.calls - steps_before == expected_steps, mode
            assert output.error is not None, mode
            if mode == "different-denoise-schedule":
                assert output.error_status_code is None
                assert expected in output.error
            elif rank == 1:
                assert output.error_status_code == (None if mode == "nonfinite-prediction" else 400)
                assert expected in output.error
            else:
                assert output.error_status_code is None
                assert "Retry this request" in output.error

        config.kv_isolate = False
        model.transformer.attention_backend = "TORCH_SDPA"
        model.transformer.nonfinite_prediction = False
        request = OmniDiffusionRequest({**prompt, "mode": "valid"}, sampling, f"valid-{rank}")
        steps_before = model.transformer.calls
        output = runner.execute_model(request)
        assert output.error is None
        assert output.output is not None
        assert model._latent_clip_cache.get(request.request_id) is None
        assert model.transformer.calls - steps_before == 4
        assert world.cpu_group is not world.device_group
        assert vote_groups and all(group is world.cpu_group for group in vote_groups)

        shared_config = OmniDiffusionConfig(
            model=config.model,
            model_class_name=config.model_class_name,
            task_type=config.task_type,
            parallel_config=DiffusionParallelConfig(
                data_parallel_size=2, text_encoder_tp_size=2, vae_patch_parallel_size=2
            ),
            enable_distributed_layerwise_offload=True,
            dlo_use_allgather=True,
        )
        monkeypatch.setenv("LOCAL_RANK", str(rank))
        monkeypatch.setattr(module.current_omni_platform, "dist_backend", backend)
        shared_model = module.MiniMaxH3Pipeline(od_config=shared_config)
        assert shared_model.text_encoder_group.world_size == 2
        assert shared_model._quality_policy.resolve(quality="high", num_inference_steps=12).cache_dit is not None


def _run_collectives(tmp_path, backend):
    (tmp_path / "bad.png").write_bytes(b"invalid image")
    partition = tmp_path / "Ref2VA"
    partition.mkdir()
    (partition / "model_index.json").write_text(
        json.dumps({"_minimax_h3": {"partition": "ref2va", "tasks": ["ref2va"]}}), encoding="utf-8"
    )
    context = mp.spawn(
        _collective_worker,
        args=(str(tmp_path / "rendezvous"), backend, str(tmp_path)),
        nprocs=2,
        join=False,
    )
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


def _schedule_h3_wave(config, requests):
    from vllm_omni.diffusion.registry import get_diffusion_pre_process_func
    from vllm_omni.diffusion.sched.request_scheduler import RequestScheduler

    preprocess = get_diffusion_pre_process_func(config)
    assert preprocess is not None
    scheduler = RequestScheduler()
    scheduler.initialize(config)
    for request in requests:
        scheduler.add_request(preprocess(request))
    return scheduler.schedule().scheduled_request_ids


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("parallel_kwargs", "other_id", "first_wave"),
    [
        pytest.param({}, "keyframe", ["text", "keyframe"], id="same-dit"),
        pytest.param({}, "reference", ["text"], id="different-dit"),
        pytest.param({"text_encoder_tp_size": 2}, "keyframe", ["text"], id="shared-encoder"),
        pytest.param({"vae_patch_parallel_size": 2}, "keyframe", ["text"], id="shared-vae"),
        pytest.param({"ulysses_degree": 2}, "keyframe", ["text"], id="multi-rank-replica"),
    ],
)
def test_dlo_dp_wave_admission(tmp_path, parallel_kwargs, other_id, first_wave):
    from PIL import Image

    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    config = OmniDiffusionConfig(
        model=str(tmp_path),
        model_class_name="MiniMaxH3Pipeline",
        task_type="combined",
        max_num_seqs=2,
        parallel_config=DiffusionParallelConfig(data_parallel_size=2, **parallel_kwargs),
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=True,
    )
    other_media = {"video": ["reference.mp4"]} if other_id == "reference" else {"image": Image.new("RGB", (32, 32))}
    requests = [
        OmniDiffusionRequest(
            {"prompt": request_id, "multi_modal_data": media},
            OmniDiffusionSamplingParams(num_inference_steps=4, seed=0),
            request_id,
        )
        for request_id, media in (("text", {}), (other_id, other_media))
    ]
    assert _schedule_h3_wave(config, requests) == first_wave


@pytest.mark.cpu
@pytest.mark.parametrize(("frames", "expected"), [(124, ["text", "keyframe"]), (209, ["text"])])
@pytest.mark.parametrize("partition", ["combined", "fl2va"])
def test_continuation_wave_uses_effective_windows(tmp_path, frames, expected, partition):
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    config = OmniDiffusionConfig(
        model=str(tmp_path),
        model_class_name="MiniMaxH3Pipeline",
        task_type=partition,
        max_num_seqs=2,
        parallel_config=DiffusionParallelConfig(data_parallel_size=2),
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=True,
    )
    requests = [
        OmniDiffusionRequest(
            {"prompt": name, "multi_modal_data": media},
            OmniDiffusionSamplingParams(num_frames=frames, extra_args={"long_video_mode": "continuation"}),
            name,
        )
        for name, media in (("text", {}), ("keyframe", {"image": "frame.png"}))
    ]
    assert _schedule_h3_wave(config, requests) == expected


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("tasks", "source", "first_wave"),
    [
        pytest.param(("t2va", "fl2va"), "inline", ["a", "b"], id="inline-same-dit"),
        pytest.param(("t2va", "ref2va"), "inline", ["a"], id="inline-different-dit"),
        pytest.param(("t2va", "fl2va"), "window", ["a"], id="encoded-window-count"),
        pytest.param(("t2va", "t2va"), "over-limit", None, id="encoded-frame-limit"),
        pytest.param(("t2va", "fl2va"), "connector", ["a"], id="connector-unknown-task"),
        pytest.param(("t2va", "t2va"), "explicit", ["a", "b"], id="connector-explicit-task"),
    ],
)
def test_split_stage_dlo_dp_wave_admission(tmp_path, tasks, source, first_wave):
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.errors import OmniClientError
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderConditioning
    from vllm_omni.model_executor.stage_input_processors.minimax_h3 import encoder2diffusion

    config = OmniDiffusionConfig(
        model=str(tmp_path),
        model_class_name="MiniMaxH3Pipeline",
        task_type="combined",
        max_num_seqs=2,
        model_loaded={"text_encoder": False, "vae_encoder": False},
        parallel_config=DiffusionParallelConfig(data_parallel_size=2),
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=True,
    )
    requests = []
    for request_id, task in zip(("a", "b"), tasks, strict=True):
        payload = None
        encoded_shapes = {"inline": (22, 7, 37), "window": (209, 62, 348), "over-limit": (379, 112, 632)}
        if source in encoded_shapes:
            frames, video_t, audio_t = encoded_shapes[source]
            payload = MiniMaxH3EncoderConditioning(
                hidden_states=torch.zeros(3, 5120, dtype=torch.bfloat16),
                token_tags=torch.zeros(3, dtype=torch.long),
                task=task,
                height=32,
                width=32,
                num_frames=frames,
                latent_t=video_t,
                audio_t=audio_t,
                visual_condition=torch.ones(1, 96) if task != "t2va" else None,
                visual_condition_shapes=((1, 2, 2),) if task != "t2va" else (),
                keyframe_frame_indices=(0,) if task == "fl2va" else (),
            ).to_omni_payload()
        result = SimpleNamespace(outputs=[SimpleNamespace(multimodal_output=payload)])
        prompt = encoder2diffusion([result], {"prompt": request_id})
        extra = {"task": task} if source == "explicit" else {}
        if source in ("window", "over-limit"):
            extra["long_video_mode"] = "continuation"
        sampling = OmniDiffusionSamplingParams(num_inference_steps=4, num_frames=124, extra_args=extra)
        requests.append(OmniDiffusionRequest(prompt, sampling, request_id))
    if first_wave is None:
        with pytest.raises(OmniClientError, match="output duration exceeds"):
            _schedule_h3_wave(config, requests)
    else:
        assert _schedule_h3_wave(config, requests) == first_wave


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("parallel_kwargs", "use_allgather", "reject"),
    [
        ({}, True, True),
        ({"text_encoder_tp_size": 2}, True, False),
        ({}, False, False),
    ],
)
def test_continue_from_admission_in_dlo_dp(tmp_path, parallel_kwargs, use_allgather, reject):
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.registry import get_diffusion_pre_process_func
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.errors import OmniClientError
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    config = OmniDiffusionConfig(
        model=str(tmp_path),
        model_class_name="MiniMaxH3Pipeline",
        parallel_config=DiffusionParallelConfig(data_parallel_size=2, **parallel_kwargs),
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=use_allgather,
    )
    preprocess = get_diffusion_pre_process_func(config)
    request = OmniDiffusionRequest(
        {"prompt": "Continue the source video"},
        OmniDiffusionSamplingParams(seed=0, extra_args={"continue_from": "source-video-0"}),
        "continuation",
    )
    if reject:
        assert preprocess is not None
        with pytest.raises(OmniClientError, match="continue_from.*DLO AllGather") as error:
            preprocess(request)
        assert error.value.status_code == 400
    else:
        assert (preprocess(request) if preprocess is not None else request) is request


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

    This test drives the shared-conditioning collectives. The two-rank Gloo
    regression checks the separate DLO wave votes.
    """
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    device_group = object()
    cpu_group = object()
    world = SimpleNamespace(device_group=device_group, cpu_group=cpu_group, world_size=2, rank_in_group=0)

    object_groups: list[object] = []
    tensor_groups: list[object] = []
    state = {"calls": 0, "stop_at": 1}

    class _StopAtObjectCollectiveError(Exception):
        """Stops a driven method right after its object collective."""

    def fake_broadcast_object_list(obj_list, src=0, group=None, **kwargs):
        object_groups.append(group)
        state["calls"] += 1
        if state["calls"] >= state["stop_at"]:
            raise _StopAtObjectCollectiveError

    def fake_all_gather_object(output_list, obj, group=None, **kwargs):
        object_groups.append(group)
        state["calls"] += 1
        if state["calls"] >= state["stop_at"]:
            raise _StopAtObjectCollectiveError

    def fake_broadcast(tensor, src=0, group=None, **kwargs):
        tensor_groups.append(group)

    monkeypatch.setattr(module.dist, "broadcast_object_list", fake_broadcast_object_list)
    monkeypatch.setattr(module.dist, "all_gather_object", fake_all_gather_object)
    monkeypatch.setattr(module.dist, "broadcast", fake_broadcast)

    model = object.__new__(module.MiniMaxH3Pipeline)
    torch.nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model._conditioning_group = world
    model.video_vae = SimpleNamespace(is_distributed_enabled=lambda: False)
    model.audio_vae = SimpleNamespace()
    model._broadcast_media_conditioning = lambda conditioning: conditioning
    monkeypatch.setattr(module, "encode_media", lambda media, **kwargs: SimpleNamespace())

    def drive(stop_at, call):
        """Run ``call`` until its object collective(s) happened."""
        state["calls"] = 0
        state["stop_at"] = stop_at
        with pytest.raises(_StopAtObjectCollectiveError):
            call()

    # The rank-0 failure broadcast.
    drive(1, lambda: module._broadcast_rank0_exception(None, world))
    # The media input distribution.
    media = SimpleNamespace(to_mm_tensors=lambda: [], to_metadata=lambda: {})
    drive(1, lambda: model._distribute_media_inputs(media))
    # The media conditioning broadcast.
    conditioning = module.MiniMaxH3EncoderMediaConditioning(
        task="t2va", height=1, width=1, num_frames=1, latent_t=1, audio_t=1
    )
    drive(1, lambda: module.MiniMaxH3Pipeline._broadcast_media_conditioning(model, conditioning))
    # The local-media error-status gather.
    drive(1, lambda: model._encode_local_media(object()))
    # The local-conditioning header broadcast: the rank-0 failure broadcast runs
    # first inside the method, so the header is its second object collective.
    world.rank_in_group = 1
    sampling = SimpleNamespace(extra_args={})
    drive(2, lambda: model._prepare_local_conditioning(None, sampling))
    world.rank_in_group = 0

    # The tensor broadcasts move device tensors and stay on the device group.
    module._broadcast_tensor(torch.ones(2, 3), dtype=torch.float32, device=torch.device("cpu"), request_group=world)

    assert object_groups == [cpu_group] * 6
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
