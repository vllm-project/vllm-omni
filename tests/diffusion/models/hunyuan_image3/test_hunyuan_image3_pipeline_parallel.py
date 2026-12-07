# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from transformers.modeling_outputs import BaseModelOutputWithPast
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.sequence import IntermediateTensors

import vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_transformer as transformer_module
import vllm_omni.diffusion.models.hunyuan_image3.pipeline_hunyuan_image3 as pipeline_module
from vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_transformer import HunyuanImage3Model
from vllm_omni.diffusion.models.hunyuan_image3.pipeline_hunyuan_image3 import HunyuanImage3Pipeline
from vllm_omni.diffusion.worker.input_batch import InputBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _AddOneLayer(torch.nn.Module):
    def forward(self, hidden_states, **kwargs):
        return (hidden_states + 1,)


class _PPGroup:
    is_first_rank = False
    is_last_rank = False


class _FinalPPGroup:
    is_first_rank = False
    is_last_rank = True


def _model() -> HunyuanImage3Model:
    model = torch.nn.Module.__new__(HunyuanImage3Model)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        output_attentions=False,
        output_hidden_states=False,
        use_cache=False,
        use_return_dict=True,
        hidden_size=2,
        tie_word_embeddings=False,
        num_attention_heads=1,
        num_key_value_heads=1,
        num_experts=1,
        use_cla=False,
    )
    model.start_layer = 2
    model.end_layer = 4
    model.layers = torch.nn.ModuleList([PPMissingLayer(), PPMissingLayer(), _AddOneLayer(), _AddOneLayer()])
    model.embed_tokens = PPMissingLayer()
    model.norm = PPMissingLayer()
    model.has_native_moe = True
    model.pre_processor = torch.nn.Identity()
    model.unifiled_cat = torch.nn.Identity()
    model.post_processor = torch.nn.Identity()
    return model


def test_hunyuan_decoder_consumes_intermediate_states_and_runs_only_local_layers(monkeypatch):
    monkeypatch.setattr(
        transformer_module.current_omni_platform, "reset_diffusion_fused_moe_forward_context", lambda: None
    )
    monkeypatch.setattr(transformer_module, "get_sequence_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_module, "get_pp_group", lambda: _PPGroup())

    hidden_states = torch.zeros(1, 3, 2)
    outputs = _model()(
        input_ids=torch.ones(1, 3, dtype=torch.long),
        inputs_embeds=None,
        intermediate_tensors=IntermediateTensors({"hidden_states": hidden_states}),
        attention_mask=None,
        position_ids=torch.arange(3).unsqueeze(0),
        custom_pos_emb=(torch.ones(1, 3, 2), torch.ones(1, 3, 2)),
        query_lens=[3],
        seq_lens=[3],
        return_dict=True,
    )

    assert isinstance(outputs, IntermediateTensors)
    torch.testing.assert_close(outputs["hidden_states"], torch.full((1, 3, 2), 2.0))


@pytest.mark.parametrize("checkpoint_name", ["wte.weight", "ln_f.weight"])
def test_hunyuan_loader_skips_pp_missing_embedding_and_norm(checkpoint_name):
    model = _model()

    loaded = model.load_weights([(checkpoint_name, torch.ones(2, 2))])

    assert loaded == set()


def test_hunyuan_forward_call_runs_ragged_final_layer_after_last_pp_stage(monkeypatch):
    class _FinalModel(torch.nn.Module):
        def forward(self, **kwargs):
            assert isinstance(kwargs["intermediate_tensors"], IntermediateTensors)
            return BaseModelOutputWithPast(last_hidden_state=torch.full((1, 4, 2), 3.0))

    pipeline = torch.nn.Module.__new__(HunyuanImage3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.config = SimpleNamespace(use_return_dict=True)
    pipeline.hf_config = SimpleNamespace(patch_size=1)
    pipeline.vllm_config = object()
    pipeline.model = _FinalModel()
    final_layer_args: dict[str, object] = {}

    def final_layer(hidden_states, image_mask, timestep, token_h, token_w, first_step, num_special_tokens):
        final_layer_args.update(
            hidden_states=hidden_states,
            token_h=token_h,
            token_w=token_w,
            first_step=first_step,
        )
        return torch.ones(1, 1, 2, 2)

    pipeline.ragged_final_layer = final_layer
    monkeypatch.setattr(transformer_module, "get_pp_group", lambda: _FinalPPGroup())
    monkeypatch.setattr("vllm.forward_context.set_forward_context", lambda *_args, **_kwargs: nullcontext())

    result = HunyuanImage3Pipeline.forward_call(
        pipeline,
        input_ids=None,
        attention_mask=torch.ones(1, 1, 4, 4),
        position_ids=torch.arange(4).unsqueeze(0),
        custom_pos_emb=(torch.ones(1, 4, 2), torch.ones(1, 4, 2)),
        mode="gen_image",
        first_step=True,
        images=torch.ones(1, 1, 2, 2),
        image_mask=torch.tensor([[False, False, True, True]]),
        timestep=torch.tensor([1.0]),
        gen_timestep_scatter_index=torch.tensor([[1]]),
        query_lens=[4],
        seq_lens=[4],
        intermediate_tensors=IntermediateTensors({"hidden_states": torch.zeros(1, 4, 2)}),
    )

    assert result.diffusion_prediction.shape == (1, 1, 2, 2)
    assert final_layer_args["token_h"] == 2
    assert final_layer_args["token_w"] == 2
    assert final_layer_args["first_step"] is True
    torch.testing.assert_close(final_layer_args["hidden_states"], torch.full((1, 4, 2), 3.0))


@pytest.mark.parametrize("missing_prefix_layers", [0, 2])
def test_step_cache_split_uses_local_layer_lengths(missing_prefix_layers):
    from vllm_omni.diffusion.models.hunyuan_image3 import pipeline_hunyuan_image3 as pipeline_module

    pipeline = torch.nn.Module.__new__(HunyuanImage3Pipeline)
    torch.nn.Module.__init__(pipeline)
    cache = [None] * missing_prefix_layers + [{"lens": torch.tensor([3])}]
    state = SimpleNamespace(
        extra={
            pipeline_module._STEP_CFG_FACTOR: 1,
            pipeline_module._STEP_MODEL_KWARGS: {},
            pipeline_module._STEP_PROMPT_KV: cache,
        }
    )
    mask = torch.arange(16).reshape(1, 1, 2, 8)

    pipeline._split_merged_kwargs_to_states(
        [state],
        {"attention_mask": mask},
        [0],
        [0],
    )

    result = state.extra[pipeline_module._STEP_MODEL_KWARGS]
    torch.testing.assert_close(result["attention_mask"], torch.cat([mask[..., :3], mask[..., 6:]], dim=-1))
    assert result["query_lens"] == [2]
    assert result["seq_lens"] == [5]


@pytest.mark.parametrize("last_stage", [False, True])
def test_mixed_phase_batch_executes_every_group_and_preserves_output_order(last_stage):
    pipeline = torch.nn.Module.__new__(HunyuanImage3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._uses_scheduler_paged_kv = lambda: False
    pipeline._ensure_grouped_attention_backend_supported = lambda count: None
    states = [
        StepRequestState(
            request_id=str(index),
            sampling=OmniDiffusionSamplingParams(),
            step_index=step,
            timesteps=torch.arange(3),
            latents=torch.full((1, 4, 2, 2), float(index)),
            extra={
                pipeline_module._STEP_CFG_FACTOR: 1,
                pipeline_module._STEP_MODEL_KWARGS: {"num_image_tokens": 4},
            },
        )
        for index, step in enumerate((0, 1, 0))
    ]
    calls = []

    def denoise_group(group):
        calls.append([state.request_id for state in group])
        return torch.cat([state.latents for state in group]) if last_stage else None

    pipeline._denoise_step_group = denoise_group
    output = pipeline.denoise_step(InputBatch.make_batch(states))

    assert calls == [["0", "2"], ["1"]]
    if last_stage:
        torch.testing.assert_close(output, torch.cat([state.latents for state in states]))
    else:
        assert output is None


@pytest.mark.parametrize("first_step", [True, False])
@pytest.mark.parametrize("return_dict", [True, False])
def test_forward_call_preserves_single_stage_and_split_stage_outputs(monkeypatch, first_step, return_dict):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding.from_pretrained(torch.arange(8.0).reshape(4, 2))
            self.increment = 2
            self.last_stage = True

        def forward(self, inputs_embeds, intermediate_tensors=None, return_dict=True, **kwargs):
            hidden = inputs_embeds if intermediate_tensors is None else intermediate_tensors["hidden_states"]
            hidden = hidden + self.increment
            if not self.last_stage:
                return IntermediateTensors({"hidden_states": hidden})
            return BaseModelOutputWithPast(last_hidden_state=hidden) if return_dict else (hidden,)

    pipeline = torch.nn.Module.__new__(HunyuanImage3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.config = SimpleNamespace(use_return_dict=True, hidden_size=2)
    pipeline.hf_config = SimpleNamespace(patch_size=1)
    pipeline.vllm_config = object()
    pipeline.model = Model()
    pipeline._uses_scheduler_paged_kv = lambda: False
    pipeline.instantiate_vae_image_tokens = lambda embeds, *args: (embeds, 2, 2)
    pipeline.instantiate_timestep_tokens = lambda embeds, *args: embeds + 1
    pipeline.instantiate_guidance_tokens = lambda embeds, *args: embeds
    pipeline.instantiate_timestep_r_tokens = lambda embeds, *args: embeds
    pipeline.time_embed = lambda timestep: timestep
    pipeline.patch_embed = lambda images, timestep: (images.flatten(2).transpose(1, 2).expand(-1, -1, 2), 2, 2)
    pipeline.timestep_emb = lambda timestep: torch.ones(1, 1, 2)
    pipeline.ragged_final_layer = lambda hidden, *args: hidden
    monkeypatch.setattr("vllm.forward_context.set_forward_context", lambda *args, **kwargs: nullcontext())
    token_count = 4 if first_step else 5
    kwargs = dict(
        input_ids=torch.arange(4).reshape(1, 4) if first_step else None,
        position_ids=torch.arange(token_count).reshape(1, token_count),
        images=torch.ones(1, 1, 2, 2),
        image_mask=torch.ones(1, 4, dtype=torch.bool),
        timestep=torch.tensor([1.0]),
        gen_timestep_scatter_index=torch.tensor([[0]]),
        custom_pos_emb=(torch.ones(1, token_count, 2), torch.ones(1, token_count, 2)),
        mode="gen_image",
        first_step=first_step,
        return_dict=return_dict,
    )
    reference = pipeline.forward_call(**kwargs)
    expected = reference.diffusion_prediction if return_dict else reference[-1]

    pipeline.model.increment = 1
    pipeline.model.last_stage = False
    intermediate = pipeline.forward_call(**kwargs)
    assert isinstance(intermediate, IntermediateTensors)
    pipeline.model.last_stage = True
    result = pipeline.forward_call(**kwargs, intermediate_tensors=intermediate)

    torch.testing.assert_close(result.diffusion_prediction, expected, rtol=0, atol=0)


@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("seed", [None, 42])
def test_scheduler_uses_request_state_and_preserves_dtype(monkeypatch, pp_size, seed):
    from vllm_omni.diffusion.distributed import pipeline_parallel as pp_module

    sent_dtypes = []

    class LastGroup:
        is_last_rank = True

        def isend_tensor(self, tensor, dst):
            assert dst == 0
            sent_dtypes.append(tensor.dtype)
            return []

    monkeypatch.setattr(pp_module, "get_pipeline_parallel_world_size", lambda: pp_size)
    monkeypatch.setattr(pp_module, "get_pp_group", LastGroup)
    pipeline = torch.nn.Module.__new__(HunyuanImage3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.od_config = SimpleNamespace(step_execution=True)
    schedulers = [pipeline_module.HunyuanImage3FlowMatchEulerDiscreteScheduler() for _ in range(2)]
    for scheduler in schedulers:
        scheduler.set_timesteps(3)
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    latents = torch.zeros(1, 4, 2, 2, dtype=torch.bfloat16)
    state = StepRequestState(
        request_id="request",
        sampling=OmniDiffusionSamplingParams(),
        timesteps=schedulers[0].timesteps,
        scheduler=schedulers[0],
        latents=latents.clone(),
        extra={pipeline_module._STEP_GENERATOR: generator},
    )
    for step, timestep in enumerate(state.timesteps):
        prediction = torch.full(latents.shape, float(step + 1), dtype=torch.float32)
        latents = schedulers[1].step(prediction, timestep, latents, return_dict=False)[0].to(torch.bfloat16)
        pipeline.step_scheduler(state, prediction)
        assert state.step_index == step + 1
        assert state.latents.dtype == torch.bfloat16
        torch.testing.assert_close(state.latents, latents, rtol=0, atol=0)
    assert sent_dtypes == ([torch.bfloat16] * (state.total_steps - 1) if pp_size > 1 else [])


@pytest.mark.parametrize("first_stage", [False, True], ids=["sender", "receiver"])
@pytest.mark.parametrize("step_index", [0, 1], ids=["continuation", "terminal"])
def test_hunyuan_posts_feedback_only_when_another_step_needs_it(monkeypatch, first_stage, step_index):
    from vllm_omni.diffusion.distributed import pipeline_parallel as pp_module
    from vllm_omni.diffusion.distributed.pipeline_parallel import AsyncLatents

    feedback = []

    class Group:
        is_first_rank = first_stage
        is_last_rank = not first_stage
        world_size = 2

        def isend_tensor(self, tensor, dst):
            assert dst == 0
            feedback.append("send")
            assert tensor.dtype == torch.bfloat16
            return []

        def irecv_tensor(self, tensor, src):
            assert src == 1
            feedback.append("receive")
            assert tensor.dtype == torch.bfloat16
            return []

    class Scheduler:
        def step(self, noise_pred, timestep, latents, return_dict):
            return (latents + noise_pred,)

    monkeypatch.setattr(pp_module, "get_pipeline_parallel_world_size", lambda: 2)
    monkeypatch.setattr(pp_module, "get_pp_group", Group)
    pipeline = torch.nn.Module.__new__(HunyuanImage3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.od_config = SimpleNamespace(step_execution=True)
    latents = torch.zeros(1, 4, 2, 2, dtype=torch.bfloat16)
    state = StepRequestState(
        request_id="request",
        sampling=OmniDiffusionSamplingParams(),
        timesteps=torch.tensor([1.0, 0.5]),
        step_index=step_index,
        latents=latents,
        scheduler=Scheduler(),
    )
    prediction = None if first_stage else torch.ones_like(latents, dtype=torch.float32)

    pipeline.step_scheduler(state, prediction)

    assert state.step_index == step_index + 1
    if step_index == 0:
        assert feedback == (["receive"] if first_stage else ["send"])
        assert isinstance(state.latents, AsyncLatents) is first_stage
    else:
        assert feedback == [], "terminal latents are consumed only on the last PP stage"
        assert isinstance(state.latents, torch.Tensor)
        if first_stage:
            assert state.latents is latents
    if not first_stage:
        assert state.latents.dtype == torch.bfloat16
        torch.testing.assert_close(state.latents, torch.ones_like(latents), rtol=0, atol=0)


@pytest.mark.parametrize(("start_layer", "end_layer"), [(0, 2), (2, 4)], ids=["pp1", "non-zero-stage"])
def test_hunyuan_local_decoder_layers_and_step_kv_round_trip(start_layer, end_layer):
    class _KVLayer(torch.nn.Module):
        def __init__(self, layer_idx: int) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.self_attn = SimpleNamespace(
                image_attn=SimpleNamespace(
                    _injected_ar_kv=None,
                    image_kv_cache_map=None,
                    image_kv_cache_lens=None,
                )
            )

    model = torch.nn.Module.__new__(HunyuanImage3Model)
    torch.nn.Module.__init__(model)
    model.start_layer = start_layer
    model.end_layer = end_layer
    model.layers = torch.nn.ModuleList(
        [_KVLayer(idx) if start_layer <= idx < end_layer else PPMissingLayer() for idx in range(4)]
    )

    local = list(model.iter_local_decoder_layers())
    assert [idx for idx, _ in local] == list(range(start_layer, end_layer))
    assert all(layer is model.layers[idx] for idx, layer in local)

    pipeline = torch.nn.Module.__new__(HunyuanImage3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.model = model

    ar_kv = {
        idx: {
            "key": torch.full((4, 1, 2), float(idx + 1)),
            "value": torch.full((4, 1, 2), float(idx + 10)),
        }
        for idx in range(start_layer, end_layer)
    }
    pipeline.inject_ar_kv_into_layers(ar_kv, positive_reuse_len=3)
    snapshot = pipeline._snapshot_injected_ar_kv()
    assert snapshot is not None
    assert len(snapshot) == 4
    for idx in range(4):
        if start_layer <= idx < end_layer:
            assert snapshot[idx] is not None
            assert snapshot[idx][0][0].shape == (3, 1, 2)
            assert model.layers[idx].self_attn.image_attn._injected_ar_kv is None
        else:
            assert snapshot[idx] is None

    state = StepRequestState(
        request_id="req",
        sampling=OmniDiffusionSamplingParams(),
        step_index=1,
        extra={pipeline_module._STEP_AR_KV: snapshot},
    )
    pipeline._restore_injected_ar_kv([state], [0], [0])
    for idx, layer in local:
        restored = layer.self_attn.image_attn._injected_ar_kv
        assert restored is not None
        torch.testing.assert_close(restored[0][0], torch.full((3, 1, 2), float(idx + 1)))

    for idx, layer in local:
        mgr = layer.self_attn.image_attn
        mgr.image_kv_cache_map = (
            torch.full((1, 3, 2), float(idx + 1)),
            torch.full((1, 3, 2), float(idx + 10)),
        )
        mgr.image_kv_cache_lens = torch.tensor([3])
    pipeline._capture_prompt_kv_cache([state], [0], [0])
    captured = state.extra[pipeline_module._STEP_PROMPT_KV]
    assert [idx for idx, entry in enumerate(captured) if entry is not None] == list(range(start_layer, end_layer))

    state.step_index = 1
    pipeline._restore_prompt_kv_cache([state], [0], [0])
    for idx, layer in local:
        mgr = layer.self_attn.image_attn
        torch.testing.assert_close(mgr.image_kv_cache_map[0], torch.full((1, 3, 2), float(idx + 1)))

    # Missing KV on a real local layer must raise instead of silently skipping.
    state.extra[pipeline_module._STEP_PROMPT_KV][start_layer] = None
    with pytest.raises(ValueError, match=f"layer {start_layer}"):
        pipeline._restore_prompt_kv_cache([state], [0], [0])

    state.extra[pipeline_module._STEP_AR_KV][start_layer] = None
    with pytest.raises(ValueError, match="AR-KV snapshot is incomplete"):
        pipeline._restore_injected_ar_kv([state], [0], [0])


def test_hunyuan_merged_lora_spec_rejected_under_pipeline_parallelism():
    from vllm.model_executor.models.utils import PPMissingLayer

    from vllm_omni.lora.capability import MergedLoRACapabilityError

    pipeline = object.__new__(pipeline_module.HunyuanImage3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.od_config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=2))
    pipeline.model = torch.nn.Module()
    pipeline.transformer = pipeline.model
    with pytest.raises(MergedLoRACapabilityError, match="pipeline parallelism"):
        pipeline.merged_lora_spec()

    pipeline_sharded = object.__new__(pipeline_module.HunyuanImage3Pipeline)
    torch.nn.Module.__init__(pipeline_sharded)
    pipeline_sharded.od_config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=1))
    pipeline_sharded.model = torch.nn.Sequential(PPMissingLayer())
    pipeline_sharded.transformer = pipeline_sharded.model
    with pytest.raises(MergedLoRACapabilityError, match="pipeline parallelism"):
        pipeline_sharded.merged_lora_spec()


def test_negative_cfg_prefill_routes_activations_across_pp_stages(monkeypatch):
    from vllm.model_executor.models.utils import PPMissingLayer
    from vllm.sequence import IntermediateTensors

    import vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_transformer as transformer_module

    wire: dict[str, torch.Tensor] = {}

    class _DoneHandle:
        def __init__(self) -> None:
            self.waited = False

        def is_completed(self) -> bool:
            return False

        def wait(self) -> None:
            self.waited = True

    class _FakePPGroup:
        world_size = 2

        def __init__(self, rank: int) -> None:
            self.is_first_rank = rank == 0
            self.is_last_rank = rank == 1

        def isend_tensor_dict(self, tensor_dict, nonblocking_metadata=False):
            wire.clear()
            wire.update({k: v.detach().clone() for k, v in tensor_dict.items()})
            return [_DoneHandle()]

        def recv_tensor_dict(self):
            return {k: v.detach().clone() for k, v in wire.items()}

    class _StageBackbone(torch.nn.Module):
        def __init__(self, stage_rank: int) -> None:
            super().__init__()
            self.stage_rank = stage_rank
            self.seen_inputs: list[tuple[object, object, bool]] = []
            self.embed_tokens = torch.nn.Embedding(16, 4) if stage_rank == 0 else PPMissingLayer()

        def forward(
            self,
            input_ids=None,
            inputs_embeds=None,
            uncond_cfg_prefill=False,
            intermediate_tensors=None,
            **kwargs,
        ):
            self.seen_inputs.append((input_ids, intermediate_tensors, uncond_cfg_prefill))
            if intermediate_tensors is not None:
                hidden = intermediate_tensors["hidden_states"] + 2.0
            else:
                hidden = inputs_embeds + 1.0
            if self.stage_rank == 0:
                return IntermediateTensors({"hidden_states": hidden})
            return SimpleNamespace(
                __getitem__=lambda _self, idx: hidden,
                past_key_values=None,
                hidden_states=(hidden,),
                attentions=None,
            )

    def _build_stage_pipeline(stage_rank: int):
        host = object.__new__(pipeline_module.HunyuanImage3Pipeline)
        torch.nn.Module.__init__(host)
        host.config = SimpleNamespace(use_return_dict=True, hidden_size=4)
        host.hf_config = SimpleNamespace(patch_size=2)
        host.od_config = SimpleNamespace(step_execution=True)
        host.vllm_config = SimpleNamespace()
        host.model = _StageBackbone(stage_rank)
        host._check_inputs = lambda *a, **k: None
        host.get_pos_emb = lambda custom_pos_emb, position_ids: custom_pos_emb
        host.ragged_final_layer = lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("ragged_final_layer must not run during uncond_cfg_prefill")
        )
        t2i = object.__new__(transformer_module.HunyuanImage3Text2ImagePipeline)
        t2i.model = host
        return host, t2i

    stage0_host, stage0_t2i = _build_stage_pipeline(0)
    stage1_host, stage1_t2i = _build_stage_pipeline(1)
    with torch.no_grad():
        stage0_host.model.embed_tokens.weight.fill_(3.0)

    monkeypatch.setattr(transformer_module, "is_pp_group_initialized", lambda: True)
    monkeypatch.setattr("vllm.forward_context.set_forward_context", lambda *a, **k: _null_context())

    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    model_kwargs = {
        "attention_mask": torch.ones(2, 1, 4, 4),
        "position_ids": torch.arange(4).unsqueeze(0).expand(2, 4),
        "custom_pos_emb": (torch.ones(2, 4, 2), torch.ones(2, 4, 2)),
    }

    monkeypatch.setattr(transformer_module, "get_pp_group", lambda: _FakePPGroup(0))
    stage0_t2i._maybe_run_negative_cfg_prefill(
        input_ids=input_ids,
        model_kwargs=model_kwargs,
        batch_size=1,
        negative_reuse_len=1,
        positive_reuse_len=3,
        cfg_parallel_ready=False,
        cfg_rank=None,
        device=torch.device("cpu"),
    )
    assert "hidden_states" in wire
    assert len(stage0_host._pp_send_work) == 1
    torch.testing.assert_close(wire["hidden_states"], torch.full((1, 2, 4), 4.0))

    monkeypatch.setattr(transformer_module, "get_pp_group", lambda: _FakePPGroup(1))
    stage1_t2i._maybe_run_negative_cfg_prefill(
        input_ids=input_ids,
        model_kwargs=model_kwargs,
        batch_size=1,
        negative_reuse_len=1,
        positive_reuse_len=3,
        cfg_parallel_ready=False,
        cfg_rank=None,
        device=torch.device("cpu"),
    )
    assert len(stage1_host.model.seen_inputs) == 1
    seen_ids, seen_it, seen_uncond = stage1_host.model.seen_inputs[0]
    assert seen_ids is None
    assert seen_uncond is True
    assert isinstance(seen_it, IntermediateTensors)
    torch.testing.assert_close(seen_it["hidden_states"], torch.full((1, 2, 4), 4.0))


def _null_context():
    from contextlib import nullcontext

    return nullcontext()
