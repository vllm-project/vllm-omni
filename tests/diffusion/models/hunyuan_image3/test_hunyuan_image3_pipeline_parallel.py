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


@pytest.mark.parametrize("has_native_moe", [True, False])
def test_hunyuan_decoder_consumes_intermediate_states_and_runs_only_local_layers(monkeypatch, has_native_moe):
    reset_calls = 0

    def _record_reset() -> None:
        nonlocal reset_calls
        reset_calls += 1

    monkeypatch.setattr(
        transformer_module.current_omni_platform, "reset_diffusion_fused_moe_forward_context", _record_reset
    )
    monkeypatch.setattr(transformer_module, "get_sequence_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_module, "get_pp_group", lambda: _PPGroup())

    model = _model()
    model.has_native_moe = has_native_moe
    hidden_states = torch.zeros(1, 3, 2)
    outputs = model(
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

    assert reset_calls == int(has_native_moe)
    assert isinstance(outputs, IntermediateTensors)
    torch.testing.assert_close(outputs["hidden_states"], torch.full((1, 3, 2), 2.0))


@pytest.mark.parametrize("checkpoint_name", ["wte.weight", "ln_f.weight"])
def test_hunyuan_loader_skips_pp_missing_embedding_and_norm(checkpoint_name):
    model = _model()

    loaded = model.load_weights([(checkpoint_name, torch.ones(2, 2))])

    assert loaded == set()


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
    final_layer_args: dict[str, object] = {}

    def _capture_final_layer(hidden, image_mask, timestep, token_h, token_w, first_step_flag, num_special_tokens):
        final_layer_args.update(hidden=hidden, token_h=token_h, token_w=token_w, first_step=first_step_flag)
        return hidden

    pipeline.ragged_final_layer = _capture_final_layer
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
    final_layer_args.clear()
    pipeline.model.last_stage = True
    result = pipeline.forward_call(**kwargs, intermediate_tensors=intermediate)

    torch.testing.assert_close(result.diffusion_prediction, expected, rtol=0, atol=0)
    assert final_layer_args["token_h"] == 2 and final_layer_args["token_w"] == 2
    assert final_layer_args["first_step"] is first_step
    torch.testing.assert_close(final_layer_args["hidden"], expected, rtol=0, atol=0)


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


def test_meanflow_timesteps_r_advances_on_first_pp_stage(monkeypatch):
    from vllm_omni.diffusion.distributed import pipeline_parallel as pp_module

    captured_timesteps_r: list[float] = []

    class FirstGroup:
        is_first_rank = True
        is_last_rank = False
        world_size = 2

        def irecv_tensor(self, tensor, src):
            return []

    pipeline = torch.nn.Module.__new__(HunyuanImage3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.od_config = SimpleNamespace(step_execution=True)
    pipeline.hf_config = SimpleNamespace(use_meanflow=True, cfg_distilled=False)
    monkeypatch.setattr(HunyuanImage3Pipeline, "device", property(lambda self: torch.device("cpu")))
    pipeline._uses_scheduler_paged_kv = lambda: False
    pipeline._merge_step_model_inputs = lambda states, *a: (torch.ones((1, 2), dtype=torch.long), {})
    pipeline._restore_injected_ar_kv = lambda *a: None
    pipeline._restore_prompt_kv_cache = lambda *a: None
    pipeline._capture_prompt_kv_cache = lambda *a: None
    pipeline._maybe_scale_step_latents = lambda latents, *a: latents
    pipeline._update_model_kwargs_for_generation = lambda _out, kwargs, **k: kwargs
    pipeline._split_merged_kwargs_to_states = lambda *a, **k: None

    def capture_prepare(input_ids, images, timestep, **model_kwargs):
        captured_timesteps_r.append(float(model_kwargs["timesteps_r"].item()))
        return {"input_ids": input_ids, "images": images, "timestep": timestep, **model_kwargs}

    pipeline.prepare_inputs_for_generation = capture_prepare
    pipeline.predict_noise_maybe_with_cfg = lambda **kwargs: None

    monkeypatch.setattr(pipeline_module, "get_pipeline_parallel_world_size", lambda: 2)
    monkeypatch.setattr(pipeline_module, "set_forward_context_denoise_step_idx", lambda idx: None)
    monkeypatch.setattr(pp_module, "get_pipeline_parallel_world_size", lambda: 2)
    monkeypatch.setattr(pp_module, "get_pp_group", FirstGroup)

    scheduler = pipeline_module.HunyuanImage3FlowMatchEulerDiscreteScheduler()
    scheduler.set_timesteps(3)
    timesteps = torch.tensor([900.0, 600.0, 300.0], dtype=torch.float32)
    scheduler.timesteps = timesteps
    state = StepRequestState(
        request_id="mf-pp",
        sampling=OmniDiffusionSamplingParams(),
        timesteps=timesteps,
        scheduler=scheduler,
        latents=torch.zeros(1, 4, 2, 2, dtype=torch.bfloat16),
        extra={
            pipeline_module._STEP_CFG_FACTOR: 1,
            pipeline_module._STEP_GUIDANCE_SCALE: 0.0,
            pipeline_module._STEP_MODEL_KWARGS: {"num_image_tokens": 4},
            pipeline_module._STEP_AR_KV: None,
            pipeline_module._STEP_INPUT_IDS: torch.ones((1, 2), dtype=torch.long),
            pipeline_module._STEP_PROMPT_KV: None,
        },
    )
    for _ in range(3):
        pipeline._denoise_step_group([state])
        pipeline.step_scheduler(state, None)

    assert captured_timesteps_r == [600.0, 300.0, 0.0]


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


class _DoneHandle:
    def __init__(self, *, completed_before_wait: bool = False) -> None:
        self.waited = False
        self._completed_before_wait = completed_before_wait

    def is_completed(self) -> bool:
        return self.waited if self._completed_before_wait else False

    def wait(self) -> None:
        self.waited = True


class _FakeWirePPGroup:
    world_size = 2

    def __init__(
        self,
        rank: int,
        wire: dict[str, torch.Tensor],
        *,
        handles: list[_DoneHandle] | None = None,
        require_blocking_metadata: bool = False,
        completed_on_wait: bool = False,
    ) -> None:
        self.is_first_rank = rank == 0
        self.is_last_rank = rank == 1
        self._wire = wire
        self._handles = handles
        self._require_blocking_metadata = require_blocking_metadata
        self._completed_on_wait = completed_on_wait

    def isend_tensor_dict(self, tensor_dict, nonblocking_metadata=False):
        if self._require_blocking_metadata:
            assert nonblocking_metadata is False
        self._wire.clear()
        self._wire.update({k: v.detach().clone() for k, v in tensor_dict.items()})
        handle = _DoneHandle(completed_before_wait=self._completed_on_wait)
        if self._handles is not None:
            self._handles.append(handle)
        return [handle]

    def recv_tensor_dict(self):
        return {k: v.detach().clone() for k, v in self._wire.items()}


class _HunyuanStageBackbone(torch.nn.Module):
    def __init__(self, stage_rank: int, *, embed_fill: float | None = None, prefill_probe=None) -> None:
        super().__init__()
        self.stage_rank = stage_rank
        self.start_layer = stage_rank
        self.end_layer = stage_rank + 1
        layer = SimpleNamespace(
            layer_idx=stage_rank,
            self_attn=SimpleNamespace(image_attn=SimpleNamespace(num_kv_heads=2, head_dim=4)),
        )
        self.layers = [layer, PPMissingLayer()] if stage_rank == 0 else [PPMissingLayer(), layer]
        self.embed_tokens = torch.nn.Embedding(32, 4) if stage_rank == 0 else PPMissingLayer()
        if stage_rank == 0 and embed_fill is not None:
            with torch.no_grad():
                self.embed_tokens.weight.fill_(embed_fill)
        self._prefill_probe = prefill_probe
        self.seen_inputs: list[tuple[object, object, bool, int, bool]] = []
        self.seen_shapes: list[tuple[int, ...]] = []

    def iter_local_decoder_layers(self):
        return HunyuanImage3Model.iter_local_decoder_layers(self)

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        uncond_cfg_prefill=False,
        ar_kv_reuse_len=0,
        intermediate_tensors=None,
        **kwargs,
    ):
        probe_val = bool(self._prefill_probe()) if self._prefill_probe is not None else False
        self.seen_inputs.append((input_ids, intermediate_tensors, uncond_cfg_prefill, ar_kv_reuse_len, probe_val))
        hidden = inputs_embeds + 1.0 if intermediate_tensors is None else intermediate_tensors["hidden_states"] + 2.0
        self.seen_shapes.append(tuple(hidden.shape))
        if self.stage_rank == 0:
            return IntermediateTensors({"hidden_states": hidden})
        return SimpleNamespace(
            __getitem__=lambda _self, idx: hidden,
            past_key_values=None,
            hidden_states=(hidden,),
            attentions=None,
        )


def _build_hunyuan_stage_pipeline(
    stage_rank: int,
    *,
    step_execution: bool = False,
    embed_fill: float | None = None,
    prefill_probe=None,
    with_inject_mock: bool = False,
):
    from unittest.mock import Mock

    host = object.__new__(pipeline_module.HunyuanImage3Pipeline)
    torch.nn.Module.__init__(host)
    host.config = SimpleNamespace(use_return_dict=True, hidden_size=4, cfg_distilled=False)
    host.hf_config = SimpleNamespace(patch_size=2)
    host.od_config = SimpleNamespace(step_execution=step_execution)
    host.vllm_config = SimpleNamespace()
    host.model = _HunyuanStageBackbone(stage_rank, embed_fill=embed_fill, prefill_probe=prefill_probe)
    host._check_inputs = lambda *a, **k: None
    host.get_pos_emb = lambda custom_pos_emb, position_ids: custom_pos_emb
    host._uses_scheduler_paged_kv = lambda: False
    if with_inject_mock:
        host.inject_ar_kv_into_layers = Mock()
    else:
        host.ragged_final_layer = lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("ragged_final_layer must not run during uncond_cfg_prefill")
        )
    t2i = object.__new__(transformer_module.HunyuanImage3Text2ImagePipeline)
    t2i._guidance_scale = 5.0
    t2i.model = host
    return host, t2i


def _make_ar_kv_inputs(ar_kv_data, *, neg_boundary: int = 2):
    from vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_tokenizer import TokenizerEncodeOutput

    input_ids = torch.arange(24).reshape(2, 12)
    tokenizer_output = TokenizerEncodeOutput(
        think_recaption_end_pos=[[8]],
        uncond_cfg_start_pos=[[None], [neg_boundary]],
        joint_image_slices=[[]],
    )
    kwargs = {
        "ar_kv_data": ar_kv_data,
        "tokenizer_output": tokenizer_output,
        "query_lens": [12, 12],
        "attention_mask": torch.ones(2, 1, 12, 12),
        "position_ids": input_ids.clone(),
        "custom_pos_emb": (torch.ones(2, 12, 2), torch.ones(2, 12, 2)),
        "image_mask": torch.zeros_like(input_ids, dtype=torch.bool),
        "gen_timestep_scatter_index": torch.tensor([[9], [9]]),
    }
    return input_ids, kwargs


def test_negative_cfg_prefill_routes_activations_across_pp_stages(monkeypatch):
    wire: dict[str, torch.Tensor] = {}
    stage0_host, stage0_t2i = _build_hunyuan_stage_pipeline(0, step_execution=True, embed_fill=3.0)
    stage1_host, stage1_t2i = _build_hunyuan_stage_pipeline(1, step_execution=True)

    monkeypatch.setattr(transformer_module, "is_pp_group_initialized", lambda: True)
    monkeypatch.setattr("vllm.forward_context.set_forward_context", lambda *a, **k: nullcontext())

    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    model_kwargs = {
        "attention_mask": torch.ones(2, 1, 4, 4),
        "position_ids": torch.arange(4).unsqueeze(0).expand(2, 4),
        "custom_pos_emb": (torch.ones(2, 4, 2), torch.ones(2, 4, 2)),
    }

    monkeypatch.setattr(transformer_module, "get_pp_group", lambda: _FakeWirePPGroup(0, wire))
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
    assert "hidden_states" in wire and len(stage0_host._pp_send_work) == 1
    torch.testing.assert_close(wire["hidden_states"], torch.full((1, 2, 4), 4.0))

    monkeypatch.setattr(transformer_module, "get_pp_group", lambda: _FakeWirePPGroup(1, wire))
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
    seen_ids, seen_it, seen_uncond, _, _ = stage1_host.model.seen_inputs[0]
    assert seen_ids is None and seen_uncond is True and isinstance(seen_it, IntermediateTensors)
    torch.testing.assert_close(seen_it["hidden_states"], torch.full((1, 2, 4), 4.0))


def test_paged_kv_negative_cfg_prefill_routes_activations_across_pp_stages(monkeypatch):
    from contextlib import contextmanager

    wire: dict[str, torch.Tensor] = {}
    send_handles: list[_DoneHandle] = []
    active_prefill_events: list[tuple[int, int, int]] = []
    state = {"stage": 0, "prefill_active": False}

    stage0_host, stage0_t2i = _build_hunyuan_stage_pipeline(
        0, embed_fill=5.0, prefill_probe=lambda: state["prefill_active"]
    )
    stage1_host, stage1_t2i = _build_hunyuan_stage_pipeline(1, prefill_probe=lambda: state["prefill_active"])

    @contextmanager
    def _fake_paged_kv_prefill(seq_id: int, num_tokens: int):
        active_prefill_events.append((state["stage"], seq_id, num_tokens))
        state["prefill_active"] = True
        try:
            yield
        finally:
            state["prefill_active"] = False

    monkeypatch.setattr(transformer_module, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(transformer_module, "get_paged_kv_computed_tokens", lambda: (3, 1))
    monkeypatch.setattr(transformer_module, "paged_kv_prefill", _fake_paged_kv_prefill)
    monkeypatch.setattr(transformer_module, "is_pp_group_initialized", lambda: True)
    monkeypatch.setattr("vllm.forward_context.set_forward_context", lambda *a, **k: nullcontext())

    def _make_inputs():
        return torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), {
            "attention_mask": torch.ones(2, 1, 5, 5),
            "position_ids": torch.arange(5).unsqueeze(0).expand(2, 5).clone(),
            "custom_pos_emb": (torch.ones(2, 5, 2), torch.ones(2, 5, 2)),
            "query_lens": [5, 5],
            "image_mask": torch.zeros(2, 5, dtype=torch.bool),
            "gen_timestep_scatter_index": torch.tensor([[4], [4]]),
        }

    for rank, t2i in ((0, stage0_t2i), (1, stage1_t2i)):
        state["stage"] = rank
        monkeypatch.setattr(
            transformer_module,
            "get_pp_group",
            lambda r=rank: _FakeWirePPGroup(
                r, wire, handles=send_handles, require_blocking_metadata=True, completed_on_wait=True
            ),
        )
        ids, kwargs = _make_inputs()
        out_ids, reuse = t2i._maybe_handle_ar_kv_reuse(
            ids, kwargs, batch_size=1, cfg_parallel_ready=False, cfg_rank=None, device=torch.device("cpu")
        )
        assert reuse == 3 and out_ids.shape == (2, 2)

    assert len(send_handles) == 1 and send_handles[0].waited is True
    assert active_prefill_events == [(0, 1, 3), (1, 1, 3)]
    assert stage0_host.model.seen_inputs[0][4] is True
    seen_ids, seen_it, seen_uncond, seen_ar_len, seen_active = stage1_host.model.seen_inputs[0]
    assert seen_ids is None and seen_uncond is True and seen_ar_len == 1 and seen_active is True
    assert isinstance(seen_it, IntermediateTensors)
    torch.testing.assert_close(seen_it["hidden_states"], torch.full((1, 2, 4), 6.0))


@pytest.mark.parametrize(
    ("ar_kv_data", "stage0_match", "stage1_match"),
    [
        (
            {1: {"key": torch.zeros(8, 2, 4), "value": torch.zeros(8, 2, 4)}},
            "missing key/value tensors for layer 0",
            "AR KV cache validation failed on another pipeline parallel stage.*layer 0",
        ),
        (
            {0: {"key": torch.zeros(8, 2, 4), "value": torch.zeros(8, 2, 4)}},
            "AR KV cache validation failed on another pipeline parallel stage.*layer 1",
            "missing key/value tensors for layer 1",
        ),
        (
            {
                0: {"key": torch.zeros(8, 2, 4), "value": torch.zeros(8, 2, 4)},
                1: {"key": torch.zeros(3, 2, 4), "value": torch.zeros(3, 2, 4)},
            },
            "negative CFG prefill boundary",
            "negative CFG prefill boundary",
        ),
        (
            {
                0: {"key": torch.zeros(8, 2, 4), "value": torch.zeros(8, 1, 4)},
                1: {"key": torch.zeros(8, 2, 4), "value": torch.zeros(8, 2, 4)},
            },
            "incompatible per-token width",
            "AR KV cache validation failed on another pipeline parallel stage.*incompatible per-token width",
        ),
        (
            {
                0: {"key": torch.zeros(8, 1, 4), "value": torch.zeros(8, 1, 4)},
                1: {"key": torch.zeros(8, 2, 4), "value": torch.zeros(8, 2, 4)},
            },
            "incompatible per-token width",
            "AR KV cache validation failed on another pipeline parallel stage.*incompatible per-token width",
        ),
    ],
)
def test_dense_ar_kv_validation_failure_aborts_all_pp_stages_before_exchange(
    monkeypatch, ar_kv_data, stage0_match, stage1_match
):
    import re
    import threading

    stage_local = threading.local()
    barrier = threading.Barrier(2, timeout=5.0)
    shared_statuses: list[object] = [None, None]
    cpu_group_sentinel = object()

    class _StrictNoExchangePPGroup:
        world_size = 2
        cpu_group = cpu_group_sentinel

        def __init__(self, rank: int) -> None:
            self.is_first_rank = rank == 0
            self.is_last_rank = rank == 1

        def isend_tensor_dict(self, *_args, **_kwargs):
            raise AssertionError("isend_tensor_dict must not run when AR KV validation fails")

        def recv_tensor_dict(self):
            raise AssertionError("recv_tensor_dict must not run when AR KV validation fails")

    def _fake_all_gather_object(output_list, obj, group=None):
        assert group is cpu_group_sentinel
        shared_statuses[stage_local.rank] = obj
        barrier.wait()
        output_list[:] = list(shared_statuses)

    pp_groups = [_StrictNoExchangePPGroup(0), _StrictNoExchangePPGroup(1)]
    monkeypatch.setattr(transformer_module, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(transformer_module, "get_paged_kv_computed_tokens", lambda: ())
    monkeypatch.setattr(transformer_module, "is_pp_group_initialized", lambda: True)
    monkeypatch.setattr(transformer_module, "get_pp_group", lambda: pp_groups[stage_local.rank])
    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather_object)

    stages = [
        _build_hunyuan_stage_pipeline(0, with_inject_mock=True),
        _build_hunyuan_stage_pipeline(1, with_inject_mock=True),
    ]
    errors: list[BaseException | None] = [None, None]

    def _run(rank: int) -> None:
        stage_local.rank = rank
        _, t2i = stages[rank]
        ids, kwargs = _make_ar_kv_inputs(ar_kv_data, neg_boundary=4)
        try:
            t2i._maybe_handle_ar_kv_reuse(
                ids, kwargs, batch_size=1, cfg_parallel_ready=False, cfg_rank=None, device=torch.device("cpu")
            )
        except BaseException as exc:
            errors[rank] = exc

    threads = [threading.Thread(target=_run, args=(rank,)) for rank in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive(), "PP stage hung waiting for peer after validation failure"

    assert isinstance(errors[0], ValueError) and isinstance(errors[1], ValueError)
    assert re.search(stage0_match, str(errors[0])) and re.search(stage1_match, str(errors[1]))
    stages[0][0].inject_ar_kv_into_layers.assert_not_called()
    stages[1][0].inject_ar_kv_into_layers.assert_not_called()


def test_hunyuan_request_mode_rejected_under_pipeline_parallelism(monkeypatch):
    od_config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
        step_execution=False,
        streaming_output=False,
        additional_config={},
    )
    with pytest.raises(ValueError, match="requires step execution"):
        pipeline_module.HunyuanImage3Pipeline(od_config)

    pipe = object.__new__(pipeline_module.HunyuanImage3Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe.od_config = od_config
    with pytest.raises(ValueError, match="requires step execution"):
        pipe.forward(SimpleNamespace())

    pipe_pp_group = object.__new__(pipeline_module.HunyuanImage3Pipeline)
    torch.nn.Module.__init__(pipe_pp_group)
    pipe_pp_group.od_config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=1))
    monkeypatch.setattr(pipeline_module, "is_pp_group_initialized", lambda: True)
    monkeypatch.setattr(pipeline_module, "get_pipeline_parallel_world_size", lambda: 2)
    with pytest.raises(ValueError, match="requires step execution"):
        pipe_pp_group.forward(SimpleNamespace())

    t2i = object.__new__(transformer_module.HunyuanImage3Text2ImagePipeline)
    monkeypatch.setattr(transformer_module, "is_pp_group_initialized", lambda: True)
    monkeypatch.setattr(transformer_module, "get_pp_group", lambda: SimpleNamespace(world_size=2))
    with pytest.raises(ValueError, match="requires step execution"):
        t2i(batch_size=1, image_size=[64, 64])


def _hunyuan_ar_kv_pp_gloo_worker(local_rank: int, init_method: str, result_queue, tp_size: int) -> None:
    import vllm.forward_context as vllm_forward_context
    from vllm.distributed import get_tensor_model_parallel_rank

    from tests.helpers.distributed import configure_cpu_collective_worker
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env,
        get_pp_group,
        init_distributed_environment,
        initialize_model_parallel,
    )

    configure_cpu_collective_worker()
    init_distributed_environment(
        world_size=2 * tp_size,
        rank=local_rank,
        distributed_init_method=init_method,
        backend="gloo",
    )
    initialize_model_parallel(tensor_parallel_size=tp_size, pipeline_parallel_size=2, backend="gloo")

    orig_set_fc = vllm_forward_context.set_forward_context
    vllm_forward_context.set_forward_context = lambda *a, **k: nullcontext()
    try:
        pp_rank = get_pp_group().rank_in_group
        tp_rank = get_tensor_model_parallel_rank()
        host, t2i = _build_hunyuan_stage_pipeline(pp_rank, step_execution=True, embed_fill=3.0, with_inject_mock=True)

        bad_ids, bad_kwargs = _make_ar_kv_inputs(
            {
                0: {"key": torch.zeros(8, 2, 4), "value": torch.zeros(8, 1 if (pp_rank, tp_rank) == (0, 0) else 2, 4)},
                1: {"key": torch.zeros(8, 2, 4), "value": torch.zeros(8, 2, 4)},
            }
        )
        try:
            t2i._maybe_handle_ar_kv_reuse(
                bad_ids, bad_kwargs, batch_size=1, cfg_parallel_ready=False, cfg_rank=None, device=torch.device("cpu")
            )
            bad_err = None
        except ValueError as exc:
            bad_err = str(exc)

        bad_prefill_shapes = list(host.model.seen_shapes)
        bad_inject_calls = host.inject_ar_kv_into_layers.call_count

        layer0_len = 8 if tp_rank == 0 else 7
        layer1_len = 5 if tp_rank == 0 else 4
        ok_ar_kv = {
            0: {"key": torch.zeros(layer0_len, 2, 4), "value": torch.zeros(layer0_len, 2, 4)},
            1: {"key": torch.zeros(layer1_len, 2, 4), "value": torch.zeros(layer1_len, 2, 4)},
        }
        ok_ids, ok_kwargs = _make_ar_kv_inputs(ok_ar_kv)
        out_ids, reuse_len = t2i._maybe_handle_ar_kv_reuse(
            ok_ids, ok_kwargs, batch_size=1, cfg_parallel_ready=False, cfg_rank=None, device=torch.device("cpu")
        )
        host._sync_pp_send()
        inject_lens = [call.args[1] for call in host.inject_ar_kv_into_layers.call_args_list]
        result_queue.put(
            (
                (pp_rank, tp_rank),
                bad_err,
                bad_prefill_shapes,
                bad_inject_calls,
                reuse_len,
                tuple(out_ids.shape),
                list(host.model.seen_shapes),
                inject_lens,
            )
        )
        torch.distributed.barrier()
    finally:
        vllm_forward_context.set_forward_context = orig_set_fc
        destroy_distributed_env()


@pytest.mark.parametrize("tp_size", [1, 2])
def test_dense_ar_kv_pp_gloo_validation_and_exchange(tp_size):
    import time

    from vllm.utils.network_utils import get_file_store_init_method

    from tests.helpers.distributed import collective_context

    context = collective_context("cpu")
    world_size = 2 * tp_size
    with context.Manager() as manager:
        results = manager.Queue()
        workers = torch.multiprocessing.start_processes(
            _hunyuan_ar_kv_pp_gloo_worker,
            args=(get_file_store_init_method(), results, tp_size),
            nprocs=world_size,
            start_method=context.get_start_method(),
            join=False,
        )
        try:
            deadline = time.monotonic() + 60
            while not workers.join(timeout=max(0, deadline - time.monotonic())):
                if time.monotonic() >= deadline:
                    pytest.fail(f"PP2×TP{tp_size} AR KV validation timed out")
            outcomes = {rank: rest for rank, *rest in (results.get(timeout=2) for _ in range(world_size))}
        finally:
            for process in workers.processes:
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)

    assert set(outcomes) == {(pp_rank, tp_rank) for pp_rank in range(2) for tp_rank in range(tp_size)}
    expected_reuse = 5 if tp_size == 1 else 4
    expected_shape = (2, 12 - expected_reuse)
    expected_prefill = [(1, expected_reuse - 2, 4)]
    for coord, (error, bad_shapes, bad_injects, reuse_len, shape, prefill_shapes, inject_lens) in outcomes.items():
        assert error is not None
        if coord == (0, 0):
            assert "incompatible per-token width" in error
        elif coord == (0, 1):
            assert "another tensor parallel shard" in error
        else:
            assert "another pipeline parallel stage" in error
        assert bad_shapes == [] and bad_injects == 0
        assert reuse_len == expected_reuse and shape == expected_shape
        assert prefill_shapes == expected_prefill
        assert inject_lens == [expected_reuse]
