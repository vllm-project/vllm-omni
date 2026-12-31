# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A Qwen-Image request must not depend on its batch neighbours under VLLM_BATCH_INVARIANT=1."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.utils import default_unquantized_gemm

from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, OmniDiffusionConfig
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.models.qwen_image import qwen_image_transformer as qwen
from vllm_omni.diffusion.models.qwen_image.cfg_parallel import QwenImageCFGParallelMixin
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImagePipeline
from vllm_omni.diffusion.offloader.tensor_utils import clear_tensor_storage
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("enabled", [False, True])
def test_each_prompt_is_encoded_once_at_its_own_length_when_enabled(monkeypatch, enabled):
    monkeypatch.setattr("vllm_omni.diffusion.batch_invariance._enabled", enabled)
    seen = []

    class _Tokens(SimpleNamespace):
        def to(self, device):
            return self

    def tokenizer(texts, **_kwargs):
        ids = [torch.arange(1, len(t.split()) + 1) for t in texts]
        width = max(map(len, ids))
        padded = torch.stack([F.pad(i, (0, width - len(i))) for i in ids])
        return _Tokens(input_ids=padded, attention_mask=(padded > 0).long())

    def text_encoder(input_ids, output_hidden_states, attention_mask=None):
        seen.append(tuple(input_ids.shape))
        return SimpleNamespace(hidden_states=[input_ids.unsqueeze(-1).float()])

    pipeline = SimpleNamespace(
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        tokenizer_max_length=1024,
        prompt_template_encode="sys {}",
        prompt_template_encode_start_idx=0,
        device="cpu",
        _extract_masked_hidden=lambda h, m: QwenImagePipeline._extract_masked_hidden(None, h, m),
    )

    embeds, mask = QwenImagePipeline._get_qwen_prompt_embeds(pipeline, ["a", "a b c", "a"], dtype=torch.float32)

    assert seen == ([(1, 2), (1, 4)] if enabled else [(3, 4)])
    assert mask.tolist() == [[1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0]]
    assert embeds[..., 0].tolist() == [[1, 2, 0, 0], [1, 2, 3, 4], [1, 2, 0, 0]]


@pytest.mark.parametrize("override", [None, "4096"])
def test_fused_rope_does_not_depend_on_the_batch_size_when_enabled(monkeypatch, override):
    """At 512x512, one request has fewer tokens than the default threshold and a batch has more."""
    monkeypatch.setattr(qwen, "pack_qk_norm_rope_table", lambda *_args, **_kwargs: "fused")
    monkeypatch.delenv("VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS", raising=False)
    vid_freqs, txt_freqs = torch.ones(1024, 4, dtype=torch.complex64), torch.ones(13, 4, dtype=torch.complex64)

    monkeypatch.setattr("vllm_omni.diffusion.batch_invariance._enabled", False)
    paths = [qwen._packed_qk_norm_rope_table(vid_freqs, txt_freqs, batch, torch.bfloat16) for batch in (1, 4)]
    assert paths == [None, "fused"]

    if override is not None:
        monkeypatch.setenv("VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS", override)
    monkeypatch.setattr("vllm_omni.diffusion.batch_invariance._enabled", True)
    paths = [qwen._packed_qk_norm_rope_table(vid_freqs, txt_freqs, batch, torch.bfloat16) for batch in (1, 4)]
    assert paths == ["fused", "fused"]


@pytest.fixture
def tiny_transformer(monkeypatch):
    """The real transformer on CPU, single rank, through the generic SDPA backend."""
    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(linear, "dispatch_unquantized_gemm", lambda *_args, **_kwargs: default_unquantized_gemm)
    monkeypatch.setattr(linear, "linear_batch_invariant", F.linear)
    monkeypatch.setattr(qwen.RotaryEmbedding, "forward_cuda", qwen.RotaryEmbedding.forward_native)
    backend_path = "vllm_omni.diffusion.attention.backends.sdpa.SDPABackend"
    monkeypatch.setattr(
        type(current_omni_platform), "get_diffusion_attn_backend_cls", classmethod(lambda *_a, **_k: backend_path)
    )
    config = OmniDiffusionConfig(
        model="tiny",
        dtype=torch.float32,
        enforce_eager=True,
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
    )
    with set_current_diffusion_config(config), set_forward_context(omni_diffusion_config=config):
        model = qwen.QwenImageTransformer2DModel(
            config,
            num_layers=2,
            attention_head_dim=16,
            num_attention_heads=2,
            joint_attention_dim=32,
            axes_dims_rope=(4, 6, 6),
        )
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(
                torch.randn(param.shape, generator=generator) / 8 if param.ndim > 1 else torch.ones(param.shape)
            )
    return model.eval(), config


def test_text_padding_moves_to_the_front_with_its_rope_rows():
    text = torch.tensor([[1, 2, 3], [4, 0, 0]])[..., None]
    mask = torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.bool)
    table = torch.arange(5).repeat(2)[:, None]

    text, mask, table = qwen._move_text_padding_to_front(text, mask, table)

    assert text[..., 0].tolist() == [[1, 2, 3], [0, 0, 4]]
    assert mask.tolist() == [[True] * 3, [False, False, True]]
    assert table[:, 0].tolist() == [0, 1, 2, 3, 4, 1, 2, 0, 3, 4]


@pytest.mark.parametrize("enabled", [False, True])
def test_transformer_moves_and_labels_the_text_padding_when_enabled(tiny_transformer, monkeypatch, enabled):
    """The attention backend packs a request's own tokens only when they are contiguous."""
    monkeypatch.setattr("vllm_omni.diffusion.batch_invariance._enabled", enabled)
    table = torch.arange(19.0).repeat(2)[:, None].expand(-1, 16)
    monkeypatch.setattr(qwen, "_packed_qk_norm_rope_table", lambda *_args: table)
    monkeypatch.setattr(qwen, "_fused_cuda_supported", lambda *_args, **_kwargs: True)
    model, config = tiny_transformer
    seen, positions = [], []

    def fused(*args):
        positions.append(args[10][19:, 0].tolist())
        return tuple(torch.cat((args[i], args[i + 3]), dim=1) for i in range(3))

    monkeypatch.setattr(qwen, "fused_joint_qkv_norm_rope", fused)

    def forward(self, query, key, value, attn_metadata=None):
        seen.append((attn_metadata.attn_mask.tolist(), attn_metadata.extra))
        return query

    monkeypatch.setattr(SDPAImpl, "forward", forward)
    with torch.no_grad(), set_forward_context(omni_diffusion_config=config):
        model(
            hidden_states=torch.randn(2, 16, 64),
            encoder_hidden_states=torch.randn(2, 3, 32),
            encoder_hidden_states_mask=torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.bool),
            timestep=torch.full((2,), 0.5),
            img_shapes=[[(1, 4, 4)]] * 2,
            txt_seq_lens=[3, 1],
        )

    short_prompt = [False, False, True] if enabled else [True, False, False]
    mask = [[True] * 19, short_prompt + [True] * 16]
    assert seen == [(mask, {"attention_mask_mode": "left_padding"} if enabled else {})] * 2
    assert positions == [([1, 2, 0] if enabled else [0, 1, 2]) + list(range(3, 19))] * 2


@pytest.mark.parametrize("enabled", [False, True])
def test_modulation_of_all_steps_is_computed_once_when_enabled(tiny_transformer, monkeypatch, enabled):
    monkeypatch.setattr("vllm_omni.diffusion.batch_invariance._enabled", enabled)
    monkeypatch.setattr(SDPAImpl, "forward", lambda _self, query, *_args: query)
    model, config = tiny_transformer
    launches, outputs = [], []
    model.transformer_blocks[0].img_mod.register_forward_hook(lambda _m, args, _out: launches.append(len(args[0])))

    class _Pipeline(QwenImageCFGParallelMixin):
        interrupt = False
        transformer = model
        scheduler = SimpleNamespace(set_begin_index=lambda _index: None)

        def progress_bar(self, total):
            return nullcontext(SimpleNamespace(update=lambda: None))

        def predict_noise_maybe_with_cfg(self, _do_cfg, _scale, kwargs, *_args):
            outputs.append(model(**kwargs).sample)
            kwargs.pop("modulation", None)
            torch.testing.assert_close(outputs[-1], model(**kwargs).sample)
            return outputs[-1]

        def scheduler_step_maybe_with_cfg(self, _noise, _t, latents, _do_cfg):
            return latents

    with torch.no_grad(), set_forward_context(omni_diffusion_config=config):
        _Pipeline().diffuse(
            prompt_embeds=torch.randn(2, 3, 32),
            prompt_embeds_mask=None,
            negative_prompt_embeds=None,
            negative_prompt_embeds_mask=None,
            latents=torch.randn(2, 16, 64),
            img_shapes=[[(1, 4, 4)]] * 2,
            txt_seq_lens=[3, 3],
            negative_txt_seq_lens=None,
            timesteps=torch.tensor([900.0, 500.0, 100.0]),
            do_true_cfg=False,
            guidance=None,
            true_cfg_scale=1.0,
        )

    assert launches == ([3, 2, 2, 2] if enabled else [2] * 6)
    assert not torch.equal(outputs[0], outputs[1])


def test_offloaded_blocks_compute_their_own_modulation(tiny_transformer):
    model, _config = tiny_transformer
    timesteps = torch.tensor([0.9, 0.5])
    with torch.no_grad():
        assert model.precompute_modulation(timesteps).shape == (2, 2, 12 * 32)
        clear_tensor_storage(model.transformer_blocks[0].img_mod.parameters())
        assert model.precompute_modulation(timesteps) is None


@pytest.mark.parametrize("ring_degree", [1, 2])
@pytest.mark.parametrize("lengths", [(3, 1), (1, 3), (2, 2)])
@pytest.mark.parametrize("has_masks", [True, False])
def test_cfg_batching_pads_prompts_only_if_the_padding_is_masked(monkeypatch, ring_degree, lengths, has_masks):
    pad, paddings = torch.nn.functional.pad, []
    monkeypatch.setattr(torch.nn.functional, "pad", lambda x, size: paddings.append(size[-1]) or pad(x, size))
    pipeline = QwenImagePipeline.__new__(QwenImagePipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = SimpleNamespace(parallel_config=SimpleNamespace(ring_degree=ring_degree))
    branches = [
        {
            "hidden_states": torch.zeros(1, 4, 8),
            "encoder_hidden_states": torch.ones(1, length, 8),
            "encoder_hidden_states_mask": torch.ones(1, length, dtype=torch.long) if has_masks else None,
            "txt_seq_lens": [length],
        }
        for length in lengths
    ]

    merged = pipeline.merge_cfg_branch_kwargs(*branches)

    if (ring_degree > 1 or not has_masks) and lengths[0] != lengths[1]:
        assert merged is None
    else:
        assert paddings == [2] * (2 if lengths[0] != lengths[1] else 0)
        if has_masks:
            assert merged[0]["encoder_hidden_states_mask"].sum(1).tolist() == list(lengths)
        assert merged[0]["encoder_hidden_states"].shape == (2, max(lengths), 8)


@pytest.mark.parametrize("attribute", ["zero_cond_t", "guidance_embeds"])
def test_modulation_that_needs_more_than_the_timestep_is_not_precomputed(tiny_transformer, monkeypatch, attribute):
    model, _config = tiny_transformer
    monkeypatch.setattr(model, attribute, True)
    with torch.no_grad():
        assert model.precompute_modulation(torch.tensor([0.5])) is None
