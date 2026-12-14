# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.minimax_h3.vae_compile import install_compiled_rope_output_guard

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _checkpoint_decoder(compiled):
    """Model the checkpoint's shared helper and module-level compile cache."""
    namespace = {"nn": nn, "_COMPILED_APPLY_ROTARY_POS_EMB": compiled, "disabled": False}
    exec(
        "def _get_apply_rotary_pos_emb_impl():\n"
        "    if disabled or _COMPILED_APPLY_ROTARY_POS_EMB is None:\n"
        "        return lambda value, rope: value\n"
        "    return _COMPILED_APPLY_ROTARY_POS_EMB\n"
        "def apply_rotary_pos_emb(value, rope):\n"
        "    return _get_apply_rotary_pos_emb_impl()(value, rope)\n"
        "class Attention(nn.Module):\n"
        "    def forward(self, query, key, rope=None):\n"
        "        query = apply_rotary_pos_emb(query, rope)\n"
        "        key = apply_rotary_pos_emb(key, rope)\n"
        "        return query, key\n",
        namespace,
    )
    decoder, block = nn.Module(), nn.Module()
    block.attn = namespace["Attention"]()
    decoder.transformer_blocks = nn.ModuleList([block])
    return decoder, namespace


@pytest.mark.cpu
def test_compiled_outputs_survive_the_next_call():
    buffer = torch.empty(4)

    def compiled(value, rope):
        return buffer.copy_(value)

    decoder, _ = _checkpoint_decoder(compiled)
    query, key = torch.arange(4.0), torch.arange(4.0) + 10
    unguarded_q, _ = decoder.transformer_blocks[0].attn(query, key)
    assert torch.equal(unguarded_q, key)

    install_compiled_rope_output_guard(decoder)
    actual_q, actual_k = decoder.transformer_blocks[0].attn(query, key)
    compiled(key + 20, None)
    assert torch.equal(actual_q, query)
    assert torch.equal(actual_k, key)
    assert actual_q.data_ptr() != actual_k.data_ptr()


@pytest.mark.cpu
@pytest.mark.parametrize("mode", ["eager", "disabled", "fallback"])
def test_eager_and_fallback_outputs_preserve_identity(mode):
    decoder, namespace = _checkpoint_decoder(lambda value, rope: value)
    if mode == "eager":
        namespace["_COMPILED_APPLY_ROTARY_POS_EMB"] = None
    elif mode == "disabled":
        namespace["disabled"] = True
    else:
        exec(
            "def apply_rotary_pos_emb(value, rope):\n"
            "    global _COMPILED_APPLY_ROTARY_POS_EMB\n"
            "    _COMPILED_APPLY_ROTARY_POS_EMB = None\n"
            "    return value\n",
            namespace,
        )
    install_compiled_rope_output_guard(decoder)
    query, key = torch.randn(4), torch.randn(4)
    actual_q, actual_k = decoder.transformer_blocks[0].attn(query, key)
    assert actual_q is query
    assert actual_k is key


@pytest.mark.cpu
def test_guard_is_idempotent_and_unknown_contract_is_untouched():
    decoder, namespace = _checkpoint_decoder(None)
    install_compiled_rope_output_guard(decoder)
    guarded = namespace["apply_rotary_pos_emb"]
    install_compiled_rope_output_guard(decoder)
    assert namespace["apply_rotary_pos_emb"] is guarded

    unknown, namespace = _checkpoint_decoder(None)
    original = namespace["apply_rotary_pos_emb"]
    del namespace["_COMPILED_APPLY_ROTARY_POS_EMB"]
    install_compiled_rope_output_guard(unknown)
    assert namespace["apply_rotary_pos_emb"] is original
    install_compiled_rope_output_guard(nn.Module())


@pytest.mark.cpu
def test_nvfp4_replacement_decoder_installs_rope_guard_without_fused_ops(monkeypatch, tmp_path):
    """Verify NVFP4 replacement decoders install the RoPE guard while skipping fused optimizations."""
    from tests.diffusion.models.minimax_h3.test_fasth3_vae_nvfp4 import _checkpoint, _host
    from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module
    from vllm_omni.diffusion.models.minimax_h3 import vae_nvfp4

    buffer = torch.empty(4)

    def compiled(value, rope):
        """Overwrite a shared buffer on each call to model CUDA Graph output reuse."""
        return buffer.copy_(value)

    checkpoint_decoder, _ = _checkpoint_decoder(compiled)
    host_model = _host()
    attention = checkpoint_decoder.transformer_blocks[0].attn
    attention.dim_head = 64
    attention.to_qkv = nn.Linear(128, 384)
    attention.to_out = nn.Linear(128, 128)
    host_model.decoder.transformer_blocks[0].attn = attention
    original_decoder = host_model.decoder
    checkpoint_path = _checkpoint(tmp_path, host_model)

    query, key = torch.arange(4.0), torch.arange(4.0) + 10
    unguarded_q, _ = original_decoder.transformer_blocks[0].attn(query, key)
    assert torch.equal(unguarded_q, key)

    class Remote(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = host_model

    guarded_decoders = []
    optimize_calls = []

    def spy_guard(decoder):
        """Record the guarded decoder before running the real guard installer."""
        guarded_decoders.append(decoder)
        install_compiled_rope_output_guard(decoder)

    monkeypatch.setattr(vae_module, "_load_component_config", lambda _: {})
    monkeypatch.setattr(vae_module, "_check_trust_remote_code", lambda *args, **kwargs: None)
    monkeypatch.setattr(vae_module, "_load_remote_component", lambda *args, **kwargs: Remote())
    monkeypatch.setattr(vae_nvfp4, "resolve_video_decoder_checkpoint", lambda source, device: Path(source))
    monkeypatch.setattr(vae_module, "install_compiled_rope_output_guard", spy_guard)
    monkeypatch.setattr(vae_module, "install_h3_vae_optimizations", lambda *args, **kwargs: optimize_calls.append(args))
    monkeypatch.setattr(vae_module, "install_temporal_stream_patches", lambda *args, **kwargs: None)
    monkeypatch.setattr(vae_module.MiniMaxH3VideoVAE, "_build_residency_stagers", lambda *args, **kwargs: None)
    monkeypatch.setattr(vae_module.MiniMaxH3VideoVAE, "_tile_gather_reuse_enabled", lambda self: False)

    vae = vae_module.MiniMaxH3VideoVAE(
        "unused",
        device=torch.device("cuda"),
        load_device=torch.device("cpu"),
        decoder_source=str(checkpoint_path),
    )

    assert isinstance(vae.model.decoder, vae_nvfp4.FastH3NVFP4Decoder)
    assert vae.model.decoder is not original_decoder
    assert guarded_decoders == [vae.model.decoder]
    assert optimize_calls == []

    actual_q, actual_k = vae.model.decoder.transformer_blocks[0].attn(query, key)
    compiled(key + 20, None)
    assert torch.equal(actual_q, query)
    assert torch.equal(actual_k, key)
    assert actual_q.data_ptr() != actual_k.data_ptr()


@pytest.mark.cpu
@pytest.mark.parametrize("lightvae_decoder_path", [None, "unused-lite"])
def test_npu_litevae_exclusion_skips_rope_guard_and_fused_ops(monkeypatch, lightvae_decoder_path):
    """Verify NPU LiteVAE skips both the RoPE guard and fused optimizations while native NPU keeps both."""
    from vllm_omni.diffusion.models.minimax_h3 import lightvae
    from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module

    class Remote(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.decoder = nn.Module()

    guard_calls = []
    optimize_calls = []
    device = Mock(spec=torch.device, type="npu")

    monkeypatch.setattr(vae_module, "_load_component_config", lambda _: {})
    monkeypatch.setattr(vae_module, "_check_trust_remote_code", lambda *args, **kwargs: None)
    monkeypatch.setattr(vae_module, "_load_remote_component", lambda *args, **kwargs: Remote())
    monkeypatch.setattr(vae_module, "install_compiled_rope_output_guard", guard_calls.append)
    monkeypatch.setattr(
        vae_module,
        "install_h3_vae_optimizations",
        lambda decoder, **kwargs: optimize_calls.append(decoder),
    )
    monkeypatch.setattr(vae_module, "install_temporal_stream_patches", lambda *args, **kwargs: None)
    monkeypatch.setattr(vae_module.MiniMaxH3VideoVAE, "_build_residency_stagers", lambda *args, **kwargs: None)
    monkeypatch.setattr(vae_module.MiniMaxH3VideoVAE, "_tile_gather_reuse_enabled", lambda self: False)
    if lightvae_decoder_path is not None:
        monkeypatch.setattr(
            lightvae,
            "read_h3_lite_decoder_checkpoint",
            lambda _: SimpleNamespace(kept_layers=[0]),
        )
        monkeypatch.setattr(lightvae, "install_h3_lite_decoder", lambda *args, **kwargs: None)

    vae = vae_module.MiniMaxH3VideoVAE(
        "unused",
        device=device,
        load_device=torch.device("cpu"),
        lightvae_decoder_path=lightvae_decoder_path,
    )

    if lightvae_decoder_path is None:
        assert guard_calls == [vae.model.decoder]
        assert optimize_calls == [vae.model.decoder]
    else:
        assert guard_calls == []
        assert optimize_calls == []


def _rope(value, rope):
    cos, sin = rope
    rotated, passed = value[..., : cos.shape[-1]], value[..., cos.shape[-1] :]
    first, second = rotated.chunk(2, dim=-1)
    rotated = rotated * cos + torch.cat((-second, first), dim=-1) * sin
    return torch.cat((rotated, passed), dim=-1)


def _assert_unguarded_rope_overwrites(compiled, query, key, rope):
    """Require the real overwrite hazard after allowing CUDA Graph warmup.

    PyTorch may report invalidated storage or expose overwritten values.
    Unrelated runtime errors propagate; a compiler that skips CUDA Graphs
    must not turn this regression into a vacuous pass.
    """
    decoder, _ = _checkpoint_decoder(compiled)
    attention = decoder.transformer_blocks[0].attn
    expected_q = _rope(query, rope)
    for _ in range(4):
        try:
            actual_q, _ = attention(query, key, rope)
            torch.testing.assert_close(actual_q, expected_q, atol=4e-3, rtol=2e-3)
        except RuntimeError as error:
            if "overwritten by a subsequent run" not in str(error):
                raise
            return
        except AssertionError:
            return
    pytest.fail("Unguarded RoPE did not overwrite Q; this run does not exercise the CUDA Graph regression")


@hardware_test(res={"cuda": ["L4", "H100", "B200"]}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph regression requires CUDA")
def test_reduce_overhead_rope_outputs_survive_qk_and_later_calls():
    compiled = torch.compile(_rope, mode="reduce-overhead", fullgraph=True)
    decoder, _ = _checkpoint_decoder(compiled)
    install_compiled_rope_output_guard(decoder)
    attention = decoder.transformer_blocks[0].attn
    torch.manual_seed(3100)
    query = torch.randn(1, 195, 32, 64, device="cuda", dtype=torch.float16)
    key = torch.randn_like(query)
    cos = torch.randn(1, 195, 1, 48, device="cuda", dtype=torch.float16)
    rope = cos, torch.randn_like(cos)
    retained = []
    with torch.inference_mode():
        _assert_unguarded_rope_overwrites(compiled, query, key, rope)
        for scale in (1.0, 0.99, 1.01, 0.98):
            current_q, current_k = query * scale, key * scale
            actual_q, actual_k = attention(current_q, current_k, rope)
            retained.append((actual_q, actual_k, _rope(current_q, rope), _rope(current_k, rope)))
        for actual_q, actual_k, expected_q, expected_k in retained:
            torch.testing.assert_close(actual_q, expected_q, atol=4e-3, rtol=2e-3)
            torch.testing.assert_close(actual_k, expected_k, atol=4e-3, rtol=2e-3)
            assert actual_q.data_ptr() != actual_k.data_ptr()
