# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for MiniMax-H3 zero-sync timestep caching, empty audio skip,
CPU noise overlap/cancellation, and TokenRefiner NPU attention guards."""

from __future__ import annotations

import contextlib
import sys
import threading
import time
import types
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.cancellation import RequestCancellationRegistry, request_cancellation_scope
from vllm_omni.diffusion.data import DiffusionRequestAbortedError, OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3i
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import MiniMaxH3DenoiseBranch
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
    MINIMAX_H3_LASER_INPUT_SCALE,
    MiniMaxH3Attention,
    MiniMaxH3DiTArchConfig,
)
from vllm_omni.diffusion.models.minimax_h3.packed_sequence import minimax_h3_packed_sequence_ref2va_blocks
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _make_branch(
    *,
    ref_blocks: list[dict[str, Any]] | None = None,
    audio_t: int = 0,
    text_len: int = 12,
    latent_h: int = 8,
    latent_w: int = 8,
) -> MiniMaxH3DenoiseBranch:
    blocks = ref_blocks or []
    used = text_len + latent_h * latent_w // 4 + sum(b["latent_h"] * b["latent_w"] // 4 for b in blocks) + audio_t
    seq_len = ((used + 15) // 16) * 16 + 16
    packed = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=text_len,
        latent_t=1,
        latent_h=latent_h,
        latent_w=latent_w,
        audio_t=audio_t,
        ref_blocks=blocks,
        seq_len=seq_len,
    )
    return MiniMaxH3DenoiseBranch(
        packed=packed,
        text_embeddings=torch.zeros(text_len, 8, dtype=torch.bfloat16),
        token_tags=packed["token_tags"].clone(),
        device=torch.device("cpu"),
    )


def _reference_unique(branch: MiniMaxH3DenoiseBranch, **scalars: Any) -> tuple[torch.Tensor, torch.Tensor]:
    timesteps = torch.empty(branch.seq_len, dtype=torch.float32, device=branch.device)
    branch.fill_timesteps(timesteps, **scalars)
    return torch.unique(timesteps, sorted=True, return_inverse=True)


def _make_t2i_pipe() -> h3i.MiniMaxH3ImagePipeline:
    pipe = h3i.MiniMaxH3ImagePipeline.__new__(h3i.MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipe)
    pipe.num_steps = 1
    pipe.pdd_sigmas = (1.0, 0.0)
    pipe.supported_tasks = {"t2i", "edit"}
    pipe.min_generation_area = 32 * 32
    pipe.device = torch.device("cpu")
    pipe.od_config = OmniDiffusionConfig()
    pipe._resident_dit_layers_on_device = contextlib.nullcontext
    return pipe


def _make_t2i_request(request_id: str, seed: int = 12345) -> DiffusionRequestBatch:
    return DiffusionRequestBatch(
        requests=[
            OmniDiffusionRequest(
                prompt="a lighthouse at dawn",
                sampling_params=OmniDiffusionSamplingParams(
                    width=64,
                    height=64,
                    num_inference_steps=1,
                    seed=seed,
                    generator_device="cpu",
                    output_type="latent",
                ),
                request_id=request_id,
            )
        ]
    )


def test_t2i_unique_timesteps_and_cached_inverse_match_torch_unique() -> None:
    branch = _make_branch(ref_blocks=[], audio_t=0)
    video_rows = torch.randn(branch.img_pos.numel(), 96)
    audio_rows = torch.empty((0, 32), dtype=torch.float32)

    inv_tensors = []
    for t_video in (0.0, 0.0324763, 0.25, 0.7679911, 0.999, 1.0):
        scalars = {
            "t_video": t_video,
            "t_audio": t_video,
            "imgvid_cond_timestep": 0.999,
            "audio_ref_cond_timestep": 1.0,
        }
        exp_u, exp_inv = _reference_unique(branch, **scalars)
        kwargs = branch.forward_kwargs(video_rows=video_rows, audio_rows=audio_rows, **scalars)
        assert torch.equal(kwargs["unique_timesteps"], exp_u)
        assert torch.equal(kwargs["inverse_indices"], exp_inv)
        assert getattr(kwargs["unique_timesteps"], "_h3_host_key") == repr(exp_u.tolist())
        assert kwargs["audio_x"] is branch.audio_x_base
        inv_tensors.append(kwargs["inverse_indices"])

    assert all(inv is inv_tensors[0] for inv in inv_tensors)
    again_u, again_inv = branch.unique_step_timesteps(
        t_video=0.25, t_audio=0.25, imgvid_cond_timestep=0.999, audio_ref_cond_timestep=1.0
    )
    assert again_u is branch._unique_timesteps_cache[(0.25,)]
    assert again_inv is inv_tensors[0]


@pytest.mark.parametrize(
    ("t_video", "cond", "expected_len"),
    [
        (0.25, 0.999, 2),
        (0.999, 0.999, 1),
        (1.0, 0.999, 2),
    ],
)
def test_image_edit_unique_timesteps_match_torch_unique(t_video: float, cond: float, expected_len: int) -> None:
    branch = _make_branch(ref_blocks=[{"kind": "image", "latent_h": 4, "latent_w": 6}], audio_t=0)
    scalars = {
        "t_video": t_video,
        "t_audio": t_video,
        "imgvid_cond_timestep": cond,
        "audio_ref_cond_timestep": 1.0,
    }
    exp_u, exp_inv = _reference_unique(branch, **scalars)
    assert exp_u.numel() == expected_len

    u1, inv1 = branch.unique_step_timesteps(**scalars)
    u2, inv2 = branch.unique_step_timesteps(
        t_video=(t_video + 0.01 if t_video < cond - 0.02 else t_video),
        t_audio=t_video,
        imgvid_cond_timestep=cond,
        audio_ref_cond_timestep=1.0,
    )
    assert torch.equal(u1, exp_u)
    assert torch.equal(inv1, exp_inv)
    assert inv2 is inv1


def test_audio_and_video_target_timesteps_preserve_native_paths() -> None:
    audio_branch = _make_branch(ref_blocks=[], audio_t=6)
    video_rows = torch.randn(audio_branch.img_pos.numel(), 96)
    audio_rows = torch.randn(audio_branch.audio_pos.numel(), 32)
    scalars = {
        "t_video": 0.25,
        "t_audio": 0.5,
        "imgvid_cond_timestep": 0.999,
        "audio_ref_cond_timestep": 1.0,
    }
    exp_u, exp_inv = _reference_unique(audio_branch, **scalars)
    kwargs = audio_branch.forward_kwargs(video_rows=video_rows, audio_rows=audio_rows, **scalars)
    assert kwargs["audio_x"] is not audio_branch.audio_x_base
    assert torch.equal(kwargs["audio_x"][0, audio_branch.audio_pos_dev], audio_rows)
    assert torch.equal(kwargs["unique_timesteps"], exp_u)
    assert torch.equal(kwargs["inverse_indices"], exp_inv)

    t2i_branch = _make_branch(ref_blocks=[], audio_t=0)
    n_targets = int(t2i_branch.update_mask.sum())
    per_row_ts = torch.linspace(0.1, 0.8, n_targets, dtype=torch.float32)
    exp_u_var, exp_inv_var = _reference_unique(
        t2i_branch,
        t_video=0.25,
        t_audio=0.25,
        imgvid_cond_timestep=0.999,
        audio_ref_cond_timestep=1.0,
        video_target_timesteps=per_row_ts,
    )
    kwargs_var = t2i_branch.forward_kwargs(
        video_rows=torch.randn(t2i_branch.img_pos.numel(), 96),
        audio_rows=torch.empty((0, 32), dtype=torch.float32),
        t_video=0.25,
        t_audio=0.25,
        imgvid_cond_timestep=0.999,
        audio_ref_cond_timestep=1.0,
        video_target_timesteps=per_row_ts,
    )
    assert torch.equal(kwargs_var["unique_timesteps"], exp_u_var)
    assert torch.equal(kwargs_var["inverse_indices"], exp_inv_var)


def test_t2i_cpu_noise_overlap_is_bit_exact_and_concurrent() -> None:
    noise_started = threading.Event()
    encode_entered = threading.Event()
    overlapped = False
    captured_noise: list[torch.Tensor] = []

    pipe = _make_t2i_pipe()
    orig_noise_rows = h3i.MiniMaxH3ImagePipeline._noise_rows

    def slow_noise_rows(generator: torch.Generator, lh: int, lw: int) -> torch.Tensor:
        noise_started.set()
        encode_entered.wait(timeout=2.0)
        return orig_noise_rows(generator, lh, lw)

    def encode_text(prompt: str, references: list[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal overlapped
        encode_entered.set()
        overlapped = noise_started.wait(timeout=2.0)
        time.sleep(0.01)
        return torch.zeros((4, 8), dtype=torch.bfloat16), torch.ones(4, dtype=torch.long)

    def denoise(*, target_noise: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        captured_noise.append(target_noise.clone())
        return target_noise

    pipe._noise_rows = staticmethod(slow_noise_rows)
    pipe._encode_text = encode_text
    pipe._denoise = denoise

    out = pipe.forward(_make_t2i_request("overlap-test", seed=12345))
    assert overlapped, "CPU noise generation did not overlap with _encode_text"

    serial_gen = torch.Generator(device="cpu").manual_seed(12345)
    expected_noise = orig_noise_rows(serial_gen, 64 // 16, 64 // 16)
    assert torch.equal(captured_noise[0], expected_noise)
    assert out.output is not None


def test_t2i_cpu_noise_cancellation_while_worker_occupied(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_omni_platform, "synchronize", lambda: None)
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    noise_called = threading.Event()
    submitted_futures: list[Any] = []

    def occupy_worker() -> torch.Tensor:
        blocker_started.set()
        release_blocker.wait(timeout=5.0)
        return torch.empty(0)

    pool = h3i._cpu_noise_pool()
    blocker_future = pool.submit(occupy_worker)
    assert blocker_started.wait(timeout=2.0)

    class _TrackingPool:
        def submit(self, fn: Any, *args: Any) -> Any:
            fut = pool.submit(fn, *args)
            submitted_futures.append(fut)
            return fut

    monkeypatch.setattr(h3i, "_cpu_noise_pool", lambda: _TrackingPool())

    registry = RequestCancellationRegistry()
    signal = registry.create("cancel-occupied")
    pipe = _make_t2i_pipe()

    def unexpected_noise_rows(generator: torch.Generator, lh: int, lw: int) -> torch.Tensor:
        noise_called.set()
        return torch.empty(0)

    def encode_text(prompt: str, references: list[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        registry.cancel(["cancel-occupied"])
        return torch.zeros((4, 8), dtype=torch.bfloat16), torch.ones(4, dtype=torch.long)

    pipe._noise_rows = staticmethod(unexpected_noise_rows)
    pipe._encode_text = encode_text
    pipe._denoise = Mock(side_effect=AssertionError("_denoise must not run after cancellation"))

    try:
        with request_cancellation_scope([signal]), pytest.raises(DiffusionRequestAbortedError):
            pipe.forward(_make_t2i_request("cancel-occupied"))
        assert len(submitted_futures) == 1
        assert submitted_futures[0].cancelled()
        assert not release_blocker.is_set()
    finally:
        release_blocker.set()
        blocker_future.result(timeout=5.0)
        registry.close()

    assert not noise_called.is_set()


def test_token_refiner_keeps_strided_v_on_non_npu_and_guards_npu_varlen(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.attention import layer as layer_mod
    from vllm_omni.diffusion.attention.parallel.base import NoParallelAttention
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks_mod

    last_qkv_out: list[torch.Tensor] = []

    class _LocalQKV(torch.nn.Module):
        def __init__(self, *, hidden_size: int, head_size: int, total_num_heads: int, total_num_kv_heads: int, **_kw):
            super().__init__()
            self.num_heads = total_num_heads
            self.num_kv_heads = total_num_kv_heads
            out_dim = (total_num_heads + 2 * total_num_kv_heads) * head_size
            self.linear = torch.nn.Linear(hidden_size, out_dim, bias=False, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            out = self.linear(x)
            last_qkv_out.append(out)
            return out, None

    monkeypatch.setattr(blocks_mod, "QKVParallelLinear", _LocalQKV)
    monkeypatch.setattr(blocks_mod, "RowParallelLinear", lambda *a, **k: torch.nn.Identity())
    monkeypatch.setattr(layer_mod, "build_parallel_attention_strategy", lambda **k: NoParallelAttention())
    monkeypatch.setattr(
        blocks_mod,
        "build_attention",
        lambda **k: SimpleNamespace(
            attn_backend=Mock(
                supports_packed_mask_free=lambda: True,
                supports_prefix_kv_slicing=True,
                get_name=lambda: "FLASH_ATTN",
            ),
            add_schedule_candidate_check=lambda *a, **k: None,
            use_ring=False,
        ),
    )

    arch = MiniMaxH3DiTArchConfig(
        num_layers=1,
        token_refiner_num_layers=1,
        hidden_size=64,
        num_attention_heads=2,
        attention_head_dim=32,
        ffn_hidden_size=128,
        rope_inv_freq_len=4,
    )
    refiner_attn = MiniMaxH3Attention(
        arch,
        quant_config=None,
        prefix="token_refiner.blocks.0.attn",
        role="minimax_h3.token_refiner",
        skip_sequence_parallel=True,
    )
    dit_attn = MiniMaxH3Attention(
        arch,
        quant_config=None,
        prefix="blocks.0.attn",
        role="self",
    )
    assert refiner_attn.is_token_refiner is True
    assert dit_attn.is_token_refiner is False

    x = torch.randn(10, arch.hidden_size, dtype=torch.bfloat16)
    q, k, v, _, _ = refiner_attn._project_qkv(x, rope_table=None)
    assert not v.is_contiguous()
    assert v.untyped_storage().data_ptr() == last_qkv_out[-1].untyped_storage().data_ptr()

    captured_extras: dict[str, dict[str, Any]] = {}
    captured_v: dict[str, torch.Tensor] = {}
    for name, mod in (("refiner", refiner_attn), ("dit", dit_attn)):

        def _fake_attn(q_in, k_in, v_in, metadata, _name=name):
            captured_extras[_name] = dict(metadata.extra)
            captured_v[_name] = v_in
            return torch.zeros_like(q_in)

        monkeypatch.setattr(mod, "attention", _fake_attn)
        mod.attention.attn_backend = Mock(
            supports_packed_mask_free=lambda: True,
            supports_prefix_kv_slicing=True,
            get_name=lambda: "FLASH_ATTN",
        )
        mod.attention.effective_attention = lambda _m=mod: (None, _m.attention.attn_backend)
        mod.attention.use_ring = False
        mod._run_packed_attention(
            q,
            k,
            v,
            cu_seqlens=torch.tensor([0, 10, 10], dtype=torch.int32),
            max_seqlen=10,
            packed_total=10,
        )

    assert not captured_v["refiner"].is_contiguous()
    assert captured_v["refiner"].untyped_storage().data_ptr() == v.untyped_storage().data_ptr()
    assert captured_extras["refiner"].get("npu_disable_laser") is True
    assert "laser_input_scale" not in captured_extras["refiner"]
    assert captured_extras["dit"].get("laser_input_scale") == MINIMAX_H3_LASER_INPUT_SCALE
    assert "npu_disable_laser" not in captured_extras["dit"]

    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    impl = FlashAttentionImpl(num_heads=2, head_size=32, softmax_scale=32**-0.5, causal=False, qkv_layout="BSND")
    varlen_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def _fake_varlen(q_tnd, k_tnd, v_tnd, cu_q, cu_k, softmax_scale):
        varlen_inputs.append((q_tnd, k_tnd, v_tnd))
        return torch.zeros_like(q_tnd)

    monkeypatch.setitem(
        sys.modules,
        "mindiesd",
        types.SimpleNamespace(attention_forward=Mock(), attention_forward_varlen=_fake_varlen),
    )
    impl._forward_prefix_kv_slice_npu = Mock(side_effect=AssertionError("LaserAttention must be skipped"))
    meta = AttentionMetadata(
        extra={
            "npu_attn_varlen": True,
            "npu_disable_laser": True,
            "cu_seqlens_q": torch.tensor([0, 10, 10], dtype=torch.int32),
            "cu_seqlens_k": torch.tensor([0, 10, 10], dtype=torch.int32),
            "max_seqlen_q": 10,
            "max_seqlen_k": 10,
        }
    )
    out = impl.forward_fa_npu(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), meta)
    assert out.shape == (1, 10, 2, 32)
    assert len(varlen_inputs) == 1
    assert all(t.is_contiguous() for t in varlen_inputs[0])
    impl._forward_prefix_kv_slice_npu.assert_not_called()
