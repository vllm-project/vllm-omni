# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for RightNowAI/duplex-v0 streaming encoder and turn controller."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from vllm_omni.model_executor.models.duplex_v0 import (
    DUPLEX_V0_REPO_ID,
    DUPLEX_V0_REVISION,
    ENCODER_OUT_DIM,
    FRAME_PCM16_BYTES,
    FRAME_SAMPLES,
    TURN_LABELS,
    AudioEncoderConfig,
    DuplexV0AudioEncoder,
    DuplexV0ControllerBackend,
    DuplexV0ControllerProvider,
    DuplexV0ControllerUnavailableError,
    DuplexV0TurnController,
    TurnAction,
    TurnControllerConfig,
    load_audio_encoder,
    load_turn_controller,
    pcm16_frame_to_float32,
    read_duplex_v0_checkpoint,
    resolve_duplex_v0_artifacts,
)
from vllm_omni.model_executor.models.duplex_v0.checkpoint import (
    DEFAULT_CONTROLLER_CONFIG_RELPATH,
    DEFAULT_CONTROLLER_WEIGHTS_RELPATH,
    DEFAULT_ENCODER_CONFIG_RELPATH,
    DEFAULT_ENCODER_WEIGHTS_RELPATH,
)
from vllm_omni.model_executor.models.duplex_v0.streaming import (
    MEL_N_FFT,
    MEL_N_MELS,
    CausalTransformer,
    _disable_autocast,
    _rope,
    _use_device_float64,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_tiny_models(seed: int = 0) -> tuple[DuplexV0AudioEncoder, DuplexV0TurnController]:
    """Build deterministic small encoder and controller instances for CPU unit tests."""
    torch.manual_seed(seed)
    fb = torch.rand(MEL_N_MELS, MEL_N_FFT // 2 + 1) * 0.01
    encoder = DuplexV0AudioEncoder(dim=64, layers=2, heads=4, window=20, out_dim=32, fb=fb).eval()
    controller = DuplexV0TurnController(feat_dim=32, dim=64, layers=2, heads=4, window=12).eval()
    return encoder, controller


def _write_safetensors_pair(
    directory: Path,
    encoder: DuplexV0AudioEncoder,
    controller: DuplexV0TurnController,
    *,
    write_repo_config: bool = True,
) -> tuple[Path, Path]:
    """Save encoder and controller weights/configs under ``directory/checkpoints``."""
    ckpt_dir = directory / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    enc_w = ckpt_dir / "encoder.safetensors"
    enc_c = ckpt_dir / "encoder.json"
    ctl_w = ckpt_dir / "controller.safetensors"
    ctl_c = ckpt_dir / "controller.json"

    save_file(encoder.state_dict(), str(enc_w))
    enc_c.write_text(json.dumps({"cfg": encoder.cfg}), encoding="utf-8")
    save_file(controller.state_dict(), str(ctl_w))
    ctl_c.write_text(json.dumps({"cfg": controller.cfg}), encoding="utf-8")

    if write_repo_config:
        repo_cfg = {
            "name": "RightNow Duplex",
            "version": "v0",
            "checkpoints": {
                "encoder": {
                    "weights": DEFAULT_ENCODER_WEIGHTS_RELPATH,
                    "config": DEFAULT_ENCODER_CONFIG_RELPATH,
                },
                "controller": {
                    "weights": DEFAULT_CONTROLLER_WEIGHTS_RELPATH,
                    "config": DEFAULT_CONTROLLER_CONFIG_RELPATH,
                },
            },
        }
        (directory / "config.json").write_text(json.dumps(repo_cfg), encoding="utf-8")
    return enc_w, ctl_w


def _write_pt_pair(
    directory: Path,
    encoder: DuplexV0AudioEncoder,
    controller: DuplexV0TurnController,
) -> tuple[Path, Path]:
    """Save encoder and controller ``.pt`` checkpoints with embedded configs."""
    directory.mkdir(parents=True, exist_ok=True)
    enc_path = directory / "encoder.pt"
    ctl_path = directory / "controller.pt"
    torch.save({"cfg": encoder.cfg, "model": encoder.state_dict()}, enc_path)
    torch.save({"cfg": controller.cfg, "model": controller.state_dict()}, ctl_path)
    return enc_path, ctl_path


@torch.no_grad()
def test_causal_transformer_streaming_matches_offline_and_caches_steady_mask():
    """Verify streaming Transformer output matches offline output, keeps fixed KV shapes, and caches steady masks."""
    torch.manual_seed(0)
    tf = CausalTransformer(dim=64, layers=3, heads=4, window=16).eval()
    x = torch.randn(2, 61, 64)

    state = tf.init_state()
    parts: list[torch.Tensor] = []
    for start in range(0, 61, 2):
        chunk = x[:, start : start + 2]
        out, state = tf.step(chunk, state)
        parts.append(out)
        for layer_cache in state.cache:
            assert layer_cache is not None
            assert layer_cache[0].shape == (2, 4, 15, 16)
            assert layer_cache[1].shape == (2, 4, 15, 16)

    streamed = torch.cat(parts, dim=1)
    offline = tf(x)
    assert (streamed - offline).abs().max().item() < 1e-4
    assert state.pos == 61

    m1 = tf._step_mask(2, seen=15, device=x.device)
    m2 = tf._step_mask(2, seen=100, device=x.device)
    assert m1 is m2


@torch.no_grad()
def test_audio_encoder_streaming_matches_offline():
    """Verify frame-by-frame audio encoder streaming matches offline full-clip encoding."""
    encoder, _ = _make_tiny_models(seed=1)
    num_frames = 40
    wav = torch.randn(2, num_frames * FRAME_SAMPLES) * 0.1

    state = encoder.init_state(batch=2, device=wav.device)
    parts: list[torch.Tensor] = []
    for idx in range(num_frames):
        frame = wav[:, idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES]
        out, state = encoder.step(frame, state)
        assert out.shape == (2, 2, 32)
        parts.append(out)

    streamed = torch.cat(parts, dim=1)
    offline = encoder(wav)
    assert (streamed - offline).abs().max().item() < 1e-4


@torch.no_grad()
def test_turn_controller_streaming_matches_offline():
    """Verify frame-by-frame turn controller streaming matches offline forward."""
    _, controller = _make_tiny_models(seed=2)
    caller = torch.randn(1, 60, 32)
    own = torch.randn(1, 60, 32)

    state = controller.init_state()
    parts: list[torch.Tensor] = []
    for start in range(0, 60, 2):
        out, state = controller.step(caller[:, start : start + 2], own[:, start : start + 2], state)
        assert out.shape == (1, 1, len(TURN_LABELS))
        parts.append(out)

    streamed = torch.cat(parts, dim=1)
    offline = controller(caller, own)
    assert (streamed - offline).abs().max().item() < 1e-4


def test_default_checkpoint_tensor_counts_and_keys():
    """Verify default architectures match RightNowAI/duplex-v0 published tensor counts and keys."""
    with torch.device("meta"):
        encoder = DuplexV0AudioEncoder()
        controller = DuplexV0TurnController()

    enc_tensors = sum(t.numel() for t in encoder.state_dict().values())
    ctl_tensors = sum(t.numel() for t in controller.state_dict().values())
    assert enc_tensors == 38_775_056
    assert ctl_tensors == 88_992_772
    assert encoder.cfg["out_dim"] == ENCODER_OUT_DIM
    assert controller.cfg["feat_dim"] == ENCODER_OUT_DIM
    assert {"mel.window", "mel.fb", "inp.weight", "ln.weight", "head.weight"} <= set(encoder.state_dict())
    assert {"in_caller.weight", "in_self.weight", "ln.weight", "head.weight"} <= set(controller.state_dict())


def test_checkpoint_loading_safetensors_and_pt(tmp_path: Path):
    """Verify loading both safetensors+JSON and .pt checkpoints yields identical predictions."""
    encoder, controller = _make_tiny_models(seed=3)
    enc_st, ctl_st = _write_safetensors_pair(tmp_path / "st", encoder, controller)
    enc_pt, ctl_pt = _write_pt_pair(tmp_path / "pt", encoder, controller)

    loaded_enc_st = load_audio_encoder(enc_st, device="cpu")
    loaded_ctl_st = load_turn_controller(ctl_st, device="cpu")
    loaded_enc_pt = load_audio_encoder(enc_pt, device="cpu")
    loaded_ctl_pt = load_turn_controller(ctl_pt, device="cpu")

    rng = np.random.default_rng(7)
    caller = rng.standard_normal(FRAME_SAMPLES).astype(np.float32) * 0.1
    own = rng.standard_normal(FRAME_SAMPLES).astype(np.float32) * 0.1

    ref_backend = DuplexV0ControllerBackend(encoder, controller, device="cpu")
    st_backend = DuplexV0ControllerBackend(loaded_enc_st, loaded_ctl_st, device="cpu")
    pt_backend = DuplexV0ControllerBackend(loaded_enc_pt, loaded_ctl_pt, device="cpu")

    ref_pred = ref_backend.step(ref_backend.new_session(), caller, own)
    st_pred = st_backend.step(st_backend.new_session(), caller, own)
    pt_pred = pt_backend.step(pt_backend.new_session(), caller, own)

    assert st_pred.action == ref_pred.action
    assert pt_pred.action == ref_pred.action
    assert np.allclose(st_pred.probabilities, ref_pred.probabilities, atol=1e-6)
    assert np.allclose(pt_pred.probabilities, ref_pred.probabilities, atol=1e-6)


def test_backend_session_isolation_reset_and_pcm16():
    """Verify independent session state, reset replay determinism, and PCM16 equivalence."""
    encoder, controller = _make_tiny_models(seed=4)
    backend = DuplexV0ControllerBackend(encoder, controller, device="cpu", warmup_steps=2)

    rng = np.random.default_rng(42)
    frames_a = [
        (
            rng.standard_normal(FRAME_SAMPLES).astype(np.float32) * 0.1,
            rng.standard_normal(FRAME_SAMPLES).astype(np.float32) * 0.1,
        )
        for _ in range(5)
    ]
    frames_b = [
        (
            rng.standard_normal(FRAME_SAMPLES).astype(np.float32) * 0.2,
            rng.standard_normal(FRAME_SAMPLES).astype(np.float32) * 0.2,
        )
        for _ in range(5)
    ]

    sess_a = backend.new_session()
    sess_b = backend.new_session()
    sess_a_solo = backend.new_session()

    preds_a: list[tuple[float, ...]] = []
    preds_a_solo: list[tuple[float, ...]] = []
    for (ca, oa), (cb, ob) in zip(frames_a, frames_b):
        pa = backend.step(sess_a, ca, oa)
        _ = backend.step(sess_b, cb, ob)
        pa_solo = backend.step(sess_a_solo, ca, oa)
        assert abs(sum(pa.probabilities) - 1.0) < 1e-5
        assert pa.label == TURN_LABELS[int(pa.action)]
        assert pa.prob(pa.action) == pytest.approx(pa.as_dict()[pa.label])
        preds_a.append(pa.probabilities)
        preds_a_solo.append(pa_solo.probabilities)

    assert sess_a.frames_processed == 5
    assert np.allclose(preds_a, preds_a_solo, atol=1e-6)
    assert sess_a == sess_a
    assert sess_a != sess_b
    active_sessions = [sess_a, sess_b]
    assert sess_b in active_sessions
    session_meta = {sess_a: "a", sess_b: "b"}
    assert session_meta[sess_a] == "a"
    active_sessions.remove(sess_b)
    assert active_sessions == [sess_a]

    backend.reset_session(sess_a)
    assert sess_a.frames_processed == 0
    replayed = [backend.step(sess_a, ca, oa).probabilities for ca, oa in frames_a]
    assert np.allclose(replayed, preds_a, atol=1e-6)

    pcm_caller = (np.clip(frames_a[0][0], -1.0, 1.0) * 32767.0).astype("<i2")
    pcm_own = (np.clip(frames_a[0][1], -1.0, 1.0) * 32767.0).astype("<i2")
    p_bytes = backend.step_pcm16(backend.new_session(), pcm_caller.tobytes(), pcm_own.tobytes())
    p_arr = backend.step_pcm16(backend.new_session(), pcm_caller, pcm_own)
    p_f32 = backend.step(
        backend.new_session(),
        pcm16_frame_to_float32(pcm_caller),
        pcm16_frame_to_float32(pcm_own),
    )
    assert p_bytes == p_arr == p_f32


def test_step_batch_matches_single_session_across_heterogeneous_positions():
    """Verify batched stepping matches solo stepping across new, warm-up, and full-window sessions."""
    encoder, controller = _make_tiny_models(seed=9)
    backend = DuplexV0ControllerBackend(encoder, controller, device="cpu")
    rng = np.random.default_rng(123)

    def _rand_frame() -> tuple[np.ndarray, np.ndarray]:
        return (
            rng.standard_normal(FRAME_SAMPLES).astype(np.float32) * 0.1,
            rng.standard_normal(FRAME_SAMPLES).astype(np.float32) * 0.1,
        )

    stagger = [0, 4, 16]
    batched_sessions = [backend.new_session() for _ in stagger]
    solo_sessions = [backend.new_session() for _ in stagger]

    for idx, pre_steps in enumerate(stagger):
        for _ in range(pre_steps):
            c, o = _rand_frame()
            backend.step(batched_sessions[idx], c, o)
            backend.step(solo_sessions[idx], c, o)

    for _ in range(15):
        step_pairs = [_rand_frame() for _ in stagger]
        callers = [pair[0] for pair in step_pairs]
        owns = [pair[1] for pair in step_pairs]
        batched_preds = backend.step_batch(batched_sessions, callers, owns)
        solo_preds = [backend.step(sess, c, o) for sess, c, o in zip(solo_sessions, callers, owns)]
        for bp, sp in zip(batched_preds, solo_preds):
            assert bp.action == sp.action
            assert np.allclose(bp.probabilities, sp.probabilities, atol=1e-5)

    for b_sess, s_sess in zip(batched_sessions, solo_sessions):
        assert b_sess.frames_processed == s_sess.frames_processed
        assert b_sess.encoder.tf.pos == s_sess.encoder.tf.pos
        assert b_sess.controller.pos == s_sess.controller.pos

    enc_ptrs = {s.encoder.tf.cache[0][0].data_ptr() for s in batched_sessions if s.encoder.tf.cache[0] is not None}
    ctl_ptrs = {s.controller.cache[0][0].data_ptr() for s in batched_sessions if s.controller.cache[0] is not None}
    assert len(enc_ptrs) == len(batched_sessions)
    assert len(ctl_ptrs) == len(batched_sessions)

    assert backend.step_batch([], [], []) == []
    pcm_c = [(np.clip(_rand_frame()[0], -1.0, 1.0) * 32767.0).astype("<i2").tobytes() for _ in range(2)]
    pcm_o = [(np.clip(_rand_frame()[1], -1.0, 1.0) * 32767.0).astype("<i2").tobytes() for _ in range(2)]
    s_b = [backend.new_session(), backend.new_session()]
    s_s = [backend.new_session(), backend.new_session()]
    bp_pcm = backend.step_batch_pcm16(s_b, pcm_c, pcm_o)
    sp_pcm = [backend.step_pcm16(s, c, o) for s, c, o in zip(s_s, pcm_c, pcm_o)]
    for bp, sp in zip(bp_pcm, sp_pcm):
        assert bp.action == sp.action
        assert np.allclose(bp.probabilities, sp.probabilities, atol=1e-5)

    for _ in range(15):
        homo_pairs = [_rand_frame() for _ in range(2)]
        h_callers = [pair[0] for pair in homo_pairs]
        h_owns = [pair[1] for pair in homo_pairs]
        hb = backend.step_batch(s_b, h_callers, h_owns)
        hs = [backend.step(sess, c, o) for sess, c, o in zip(s_s, h_callers, h_owns)]
        for bp, sp in zip(hb, hs):
            assert bp.action == sp.action
            assert np.allclose(bp.probabilities, sp.probabilities, atol=1e-5)

    with pytest.raises(ValueError, match="batch_per_state must be positive"):
        controller.tf.step_batched(torch.zeros(1, 1, 64), [controller.tf.init_state()], batch_per_state=0)


def test_concurrent_same_session_and_overlapping_batches_are_serialized():
    """Verify per-session locking prevents lost frames and opposite-order batches do not deadlock."""
    encoder, controller = _make_tiny_models(seed=10)
    backend = DuplexV0ControllerBackend(encoder, controller, device="cpu")
    sess = backend.new_session()
    frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: backend.step(sess, frame, frame), range(12)))

    assert sess.frames_processed == 12
    assert sess.encoder.tf.pos == 24
    assert sess.controller.pos == 12

    sess_a = backend.new_session()
    sess_b = backend.new_session()

    def _run_batch(order: list) -> None:
        for _ in range(5):
            backend.step_batch(order, [frame, frame], [frame, frame])

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_batch, [sess_a, sess_b])
        f2 = pool.submit(_run_batch, [sess_b, sess_a])
        f1.result(timeout=10)
        f2.result(timeout=10)

    assert sess_a.frames_processed == 10
    assert sess_b.frames_processed == 10


def test_backend_input_validation():
    """Verify malformed shapes, dtypes, non-finite values, and invalid batch args raise without mutating state."""
    encoder, controller = _make_tiny_models(seed=5)
    backend = DuplexV0ControllerBackend(encoder, controller, device="cpu")
    sess = backend.new_session()
    valid = np.zeros(FRAME_SAMPLES, dtype=np.float32)

    with pytest.raises(ValueError, match="shape"):
        backend.step(sess, np.zeros(FRAME_SAMPLES - 1, dtype=np.float32), valid)
    with pytest.raises(ValueError, match="floating-point"):
        backend.step(sess, np.zeros(FRAME_SAMPLES, dtype=np.int16), valid)
    nan_frame = valid.copy()
    nan_frame[10] = np.nan
    with pytest.raises(ValueError, match="finite"):
        backend.step(sess, nan_frame, valid)
    inf_tensor = torch.zeros(FRAME_SAMPLES, dtype=torch.float32)
    inf_tensor[0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        backend.step(sess, valid, inf_tensor)
    overflow_f64 = np.zeros(FRAME_SAMPLES, dtype=np.float64)
    overflow_f64[0] = 1e300
    with pytest.raises(ValueError, match="finite"):
        backend.step(sess, overflow_f64, valid)
    with pytest.raises(ValueError, match=str(FRAME_PCM16_BYTES)):
        backend.step_pcm16(sess, b"\x00" * 10, b"\x00" * FRAME_PCM16_BYTES)
    with pytest.raises(ValueError, match="duplicate sessions"):
        backend.step_batch([sess, sess], [valid, valid], [valid, valid])
    sess_other = backend.new_session()
    with pytest.raises(ValueError, match=r"caller_frames\[1\].*finite"):
        backend.step_batch([sess, sess_other], [valid, nan_frame], [valid, valid])
    with pytest.raises(ValueError, match="same length"):
        backend.step_batch([sess], [valid, valid], [valid])
    assert sess.frames_processed == 0
    assert sess_other.frames_processed == 0


def test_provider_resolves_local_dir_explicit_paths_and_pinned_hf_cache(tmp_path: Path, monkeypatch):
    """Verify provider resolution for local dirs, HF blob symlinks, explicit paths, and pinned HF cache."""
    encoder, controller = _make_tiny_models(seed=6)
    repo_dir = tmp_path / "duplex_v0_repo"
    enc_w, ctl_w = _write_safetensors_pair(repo_dir, encoder, controller)

    dir_provider = DuplexV0ControllerProvider(model_path=repo_dir, device="cpu", warmup_steps=0)
    with ThreadPoolExecutor(max_workers=4) as pool:
        backends = list(pool.map(lambda _: dir_provider.get(), range(4)))
    assert all(b is backends[0] for b in backends)

    no_cfg_dir = tmp_path / "duplex_v0_no_cfg"
    _write_safetensors_pair(no_cfg_dir, encoder, controller, write_repo_config=False)
    no_cfg_backend = DuplexV0ControllerProvider(model_path=no_cfg_dir, device="cpu", warmup_steps=0).get()
    assert isinstance(no_cfg_backend, DuplexV0ControllerBackend)

    hf_hub_dir = tmp_path / "hf_hub_sim"
    blobs_dir = hf_hub_dir / "blobs"
    blobs_dir.mkdir(parents=True)
    enc_blob = blobs_dir / "deadbeef01"
    enc_cfg_blob = blobs_dir / "deadbeef02"
    ctl_blob = blobs_dir / "deadbeef03"
    ctl_cfg_blob = blobs_dir / "deadbeef04"
    save_file(encoder.state_dict(), str(enc_blob))
    enc_cfg_blob.write_text(json.dumps({"cfg": encoder.cfg}), encoding="utf-8")
    save_file(controller.state_dict(), str(ctl_blob))
    ctl_cfg_blob.write_text(json.dumps({"cfg": controller.cfg}), encoding="utf-8")

    snap_dir = hf_hub_dir / "snapshots" / DUPLEX_V0_REVISION
    snap_ckpts = snap_dir / "checkpoints"
    snap_ckpts.mkdir(parents=True)
    (snap_ckpts / "encoder.safetensors").symlink_to("../../../blobs/deadbeef01")
    (snap_ckpts / "encoder.json").symlink_to("../../../blobs/deadbeef02")
    (snap_ckpts / "controller.safetensors").symlink_to("../../../blobs/deadbeef03")
    (snap_ckpts / "controller.json").symlink_to("../../../blobs/deadbeef04")
    snap_backend = DuplexV0ControllerProvider(model_path=snap_dir, device="cpu", warmup_steps=0).get()
    assert isinstance(snap_backend, DuplexV0ControllerBackend)

    file_provider = DuplexV0ControllerProvider(
        encoder_path=enc_w,
        controller_path=ctl_w,
        device="cpu",
        warmup_steps=0,
    )
    assert isinstance(file_provider.get(), DuplexV0ControllerBackend)

    custom_dir = tmp_path / "custom_configs"
    custom_dir.mkdir()
    custom_enc_w = custom_dir / "enc_weights.safetensors"
    custom_ctl_w = custom_dir / "ctl_weights.safetensors"
    custom_enc_c = custom_dir / "my_enc_cfg.json"
    custom_ctl_c = custom_dir / "my_ctl_cfg.json"
    save_file(encoder.state_dict(), str(custom_enc_w))
    save_file(controller.state_dict(), str(custom_ctl_w))
    custom_enc_c.write_text(json.dumps({"cfg": encoder.cfg}), encoding="utf-8")
    custom_ctl_c.write_text(json.dumps({"cfg": controller.cfg}), encoding="utf-8")
    custom_provider = DuplexV0ControllerProvider(
        encoder_path=custom_enc_w,
        controller_path=custom_ctl_w,
        encoder_config_path=custom_enc_c,
        controller_config_path=custom_ctl_c,
        device="cpu",
        warmup_steps=0,
    )
    assert isinstance(custom_provider.get(), DuplexV0ControllerBackend)

    from vllm.transformers_utils import repo_utils

    seen_calls: list[tuple[str | Path, str, str | None]] = []

    def fake_try_get_local_file(model, file_name, revision="main"):
        seen_calls.append((model, file_name, revision))
        candidate = no_cfg_dir / file_name
        return candidate if candidate.is_file() else None

    monkeypatch.setattr(repo_utils, "try_get_local_file", fake_try_get_local_file)
    hf_provider = DuplexV0ControllerProvider(device="cpu", warmup_steps=0)
    assert isinstance(hf_provider.get(), DuplexV0ControllerBackend)
    assert all(model == DUPLEX_V0_REPO_ID and rev == DUPLEX_V0_REVISION for model, _, rev in seen_calls)
    assert {name for _, name, _ in seen_calls} == {
        DEFAULT_ENCODER_WEIGHTS_RELPATH,
        DEFAULT_ENCODER_CONFIG_RELPATH,
        DEFAULT_CONTROLLER_WEIGHTS_RELPATH,
        DEFAULT_CONTROLLER_CONFIG_RELPATH,
    }


def test_provider_error_handling(tmp_path: Path, monkeypatch):
    """Verify provider validation, missing local paths, .pt config rejection, missing fields, and error wrapping."""
    with pytest.raises(ValueError, match="both be set or both be omitted"):
        DuplexV0ControllerProvider(encoder_path=tmp_path / "encoder.safetensors")
    with pytest.raises(ValueError, match="both be set or both be omitted"):
        resolve_duplex_v0_artifacts(encoder_path=tmp_path / "encoder.safetensors")
    with pytest.raises(ValueError, match="encoder_config_path requires encoder_path"):
        DuplexV0ControllerProvider(encoder_config_path=tmp_path / "encoder.json")
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_duplex_v0_artifacts(
            model_path=tmp_path,
            encoder_path=tmp_path / "encoder.safetensors",
            controller_path=tmp_path / "controller.safetensors",
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        DuplexV0ControllerProvider(
            model_path=tmp_path,
            encoder_path=tmp_path / "encoder.safetensors",
            controller_path=tmp_path / "controller.safetensors",
        )

    from vllm.transformers_utils import repo_utils

    monkeypatch.setattr(
        repo_utils,
        "try_get_local_file",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("HF cache should not be queried")),
    )
    for bad_rel in ("models/duplex-v0", "models/sub/duplex", str(tmp_path / "missing_repo")):
        with pytest.raises(DuplexV0ControllerUnavailableError, match="does not exist"):
            DuplexV0ControllerProvider(model_path=bad_rel).get()

    empty_dir = tmp_path / "empty_repo"
    empty_dir.mkdir()
    with pytest.raises(DuplexV0ControllerUnavailableError, match="Missing duplex-v0 encoder weights"):
        DuplexV0ControllerProvider(model_path=empty_dir).get()

    encoder_pt, controller_pt = _make_tiny_models(seed=7)
    enc_pt, ctl_pt = _write_pt_pair(tmp_path / "pt_reject", encoder_pt, controller_pt)
    dummy_cfg = tmp_path / "pt_reject" / "dummy.json"
    dummy_cfg.write_text("{}", encoding="utf-8")
    with pytest.raises(DuplexV0ControllerUnavailableError, match="not supported for non-safetensors"):
        load_audio_encoder(enc_pt, config_path=dummy_cfg)
    with pytest.raises(DuplexV0ControllerUnavailableError, match="only supported for .safetensors"):
        DuplexV0ControllerProvider(
            encoder_path=enc_pt,
            controller_path=ctl_pt,
            encoder_config_path=dummy_cfg,
        ).get()

    bad_dir = tmp_path / "missing_sidecar"
    bad_dir.mkdir()
    enc_only = bad_dir / "encoder.safetensors"
    ctl_only = bad_dir / "controller.safetensors"
    enc_only.write_bytes(b"not-real")
    ctl_only.write_bytes(b"not-real")
    with pytest.raises(DuplexV0ControllerUnavailableError, match="sidecar config JSON"):
        resolve_duplex_v0_artifacts(encoder_path=enc_only, controller_path=ctl_only)
    with pytest.raises(DuplexV0ControllerUnavailableError, match="sidecar config JSON"):
        DuplexV0ControllerProvider(encoder_path=enc_only, controller_path=ctl_only).get()

    corrupt_json = bad_dir / "encoder.json"
    corrupt_json.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(DuplexV0ControllerUnavailableError, match="Failed to read duplex-v0 config JSON"):
        read_duplex_v0_checkpoint(enc_only)

    corrupt_json.write_text(
        json.dumps({"cfg": {"dim": 64, "layers": 2, "heads": 4, "window": 20, "out_dim": 32}}),
        encoding="utf-8",
    )
    with pytest.raises(DuplexV0ControllerUnavailableError, match="Controller sidecar config JSON"):
        resolve_duplex_v0_artifacts(encoder_path=enc_only, controller_path=ctl_only)
    with pytest.raises(DuplexV0ControllerUnavailableError, match="Failed to load duplex-v0 safetensors"):
        read_duplex_v0_checkpoint(enc_only)

    mismatch_dir = tmp_path / "mismatch_weights"
    mismatch_dir.mkdir()
    mismatch_w = mismatch_dir / "encoder.safetensors"
    save_file({"wrong.weight": torch.zeros(2, 2)}, str(mismatch_w))
    (mismatch_dir / "encoder.json").write_text(
        json.dumps({"cfg": {"dim": 64, "layers": 2, "heads": 4, "window": 20, "out_dim": 32}}),
        encoding="utf-8",
    )
    with pytest.raises(DuplexV0ControllerUnavailableError, match="Incompatible duplex-v0 audio encoder weights"):
        load_audio_encoder(mismatch_w)
    (mismatch_dir / "controller.json").write_text(
        json.dumps({"cfg": {"feat_dim": 32, "dim": 64, "layers": 2, "heads": 4, "window": 12}}),
        encoding="utf-8",
    )
    with pytest.raises(DuplexV0ControllerUnavailableError, match="Incompatible duplex-v0 turn controller weights"):
        load_turn_controller(mismatch_w, config_path=mismatch_dir / "controller.json")

    for missing_key in ("window", "heads", "dim"):
        bad_enc_cfg = {"dim": 64, "layers": 2, "heads": 4, "window": 20, "out_dim": 32}
        bad_enc_cfg.pop(missing_key)
        with pytest.raises(DuplexV0ControllerUnavailableError, match=f"Missing required.*{missing_key}"):
            AudioEncoderConfig.from_mapping({"cfg": bad_enc_cfg})
        bad_ctl_cfg = {"feat_dim": 32, "dim": 64, "layers": 2, "heads": 4, "window": 12}
        bad_ctl_cfg.pop(missing_key)
        with pytest.raises(DuplexV0ControllerUnavailableError, match=f"Missing required.*{missing_key}"):
            TurnControllerConfig.from_mapping({"cfg": bad_ctl_cfg})

    for bad_dim, bad_heads in ((64, 3), (60, 4)):
        with pytest.raises(DuplexV0ControllerUnavailableError, match="head geometry"):
            AudioEncoderConfig.from_mapping(
                {"cfg": {"dim": bad_dim, "layers": 2, "heads": bad_heads, "window": 20, "out_dim": 32}}
            )
        with pytest.raises(DuplexV0ControllerUnavailableError, match="head geometry"):
            TurnControllerConfig.from_mapping(
                {"cfg": {"feat_dim": 32, "dim": bad_dim, "layers": 2, "heads": bad_heads, "window": 12}}
            )

    encoder, _ = _make_tiny_models(seed=8)
    wrong_controller = DuplexV0TurnController(feat_dim=64, dim=64, layers=2, heads=4, window=12).eval()
    with pytest.raises(DuplexV0ControllerUnavailableError, match="does not match"):
        DuplexV0ControllerBackend(encoder, wrong_controller, device="cpu")

    cause = OSError("cache unavailable")
    monkeypatch.setattr(repo_utils, "try_get_local_file", lambda **kwargs: (_ for _ in ()).throw(cause))
    with pytest.raises(DuplexV0ControllerUnavailableError) as direct_caught:
        resolve_duplex_v0_artifacts()
    assert direct_caught.value.__cause__ is cause
    hf_provider = DuplexV0ControllerProvider(device="cpu")
    with pytest.raises(DuplexV0ControllerUnavailableError) as caught:
        hf_provider.get()
    assert caught.value.__cause__ is cause
    assert hf_provider._backend is None


def test_rope_float64_platform_fallback(monkeypatch):
    """Verify RoPE falls back to CPU float64 on float64-less platforms while keeping long-session precision."""
    from vllm_omni.model_executor.models.duplex_v0 import streaming as streaming_mod

    assert _use_device_float64(torch.device("cpu")) is True
    assert _use_device_float64(torch.device("mps")) is False
    assert _use_device_float64(torch.device("xpu")) is False

    monkeypatch.setattr(streaming_mod.current_omni_platform, "supports_float64", lambda: False)
    assert _use_device_float64(torch.device("cuda")) is False

    pos = torch.tensor([90_000, 90_001], dtype=torch.long)
    cos, sin = _rope(pos, dim=64, device=torch.device("cpu"))
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    expected_ang = pos.to(torch.float64)[:, None] / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))
    assert torch.allclose(cos, expected_ang.cos().float(), atol=1e-7)
    assert torch.allclose(sin, expected_ang.sin().float(), atol=1e-7)

    with _disable_autocast("meta"):
        assert torch.zeros(1).item() == 0.0

    tf = CausalTransformer(dim=32, layers=1, heads=4, window=6).eval()
    x = torch.randn(1, 3, 32)
    with torch.no_grad():
        out_step, st = tf.step(x, tf.init_state())
        out_off = tf(x)
    assert st.pos == 3
    assert torch.allclose(out_step, out_off, atol=1e-5)

    enc, ctl = _make_tiny_models(seed=12)
    concrete_device = torch.device("meta")
    orig_to = enc.to
    monkeypatch.setattr(enc, "to", lambda *_args, **_kwargs: orig_to(concrete_device))
    backend = DuplexV0ControllerBackend(enc, ctl, device="cpu")
    assert backend.device == concrete_device
    assert next(backend.controller.parameters()).device == concrete_device


@torch.no_grad()
def test_streaming_chunk_size_invariance():
    """Verify encoder and controller outputs are invariant across different streaming chunk sizes."""
    encoder, controller = _make_tiny_models(seed=11)
    num_frames = 24
    wav = torch.randn(2, num_frames * FRAME_SAMPLES) * 0.1

    state_1 = encoder.init_state(batch=2, device=wav.device)
    parts_1: list[torch.Tensor] = []
    for idx in range(num_frames):
        out, state_1 = encoder.step(wav[:, idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES], state_1)
        parts_1.append(out)
    feats_1 = torch.cat(parts_1, dim=1)

    state_mix = encoder.init_state(batch=2, device=wav.device)
    parts_mix: list[torch.Tensor] = []
    cursor = 0
    for chunk_frames in (1, 3, 2, 4, 1, 5, 3, 5):
        end = cursor + chunk_frames
        out, state_mix = encoder.step(wav[:, cursor * FRAME_SAMPLES : end * FRAME_SAMPLES], state_mix)
        parts_mix.append(out)
        cursor = end
    assert cursor == num_frames
    feats_mix = torch.cat(parts_mix, dim=1)
    assert (feats_1 - feats_mix).abs().max().item() < 1e-4

    caller = feats_1[0:1]
    own = feats_1[1:2]
    ctl_state_1 = controller.init_state()
    ctl_parts_1: list[torch.Tensor] = []
    for idx in range(num_frames):
        out, ctl_state_1 = controller.step(
            caller[:, 2 * idx : 2 * (idx + 1)], own[:, 2 * idx : 2 * (idx + 1)], ctl_state_1
        )
        ctl_parts_1.append(out)
    logits_1 = torch.cat(ctl_parts_1, dim=1)

    ctl_state_mix = controller.init_state()
    ctl_parts_mix: list[torch.Tensor] = []
    cursor = 0
    for chunk_frames in (2, 1, 3, 6, 4, 8):
        end = cursor + chunk_frames
        out, ctl_state_mix = controller.step(
            caller[:, 2 * cursor : 2 * end],
            own[:, 2 * cursor : 2 * end],
            ctl_state_mix,
        )
        ctl_parts_mix.append(out)
        cursor = end
    assert cursor == num_frames
    logits_mix = torch.cat(ctl_parts_mix, dim=1)
    assert (logits_1 - logits_mix).abs().max().item() < 1e-4


def test_pinned_hf_cache_artifact_load_contract():
    """Load the pinned RightNowAI/duplex-v0 checkpoints if pre-cached locally, otherwise skip."""
    try:
        resolve_duplex_v0_artifacts()
    except DuplexV0ControllerUnavailableError as exc:
        pytest.skip(f"Pinned {DUPLEX_V0_REPO_ID}@{DUPLEX_V0_REVISION} not in local HF cache: {exc}")

    backend = DuplexV0ControllerProvider(device="cpu", warmup_steps=0).get()
    session = backend.new_session()
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    pred = backend.step(session, silence, silence)
    assert pred.action in tuple(TurnAction)
    assert abs(sum(pred.probabilities) - 1.0) < 1e-5
    assert session.frames_processed == 1


def test_turn_action_enum_values():
    """Verify TurnAction integer values match RightNowAI/duplex-v0 label ordering."""
    assert TurnAction.WAIT == 0
    assert TurnAction.START == 1
    assert TurnAction.STOP == 2
    assert TurnAction.BACKCHANNEL == 3
    assert len(TURN_LABELS) == 4
