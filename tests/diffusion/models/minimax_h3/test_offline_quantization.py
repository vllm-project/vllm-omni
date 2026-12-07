# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for ModelSlim offline MiniMax-H3 MX checkpoints."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_omni.diffusion.models.minimax_h3 import offline_quantization as om

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _cp(path, tensors, desc, *, sharded=False):
    path.mkdir(parents=True, exist_ok=True)
    (path / "quant_model_description.json").write_text(json.dumps(desc))
    w = {k: v for k, v in tensors.items() if k.endswith(".weight")} if sharded else tensors
    save_file(w, str(path / "weights.safetensors"))
    if sharded:
        save_file({k: v for k, v in tensors.items() if k not in w}, str(path / "scales.safetensors"))
        wm = {k: "weights.safetensors" if k in w else "scales.safetensors" for k in tensors}
        (path / "quant_model_weights.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    return path


def _mx8(path, *, sharded=False):
    w, s = torch.ones(2, 32, dtype=torch.float8_e4m3fn), torch.tensor([[126], [128]], dtype=torch.uint8)
    t = {"proj.weight": w, "proj.weight_scale": s, "proj.bias": torch.tensor([1.0, 2.0])}
    d = {"proj.weight": "W8A8_MXFP8", "proj.weight_scale": "W8A8_MXFP8", "proj.bias": "FLOAT", "version": "1.0.0"}
    return _cp(path, t, d, sharded=sharded)


def test_mx_reconstruction_math():
    u = om.unpack_fp4(torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8))
    torch.testing.assert_close(u, torch.tensor([[0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]]))
    assert torch.signbit(u[0, 8])
    w4, s4 = torch.full((2, 256), 0x22, dtype=torch.uint8), torch.full((2, 16), 126, dtype=torch.uint8)
    for dg in (1, 16):
        dual = torch.arange(1, 2 * dg + 1, dtype=torch.float32).reshape(2, dg, 1)
        exp = dual.squeeze(-1).repeat_interleave(512 // dg, dim=1) * 0.5
        torch.testing.assert_close(om.reconstruct_mx_weight(w4, s4, dual), exp)
    w8, s8 = torch.ones(2, 64, dtype=torch.float8_e4m3fn), torch.tensor([[127, 128], [126, 125]], dtype=torch.uint8)
    exp8 = torch.tensor([[1.0, 2.0], [0.5, 0.25]]).repeat_interleave(32, dim=1)
    torch.testing.assert_close(om.reconstruct_mx_weight(w8, s8), exp8)


def test_a5_device_guard_and_mode_selection(tmp_path, monkeypatch):
    assert om.is_ascend_a5_name("Ascend950PR_958b") and not om.is_ascend_a5_name("Ascend910B2")
    path, resolve = _mx8(tmp_path / "mx", sharded=True), om.resolve_offline_components
    dev = SimpleNamespace(type="npu", index=0)
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    with pytest.raises(ValueError, match=r"torch_npu.*dequantize"):
        resolve({"path": str(path)})
    with pytest.raises(ValueError, match="Ascend950 NPU"):
        om.require_native_mx_device(torch.device("cpu"))
    try:
        for name, err in (("Ascend910B2", "unsupported H3 native MX NPU"), ("Ascend950PR_958b", None)):
            om._require_a5_index.cache_clear()
            fake = SimpleNamespace(npu=SimpleNamespace(current_device=lambda: 0, get_device_name=lambda _i, n=name: n))
            monkeypatch.setitem(sys.modules, "torch_npu", fake)
            if err:
                with pytest.raises(ValueError, match=err):
                    om.require_native_mx_device(dev)
            else:
                om.require_native_mx_device(dev)
                assert resolve({"path": str(path)})["transformer"].execution_mode == "native_mx"
    finally:
        om._require_a5_index.cache_clear()
    assert resolve({"path": str(path), "execution_mode": "dequantize"})["transformer"].schemes == {"W8A8_MXFP8"}
    for cfg, err in (({"path": str(path), "execution_mode": "native"}, "offline execution_mode"),):
        with pytest.raises(ValueError, match=err):
            resolve(cfg)


def test_mxfp4_and_custom_index_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(om, "require_native_mx_device", lambda _d=None: None)
    w1, s1 = torch.full((1, 16), 0x22, dtype=torch.uint8), torch.full((1, 1), 126, dtype=torch.uint8)
    for s in ("W4A4_MXFP4_DUALSCALE", "W4A4_MXFP4"):
        t = {"proj.weight": w1, "proj.weight_scale": s1}
        cp = om.OfflineComponentCheckpoint(_cp(tmp_path / s, t, dict.fromkeys(t, s)))
        torch.testing.assert_close(dict(cp.iter_weights())["proj.weight"], torch.full((1, 32), 0.5))
    w2, s2 = torch.full((2, 32), 0x22, dtype=torch.uint8), torch.tensor([[126, 127], [128, 125]], dtype=torch.uint8)
    ds = torch.tensor([[[0.3], [0.7]], [[1.1], [1.9]]])
    dt = {"proj.weight": w2, "proj.weight_scale": s2, "proj.weight_dual_scale": ds}
    p = _cp(tmp_path / "mx4", dt, dict.fromkeys(dt, "W4A4_MXFP4_DUALSCALE"))
    cp = om.resolve_offline_components({"path": str(p), "execution_mode": "native_mx"})["transformer"]
    actual, exp = dict(cp.iter_weights()), torch.tensor([[0.15, 0.7], [2.2, 0.475]]).repeat_interleave(32, 1)
    assert set(actual) == {"proj.weight"}
    torch.testing.assert_close(actual["proj.weight"], exp)
    for alias in (False, True):
        ip = _mx8(tmp_path / f"idx_{alias}", sharded=True)
        orig = ip / "quant_model_weights.safetensors.index.json"
        (ip / "backup.safetensors.index.json").write_bytes(orig.read_bytes())
        if not alias:
            orig.unlink()
        save_file({"proj.bias": torch.zeros(2)}, str(ip / "unused.safetensors"))
        assert set(dict(om.OfflineComponentCheckpoint(ip).iter_weights())) == {"proj.weight", "proj.bias"}


def test_invalid_and_nonfinite_checkpoints_rejected(tmp_path):
    w, s, f8, u8 = "weights.safetensors", "scales.safetensors", torch.float8_e4m3fn, torch.uint8
    bak, idx = "backup.safetensors.index.json", "quant_model_weights.safetensors.index.json"
    for name, sharded, fname, mapping, err in (
        ("escape", False, bak, {"proj.weight": "../other.safetensors"}, "invalid or missing"),
        ("conflict", True, bak, {}, "conflicting safetensors index"),
        ("bad_map", False, bak, {"proj.weight": 1}, "weight_map"),
        ("swapped", True, idx, {"proj.weight": s, "proj.weight_scale": w, "proj.bias": s}, "does not match index"),
        ("unindexed", True, idx, {"proj.weight": w, "proj.weight_scale": s}, "does not match index"),
        ("missing", True, idx, {"proj.weight": w, "proj.weight_scale": s, "proj.bias": s, "m.weight": w}, "missing"),
    ):
        cp_dir = _mx8(tmp_path / name, sharded=sharded)
        (cp_dir / fname).write_text(json.dumps({"weight_map": mapping}))
        with pytest.raises(ValueError, match=err):
            om.OfflineComponentCheckpoint(cp_dir)
    s1, w_ok = torch.full((1, 1), 126, dtype=u8), torch.ones((1, 32), dtype=f8)
    t2 = {f"{p}.weight": torch.ones((2, 32), dtype=f8) for p in ("a", "b")}
    t2 |= {f"{p}.weight_scale": torch.full((2, 1), 128, dtype=u8) for p in ("a", "b")}
    d2, oerr = dict.fromkeys(t2, "W8A8_MXFP8"), r"b\.weight_scale: W8A8_MXFP8 scale requires matching b\.weight"
    dk, ds1 = "proj.weight_dual_scale", torch.full((1, 1, 1), 2.0)
    t4 = {"proj.weight": torch.full((1, 16), 0x22, dtype=u8), "proj.weight_scale": s1}
    d4 = {**dict.fromkeys(t4, "W4A4_MXFP4_DUALSCALE"), dk: "W4A4_MXFP4_DUALSCALE"}
    t8 = {"proj.weight": w_ok, "proj.weight_scale": s1, dk: ds1}
    for tag, t, d, err in (
        ("bad", {"proj.weight": torch.ones(2, 2)}, {"proj.weight": "W8A8_DYNAMIC"}, "unsupported offline MX scheme"),
        ("d4", t4, d4, "weight_dual_scale"),
        ("d8", t8, dict.fromkeys(t8, "W8A8_MXFP8"), "weight_dual_scale"),
        ("ds_flt", {**t4, dk: ds1}, {**d4, dk: "FLOAT"}, "weight_dual_scale"),
        ("undesc", t2, {k: v for k, v in d2.items() if k != "b.weight"}, oerr),
        ("unbacked", {k: v for k, v in t2.items() if k != "b.weight"}, d2, oerr),
        ("s_miss", t2, {k: v for k, v in d2.items() if k != "b.weight_scale"}, r"b\.weight: missing or invalid"),
        ("s_flt", t2, {**d2, "b.weight_scale": "FLOAT"}, r"b\.weight: missing or invalid"),
    ):
        with pytest.raises(ValueError, match=err):
            om.OfflineComponentCheckpoint(_cp(tmp_path / tag, t, d))
    with pytest.raises(ValueError, match="finite E8M0"):
        om.reconstruct_mx_weight(torch.ones(1, 32), torch.full((1, 1), 255, dtype=u8))
    md, nan = {"proj.weight": "W8A8_MXFP8", "proj.weight_scale": "W8A8_MXFP8"}, float("nan")
    wn, wo, sm = torch.tensor([[nan]], dtype=f8), torch.tensor([[4.0]], dtype=f8), torch.tensor([[254]], dtype=u8)
    bn, mdb = torch.tensor([nan]), {**md, "proj.bias": "FLOAT"}
    for tag, t, d, err in (
        ("nf0", {"proj.weight": wn, "proj.weight_scale": s1}, md, r"proj\.weight"),
        ("nf1", {"proj.weight": wo, "proj.weight_scale": sm}, md, r"proj\.weight"),
        ("nf2", {"proj.weight": w_ok, "proj.weight_scale": s1, "proj.bias": bn}, mdb, r"proj\.bias"),
    ):
        with pytest.raises(ValueError, match=f"{err}: weight must be finite"):
            dict(om.OfflineComponentCheckpoint(_cp(tmp_path / tag, t, d)).iter_weights())


def test_strict_transformer_loading():
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel

    def make_model():
        m = object.__new__(MiniMaxH3DiTModel)
        torch.nn.Module.__init__(m)
        m._strict_offline_loading, m.proj = True, torch.nn.Linear(2, 2, dtype=torch.bfloat16)
        return m

    w, b, m = torch.arange(4, dtype=torch.float32).reshape(2, 2), torch.tensor([1.0, 2.0]), make_model()
    assert m.load_weights([("proj.weight", w), ("proj.bias", b)]) == {"proj.weight", "proj.bias"}
    torch.testing.assert_close(m.proj.bias, b.bfloat16())
    for weights, err in (
        ([("proj.weight", w)], "incomplete"),
        ([("proj.weight", w), ("proj.bias", b), ("x.weight", w)], "no model parameter"),
        ([("proj.weight", w), ("proj.bias", b), ("proj.weight", w)], "duplicate"),
        ([("proj.bias", torch.full((2,), 3.401e38))], r"proj\.bias: offline weight is non-finite"),
        ([("proj.weight", torch.full((2, 2), float("nan")))], r"proj\.weight: offline weight is non-finite"),
    ):
        with pytest.raises(ValueError, match=err):
            make_model().load_weights(weights)


def test_offline_pipeline_rejects_startup_and_runtime_lora(tmp_path, monkeypatch):
    from vllm.lora.request import LoRARequest
    from vllm.model_executor.layers.linear import ReplicatedLinear

    from vllm_omni.diffusion.data import OmniDiffusionConfig as Cfg
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline as Pipe
    from vllm_omni.lora.manager import DiffusionLoRAManager

    cfg = {"offline_quantization": {"path": str(_mx8(tmp_path / "mx")), "execution_mode": "dequantize"}}
    for lp, app in ((str(tmp_path), "runtime"), (None, "merged"), (str(tmp_path), "startup-merge")):
        with pytest.raises(ValueError, match="do not support LoRA"):
            Pipe(od_config=Cfg(model=str(tmp_path), additional_config=cfg, lora_path=lp, lora_application=app))
    for mod in ("vllm.distributed", "vllm.model_executor.layers.linear", "vllm.model_executor.parameter"):
        monkeypatch.setattr(f"{mod}.get_tensor_model_parallel_world_size", lambda: 1, raising=False)
        monkeypatch.setattr(f"{mod}.get_tensor_model_parallel_rank", lambda: 0, raising=False)
    (tmp_path / "lora").mkdir()
    req = LoRARequest("demo", 1, str(tmp_path / "lora"))
    for comp in ("transformer", "video_vae"):
        pipe = object.__new__(Pipe)
        torch.nn.Module.__init__(pipe)
        pipe._offline_checkpoints, pipe._turbo_lora_specs, pipe._native_lora_specs = {comp: object()}, {}, {}
        pipe.transformer = torch.nn.ModuleDict({"proj": ReplicatedLinear(4, 4, bias=False)})
        mgr = DiffusionLoRAManager(
            pipeline=pipe, device=torch.device("cpu"), dtype=torch.bfloat16, max_cached_adapters=1
        )
        for fn in (lambda: mgr.add_adapter(req), lambda: mgr.set_request_adapters(req, 1.0)):
            with pytest.raises(ValueError, match="do not support LoRA"):
                fn()
        assert mgr._registered_adapters == {}
    bad_dec = {
        "offline_quantization": {"components": {"video_vae": str(tmp_path / "mx")}, "execution_mode": "dequantize"},
        "lightvae_decoder_path": "unused",
    }
    with pytest.raises(ValueError, match="replacement decoders"):
        Pipe(od_config=Cfg(model=str(tmp_path), additional_config=bad_dec))


def test_vae_overlay_strict_partial_weight_norm_and_bias_alias(tmp_path):
    t = {
        "proj.weight": torch.ones(2, 24, dtype=torch.float8_e4m3fn),
        "proj.weight_scale": torch.tensor([[126], [128]], dtype=torch.uint8),
        "proj.bias": torch.tensor([1.0, 2.0]),
        "proj.weight_quantizer.bias": torch.tensor([1.0, 2.0]),
        "conv.weight_g": torch.full((2, 1, 1), 2.0),
        "conv.weight_v": torch.arange(12, dtype=torch.float32).reshape(2, 2, 3),
        "conv.bias": torch.zeros(2),
    }
    d = {k: "W8A8_MXFP8" if k in {"proj.weight", "proj.weight_scale"} else "FLOAT" for k in t}
    for sharded in (False, True):
        cp = om.OfflineComponentCheckpoint(_cp(tmp_path / f"vae_{sharded}", t, d, sharded=sharded))
        m = torch.nn.Module()
        m.proj = torch.nn.Linear(24, 2)
        m.conv = torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(2, 2, 3))
        om.load_offline_vae_weights(m, cp)
        torch.testing.assert_close(m.proj.weight, torch.tensor([[0.5], [2.0]]).expand(2, 24))
        torch.testing.assert_close(m.proj.bias, t["proj.bias"], rtol=0, atol=0)
        torch.testing.assert_close(m.conv.parametrizations.weight.original0, t["conv.weight_g"])
        torch.testing.assert_close(m.conv.parametrizations.weight.original1, t["conv.weight_v"])
    m.register_buffer("req", torch.ones(1))
    with pytest.raises(ValueError, match="incomplete"):
        om.load_offline_vae_weights(m, cp)

    for bad in ("value", "dtype", "shape", "missing_canonical", "unknown"):
        bt = {
            "proj.weight": torch.ones(2, 32, dtype=torch.float8_e4m3fn),
            "proj.weight_scale": torch.full((2, 1), 127, dtype=torch.uint8),
            "proj.bias": torch.tensor([1.0, 2.0]),
            "proj.weight_quantizer.bias": torch.tensor([1.0, 2.0]),
        }
        if bad == "value":
            bt["proj.weight_quantizer.bias"][0] += 1
        elif bad == "dtype":
            bt["proj.weight_quantizer.bias"] = bt["proj.weight_quantizer.bias"].bfloat16()
        elif bad == "shape":
            bt["proj.weight_quantizer.bias"] = bt["proj.weight_quantizer.bias"].reshape(1, 2)
        elif bad == "missing_canonical":
            bt.pop("proj.bias")
        else:
            bt["u.bias"], bt["u.weight_quantizer.bias"] = bt["proj.bias"].clone(), bt.pop("proj.weight_quantizer.bias")
        bd = {k: "W8A8_MXFP8" if k in {"proj.weight", "proj.weight_scale"} else "FLOAT" for k in bt}
        bm = torch.nn.Module()
        bm.proj = torch.nn.Linear(32, 2)
        with pytest.raises(ValueError, match="bias alias|does not match original architecture"):
            om.load_offline_vae_weights(bm, om.OfflineComponentCheckpoint(_cp(tmp_path / f"b_{bad}", bt, bd)))


@pytest.mark.parametrize("component", ["video", "audio"])
def test_native_mx_vae_resident_transfer_follows_layer_replacement(monkeypatch, component):
    from vllm_omni.diffusion.models.minimax_h3 import native_mx, vae_nvfp4
    from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module

    events = []

    class FakeRemote(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.decoder = torch.nn.Identity()

        def to(self, *, device, dtype=None):
            del dtype
            events.append(f"{component}.to:{device.type}")
            return self

    cfg = {"latents_mean": [0.0], "latents_std": [1.0], "latent_channels": 1, "sample_rate": 44100}
    monkeypatch.setattr(vae_module, "_load_component_config", lambda _p: cfg)
    monkeypatch.setattr(vae_module, "_check_trust_remote_code", lambda *_a: None)
    monkeypatch.setattr(vae_module, "_load_offline_video_vae", lambda *_a: FakeRemote())
    monkeypatch.setattr(vae_module, "_load_offline_audio_vae", lambda *_a: FakeRemote())
    monkeypatch.setattr(vae_nvfp4, "resolve_video_decoder_checkpoint", lambda *_a: None)
    monkeypatch.setattr(vae_module, "install_h3_vae_optimizations", lambda *_a, **_kw: False)
    monkeypatch.setattr(vae_module, "install_temporal_stream_patches", lambda *_a, **_kw: None)

    def fake_install(*_a):
        events.append(f"{component}.installed")
        return 1

    monkeypatch.setattr(native_mx, "install_native_mx_vae", fake_install)
    cls = vae_module.MiniMaxH3VideoVAE if component == "video" else vae_module.MiniMaxH3AudioVAE
    cls("unused", device=SimpleNamespace(type="npu"), offline_checkpoint=SimpleNamespace(execution_mode="native_mx"))
    assert events == [f"{component}.to:cpu", f"{component}.installed", f"{component}.to:npu"]


def test_load_offline_vae_weights_closes_shards_and_validates_dtypes(tmp_path, monkeypatch):
    cp = om.OfflineComponentCheckpoint(_mx8(tmp_path / "vae_close"))
    closed = [False]

    def fake_iter():
        try:
            yield "unexpected.weight", torch.ones(1)
        finally:
            closed[0] = True

    monkeypatch.setattr(cp, "iter_weights", fake_iter)
    with pytest.raises(ValueError, match=r"unexpected\.weight"):
        om.load_offline_vae_weights(torch.nn.Linear(2, 2), cp)
    assert closed[0]
    for dt, val in ((torch.bfloat16, float(torch.finfo(torch.float32).max)), (torch.float32, float("nan"))):
        m = torch.nn.Module()
        m.proj = torch.nn.Linear(32, 2, bias=False).to(dt)
        monkeypatch.setattr(cp, "iter_weights", lambda v=val: iter([("proj.weight", torch.full((2, 32), v))]))
        with pytest.raises(ValueError, match=r"proj\.weight: offline VAE weight is non-finite"):
            om.load_offline_vae_weights(m, cp)
    im = torch.nn.Module()
    im.register_buffer("step", torch.zeros(1, dtype=torch.int64))
    monkeypatch.setattr(cp, "iter_weights", lambda: iter([("step", torch.tensor([1.5]))]))
    with pytest.raises(ValueError, match=r"step: offline VAE tensor dtype torch\.float32 != torch\.int64"):
        om.load_offline_vae_weights(im, cp)
    assert torch.equal(im.step, torch.zeros(1, dtype=torch.int64))
