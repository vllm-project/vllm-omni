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


def _int8(path, *, sharded=False):
    t = {
        "proj.weight": torch.tensor([[1, -2], [3, 4]], dtype=torch.int8),
        "proj.weight_scale": torch.tensor([[0.5], [0.25]]),
        "proj.weight_offset": torch.zeros(2, 1),
        "proj.bias": torch.tensor([1.0, 2.0]),
    }
    d = {k: "W8A8_DYNAMIC" if k != "proj.bias" else "FLOAT" for k in t}
    d["version"] = "1.0.0"
    return _cp(path, t, d, sharded=sharded)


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


def test_npu_family_and_mode_selection(tmp_path, monkeypatch):
    assert om.is_ascend_a5_name("Ascend950PR_958b") and not om.is_ascend_a5_name("Ascend910B2")
    assert om.npu_quant_family("Ascend950PR_958b") == "mx"
    assert om.npu_quant_family("Ascend910_9392") == om.npu_quant_family("Ascend910C") == "int"
    for unsupported in ("Ascend910B2", "Ascend310P"):
        with pytest.raises(ValueError, match="unsupported"):
            om.npu_quant_family(unsupported)
    path, int_path, resolve = (
        _mx8(tmp_path / "mx", sharded=True),
        _int8(tmp_path / "int", sharded=True),
        om.resolve_offline_components,
    )
    dev = SimpleNamespace(type="npu", index=0)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "torch_npu", None)
        with pytest.raises(ValueError, match=r"torch_npu.*dequantize"):
            resolve({"path": str(path)})
    for guard in (om.require_native_mx_device, om.require_native_int_device):
        with pytest.raises(ValueError, match="compatible Ascend NPU"):
            guard(torch.device("cpu"))
    try:
        for name, ok_mode, bad_mode, ok_path, bad_path, bad_err in (
            ("Ascend910_9392", "native_int", "native_mx", int_path, path, "requires dynamic INT4/INT8"),
            ("Ascend950PR_958b", "native_mx", "native_int", path, int_path, "requires MXFP8/MXFP4"),
        ):
            om._device_quant_family.cache_clear()
            fake = SimpleNamespace(npu=SimpleNamespace(current_device=lambda: 0, get_device_name=lambda _i, n=name: n))
            with monkeypatch.context() as mp:
                mp.setitem(sys.modules, "torch_npu", fake)
                with pytest.raises(ValueError, match="incompatible"):
                    (om.require_native_mx_device if ok_mode == "native_int" else om.require_native_int_device)(dev)
                (om.require_native_int_device if ok_mode == "native_int" else om.require_native_mx_device)(dev)
                assert resolve({"path": str(ok_path)})["transformer"].execution_mode == ok_mode
                with pytest.raises(ValueError, match=bad_err):
                    resolve({"path": str(bad_path), "execution_mode": ok_mode})
                with pytest.raises(ValueError, match="incompatible"):
                    resolve({"path": str(ok_path), "execution_mode": bad_mode})
    finally:
        om._device_quant_family.cache_clear()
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
    for bad_scheme in ("W8A8", "W4A8", "W8A8_UNKNOWN"):
        p = _cp(tmp_path / f"bad_{bad_scheme}", {"proj.weight": torch.ones(2, 2)}, {"proj.weight": bad_scheme})
        with pytest.raises(ValueError, match="unsupported offline scheme"):
            om.OfflineComponentCheckpoint(p)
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
@pytest.mark.parametrize("mode", ["native_mx", "native_int"])
def test_native_vae_resident_transfer_follows_layer_replacement(monkeypatch, component, mode):
    from vllm_omni.diffusion.models.minimax_h3 import native_int, native_mx, vae_nvfp4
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

    def fake_install(tag):
        def _install(*_a):
            events.append(f"{component}.{tag}")
            return 1

        return _install

    monkeypatch.setattr(native_mx, "install_native_mx_vae", fake_install("mx"))
    monkeypatch.setattr(native_int, "install_native_int_vae", fake_install("int"))
    cls = vae_module.MiniMaxH3VideoVAE if component == "video" else vae_module.MiniMaxH3AudioVAE
    cls("unused", device=SimpleNamespace(type="npu"), offline_checkpoint=SimpleNamespace(execution_mode=mode))
    expected_tag = "int" if mode == "native_int" else "mx"
    assert events == [f"{component}.to:cpu", f"{component}.{expected_tag}", f"{component}.to:npu"]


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


def test_int4_packing_padding_and_epilogue_bound(tmp_path):
    from vllm_omni.platforms.npu.quant.minimax_h3_int import pack_int4, prepare_integer_weight

    codes = (torch.arange(9 * 32).reshape(9, 32) % 16 - 8).to(torch.int8)
    packed = pack_int4(codes)
    assert (packed[0, 0].item(), packed[0, 1].item()) == (-19088744, 1985229328)
    assert packed[3:].storage_offset() > 0 and torch.equal(om.unpack_int4(packed[3:]), codes[3:])
    for bad in (
        torch.full((2, 32), 8, dtype=torch.int8),
        torch.zeros(2, 32, dtype=torch.int32),
        torch.zeros(2, 31, dtype=torch.int8),
    ):
        with pytest.raises(ValueError):
            pack_int4(bad)
    for bits, k in ((4, 5), (4, 4096), (8, 65)):
        q = (torch.arange(7 * k).reshape(7, k) % 16 - 8).to(torch.int8)
        s = torch.tensor([0.100003, 0.03, 7.01, 1e-6, 0.5, 100.0, 0.002003])
        w, scales, qs = prepare_integer_weight(q, s, bits)
        actual = om.unpack_int4(w) if bits == 4 else w
        assert (
            torch.equal(actual[:7, :k], q)
            and not torch.count_nonzero(actual[7:])
            and not torch.count_nonzero(actual[:, k:])
        )
        assert torch.equal(scales[:7], s)
        if bits == 4:
            assert qs is not None and torch.all(actual.to(torch.float64).abs().sum(1) * 8 * qs <= 16384)
            x = (torch.arange(k) % 16 - 8).to(torch.float64)
            acc = x @ actual[:7, :k].double().T
            torch.testing.assert_close(
                (acc * qs[:7]).half().float() * (scales[:7] / qs[:7]), acc.float() * s, rtol=1e-3, atol=1e-6
            )
    for is_packed in (False, True):
        q, s = codes[:3], torch.tensor([[0.00010003], [0.31531], [1.000007]])
        t = {"proj.weight": pack_int4(q) if is_packed else q, "proj.weight_scale": s}
        cp = om.OfflineComponentCheckpoint(
            _cp(tmp_path / f"i4_{is_packed}", t, dict.fromkeys(t, "W4A4_DYNAMIC")), "native_int"
        )
        w, sc = cp.integer_weight("proj.weight")
        assert torch.equal(w, q) and torch.equal(sc, s)
        assert torch.equal(dict(cp.iter_weights())["proj.weight"], q)
        torch.testing.assert_close(dict(cp.iter_weights(dequantize=True))["proj.weight"], q.float() * s)


def test_int_stream_rejections_and_vae_install(tmp_path, monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import native_int

    cp = om.OfflineComponentCheckpoint(_int8(tmp_path / "int8", sharded=True), execution_mode="native_int")
    native = dict(cp.iter_weights())
    assert (
        set(native) == {"proj.weight", "proj.weight_scale", "proj.bias"} and native["proj.weight"].dtype == torch.int8
    )
    torch.testing.assert_close(
        dict(cp.iter_weights(dequantize=True))["proj.weight"], torch.tensor([[0.5, -1.0], [0.75, 1.0]])
    )
    vae = torch.nn.Module()
    vae.proj = torch.nn.Linear(2, 2)
    om.load_offline_vae_weights(vae, cp)
    torch.testing.assert_close(vae.proj.weight, torch.tensor([[0.5, -1.0], [0.75, 1.0]]))
    monkeypatch.setattr(om, "resolve_npu_quant_family", lambda *_: "int")
    assert native_int.install_native_int_vae(vae, cp, SimpleNamespace(type="npu")) == 1
    assert isinstance(vae.proj, native_int.NativeIntLinear) and not hasattr(vae.proj, "weight")
    vae.bfloat16()
    assert vae.proj.packed_weight.dtype == torch.int8 and vae.proj.weight_scale.dtype == torch.float32
    torch.testing.assert_close(vae.proj.weight_scale[:2], torch.tensor([0.5, 0.25]))

    for kind in ("scale", "offset", "static", "range"):
        q, s, extra = torch.zeros(2, 32, dtype=torch.int8), torch.ones(2, 1), {}
        if kind == "scale":
            s[0] = 0.0
        elif kind == "offset":
            extra["proj.weight_offset"] = torch.tensor([[1.0], [0.0]])
        elif kind == "static":
            extra["proj.quant_bias"] = torch.zeros(2)
        else:
            q[0, 0] = 8
        t = {"proj.weight": q, "proj.weight_scale": s, **extra}
        d = {k: "W4A4_DYNAMIC" if k.startswith("proj.weight") else "FLOAT" for k in t}
        with pytest.raises(ValueError):
            dict(om.OfflineComponentCheckpoint(_cp(tmp_path / f"bad_{kind}", t, d), "native_int").iter_weights())


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("diffusers", [False, True])
@pytest.mark.parametrize("native_bits", [4, 8])
def test_serialized_int_tp_loaders_and_dlo_bucketing(tmp_path, monkeypatch, rank, diffusers, native_bits):
    import vllm.distributed.parallel_state as parallel_state
    import vllm.model_executor.layers.linear as linear

    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTArchConfig, MiniMaxH3DiTModel
    from vllm_omni.diffusion.models.minimax_h3.native_int import H3NativeIntConfig, NativeIntLinearMethod
    from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadHook

    monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: rank)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace(rank_in_group=rank, world_size=2))
    config = H3NativeIntConfig({"blocks.0.attn.qkv_proj": native_bits, "blocks.0.mlp.fc1": native_bits})
    model = object.__new__(MiniMaxH3DiTModel)
    torch.nn.Module.__init__(model)
    model.arch = MiniMaxH3DiTArchConfig(num_attention_heads=2, attention_head_dim=2, rope_inv_freq_len=1)
    model._diffusers_weights, model._strict_offline_loading = diffusers, True
    model._serialized_weight_map, model._rope_theta = {}, 10000.0
    model.blocks = torch.nn.ModuleList([torch.nn.Module()])
    model.blocks[0].attn, model.blocks[0].mlp, model.rope = torch.nn.Module(), torch.nn.Module(), torch.nn.Module()
    model.blocks[0].attn.qkv_proj = linear.QKVParallelLinear(
        4, 2, 2, bias=False, params_dtype=torch.bfloat16, quant_config=config, prefix="blocks.0.attn.qkv_proj"
    )
    model.blocks[0].mlp.fc1 = linear.MergedColumnParallelLinear(
        4, [8, 8], bias=False, params_dtype=torch.bfloat16, quant_config=config, prefix="blocks.0.mlp.fc1"
    )
    model.rope.register_buffer("inv_freq", torch.zeros(1))
    config.validate_model_targets(model)
    qkv = (
        (torch.arange(48, dtype=torch.int8).reshape(12, 4) % 16 - 8)
        if native_bits == 4
        else torch.arange(48, dtype=torch.int8).reshape(12, 4)
    )
    fc1 = (
        (torch.arange(64, dtype=torch.int8).reshape(16, 4) % 16 - 8)
        if native_bits == 4
        else torch.arange(64, dtype=torch.int8).reshape(16, 4)
    )
    qkv_s, fc1_s = torch.arange(1, 13, dtype=torch.float32).reshape(12, 1), torch.arange(1, 17, dtype=torch.float32)
    if diffusers:
        weights = [
            item
            for i, slot in enumerate("qkv")
            for rows in ([i * 2, i * 2 + 1, i * 2 + 6, i * 2 + 7],)
            for item in (
                (f"transformer_blocks.0.attn.to_{slot}.weight", qkv[rows]),
                (f"transformer_blocks.0.attn.to_{slot}.weight_scale", qkv_s[rows]),
            )
        ] + [
            ("transformer_blocks.0.ff.net.0.proj.weight", torch.cat(fc1.chunk(2)[::-1])),
            ("transformer_blocks.0.ff.net.0.proj.weight_scale", torch.cat(fc1_s.chunk(2)[::-1])),
        ]
    else:
        weights = [
            ("blocks.0.attn.qkv_proj.weight", qkv),
            ("blocks.0.attn.qkv_proj.weight_scale", qkv_s),
            ("blocks.0.mlp.fc1.weight", fc1),
            ("blocks.0.mlp.fc1.weight_scale", fc1_s),
            ("rope.inv_freq", torch.ones(1)),
        ]
    model.load_weights(weights)
    qkv_l, fc1_l = model.blocks[0].attn.qkv_proj, model.blocks[0].mlp.fc1
    q_rows = list(range(rank * 6, rank * 6 + 6))
    f_rows = list(range(rank * 4, rank * 4 + 4)) + list(range(8 + rank * 4, 12 + rank * 4))
    torch.testing.assert_close(qkv_l.weight, qkv[q_rows])
    torch.testing.assert_close(qkv_l.weight_scale, qkv_s[q_rows])
    torch.testing.assert_close(fc1_l.weight, fc1[f_rows])
    torch.testing.assert_close(fc1_l.weight_scale, fc1_s[f_rows, None])
    for layer in (qkv_l, fc1_l):
        assert isinstance(layer.quant_method, NativeIntLinearMethod)
        ow, os_ = layer.weight.clone(), layer.weight_scale.clone()
        layer.quant_method.process_weights_after_loading(layer)
        layer.quant_method.process_weights_after_loading(layer)
        if rank == 0 and not diffusers and layer is qkv_l:
            with monkeypatch.context() as mp:
                mp.setitem(sys.modules, "torch_npu", None)
                with pytest.raises(ValueError, match="same NPU"):
                    layer.quant_method.apply(layer, torch.randn(1, 4))
        actual = om.unpack_int4(layer.weight) if native_bits == 4 else layer.weight
        torch.testing.assert_close(actual[: ow.shape[0], :4], ow, rtol=0, atol=0)
        layer.bfloat16()
        assert layer.weight_scale.dtype == torch.float32
        torch.testing.assert_close(layer.weight_scale[: ow.shape[0]], os_.flatten(), rtol=0, atol=0)
        assert (
            (layer.qmm_scale is not None and layer.qmm_scale.dtype == torch.float32)
            if native_bits == 4
            else layer.qmm_scale is None
        )
    if rank == 0 and not diffusers:
        shards, meta = DistributedLayerwiseOffloadHook._shard_and_pin(
            dict(model.blocks[0].named_parameters()),
            dict(model.blocks[0].named_buffers()),
            dp_size=2,
            rank=0,
            pin_memory=False,
        )
        assert (torch.int32 if native_bits == 4 else torch.int8) in shards and torch.float32 in shards
        expected_fp32 = {"attn.qkv_proj.weight_scale", "mlp.fc1.weight_scale"} | (
            {"attn.qkv_proj.qmm_scale", "mlp.fc1.qmm_scale"} if native_bits == 4 else set()
        )
        assert {m["name"] for m in meta[torch.float32]} == expected_fp32
        for int_target, ws, err in (
            (True, [("proj.weight", torch.ones(2, 2)), ("proj.weight_scale", torch.ones(2, 1))], "requires int8"),
            (False, [("proj.weight", torch.ones(2, 2, dtype=torch.int8))], "unquantized layer"),
            (
                True,
                [
                    ("proj.weight", torch.ones(2, 2, dtype=torch.int8)),
                    ("proj.weight_scale", torch.tensor([[0.0], [1.0]])),
                ],
                "finite and positive",
            ),
        ):
            m = object.__new__(MiniMaxH3DiTModel)
            torch.nn.Module.__init__(m)
            m._strict_offline_loading, m.proj = True, torch.nn.Module()
            m.proj.weight = torch.nn.Parameter(
                torch.zeros(2, 2, dtype=torch.int8 if int_target else torch.bfloat16), requires_grad=False
            )
            if int_target:
                m.proj.weight_scale = torch.nn.Parameter(torch.ones(2, 1), requires_grad=False)
            with pytest.raises(ValueError, match=err):
                m.load_weights(ws)


@torch.no_grad()
def test_native_int_vae_packed_weight_and_stock_coexistence(tmp_path, monkeypatch):
    from tests.diffusion.models.minimax_h3.test_native_mx import _AudioCausalAttention, _VideoDtypeBoundary
    from vllm_omni.diffusion.models.minimax_h3 import native_int
    from vllm_omni.platforms.npu.quant import minimax_h3_int

    original_helper = _VideoDtypeBoundary.forward.__globals__["_linear_with_module_dtype"]
    torch.manual_seed(23)
    calls: list[torch.Tensor] = []

    def fake_int_gemm(x, weight, scale, bits, bias, logical_n, logical_k, qmm_scale=None):
        calls.append(x.detach().clone())
        unpacked = om.unpack_int4(weight) if bits == 4 else weight
        dense = unpacked[:logical_n, :logical_k].float() * scale[:logical_n].reshape(-1, 1)
        return torch.nn.functional.linear(x, dense.to(x.dtype), None if bias is None else bias.to(x.dtype))

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "torch_npu", None)
        cpu_layer = native_int.NativeIntLinear(
            torch.nn.Linear(4, 2), 8, torch.ones(2, 4, dtype=torch.int8), torch.ones(2)
        )
        with pytest.raises(ValueError, match="same NPU"):
            cpu_layer(torch.randn(1, 4))
    monkeypatch.setattr(minimax_h3_int, "native_int_linear", fake_int_gemm)
    monkeypatch.setattr(native_int, "require_native_int_device", lambda _d=None: None)
    stock_video, int_video = _VideoDtypeBoundary(), _VideoDtypeBoundary()
    stock_video.x_embedder.to(torch.float16)
    stock_video.proj_out.to(torch.float16)
    stock_audio, int_audio = _AudioCausalAttention(4, 4, 2), _AudioCausalAttention(4, 4, 2)
    v_w1 = (torch.arange(40, dtype=torch.int8).reshape(8, 5) % 16 - 8).to(torch.int8)
    v_w2 = (torch.arange(40, dtype=torch.int8).reshape(5, 8) % 16 - 8).to(torch.int8)
    v_s1, v_s2 = torch.full((8, 1), 0.25), torch.full((5, 1), 0.125)
    int_video.x_embedder.weight.copy_(v_w1.float() * v_s1)
    int_video.proj_out.weight.copy_(v_w2.float() * v_s2)
    a_w1 = (torch.arange(48, dtype=torch.int8).reshape(12, 4) % 16 - 8).to(torch.int8)
    a_w2 = (torch.arange(16, dtype=torch.int8).reshape(4, 4) % 16 - 8).to(torch.int8)
    a_s1, a_s2 = torch.full((12, 1), 0.125), torch.full((4, 1), 0.25)
    int_audio.qkv.weight.copy_(a_w1.float() * a_s1)
    int_audio.proj.weight.copy_(a_w2.float() * a_s2)
    v_t = {
        "x_embedder.weight": v_w1,
        "x_embedder.weight_scale": v_s1,
        "proj_out.weight": v_w2,
        "proj_out.weight_scale": v_s2,
    }
    v_d = {k: ("W4A4_DYNAMIC" if k.startswith("x_embedder") else "W8A8_DYNAMIC") for k in v_t}
    a_t = {"qkv.weight": a_w1, "qkv.weight_scale": a_s1, "proj.weight": a_w2, "proj.weight_scale": a_s2}
    v_cp = om.OfflineComponentCheckpoint(_cp(tmp_path / "vae_v", v_t, v_d), "native_int")
    a_cp = om.OfflineComponentCheckpoint(_cp(tmp_path / "vae_a", a_t, dict.fromkeys(a_t, "W8A8_DYNAMIC")), "native_int")
    x_vid, x_aud = torch.randn(1, 2, 5, dtype=torch.float32), torch.randn(2, 3, 4, dtype=torch.float32)
    exp_sv, exp_iv = stock_video(x_vid), int_video(x_vid)
    exp_sa, exp_ia = stock_audio(x_aud), int_audio(x_aud)
    dev = SimpleNamespace(type="npu", index=0)
    assert native_int.install_native_int_vae(int_video, v_cp, dev) == 2
    assert native_int.install_native_int_vae(int_audio, a_cp, dev) == 2
    assert _VideoDtypeBoundary.forward.__globals__["_linear_with_module_dtype"] is original_helper
    assert not hasattr(int_video.x_embedder, "weight") and hasattr(int_video.x_embedder, "packed_weight")
    assert "forward" not in stock_audio.__dict__ and "forward" in int_audio.__dict__
    torch.testing.assert_close(stock_video(x_vid), exp_sv, rtol=0, atol=0)
    torch.testing.assert_close(stock_audio(x_aud), exp_sa, rtol=0, atol=0)
    assert len(calls) == 0
    torch.testing.assert_close(int_video(x_vid), exp_iv, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(int_audio(x_aud), exp_ia, rtol=1e-5, atol=1e-5)
    assert len(calls) == 4
    s0, q0 = int_video.x_embedder.weight_scale.clone(), int_video.x_embedder.qmm_scale.clone()
    int_video.bfloat16()
    assert int_video.x_embedder.weight_scale.dtype == int_video.x_embedder.qmm_scale.dtype == torch.float32
    torch.testing.assert_close(int_video.x_embedder.weight_scale, s0, rtol=0, atol=0)
    torch.testing.assert_close(int_video.x_embedder.qmm_scale, q0, rtol=0, atol=0)
