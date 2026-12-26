# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for ModelSlim offline MiniMax-H3 MX checkpoints."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_omni.diffusion.models.minimax_h3 import native_int
from vllm_omni.diffusion.models.minimax_h3 import offline_quantization as om
from vllm_omni.quantization import npu_int, npu_mx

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


def _raises(err, fn, *args, **kwargs):
    with pytest.raises(ValueError, match=err):
        fn(*args, **kwargs)


def _int8(path, *, sharded=False, off_tag="W8A8_DYNAMIC"):
    w, s = torch.tensor([[1, -2], [3, 4]], dtype=torch.int8), torch.tensor([[0.5], [0.25]])
    b = torch.tensor([1.0, 2.0])
    t = {"proj.weight": w, "proj.weight_scale": s, "proj.weight_offset": torch.zeros(2, 1), "proj.bias": b}
    d = {"proj.weight": "W8A8_DYNAMIC", "proj.weight_scale": "W8A8_DYNAMIC", "proj.bias": "FLOAT", "version": "1.0.0"}
    return _cp(path, t, {**d, **({"proj.weight_offset": off_tag} if off_tag else {})}, sharded=sharded)


def _mx8(path, *, sharded=False):
    w, s = torch.ones(2, 32, dtype=torch.float8_e4m3fn), torch.tensor([[126], [128]], dtype=torch.uint8)
    t = {"proj.weight": w, "proj.weight_scale": s, "proj.bias": torch.tensor([1.0, 2.0])}
    d = {"proj.weight": "W8A8_MXFP8", "proj.weight_scale": "W8A8_MXFP8", "proj.bias": "FLOAT", "version": "1.0.0"}
    return _cp(path, t, d, sharded=sharded)


def test_mx_reconstruction_and_loading(tmp_path, monkeypatch):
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
    monkeypatch.setattr(om, "require_native_mx_device", lambda _d=None: None)
    w1, s1 = torch.full((1, 16), 0x22, dtype=torch.uint8), torch.full((1, 1), 126, dtype=torch.uint8)
    for sc in ("W4A4_MXFP4_DUALSCALE", "W4A4_MXFP4"):
        t = {"proj.weight": w1, "proj.weight_scale": s1}
        cp = om.OfflineComponentCheckpoint(_cp(tmp_path / sc, t, dict.fromkeys(t, sc)))
        torch.testing.assert_close(dict(cp.iter_weights())["proj.weight"], torch.full((1, 32), 0.5))
    w2, s2 = torch.full((2, 32), 0x22, dtype=torch.uint8), torch.tensor([[126, 127], [128, 125]], dtype=torch.uint8)
    ds = torch.tensor([[[0.3], [0.7]], [[1.1], [1.9]]])
    dt = {"proj.weight": w2, "proj.weight_scale": s2, "proj.weight_dual_scale": ds}
    p = _cp(tmp_path / "mx4", dt, dict.fromkeys(dt, "W4A4_MXFP4_DUALSCALE"))
    cp = om.resolve_offline_components({"path": str(p), "execution_mode": "native_mx"})["transformer"]
    act = dict(cp.iter_weights())
    assert set(act) == {"proj.weight"}
    torch.testing.assert_close(act["proj.weight"], torch.tensor([[0.15, 0.7], [2.2, 0.475]]).repeat_interleave(32, 1))
    for alias in (False, True):
        ip = _mx8(tmp_path / f"idx_{alias}", sharded=True)
        orig = ip / "quant_model_weights.safetensors.index.json"
        (ip / "backup.safetensors.index.json").write_bytes(orig.read_bytes())
        if not alias:
            orig.unlink()
        save_file({"proj.bias": torch.zeros(2)}, str(ip / "unused.safetensors"))
        assert set(dict(om.OfflineComponentCheckpoint(ip).iter_weights())) == {"proj.weight", "proj.bias"}


def test_npu_family_and_mode_selection(tmp_path, monkeypatch):
    assert npu_mx.is_ascend_a5_name("Ascend950PR_958b") and not npu_mx.is_ascend_a5_name("Ascend910B2")
    assert npu_mx.npu_quant_family("Ascend950PR_958b") == "mx"
    assert npu_mx.npu_quant_family("Ascend910_9392") == npu_mx.npu_quant_family("Ascend910C") == "int"
    for bad in ("Ascend910B2", "Ascend310P"):
        _raises("unsupported", npu_mx.npu_quant_family, bad)
    p, ip = _mx8(tmp_path / "mx", sharded=True), _int8(tmp_path / "int", sharded=True)
    res, dev = om.resolve_offline_components, SimpleNamespace(type="npu", index=0)
    mx_g, int_g = npu_mx.require_native_mx_device, npu_mx.require_native_int_device
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    _raises(r"torch_npu.*dequantize", res, {"path": str(p)})
    for guard in (mx_g, int_g):
        _raises("compatible Ascend NPU", guard, torch.device("cpu"))
    try:
        for name, ok_m, bad_m, ok_p, bad_p, ok_g, bad_g, err in (
            ("Ascend910_9392", "native_int", "native_mx", ip, p, int_g, mx_g, "requires dynamic INT4/INT8"),
            ("Ascend950PR_958b", "native_mx", "native_int", p, ip, mx_g, int_g, "requires MXFP8/MXFP4"),
        ):
            npu_mx._device_quant_family.cache_clear()
            fake = SimpleNamespace(npu=SimpleNamespace(current_device=lambda: 0, get_device_name=lambda _i, n=name: n))
            monkeypatch.setitem(sys.modules, "torch_npu", fake)
            _raises("incompatible", bad_g, dev)
            ok_g(dev)
            assert res({"path": str(ok_p)})["transformer"].execution_mode == ok_m
            _raises(err, res, {"path": str(bad_p), "execution_mode": ok_m})
            _raises("incompatible", res, {"path": str(ok_p), "execution_mode": bad_m})
    finally:
        npu_mx._device_quant_family.cache_clear()
    assert res({"path": str(p), "execution_mode": "dequantize"})["transformer"].schemes == {"W8A8_MXFP8"}
    _raises("offline execution_mode", res, {"path": str(p), "execution_mode": "native"})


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
        _raises(err, om.OfflineComponentCheckpoint, cp_dir)
    s1, w_ok = torch.full((1, 1), 126, dtype=u8), torch.ones((1, 32), dtype=f8)
    base, dk, ds1 = {"proj.weight": w_ok, "proj.weight_scale": s1}, "proj.weight_dual_scale", torch.full((1, 1, 1), 2.0)
    md = dict.fromkeys(base, "W8A8_MXFP8")
    t2 = {f"{p}.weight": torch.ones((2, 32), dtype=f8) for p in ("a", "b")}
    t2 |= {f"{p}.weight_scale": torch.full((2, 1), 128, dtype=u8) for p in ("a", "b")}
    t2f = {**t2, "b.weight": torch.ones((2, 32), dtype=torch.bfloat16)}
    d2, oerr = dict.fromkeys(t2, "W8A8_MXFP8"), r"b\.weight_scale: W8A8_MXFP8 scale requires matching b\.weight"
    t4 = {"proj.weight": torch.full((1, 16), 0x22, dtype=u8), "proj.weight_scale": s1}
    d4, t8 = {**dict.fromkeys(t4, "W4A4_MXFP4_DUALSCALE"), dk: "W4A4_MXFP4_DUALSCALE"}, {**base, dk: ds1}
    cases = [
        *(
            (f"bad_{sc}", {"proj.weight": torch.ones(2, 2)}, {"proj.weight": sc}, "unsupported")
            for sc in ("W8A8", "W4A8")
        ),
        ("d4", t4, d4, "weight_dual_scale"),
        ("d8", t8, dict.fromkeys(t8, "W8A8_MXFP8"), "weight_dual_scale"),
        ("ds_flt", {**t4, dk: ds1}, {**d4, dk: "FLOAT"}, "weight_dual_scale"),
        ("undesc_f", t2f, {k: v for k, v in d2.items() if k != "b.weight"}, oerr),
        ("unbacked", {k: v for k, v in t2.items() if k != "b.weight"}, d2, oerr),
        ("s_miss", t2, {k: v for k, v in d2.items() if k != "b.weight_scale"}, r"b\.weight: missing or invalid"),
        ("s_flt", t2, {**d2, "b.weight_scale": "FLOAT"}, r"b\.weight: missing or invalid"),
        (
            "mx_off",
            {**base, "proj.weight_offset": torch.ones(1, 1)},
            {**md, "proj.weight_offset": "W8A8_MXFP8"},
            "W8A8",
        ),
    ]
    for kind, shp in (("weight", (1, 32)), ("bias", (1,))):
        tm = {**base, f"raw.{kind}": torch.ones(shp, dtype=u8)}
        cases.append((f"flt_{kind}_exp", tm, {**md, f"raw.{kind}": "FLOAT"}, f"FLOAT {kind} requires floating-point"))
        cases.append((f"flt_{kind}_miss", tm, md, f"FLOAT {kind} requires floating-point"))
    for tag, t, d, err in cases:
        _raises(err, om.OfflineComponentCheckpoint, _cp(tmp_path / tag, t, d))
    _raises("finite E8M0", om.reconstruct_mx_weight, torch.ones(1, 32), torch.full((1, 1), 255, dtype=u8))
    nan, sm = float("nan"), torch.tensor([[254]], dtype=u8)
    for tag, t, d, err in (
        ("nf0", {"proj.weight": torch.tensor([[nan]], dtype=f8), "proj.weight_scale": s1}, md, r"proj\.weight"),
        ("nf1", {"proj.weight": torch.tensor([[4.0]], dtype=f8), "proj.weight_scale": sm}, md, r"proj\.weight"),
        ("nf2", {**base, "proj.bias": torch.tensor([nan])}, {**md, "proj.bias": "FLOAT"}, r"proj\.bias"),
    ):
        with pytest.raises(ValueError, match=f"{err}: weight must be finite"):
            dict(om.OfflineComponentCheckpoint(_cp(tmp_path / tag, t, d)).iter_weights())


def test_strict_transformer_loading_and_lora_rejection(tmp_path, monkeypatch):
    from vllm.lora.request import LoRARequest
    from vllm.model_executor.layers.linear import ReplicatedLinear

    from vllm_omni.diffusion.data import OmniDiffusionConfig as Cfg
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline as Pipe
    from vllm_omni.lora.manager import DiffusionLoRAManager

    def mk():
        m = object.__new__(MiniMaxH3DiTModel)
        torch.nn.Module.__init__(m)
        m._strict_offline_loading, m.proj = True, torch.nn.Linear(2, 2, dtype=torch.bfloat16)
        return m

    w, b, m = torch.arange(4, dtype=torch.float32).reshape(2, 2), torch.tensor([1.0, 2.0]), mk()
    assert m.load_weights([("proj.weight", w), ("proj.bias", b)]) == {"proj.weight", "proj.bias"}
    torch.testing.assert_close(m.proj.bias, b.bfloat16())
    for ws, err in (
        ([("proj.weight", w)], "incomplete"),
        ([("proj.weight", w), ("proj.bias", b), ("x.weight", w)], "no model parameter"),
        ([("proj.weight", w), ("proj.bias", b), ("proj.weight", w)], "duplicate"),
        ([("proj.bias", torch.full((2,), 3.401e38))], r"proj\.bias: offline weight is non-finite"),
        ([("proj.weight", torch.full((2, 2), float("nan")))], r"proj\.weight: offline weight is non-finite"),
    ):
        _raises(err, mk().load_weights, ws)
    cfg = {"offline_quantization": {"path": str(_mx8(tmp_path / "mx")), "execution_mode": "dequantize"}}
    for lp, app in ((str(tmp_path), "runtime"), (None, "merged"), (str(tmp_path), "startup-merge")):
        c = Cfg(model=str(tmp_path), additional_config=cfg, lora_path=lp, lora_application=app)
        _raises("do not support LoRA", Pipe, od_config=c)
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
            _raises("do not support LoRA", fn)
        assert mgr._registered_adapters == {}
    bad_dec = {
        "offline_quantization": {"components": {"video_vae": str(tmp_path / "mx")}, "execution_mode": "dequantize"},
        "lightvae_decoder_path": "unused",
    }
    _raises("replacement decoders", Pipe, od_config=Cfg(model=str(tmp_path), additional_config=bad_dec))
    bad_tf = {**cfg, "transformer_checkpoint": "unused"}
    _raises("transformer_checkpoint", Pipe, od_config=Cfg(model=str(tmp_path), additional_config=bad_tf))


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

    def _rec(tag: str) -> int:
        events.append(f"{component}.{tag}")
        return 1

    monkeypatch.setattr(native_mx, "install_native_mx_vae", lambda *_a: _rec("mx"))
    monkeypatch.setattr(native_int, "install_native_int_vae", lambda *_a: _rec("int"))
    cls = vae_module.MiniMaxH3VideoVAE if component == "video" else vae_module.MiniMaxH3AudioVAE
    cls("unused", device=SimpleNamespace(type="npu"), offline_checkpoint=SimpleNamespace(execution_mode=mode))
    assert events == [f"{component}.to:cpu", f"{component}.{mode.removeprefix('native_')}", f"{component}.to:npu"]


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


def test_int4_packing_streams_and_vae_install(tmp_path, monkeypatch):
    import inspect

    from vllm_omni.platforms.npu.quant.minimax_h3_int import pack_int4, prepare_integer_weight

    assert "diffusion.models.minimax_h3" not in inspect.getsource(npu_int)
    codes = (torch.arange(9 * 32).reshape(9, 32) % 16 - 8).to(torch.int8)
    packed = pack_int4(codes)
    assert (packed[0, 0].item(), packed[0, 1].item()) == (-19088744, 1985229328)
    assert packed[3:].storage_offset() > 0 and torch.equal(om.unpack_int4(packed[3:]), codes[3:])
    bad_p = (torch.full((2, 32), 8, dtype=torch.int8), torch.zeros(2, 32, dtype=torch.int32))
    for bad in (*bad_p, torch.zeros(2, 31, dtype=torch.int8)):
        _raises(None, pack_int4, bad)
    for bits, k in ((4, 5), (4, 4096), (8, 65)):
        q = (torch.arange(7 * k).reshape(7, k) % 16 - 8).to(torch.int8)
        s = torch.tensor([0.100003, 0.03, 7.01, 1e-6, 0.5, 100.0, 0.002003])
        w, scales, qs = prepare_integer_weight(q, s, bits)
        act = om.unpack_int4(w) if bits == 4 else w
        assert torch.equal(act[:7, :k], q) and not torch.count_nonzero(act[7:]) and not torch.count_nonzero(act[:, k:])
        assert torch.equal(scales[:7], s)
        if bits == 4:
            assert qs is not None and torch.all(act.to(torch.float64).abs().sum(1) * 8 * qs <= 16384)
            acc = (torch.arange(k) % 16 - 8).to(torch.float64) @ act[:7, :k].double().T
            res = (acc * qs[:7]).half().float() * (scales[:7] / qs[:7])
            torch.testing.assert_close(res, acc.float() * s, rtol=1e-3, atol=1e-6)
    for pk in (False, True):
        q, s = codes[:3], torch.tensor([[0.00010003], [0.31531], [1.000007]])
        t = {"proj.weight": pack_int4(q) if pk else q, "proj.weight_scale": s}
        cp = om.OfflineComponentCheckpoint(
            _cp(tmp_path / f"i4_{pk}", t, dict.fromkeys(t, "W4A4_DYNAMIC")), "native_int"
        )
        w, sc = cp.integer_weight("proj.weight")
        assert torch.equal(w, q) and torch.equal(sc, s) and torch.equal(dict(cp.iter_weights())["proj.weight"], q)
        torch.testing.assert_close(dict(cp.iter_weights(dequantize=True))["proj.weight"], q.float() * s)
    exp8 = torch.tensor([[0.5, -1.0], [0.75, 1.0]])
    monkeypatch.setattr(npu_mx, "resolve_npu_quant_family", lambda *_: "int")
    for tag in ("W8A8_DYNAMIC", "FLOAT", None):
        cp8 = om.OfflineComponentCheckpoint(_int8(tmp_path / f"i8_{tag}", sharded=not tag, off_tag=tag), "native_int")
        nat, dq = dict(cp8.iter_weights()), dict(cp8.iter_weights(dequantize=True))
        assert set(nat) == {"proj.weight", "proj.weight_scale", "proj.bias"} and nat["proj.weight"].dtype == torch.int8
        assert set(dq) == {"proj.weight", "proj.bias"} and torch.allclose(dq["proj.weight"], exp8)
        vae = torch.nn.ModuleDict({"proj": torch.nn.Linear(2, 2)})
        orig_w = vae.proj.weight.clone()
        om.load_offline_vae_weights(vae, cp8)
        assert torch.equal(vae.proj.weight, orig_w) and torch.equal(vae.proj.bias, torch.tensor([1.0, 2.0]))
        assert native_int.install_native_int_vae(vae, cp8, SimpleNamespace(type="npu")) == 1
        assert isinstance(vae.proj, npu_int.NativeIntLinear) and not hasattr(vae.proj, "weight")
    vae.bfloat16()
    assert vae.proj.packed_weight.dtype == torch.int8 and vae.proj.weight_scale.dtype == torch.float32
    torch.testing.assert_close(vae.proj.weight_scale[:2], torch.tensor([0.5, 0.25]))
    _raises("does not match", om.load_offline_vae_weights, torch.nn.ModuleDict({"proj": torch.nn.Linear(4, 2)}), cp8)
    z2, o2 = torch.zeros(2, 32, dtype=torch.int8), torch.ones(2, 1)
    for kind, q, s, extra in (
        ("scale", z2, torch.tensor([[0.0], [1.0]]), {}),
        ("offset", z2, o2, {"proj.weight_offset": torch.tensor([[1.0], [0.0]])}),
        ("static", z2, o2, {"proj.quant_bias": torch.zeros(2)}),
        ("range", torch.full((2, 32), 8, dtype=torch.int8), o2, {}),
    ):
        t = {"proj.weight": q, "proj.weight_scale": s, **extra}
        desc = {k: "W4A4_DYNAMIC" if k.startswith("proj.w") else "FLOAT" for k in t}
        bad_dir = _cp(tmp_path / f"bad_{kind}", t, desc)
        _raises(None, lambda c=bad_dir: dict(om.OfflineComponentCheckpoint(c, "native_int").iter_weights()))
    orphan_tensors = {"ok.weight": z2, "ok.weight_scale": o2, "miss.weight_offset": torch.zeros(2, 1)}
    orphan_description = {"ok.weight": "W4A4_DYNAMIC", "ok.weight_scale": "W4A4_DYNAMIC", "miss.weight": "W4A4_DYNAMIC"}
    orphan_dir = _cp(tmp_path / "orphan", orphan_tensors, orphan_description)
    _raises("invalid integer weight_offset", om.OfflineComponentCheckpoint, orphan_dir)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("diffusers", [False, True])
@pytest.mark.parametrize("native_bits", [4, 8])
def test_serialized_int_tp_loaders_and_dlo_bucketing(tmp_path, monkeypatch, rank, diffusers, native_bits):
    import vllm.distributed.parallel_state as parallel_state
    import vllm.model_executor.layers.linear as linear

    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTArchConfig, MiniMaxH3DiTModel
    from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadHook

    monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: rank)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace(rank_in_group=rank, world_size=2))
    scheme = "W4A4_DYNAMIC" if native_bits == 4 else "W8A8_DYNAMIC"
    qkv, fc1 = torch.arange(48, dtype=torch.int8).reshape(12, 4), torch.arange(64, dtype=torch.int8).reshape(16, 4)
    if native_bits == 4:
        qkv, fc1 = qkv % 16 - 8, fc1 % 16 - 8
    qkv_s, fc1_s = torch.arange(1, 13, dtype=torch.float32).reshape(12, 1), torch.arange(1, 17, dtype=torch.float32)
    p0, p1 = "blocks.0.attn.qkv_proj", "blocks.0.mlp.fc1"
    if diffusers:
        t0, t1 = "transformer_blocks.0.attn.to_", "transformer_blocks.0.ff.net.0.proj"
        ws = [
            (f"{t0}{s}.{k}", v[r].squeeze(-1) if k == "weight_scale" else v[r])
            for i, s in enumerate("qkv")
            for r in ([i * 2, i * 2 + 1, i * 2 + 6, i * 2 + 7],)
            for k, v in (("weight", qkv), ("weight_scale", qkv_s))
        ]
        ws += [(f"{t1}.weight", torch.cat(fc1.chunk(2)[::-1])), (f"{t1}.weight_scale", torch.cat(fc1_s.chunk(2)[::-1]))]
    else:
        ws = [(f"{p0}.weight", qkv), (f"{p0}.weight_scale", qkv_s), ("rope.inv_freq", torch.ones(1))]
        ws += [(f"{p1}.weight", fc1), (f"{p1}.weight_scale", fc1_s)]
    desc = {k: "FLOAT" if k == "rope.inv_freq" else scheme for k, _ in ws}
    cp = om.OfflineComponentCheckpoint(
        _cp(tmp_path / f"t{rank}{int(diffusers)}{native_bits}", dict(ws), desc), "native_int"
    )
    cfg = native_int.H3NativeIntConfig.from_checkpoint(cp)
    m = object.__new__(MiniMaxH3DiTModel)
    torch.nn.Module.__init__(m)
    m.arch = MiniMaxH3DiTArchConfig(num_attention_heads=2, attention_head_dim=2, rope_inv_freq_len=1)
    m._diffusers_weights, m._strict_offline_loading, m._serialized_weight_map, m._rope_theta = diffusers, True, {}, 1e4
    kw = {"bias": False, "params_dtype": torch.bfloat16, "quant_config": cfg}
    b0 = torch.nn.Module()
    b0.attn = torch.nn.ModuleDict({"qkv_proj": linear.QKVParallelLinear(4, 2, 2, prefix=p0, **kw)})
    b0.mlp = torch.nn.ModuleDict({"fc1": linear.MergedColumnParallelLinear(4, [8, 8], prefix=p1, **kw)})
    m.rope, m.blocks = torch.nn.Module(), torch.nn.ModuleList([b0])
    m.rope.register_buffer("inv_freq", torch.zeros(1))
    cfg.validate_model_targets(m)
    m.load_weights(cp.iter_weights())
    qkv_l, fc1_l = b0.attn.qkv_proj, b0.mlp.fc1
    qr = list(range(rank * 6, rank * 6 + 6))
    fr = list(range(rank * 4, rank * 4 + 4)) + list(range(8 + rank * 4, 12 + rank * 4))
    assert torch.equal(qkv_l.weight, qkv[qr]) and torch.equal(qkv_l.weight_scale, qkv_s[qr])
    assert torch.equal(fc1_l.weight, fc1[fr]) and torch.equal(fc1_l.weight_scale, fc1_s[fr, None])
    for layer in (qkv_l, fc1_l):
        assert isinstance(layer.quant_method, npu_int.NativeIntLinearMethod)
        ow, os_ = layer.weight.clone(), layer.weight_scale.clone()
        layer.quant_method.process_weights_after_loading(layer)
        layer.quant_method.process_weights_after_loading(layer)
        if rank == 0 and not diffusers and layer is qkv_l:
            with monkeypatch.context() as mp:
                mp.setitem(sys.modules, "torch_npu", None)
                _raises("same NPU", layer.quant_method.apply, layer, torch.randn(1, 4))
        act = om.unpack_int4(layer.weight) if native_bits == 4 else layer.weight
        layer.bfloat16()
        assert layer.weight_scale.dtype == torch.float32 and torch.equal(act[: ow.shape[0], :4], ow)
        assert torch.equal(layer.weight_scale[: ow.shape[0]], os_.flatten())
        lqs = layer.qmm_scale
        assert (lqs is not None and lqs.dtype == torch.float32) if native_bits == 4 else lqs is None
    if rank == 0 and diffusers and native_bits == 4:
        mix_d = {**desc, f"{t0}q.weight": "W8A8_DYNAMIC", f"{t0}q.weight_scale": "W8A8_DYNAMIC"}
        mix_cp = om.OfflineComponentCheckpoint(_cp(tmp_path / "mix", dict(ws), mix_d), "native_int")
        _raises("share one delivery scheme", native_int.H3NativeIntConfig.from_checkpoint, mix_cp)
    if rank == 0 and not diffusers:
        shards, meta = DistributedLayerwiseOffloadHook._shard_and_pin(
            dict(b0.named_parameters()), dict(b0.named_buffers()), dp_size=2, rank=0, pin_memory=False
        )
        assert (torch.int32 if native_bits == 4 else torch.int8) in shards and torch.float32 in shards
        qmm = {"attn.qkv_proj.qmm_scale", "mlp.fc1.qmm_scale"} if native_bits == 4 else set()
        assert {x["name"] for x in meta[torch.float32]} == {"attn.qkv_proj.weight_scale", "mlp.fc1.weight_scale"} | qmm
        w_i8, w_f, o21 = torch.ones(2, 2, dtype=torch.int8), torch.ones(2, 2), torch.ones(2, 1)
        for int_t, items, err in (
            (True, [("proj.weight", w_f), ("proj.weight_scale", o21)], "requires int8"),
            (False, [("proj.weight", w_i8)], "unquantized layer"),
            (True, [("proj.weight", w_i8), ("proj.weight_scale", torch.tensor([[0.0], [1.0]]))], "finite and positive"),
        ):
            bm = object.__new__(MiniMaxH3DiTModel)
            torch.nn.Module.__init__(bm)
            bm._strict_offline_loading, bm.proj = True, torch.nn.Module()
            bm.proj.weight = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.int8 if int_t else torch.bfloat16), False)
            if int_t:
                bm.proj.weight_scale = torch.nn.Parameter(o21.clone(), False)
            _raises(err, bm.load_weights, items)


@torch.no_grad()
def test_native_int_vae_packed_weight_and_stock_coexistence(tmp_path, monkeypatch):
    from tests.diffusion.models.minimax_h3.test_native_mx import _AudioCausalAttention, _VideoDtypeBoundary
    from vllm_omni.platforms.npu.quant import minimax_h3_int

    orig_h = _VideoDtypeBoundary.forward.__globals__["_linear_with_module_dtype"]
    torch.manual_seed(23)
    calls: list[torch.Tensor] = []

    def fake_gemm(x, w, s, bits, bias, ln, lk, qs=None):
        calls.append(x.detach().clone())
        dense = (om.unpack_int4(w) if bits == 4 else w)[:ln, :lk].float() * s[:ln].reshape(-1, 1)
        return torch.nn.functional.linear(x, dense.to(x.dtype), None if bias is None else bias.to(x.dtype))

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "torch_npu", None)
        c_lin = npu_int.NativeIntLinear(torch.nn.Linear(4, 2), 8, torch.ones(2, 4, dtype=torch.int8), torch.ones(2))
        _raises("same NPU", c_lin, torch.randn(1, 4))
    monkeypatch.setattr(minimax_h3_int, "native_int_linear", fake_gemm)
    monkeypatch.setattr(native_int, "require_native_int_device", lambda _d=None: None)
    sv, iv = _VideoDtypeBoundary(), _VideoDtypeBoundary()
    sa, ia = _AudioCausalAttention(4, 4, 2), _AudioCausalAttention(4, 4, 2)
    sv.x_embedder.to(torch.float16)
    sv.proj_out.to(torch.float16)
    (vw1, vs1), (vw2, vs2), (aw1, as1), (aw2, as2) = (
        (torch.arange(r * c, dtype=torch.int8).reshape(r, c) % 16 - 8, torch.full((r, 1), s))
        for r, c, s in ((8, 5, 0.25), (5, 8, 0.125), (12, 4, 0.125), (4, 4, 0.25))
    )
    for mod_, w_, s_ in ((iv.x_embedder, vw1, vs1), (iv.proj_out, vw2, vs2), (ia.qkv, aw1, as1), (ia.proj, aw2, as2)):
        mod_.weight.copy_(w_.float() * s_)
    vt = {"x_embedder.weight": vw1, "x_embedder.weight_scale": vs1}
    vt |= {"proj_out.weight": vw2, "proj_out.weight_scale": vs2}
    vd = {k: ("W4A4_DYNAMIC" if k.startswith("x_embedder") else "W8A8_DYNAMIC") for k in vt}
    at = {"qkv.weight": aw1, "qkv.weight_scale": as1, "proj.weight": aw2, "proj.weight_scale": as2}
    vcp = om.OfflineComponentCheckpoint(_cp(tmp_path / "vae_v", vt, vd), "native_int")
    acp = om.OfflineComponentCheckpoint(_cp(tmp_path / "vae_a", at, dict.fromkeys(at, "W8A8_DYNAMIC")), "native_int")
    xv, xa, dev = torch.randn(1, 2, 5), torch.randn(2, 3, 4), SimpleNamespace(type="npu", index=0)
    esv, eiv, esa, eia = sv(xv), iv(xv), sa(xa), ia(xa)
    assert native_int.install_native_int_vae(iv, vcp, dev) == 2 and native_int.install_native_int_vae(ia, acp, dev) == 2
    assert _VideoDtypeBoundary.forward.__globals__["_linear_with_module_dtype"] is orig_h
    assert not hasattr(iv.x_embedder, "weight") and hasattr(iv.x_embedder, "packed_weight")
    sa.qkv.register_buffer("packed_weight", torch.zeros(1))
    native_int._install_native_audio_attention(sa)
    assert "forward" not in sa.__dict__ and "forward" in ia.__dict__
    assert torch.equal(sv(xv), esv) and torch.equal(sa(xa), esa) and not calls
    for a, b in ((iv(xv), eiv), (ia(xa), eia)):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    assert len(calls) == 4
    s0, q0 = iv.x_embedder.weight_scale.clone(), iv.x_embedder.qmm_scale.clone()
    iv.bfloat16()
    assert iv.x_embedder.weight_scale.dtype == iv.x_embedder.qmm_scale.dtype == torch.float32
    assert torch.equal(iv.x_embedder.weight_scale, s0) and torch.equal(iv.x_embedder.qmm_scale, q0)
