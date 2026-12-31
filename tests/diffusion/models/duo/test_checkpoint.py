# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contract tests for Duo 1.2 & 1.0 bundles, DCP export, adapters, deploy, and codec."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace as Ns
from unittest.mock import MagicMock

import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3Audio
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.distributed.checkpoint import FileSystemWriter, save
from vllm.model_executor.layers.linear import ColumnParallelLinear

from tools.export_duo_causal_adapter import check_realization_load, export_dcp_adapter
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.resolver import resolve_omni_config
from vllm_omni.diffusion.models.duo import bundle as bundle_mod
from vllm_omni.diffusion.models.duo import checkpoint as ckpt_mod
from vllm_omni.diffusion.models.duo import codec as codec_mod
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _reorder_grouped_qkv_to_qkv
from vllm_omni.diffusion.registry import _DIFFUSION_PRE_PROCESS_FUNCS

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _wj(path: Path, obj: object) -> bytes:
    raw = json.dumps(obj).encode()
    path.write_bytes(raw)
    return raw


def _ccfg(ch: int, **kw) -> dict[str, object]:
    return {"latent_channels": ch, "latents_mean": [0.0] * ch, "latents_std": [1.0] * ch, **kw}


def _make_bundle(root: Path, ver: str = "1.2", *, monkeypatch=None, real_dcp: bool = False) -> Path:
    name, real = f"Duo-{ver}-causal-base", root / "realization"
    bb, dcp, vd, ad = real / "backbone", real / "dcp", root / "codec/video_vae", root / "codec/audio_vae"
    for d in (bb, dcp, vd, ad):
        d.mkdir(parents=True, exist_ok=True)
    rel = {"complete_bundle": True, "dependency": None, "name": name, "realization": "realization"}
    _wj(root / "release.json", {**rel, "schema": "duo-release-v1"})
    m_cfg = {**bundle_mod.DUO_EXPECTED_GEOMETRY, "patch_size": [1, 2, 2], "rope_theta": 10000.0}
    bb_doc = {bundle_mod._BB_KEYS.get(k, k): v for k, v in m_cfg.items() if k != "rope_theta"}
    cfg_b = _wj(bb / "config.json", {"_class_name": "MiniMaxH3DiTModel", **bb_doc})
    idx_b = _wj(bb / "model.safetensors.index.json", {"weight_map": {"rope.inv_freq": "shard.safetensors"}})
    (bb / "shard.safetensors").write_bytes(b"shard")
    if real_dcp:
        sd = {"models.student.role_embeddings.weight": torch.zeros((2, 5376)), "optimizer.step": torch.ones(1)}
        for m in bundle_mod.DUO_EXPECTED_LORA_MODULES:
            out_dim = 16 if m.endswith("ff.net.0.proj") else 8
            sd[f"models.student.{m}.lora_A.default.weight"] = torch.full((128, 8), 0.01)
            sd[f"models.student.{m}.lora_B.default.weight"] = (
                torch.arange(out_dim * 128, dtype=torch.float32).reshape(out_dim, 128) * 1e-4
            )
        save(sd, storage_writer=FileSystemWriter(str(dcp)), no_dist=True)
    else:
        (dcp / ".metadata").write_bytes(b"dcp-meta")
        (dcp / "__0_0.distcp").write_bytes(b"dcp-data")
    fmap = {
        f"dcp/{p.name}": {"sha256": _sha(p.read_bytes()), "size": p.stat().st_size}
        for p in sorted(dcp.iterdir())
        if p.is_file()
    }
    vb, ab = b"video-weights", b"audio-weights"
    (vd / "model.safetensors").write_bytes(vb)
    if ver == "1.2":
        _wj(vd / "config.json", _ccfg(24))
        _wj(ad / "config.json", _ccfg(32, auto_map={"AutoModel": "w.A"}))
        (ad / "model.safetensors").write_bytes(ab)
        (root / "intent_adapter").mkdir(parents=True, exist_ok=True)
        (root / "intent_adapter" / bundle_mod.DUO_1_2_INTENT_C2_FILENAME).write_bytes(b"c2-weights")
        if monkeypatch is not None:
            monkeypatch.setattr(bundle_mod, "DUO_1_2_INTENT_C2_SHA256", _sha(b"c2-weights"))
            monkeypatch.setattr(bundle_mod, "DUO_1_2_AUDIO_WRAPPER_WEIGHT_SHA256", _sha(ab))
    else:
        (ad / "diffusion_pytorch_model.safetensors").write_bytes(ab)
    proto = bundle_mod.DUO_1_0_PROTOCOL_MANIFEST_SHA256 if ver == "1.0" else bundle_mod.DUO_1_2_PROTOCOL_MANIFEST_SHA256
    isha = bundle_mod.DUO_1_0_INTENT_ADAPTER_SHA256 if ver == "1.0" else bundle_mod.DUO_1_2_INTENT_ADAPTER_SHA256
    decfg = (
        {"base_model": "ref2va", "conversion_version": 1, "enabled": True, "rank": 64, "scale": 1.0, "sha256": "a" * 64}
        if ver == "1.0"
        else None
    )
    id_i = {
        "adapter_weights": {"adapter_model.safetensors": isha},
        "chunk_token": "<chunk_708>",
        "fps": 24,
        "frames_per_block": 17,
        "protocol_manifest_sha256": proto,
    }
    cw = {"model.safetensors": _sha(vb), "diffusion_pytorch_model.safetensors": _sha(ab)}
    id_c = {**bundle_mod._CODEC_SCALARS, "frame_spans": [1, 4, 4, 4, 4], "weights": cw}
    id_r = {"condition_dropout": 0.0, "mode": "lora", "role_embedding": False}
    base = {"format": "original_duo", "path": "backbone", "config_sha256": _sha(cfg_b), "index_sha256": _sha(idx_b)}
    lora = {"alpha": 128, "modules": list(bundle_mod.DUO_EXPECTED_LORA_MODULES), "rank": 128}
    stu = {
        "mode": "lora",
        "role_embedding": False,
        "decfg": decfg,
        "storage": {"format": "dcp"},
        "config": m_cfg,
        "lora": lora,
        "base": base,
    }
    doc = {
        "checkpoint_id": name,
        "format": "duo-release-dcp-v1",
        "stage": "causal",
        "release": {"name": name, "realization_storage": "dcp"},
        "inference": {"flow_shift": 1.0, "sampling_steps": 50},
        "files": fmap,
        "identity": {"realization": id_r, "intent": id_i, "codec": id_c},
        "models": {"student": stu},
    }
    _wj(real / "complete.json", doc)
    return root


class _FakeLin(ColumnParallelLinear):
    def __init__(self, i: int, o: int, *, dtype=torch.bfloat16, tp: int = 1, rank: int = 0, fc1: bool = False):
        nn.Module.__init__(self)
        self.input_size, self.output_size, self.tp_size, self.tp_rank, self.gather_output = i, o, tp, rank, False
        self.weight = nn.Parameter(torch.zeros((o // tp, i), dtype=dtype), requires_grad=False)
        if tp > 1 or fc1:

            def _load(param, loaded, shard_id=None):
                part, h = loaded.chunk(tp, dim=0)[rank], param.shape[0] // 2
                dst = param.data[shard_id * h : (shard_id + 1) * h] if fc1 and shard_id is not None else param.data
                dst.copy_(part)

            self.weight.weight_loader = _load


class _TinyFullDuoModel(nn.Module):
    def __init__(self, *, tp: int = 1, rank: int = 0):
        super().__init__()
        self.arch = Ns(num_attention_heads=2, attention_head_dim=4, rope_inv_freq_len=8)
        self.rope = nn.Module()
        self.rope.register_buffer("inv_freq", torch.zeros(8))
        self.role_embeddings = nn.Embedding(2, 5376, dtype=torch.float32)
        self.role_embedding_enabled = self._realization_base_loaded = self._realization_adapter_loaded = False
        self.adaln_invalidations = 0
        self.video_patch_proj = _FakeLin(8, 8, dtype=torch.float32)
        self.audio_patch_proj = _FakeLin(8, 8, dtype=torch.float32)
        self.condition_proj = _FakeLin(8, 8)
        self.final_layer = nn.Module()
        self.final_layer.video_out = _FakeLin(8, 8, dtype=torch.float32)
        self.final_layer.audio_out = _FakeLin(8, 8, dtype=torch.float32)

        def _blk():
            b = nn.Module()
            b.attn, b.mlp = nn.Module(), nn.Module()
            b.attn.qkv_proj, b.attn.out_proj = _FakeLin(8, 24, tp=tp, rank=rank), _FakeLin(8, 8, tp=tp, rank=rank)
            b.mlp.fc1, b.mlp.fc2 = _FakeLin(8, 16, tp=tp, rank=rank, fc1=True), _FakeLin(8, 8, tp=tp, rank=rank)
            return b

        self.token_refiner = nn.Module()
        self.token_refiner.blocks = nn.ModuleList([_blk() for _ in range(2)])
        self.blocks = nn.ModuleList([_blk() for _ in range(50)])

    def invalidate_adaln_cache(self):
        self.adaln_invalidations += 1

    def post_load_weights(self):
        return None


def _base_stream(model: _TinyFullDuoModel, qkv0=None, fc1_0=None):
    sp = {"blocks.0.attn.qkv_proj.weight": qkv0, "blocks.0.mlp.fc1.weight": fc1_0}
    out = [("rope.inv_freq", ckpt_mod.canonical_rope(model.arch))]
    for n, p in model.named_parameters():
        if n != "role_embeddings.weight":
            m = model.get_submodule(n.rpartition(".")[0])
            t = sp[n].clone() if sp.get(n) is not None else torch.zeros((m.output_size, m.input_size), dtype=p.dtype)
            out.append((n, t))
    return out


@pytest.mark.parametrize(
    ("ver", "has_decfg", "layout"), [("1.2", False, "duo_1_2_config"), ("1.0", True, "duo_1_0_configless")]
)
def test_release_profiles(tmp_path, monkeypatch, ver, has_decfg, layout):
    root = _make_bundle(tmp_path / f"Duo-{ver}", ver, monkeypatch=monkeypatch)
    plan = bundle_mod.resolve_duo_bundle(root, verify_hashes=True, require_duplex_assets=True)
    assert (plan.release_name, plan.stage, plan.sampling_steps, plan.flow_shift) == (
        f"Duo-{ver}-causal-base",
        "causal",
        50,
        1.0,
    )
    assert len(plan.lora_modules) == 317 and plan.codec_layout == layout and (plan.decfg is not None) is has_decfg
    assert (plan.intent_c2_path is not None) is (ver == "1.2")
    for sub_p in (root / "realization", root / "realization/dcp"):
        assert bundle_mod.resolve_duo_bundle(sub_p).plan_fingerprint == plan.plan_fingerprint
    for sub in ("transformer", "backbone"):
        (d := tmp_path / f"sub-{sub}" / sub).mkdir(parents=True)
        (d / "model.safetensors.index.json").write_text("{}")
        assert bundle_mod.resolve_weights_subfolder(d.parent) == sub
    with pytest.raises(ValueError, match="no loadable DiT shards"):
        bundle_mod.resolve_weights_subfolder(tmp_path / "empty-dit")


def test_invalid_bundle_contracts(tmp_path, monkeypatch):
    cases = (
        ("overlay", "1.2", "unsupported_overlay_bundle"),
        ("dmd", "1.2", "unsupported_stage"),
        ("dup_key", "1.2", "duplicate_json_key"),
        ("inf_overflow", "1.2", "nonfinite_number"),
        ("bool_int", "1.2", "invalid_int"),
        ("missing_decfg", "1.2", "invalid_decfg"),
        ("null_decfg", "1.0", "invalid_decfg"),
        ("empty_wmap", "1.2", "invalid_geometry"),
        ("half_codec", "1.2", "incomplete_codec_config"),
        ("missing_c2", "1.2", "missing_file"),
        ("bad_audio_12", "1.2", "hash_mismatch"),
        ("size_diff", "1.2", "size_mismatch"),
        ("traversal", "1.2", "path_traversal"),
        ("escape_symlink", "1.2", "path_traversal"),
    )
    json_muts = {
        "dmd": lambda d: d.__setitem__("stage", "dmd"),
        "bool_int": lambda d: d["inference"].__setitem__("sampling_steps", True),
        "missing_decfg": lambda d: d["models"]["student"].pop("decfg"),
        "null_decfg": lambda d: d["models"]["student"].__setitem__("decfg", None),
        "traversal": lambda d: d["files"].__setitem__("../release.json", {"sha256": "0" * 64, "size": 10}),
    }
    for case, ver, code in cases:
        root = _make_bundle(tmp_path / case, ver, monkeypatch=monkeypatch)
        cpath = root / "realization/complete.json"
        doc = json.loads(cpath.read_text())
        if case in json_muts:
            json_muts[case](doc)
            _wj(cpath, doc)
        elif case == "overlay":
            ov = {"complete_bundle": False, "dependency": "x", "name": "Duo-1.2-distill", "realization": "realization"}
            _wj(root / "release.json", {**ov, "schema": "duo-release-v1"})
        elif case in ("dup_key", "inf_overflow"):
            ex = '"schema":"duo-release-v1",' if case == "dup_key" else '"x":1e999,'
            raw = (
                '{"schema":"duo-release-v1",'
                + ex
                + '"name":"Duo-1.2-causal-base","complete_bundle":true,"dependency":null,"realization":"realization"}'
            )
            (root / "release.json").write_text(raw)
        elif case == "empty_wmap":
            idx_b = _wj(root / "realization/backbone/model.safetensors.index.json", {"weight_map": {}})
            doc["models"]["student"]["base"]["index_sha256"] = _sha(idx_b)
            _wj(cpath, doc)
        elif case == "half_codec":
            (root / "codec/audio_vae/config.json").unlink()
        elif case == "missing_c2":
            (root / "intent_adapter" / bundle_mod.DUO_1_2_INTENT_C2_FILENAME).unlink()
            assert (
                bundle_mod.resolve_duo_bundle(root, require_duplex_assets=False).release_name == "Duo-1.2-causal-base"
            )
        elif case == "bad_audio_12":
            (root / "codec/audio_vae/model.safetensors").write_bytes(b"tampered")
        elif case == "size_diff":
            (root / "realization/dcp/.metadata").write_bytes(b"short")
        elif case == "escape_symlink":
            (outside := tmp_path / "secret.bin").write_bytes(b"dcp-meta")
            (meta := root / "realization/dcp/.metadata").unlink()
            meta.symlink_to(outside)
        with pytest.raises(bundle_mod.DuoBundleError) as exc:
            bundle_mod.resolve_duo_bundle(root, verify_hashes=(case != "traversal"), require_duplex_assets=True)
        assert exc.value.code == code


@pytest.mark.parametrize("ver", ["1.2", "1.0"])
def test_student_dcp_full_inventory_export(tmp_path, monkeypatch, ver):
    root = _make_bundle(tmp_path / f"dcp-{ver}", ver, monkeypatch=monkeypatch, real_dcp=True)
    out = tmp_path / f"student_{ver}.safetensors"
    plan = export_dcp_adapter(root, root / "realization/backbone", out)
    with safe_open(str(out), framework="pt", device="cpu") as src:
        meta = src.metadata() or {}
        assert len(src.keys()) == 635 and meta["checkpoint_id"] == f"Duo-{ver}-causal-base"
        assert meta["source_manifest_sha256"] == plan.complete_manifest_sha256
    if ver == "1.2":
        for bad_kind in ("missing", "nan"):
            bad = _make_bundle(tmp_path / f"bad-{bad_kind}", "1.2", monkeypatch=monkeypatch, real_dcp=True)
            sd = {"models.student.role_embeddings.weight": torch.zeros((2, 5376))}
            for m in bundle_mod.DUO_EXPECTED_LORA_MODULES:
                sd[f"models.student.{m}.lora_A.default.weight"] = torch.zeros((128, 8))
                sd[f"models.student.{m}.lora_B.default.weight"] = torch.zeros((8, 128))
            if bad_kind == "missing":
                sd.pop("models.student.proj_in.lora_A.default.weight")
            else:
                sd["models.student.proj_in.lora_A.default.weight"][0, 0] = float("nan")
            save(sd, storage_writer=FileSystemWriter(str(bad / "realization/dcp")), no_dist=True)
            with pytest.raises(ValueError):
                export_dcp_adapter(
                    bad, bad / "realization/backbone", tmp_path / f"o-{bad_kind}.safetensors", verify_hashes=False
                )


def test_adapter_roundtrip_merge_tp_and_atomicity(tmp_path, monkeypatch):
    r12 = _make_bundle(tmp_path / "r12", "1.2", monkeypatch=monkeypatch, real_dcp=True)
    a12 = tmp_path / "a12.safetensors"
    p12 = export_dcp_adapter(r12, r12 / "realization/backbone", a12)
    qkv0 = torch.arange(24 * 8, dtype=torch.float32).reshape(24, 8).bfloat16()
    fc1_0 = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8).bfloat16()
    ranks = [_TinyFullDuoModel(tp=2, rank=r) for r in range(2)]
    with pytest.raises(ValueError, match="requires complete base"):
        ckpt_mod.load_training_adapter(ranks[0], a12, plan=p12)
    for m in ranks:
        ckpt_mod.load_original_stream(m, _base_stream(m, qkv0, fc1_0))
    exp_qkv = _reorder_grouped_qkv_to_qkv(qkv0, num_query_groups=2, heads_per_group=1, head_dim=4)
    assert torch.equal(torch.cat([m.blocks[0].attn.qkv_proj.weight for m in ranks]), exp_qkv)
    ref_g, ref_u = fc1_0.chunk(2, 0)
    assert torch.equal(torch.cat([m.blocks[0].mlp.fc1.weight[:4] for m in ranks]), ref_g)
    assert torch.equal(torch.cat([m.blocks[0].mlp.fc1.weight[4:] for m in ranks]), ref_u)

    m1 = _TinyFullDuoModel()
    ckpt_mod.load_original_stream(m1, _base_stream(m1))
    with pytest.raises(ValueError, match="source_manifest_sha256"):
        ckpt_mod.load_training_adapter(
            m1, a12, expected_checkpoint_id="Duo-1.2-causal-base", expected_manifest_sha256="f" * 64
        )
    with safe_open(str(a12), framework="pt", device="cpu") as src:
        ts, md = {k: src.get_tensor(k) for k in src.keys()}, dict(src.metadata() or {})
    ts["proj_in.lora_A.default.weight"][0, 0] = float("nan")
    save_file(ts, str(tmp_path / "nan.safetensors"), metadata=md)
    with pytest.raises(ValueError, match="finite FP32"):
        ckpt_mod.load_training_adapter(m1, tmp_path / "nan.safetensors", plan=p12)
    ckpt_mod.load_training_adapter(m1, a12, plan=p12)
    assert isinstance(m1.blocks[0].attn.qkv_proj, ckpt_mod.SplitQKVRealizationLoRALinear)
    assert isinstance(m1.blocks[0].mlp.fc1, ckpt_mod.FixedRealizationLoRALinear) and m1.adaln_invalidations == 1
    val_h, gate_h = (torch.arange(16 * 128, dtype=torch.float32).reshape(16, 128) * 1e-4).chunk(2, 0)
    torch.testing.assert_close(m1.blocks[0].mlp.fc1.lora_b, torch.cat((gate_h, val_h), 0))

    m_ovf = _TinyFullDuoModel()
    ckpt_mod.load_original_stream(m_ovf, _base_stream(m_ovf, qkv0, fc1_0))
    ts["proj_in.lora_A.default.weight"].fill_(0.01)
    ts["transformer_blocks.0.attn.to_q.lora_A.default.weight"].fill_(1e25)
    ts["transformer_blocks.0.attn.to_q.lora_B.default.weight"].fill_(1e25)
    save_file(ts, str(tmp_path / "ovf.safetensors"), metadata=md)
    with pytest.raises(ValueError, match="overflowed"):
        ckpt_mod.load_training_adapter(m_ovf, tmp_path / "ovf.safetensors", plan=p12, merge=True)
    assert not m_ovf._realization_base_loaded and not m_ovf._realization_adapter_loaded

    m_merged = _TinyFullDuoModel()
    ckpt_mod.load_original_stream(m_merged, _base_stream(m_merged, qkv0, fc1_0))
    ckpt_mod.load_training_adapter(m_merged, a12, plan=p12, merge=True)
    assert m_merged._realization_adapter_loaded and m_merged.adaln_invalidations == 1
    exp_fc1 = (
        torch.cat((ref_g, ref_u), 0).float() + torch.cat((gate_h, val_h), 0) @ torch.full((128, 8), 0.01)
    ).bfloat16()
    torch.testing.assert_close(m_merged.blocks[0].mlp.fc1.weight, exp_fc1)
    with pytest.raises(ValueError, match="cannot be stacked"):
        ckpt_mod.load_training_adapter(m_merged, a12, plan=p12, merge=True)


def test_resolved_deploy_and_check_load(tmp_path, monkeypatch):
    assert [s.model_stage for s in OMNI_PIPELINES["duo_duplex"].stages] == ["intent", "realization", "codec"]
    assert "DuoPipeline" in _DIFFUSION_PRE_PROCESS_FUNCS
    root = _make_bundle(tmp_path / "Duo-1.2-causal-base", "1.2", monkeypatch=monkeypatch)
    orig_cfg = (root / "realization/backbone/config.json").read_bytes()
    (adapter := tmp_path / "student.safetensors").write_bytes(b"stub")
    staged, resolved, engine = [], [], MagicMock()
    engine.stage_configs = [Ns(diffusion_config=Ns(model_class_name="DuoPipeline"))]

    def fake_omni(model, **kw):
        staged.append(Path(model))
        cfg = resolve_omni_config(
            model,
            trust_remote_code=True,
            deploy_config_path=kw["deploy_config"],
            cli_overrides={},
            stage_overrides=None,
            strategy_config_path=None,
        )
        resolved.append(cfg)
        return engine

    monkeypatch.setitem(sys.modules, "vllm_omni.entrypoints.omni", Ns(Omni=fake_omni))
    check_realization_load(root, adapter, tensor_parallel_size=2)
    s0 = resolved[0].stage_configs[0]
    assert s0.parallel_config.tensor_parallel_size == 2 and s0.diffusion_config.step_execution is True
    assert s0.diffusion_config.diffusion_model_runner_cls.endswith("DuoModelRunner")
    assert (root / "realization/backbone/config.json").read_bytes() == orig_cfg and not staged[0].exists()


def test_codec_release_loading_confinement_and_5latent_decode(tmp_path, monkeypatch):
    v12 = tmp_path / "b12/codec/video_vae"
    (v12 / "source").mkdir(parents=True)
    (v12 / "source/config.json").write_text("{}")
    (v12 / "model.safetensors").write_bytes(b"v12")
    v_cfg = _ccfg(24, auto_map={"AutoModel": "m.V"}, source_path="source", source_safetensors_path="model.safetensors")
    _wj(v12 / "config.json", v_cfg)
    monkeypatch.setattr(
        codec_mod, "_load_remote_component", lambda p, cfg, trust_remote_code: Ns(model=nn.Linear(2, 2))
    )
    assert codec_mod.load_codec("video", tmp_path / "b12", trust_remote_code=True).parallel_tiling is False
    assert not (v12 / "source/model.safetensors").exists()
    _wj(v12 / "config.json", {**v_cfg, "source_path": "../escape"})
    with pytest.raises(bundle_mod.DuoBundleError) as exc:
        codec_mod.load_codec("video", tmp_path / "b12", trust_remote_code=True)
    assert exc.value.code == "path_traversal"

    b10, pack = tmp_path / "b10", tmp_path / "pack"
    (b10 / "codec/audio_vae").mkdir(parents=True)
    (b10 / "codec/audio_vae/diffusion_pytorch_model.safetensors").write_bytes(b"a10")
    with pytest.raises(FileNotFoundError, match="codec_components_root"):
        codec_mod.load_codec("audio", b10, trust_remote_code=True)
    (pack / "FL2VA/audio_vae").mkdir(parents=True)
    _wj(pack / "FL2VA/audio_vae/config.json", _ccfg(32))
    audio_m = AutoencoderKLMiniMaxH3Audio.__new__(AutoencoderKLMiniMaxH3Audio)
    nn.Module.__init__(audio_m)
    monkeypatch.setattr(AutoencoderKLMiniMaxH3Audio, "from_pretrained", lambda p: audio_m)
    assert codec_mod.load_codec("audio", b10, trust_remote_code=False, codec_components_root=pack) is audio_m

    vu, au = codec_mod.unpack_duo_latents(
        {"video_latent": torch.zeros(1, 5, 96), "audio_latent": torch.zeros(1, 58, 32)}, height=32, width=32
    )
    assert vu.shape == (24, 5, 2, 2) and au.shape == (2, 32, 29)
    assert codec_mod._normalize_decoded_audio(torch.zeros(1, 2, 23200)).shape == (2, 23200)

    seen_t, enc_shapes, aud_calls, real_enc = [], [], [0], codec_mod.encode_av_chunk
    monkeypatch.setattr(
        torch.distributed, "broadcast", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no broadcast"))
    )

    def _enc_wrap(r, w, b, **kw):
        enc_shapes.append(w.shape)
        return real_enc(r, w, b, **kw)

    monkeypatch.setattr(codec_mod, "encode_av_chunk", _enc_wrap)

    def _vid_decode(z):
        seen_t.append(t_in := int(z.shape[2]))
        return torch.zeros((1, 3, 1 + (t_in - 1) * 4, 4, 4))

    def _aud_decode(_z):
        aud_calls[0] += 1
        return Ns(sample=torch.zeros((2, 1, 23200)))

    vid = Ns(
        causal_decoder=False,
        parameters=lambda: iter([torch.zeros(1)]),
        processor=Ns(revert_tensor=lambda x: x),
        latents_mean=torch.zeros(24),
        latents_std=torch.ones(24),
        decode_temporal=_vid_decode,
    )
    aud = Ns(duo_latents_mean=torch.zeros(32), duo_latents_std=torch.ones(32), decode=_aud_decode)

    def _pipe(reply: bool):
        p = codec_mod.DuoCodecPipeline.__new__(codec_mod.DuoCodecPipeline)
        nn.Module.__init__(p)
        p.max_sessions, p._is_reply_rank, p.sessions, p.admitted_sessions = 4, reply, {}, {"s0"}
        p.video, p.audio = vid, (aud if reply else None)
        return p

    rp, pp = _pipe(True), _pipe(False)
    for b in range(3):
        blk = codec_mod.DuoCodecBlock("s0", 0, b, torch.zeros(24, 5, 2, 2), torch.zeros(2, 32, 29), final=(b == 2))
        assert rp._decode_block(blk).custom_output["payload"] is not None
        assert pp._decode_block(blk).custom_output["payload"] is None
    assert aud_calls[0] == 3 and seen_t == [5, 5, 5, 5, 5, 5] and enc_shapes == [(2, 22667), (2, 22667), (2, 22666)]
    with pytest.raises(ValueError, match="not admitted"):
        rp._decode_block(codec_mod.DuoCodecBlock("s0", 0, 3, torch.zeros(24, 5, 2, 2), torch.zeros(2, 32, 29)))


def test_export_cli_positional_parsing(monkeypatch):
    import tools.export_duo_causal_adapter as export_mod

    calls: list[tuple[str, tuple[object, ...]]] = []
    monkeypatch.setattr(export_mod, "export_dcp_adapter", lambda *a, **kw: calls.append(("export", a)))
    monkeypatch.setattr(export_mod, "check_realization_load", lambda *a, **kw: calls.append(("check", a)))
    export_mod.main(["--check-load", "ckpt", "ad.safetensors"])
    export_mod.main(["ckpt", "bb", "out.safetensors"])
    export_mod.main(["--check-load", "ckpt", "bb", "out.safetensors"])
    assert calls == [
        ("check", (Path("ckpt"), Path("ad.safetensors"))),
        ("export", (Path("ckpt"), Path("bb"), Path("out.safetensors"))),
        ("export", (Path("ckpt"), Path("bb"), Path("out.safetensors"))),
        ("check", (Path("ckpt"), Path("out.safetensors"))),
    ]
    with pytest.raises(SystemExit):
        export_mod.main(["ckpt", "only_two_args"])
