# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight-free total release resolver for Duo 1.2 & 1.0 causal-base bundles."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

_HEX = frozenset("0123456789abcdef")
DUO_1_0_PROTOCOL_MANIFEST_SHA256 = "bb650b4233bb62781208bb3e59665111455a6f6ebdcc4f0390b4ebe8729c48db"
DUO_1_0_INTENT_ADAPTER_SHA256 = "2f7de1b18f515398f3c56c35b7472c9a15033ddd7f544822c6786bf91853d021"
DUO_1_2_PROTOCOL_MANIFEST_SHA256 = "d5fc2646ebbb8a892b09ba7f9a7772ae132bfe1fd5aa97856dce871cfc749251"
DUO_1_2_INTENT_ADAPTER_SHA256 = "9c11ef465bd7f8b12b1db625cd4226037feb9afd08c7567fcea9f63ff77072e4"
DUO_1_2_INTENT_C2_FILENAME = "adapters-384.pt"
DUO_1_2_INTENT_C2_SHA256 = "43dab7e6813c1c7f4cb676426d8c6d97909454e81d72337b6019c5f7280af30f"
DUO_1_2_AUDIO_WRAPPER_WEIGHT_SHA256 = "37dddc2f3e6d5d5139d823d5ea283bbf304dadcb885b1ccda818aa13dade5ea2"

DUO_EXPECTED_GEOMETRY: Mapping[str, Any] = MappingProxyType(
    {
        "num_layers": 50,
        "num_refiner_layers": 2,
        "hidden_size": 5376,
        "num_attention_heads": 56,
        "attention_head_dim": 128,
        "ffn_dim": 14336,
        "text_dim": 5120,
        "in_channels": 24,
        "audio_in_channels": 32,
        "patch_size": (1, 2, 2),
        "freq_dim": 256,
        "time_embed_hidden_dim": 5376,
        "time_embed_dim": 2688,
        "rope_freq_dim": 16,
        "norm_eps": 1e-5,
        "qk_norm_eps": 1e-5,
        "final_norm_eps": 1e-5,
    }
)
_BB_KEYS = {
    "num_refiner_layers": "token_refiner_num_layers",
    "ffn_dim": "ffn_hidden_size",
    "in_channels": "latents_dim",
    "audio_in_channels": "audio_latents_dim",
    "freq_dim": "timestep_input_dim",
    "time_embed_hidden_dim": "time_embed_hidden_size",
    "rope_freq_dim": "rope_inv_freq_len",
}
_CODEC_SCALARS: Mapping[str, Any] = MappingProxyType(
    {
        "version": 1,
        "mode": "duo_5_17",
        "fps": 24,
        "frames_per_block": 17,
        "video_latents_per_block": 5,
        "audio_latents_per_block": 29,
        "audio_sample_rate": 32000,
        "audio_hop": 800,
        "decode_policy": "exact_delay_eof_last_two",
        "normalization": "duo_channel_mean_std",
        "posterior": "mean",
        "vae_dtype": "torch.float32",
        "video_autocast_dtype": "torch.bfloat16",
        "feature_dtype": "torch.bfloat16",
    }
)
_TAILS = ("attn.to_k", "attn.to_out.0", "attn.to_q", "attn.to_v", "ff.net.0.proj", "ff.net.2")
DUO_EXPECTED_LORA_MODULES: tuple[str, ...] = tuple(
    sorted(
        {"audio_proj_in", "audio_proj_out", "context_embedder", "proj_in", "proj_out"}
        | {f"token_refiner.refiner_blocks.{i}.{t}" for i in range(2) for t in _TAILS}
        | {f"transformer_blocks.{i}.{t}" for i in range(50) for t in _TAILS}
    )
)
_P12, _I12, _C2 = DUO_1_2_PROTOCOL_MANIFEST_SHA256, DUO_1_2_INTENT_ADAPTER_SHA256, DUO_1_2_INTENT_C2_FILENAME
_P10, _I10 = DUO_1_0_PROTOCOL_MANIFEST_SHA256, DUO_1_0_INTENT_ADAPTER_SHA256
_SPECS: Mapping[str, tuple[str, str, str, str, str | None]] = MappingProxyType(
    {
        "Duo-1.2-causal-base": ("1.2", _P12, _I12, "duo_1_2_config", _C2),
        "Duo-1.0-causal-base": ("1.0", _P10, _I10, "duo_1_0_configless", None),
    }
)
DUO_CAUSAL_BASE_RELEASES: tuple[str, ...] = tuple(_SPECS)
_GEOM_SPEC = {k: list(v) if k == "patch_size" else v for k, v in DUO_EXPECTED_GEOMETRY.items()}


class DuoBundleError(ValueError):
    """Typed fail-closed error raised by ``resolve_duo_bundle`` before any model load."""

    def __init__(self, code: str, path: str | Path | None = None, expected: Any = None, actual: Any = None) -> None:
        self.code, self.path, self.expected, self.actual = code, None if path is None else str(path), expected, actual
        super().__init__(f"[{code}] path={self.path} expected={expected!r} actual={actual!r}")


@dataclass(frozen=True)
class DuoBundlePlan:
    release_name: str
    version: str
    root: Path
    realization_dir: Path
    complete_manifest_path: Path
    complete_manifest_sha256: str
    backbone_dir: Path
    dcp_dir: Path
    lora_modules: tuple[str, ...]
    decfg: Mapping[str, Any] | None
    intent_c2_path: Path | None
    intent_c2_sha256: str | None
    codec_root: Path | None
    codec_layout: str | None
    codec_weights_sha256: Mapping[str, str]
    file_digests: Mapping[str, str]
    plan_fingerprint: str
    stage, sampling_steps, flow_shift, lora_rank, lora_alpha, role_embedding = "causal", 50, 1.0, 128, 128, False
    geometry = DUO_EXPECTED_GEOMETRY

    @property
    def weights_dir(self) -> Path:
        return self.backbone_dir


def is_hex64(value: Any) -> bool:
    return type(value) is str and len(value) == 64 and all(c in _HEX for c in value)


def sha256_file(path: str | Path) -> str:
    try:
        with Path(path).open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except OSError as exc:
        raise DuoBundleError("io_error", path, "readable file", str(exc)) from exc


def parse_json_strict(path: Path) -> Any:
    if not path.is_file():
        raise DuoBundleError("missing_file", path, "existing JSON file", "missing")

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            _ok(k not in out, "duplicate_json_key", path, f"unique key {k!r}", k)
            out[k] = v
        return out

    def _pfloat(tok: str) -> float:
        _ok(math.isfinite(val := float(tok)), "nonfinite_number", path, "finite JSON number", tok)
        return val

    try:
        raw = path.read_bytes().decode("utf-8")
        return json.loads(raw, object_pairs_hook=_no_dups, parse_float=_pfloat, parse_constant=_pfloat)
    except DuoBundleError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DuoBundleError("invalid_json", path, "valid UTF-8 JSON", str(exc)) from exc


def _ok(cond: bool, code: str, p: Path, exp: Any = None, act: Any = None) -> None:
    if not cond:
        raise DuoBundleError(code, p, exp, act)


def _check(val: Any, spec: Any, p: Path, code: str = "invalid_type") -> Any:
    if isinstance(spec, Mapping):
        _ok(isinstance(val, Mapping), code, p, "object", type(val).__name__)
        for k, sub in spec.items():
            _ok(k in val, code, p, k, "missing")
            _check(val[k], sub, p, code)
    elif isinstance(spec, list):
        _ok(isinstance(val, list) and len(val) == len(spec), code, p, spec, val)
        for x, s in zip(val, spec, strict=True):
            _check(x, s, p, code)
    elif callable(spec):
        _ok(bool(spec(val)), code, p, getattr(spec, "__name__", "valid"), val)
    elif type(spec) is int:
        _ok(type(val) is int, "invalid_int", p, spec, repr(val))
        _ok(val == spec, code, p, spec, val)
    elif type(spec) is float:
        _ok(type(val) in (int, float) and math.isfinite(float(val)), "invalid_number", p, spec, repr(val))
        _ok(float(val) == spec, code, p, spec, val)
    elif type(spec) is bool or spec is None:
        _ok(val is spec, code, p, spec, val)
    else:
        if type(spec) is str and is_hex64(spec):
            _ok(is_hex64(val), "invalid_digest", p, "sha256", val)
        _ok(val == spec, code, p, spec, val)
    return val


def _verify_file(path: Path, expected_sha: str, *, verify: bool, expected_size: int | None = None) -> None:
    _ok(path.is_file(), "missing_file", path, expected_sha, "missing")
    if verify:
        if expected_size is not None:
            _ok((asz := path.stat().st_size) == expected_size, "size_mismatch", path, expected_size, asz)
        _ok((got := sha256_file(path)) == expected_sha, "hash_mismatch", path, expected_sha, got)


def safe_rel(base: Path, rel: Any, roots: Sequence[Path] = ()) -> Path:
    """Resolve a safe relative POSIX path confined within ``base``, ``roots``, and HF blobs."""
    _ok(type(rel) is str and bool(rel) and rel != "." and "\x00" not in rel and "\\" not in rel, "path_traversal", base)
    posix = PurePosixPath(rel)
    _ok(not posix.is_absolute() and ".." not in posix.parts, "path_traversal", base, "relative", rel)
    cand, rbase = base / Path(*posix.parts), base.resolve()
    allowed = [rbase, *(Path(r).resolve() for r in roots)]
    if (snap := next((q for q in (rbase, *rbase.parents) if q.name == "snapshots"), None)) is not None:
        allowed.append((snap.parent / "blobs").resolve())
    cur = base
    targets = []
    for part in posix.parts:
        cur = cur / part
        if cur.is_symlink():
            targets.append(cur)
    for t in (*targets, cand):
        tgt = t.resolve(strict=False)
        _ok(any(tgt == r or tgt.is_relative_to(r) for r in allowed), "path_traversal", t, "approved", str(tgt))
    return cand


def _check_geometry(cfg: Any, p: Path, *, backbone: bool) -> None:
    _ok(isinstance(cfg, Mapping), "invalid_type", p, "config", type(cfg).__name__)
    if backbone:
        _ok(cfg.get("quantization_config") is None, "unsupported_quantized_bundle", p, None)
    _check({k: cfg.get(_BB_KEYS.get(k, k) if backbone else k) for k in _GEOM_SPEC}, _GEOM_SPEC, p, "invalid_geometry")
    if not backbone and "rope_theta" in cfg:
        _check(cfg["rope_theta"], 10000.0, p, "invalid_geometry")


def validate_codec_config(config_path: Path, expected_channels: int | None = None) -> dict[str, Any]:
    cfg = dict(_check(parse_json_strict(config_path), {}, config_path))
    ch = cfg.get("latent_channels")
    _ok(type(ch) is int, "invalid_int", config_path, "latent_channels", repr(ch))
    assert type(ch) is int
    _ok(ch > 0 and (expected_channels is None or ch == expected_channels), "invalid_codec_config", config_path, ch)
    for key in ("latents_mean", "latents_std"):
        vals = cfg.get(key)
        _ok(isinstance(vals, list) and len(vals) == ch, "invalid_codec_config", config_path, f"{key}[{ch}]", vals)
        assert isinstance(vals, list)
        for v in vals:
            _ok(type(v) in (int, float) and math.isfinite(float(v)), "invalid_number", config_path, key, repr(v))
            if key == "latents_std":
                _ok(float(v) > 0.0, "invalid_codec_config", config_path, "positive latents_std")
    return cfg


def resolve_duo_bundle(
    root: str | Path, *, verify_hashes: bool = True, require_duplex_assets: bool = True
) -> DuoBundlePlan:
    """Resolve and strictly validate a Duo 1.2 or 1.0 ``causal-base`` bundle."""
    broot = Path(root)
    if not (broot / "release.json").is_file():
        if (broot / "complete.json").is_file() and (broot.parent / "release.json").is_file():
            broot = broot.parent
        elif broot.name == "dcp" and (broot.parent.parent / "release.json").is_file():
            broot = broot.parent.parent
    _ok(broot.is_dir(), "missing_root", broot, "existing directory", "missing")
    roots = (broot.resolve(),)

    def relp(base: Path, rel: Any) -> Path:
        return safe_rel(base, rel, roots)

    def vf(p: Path, sha: str, sz: int | None = None) -> None:
        _verify_file(p, sha, verify=verify_hashes, expected_size=sz)

    rp = relp(broot, "release.json")
    rdoc = _check(parse_json_strict(rp), {}, rp)
    _check(rdoc.get("schema"), "duo-release-v1", rp, "invalid_schema")
    _check(rdoc.get("realization"), "realization", rp, "invalid_realization_path")
    cb, name = rdoc.get("complete_bundle"), rdoc.get("name")
    _ok(type(cb) is bool, "invalid_type", rp, "complete_bundle: bool", cb)
    _ok(bool(cb) and rdoc.get("dependency") is None, "unsupported_overlay_bundle", rp, "complete", name)
    spec = _SPECS.get(name) if type(name) is str else None
    _ok(spec is not None, "unsupported_release", rp, list(_SPECS), name)
    assert isinstance(name, str) and spec is not None
    ver, proto_sha, intent_sha, exp_layout, c2_file = spec

    rdir = relp(broot, "realization")
    cp = relp(rdir, "complete.json")
    m = _check(parse_json_strict(cp), {}, cp)
    models = _check(m.get("models"), {}, cp)
    _ok(set(models) == {"student"}, "model_key_mismatch", cp, ["student"], sorted(models))

    def _walk(dotted: str, miss_code: str) -> Any:
        cur, parts = m, dotted.split(".")
        for k in parts[:-1]:
            cur = _check(cur, {}, cp).get(k)
        _check(cur, {}, cp)
        _ok(parts[-1] in cur, miss_code, cp, dotted, "missing")
        return cur[parts[-1]]

    decfg_exp: Any = (
        None
        if ver == "1.2"
        else {"enabled": True, "base_model": "ref2va", "conversion_version": 1, "rank": 64, "scale": 1.0}
    )
    intent_exp = {
        "chunk_token": "<chunk_708>",
        "fps": 24,
        "frames_per_block": 17,
        "protocol_manifest_sha256": proto_sha,
    }
    cw_exp = {"model.safetensors": is_hex64, "diffusion_pytorch_model.safetensors": is_hex64}
    for path_k, exp, code in (
        ("checkpoint_id", name, "release_mismatch"),
        ("release.name", name, "release_mismatch"),
        ("release.realization_storage", "dcp", "unsupported_storage"),
        ("format", "duo-release-dcp-v1", "unsupported_format"),
        ("stage", "causal", "unsupported_stage"),
        ("inference", {"sampling_steps": 50, "flow_shift": 1.0}, "sampling_mismatch"),
        ("models.student.mode", "lora", "mode_mismatch"),
        ("models.student.role_embedding", False, "invalid_role_embedding"),
        ("models.student.decfg", decfg_exp, "invalid_decfg"),
        ("models.student.storage.format", "dcp", "unsupported_storage"),
        (
            "identity.realization",
            {"condition_dropout": 0.0, "role_embedding": False, "mode": "lora"},
            "invalid_realization_identity",
        ),
        ("identity.intent", intent_exp, "invalid_intent_identity"),
        ("identity.intent.adapter_weights", {"adapter_model.safetensors": intent_sha}, "invalid_intent_identity"),
        ("identity.codec", {**_CODEC_SCALARS, "frame_spans": [1, 4, 4, 4, 4]}, "invalid_codec_identity"),
        ("identity.codec.weights", cw_exp, "invalid_digest"),
        ("models.student.lora", {"rank": 128, "alpha": 128}, "invalid_lora_config"),
        ("models.student.base.format", "original_duo", "invalid_base_format"),
        ("models.student.base.path", "backbone", "invalid_base_path"),
        ("models.student.base", {"config_sha256": is_hex64, "index_sha256": is_hex64}, "invalid_digest"),
    ):
        _check(_walk(path_k, code), exp, cp, code)

    entry = models["student"]
    if (g := m["inference"].get("guidance_scale")) is not None:
        _check(g, 1.0, cp, "invalid_guidance")
    _ok(m["identity"]["realization"].get("quantization") is None, "unsupported_quantized_bundle", cp, None)
    _check_geometry(entry.get("config"), cp, backbone=False)
    if isinstance(decfg := entry["decfg"], Mapping):
        _check(decfg.get("sha256"), is_hex64, cp, "invalid_digest")
    mods = entry["lora"].get("modules")
    ok_mods = isinstance(mods, list) and all(type(x) is str for x in mods) and len(mods) == len(set(mods))
    _ok(ok_mods and tuple(sorted(mods)) == DUO_EXPECTED_LORA_MODULES, "invalid_lora_modules", cp)

    fmap = _check(m.get("files"), {}, cp)
    _ok("dcp/.metadata" in fmap, "missing_dcp_metadata", cp, "dcp/.metadata")
    digests: dict[str, str] = {}
    for rel in sorted(fmap):
        fe = _check(fmap[rel], {}, cp)
        sz, sha = fe.get("size"), fe.get("sha256")
        _ok(type(sz) is int, "invalid_int", cp, "size", repr(sz))
        assert type(sz) is int
        _ok(sz >= 0, "invalid_file_size", cp, ">= 0", sz)
        _check(sha, is_hex64, cp, "invalid_digest")
        vf(relp(rdir, rel), sha, sz)
        digests[rel] = sha

    bb, base = relp(rdir, "backbone"), entry["base"]
    bb_cfg, idxp = relp(bb, "config.json"), relp(bb, "model.safetensors.index.json")
    vf(bb_cfg, base["config_sha256"])
    vf(idxp, base["index_sha256"])
    _check_geometry(parse_json_strict(bb_cfg), bb_cfg, backbone=True)
    wmap = _check(_check(parse_json_strict(idxp), {}, idxp).get("weight_map"), {}, idxp)
    _ok(bool(wmap), "invalid_geometry", idxp, "non-empty weight_map", wmap)
    for srel in sorted(set(wmap.values())):
        _ok(relp(bb, srel).is_file(), "missing_file", bb / str(srel), srel, "missing")
    dcp_dir = relp(rdir, "dcp")
    _ok(dcp_dir.is_dir(), "missing_file", dcp_dir, "realization/dcp", "missing")

    cw_src = m["identity"]["codec"]["weights"]
    cweights = {k: cw_src[k] for k in ("model.safetensors", "diffusion_pytorch_model.safetensors")}
    croot = next((relp(broot, d) for d in ("codec", "FL2VA") if (broot / d).is_dir()), None)
    clayout: str | None = None
    if croot is None:
        _ok(not require_duplex_assets, "missing_file", broot / "codec", "codec directory", "missing")
    else:
        vd, ad = relp(croot, "video_vae"), relp(croot, "audio_vae")
        _ok(vd.is_dir() and ad.is_dir(), "incomplete_codec_layout", croot, "video_vae and audio_vae")
        hv, ha = (vd / "config.json").is_file(), (ad / "config.json").is_file()
        _ok(hv == ha, "incomplete_codec_config", croot, "both or neither config.json", (hv, ha))
        clayout = "duo_1_2_config" if hv else "duo_1_0_configless"
        _ok(clayout == exp_layout, "codec_layout_mismatch", croot, exp_layout, clayout)
        acfg = validate_codec_config(relp(ad, "config.json"), 32) if ha else {}
        if hv:
            validate_codec_config(relp(vd, "config.json"), 24)
        use12 = clayout == "duo_1_2_config" and (
            isinstance((acfg.get("auto_map") or {}).get("AutoModel"), str) or (ad / "model.safetensors").is_file()
        )
        arel = "model.safetensors" if use12 else "diffusion_pytorch_model.safetensors"
        asha = DUO_1_2_AUDIO_WRAPPER_WEIGHT_SHA256 if use12 else cweights[arel]
        vf(relp(vd, "model.safetensors"), cweights["model.safetensors"])
        vf(relp(ad, arel), asha)

    c2p = relp(broot, f"intent_adapter/{c2_file}") if c2_file is not None else None
    c2sha = DUO_1_2_INTENT_C2_SHA256 if c2_file is not None else None
    if c2p is not None and c2sha is not None and (require_duplex_assets or c2p.is_file()):
        vf(c2p, c2sha)

    msha = sha256_file(cp)
    plan_fp = hashlib.sha256(f"{name}:{msha}:{clayout}:{c2sha}".encode()).hexdigest()
    decfg_ro = MappingProxyType(dict(decfg)) if isinstance(decfg, Mapping) else None
    return DuoBundlePlan(
        name,
        ver,
        broot,
        rdir,
        cp,
        msha,
        bb,
        dcp_dir,
        tuple(mods),
        decfg_ro,
        c2p,
        c2sha,
        croot,
        clayout,
        MappingProxyType(cweights),
        MappingProxyType(digests),
        plan_fp,
    )


def resolve_weights_subfolder(directory: str | Path) -> str | None:
    """Probe flat root, ``transformer/``, and ``backbone/`` in deterministic precedence order."""
    root = Path(directory)
    indexes = ("model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json")
    for sub in (None, "transformer", "backbone"):
        d = root if sub is None else root / sub
        if d.is_dir() and (any((d / f).is_file() for f in indexes) or any(d.glob("*.safetensors"))):
            return sub
    raise ValueError(f"{root}: no loadable DiT shards found in root, 'transformer/', or 'backbone/'")
