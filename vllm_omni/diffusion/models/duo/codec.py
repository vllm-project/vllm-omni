# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Block-local 5-latent Duo codec loader, video/audio decoder, wire codec, and pipeline."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.minimax_h3.vae import _load_remote_component
from vllm_omni.model_executor.models.duo.media import encode_av_chunk, sample_boundary
from vllm_omni.platforms import current_omni_platform

from .bundle import safe_rel, validate_codec_config
from .contracts import RealizationConditionTicket

DECODED_AUDIO_SAMPLES, _BLOCK_LATENTS, _FRAMES = 23200, 5, 17


def resolve_codec_dir(kind: str, root: str | Path, *, require_config: bool = False) -> Path:
    if kind not in ("video", "audio"):
        raise ValueError(f"Unsupported Duo codec kind: {kind!r}")
    base = Path(root)
    cands = (base / "codec" / f"{kind}_vae", base / "FL2VA" / f"{kind}_vae", base / f"{kind}_vae")
    hit = next((c for c in cands if c.is_dir() and (not require_config or (c / "config.json").is_file())), None)
    if hit is None:
        raise FileNotFoundError(f"Duo {kind}_vae not found under {base}; searched: {', '.join(map(str, cands))}")
    return hit


def _link_entries(
    src: Path, dst: Path, *, roots: tuple[Path, ...], skip: set[str] = set(), skip_st: bool = False
) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for entry in src.iterdir():
        if entry.name not in skip and not (skip_st and entry.name.endswith(".safetensors")):
            target = safe_rel(src, entry.name, roots).resolve()
            (dst / entry.name).symlink_to(target, target_is_directory=target.is_dir())


@contextmanager
def _private_codec_view(kind: str, comp_dir: Path, *, codec_components_root: str | Path | None = None):
    """Yield ``(staged_dir, config)`` with confined symlinks and no source mutation."""
    has_cfg = (comp_dir / "config.json").is_file()
    roots: tuple[Path, ...]
    if has_cfg:
        pack_dir, roots = comp_dir, (comp_dir.resolve(),)
    else:
        if codec_components_root is None:
            raise FileNotFoundError(f"{comp_dir}: missing config.json (Duo 1.0 codec requires codec_components_root)")
        pack_dir = resolve_codec_dir(kind, codec_components_root, require_config=True)
        roots = (comp_dir.resolve(), pack_dir.resolve())
    cfg = validate_codec_config(safe_rel(pack_dir, "config.json", roots), 24 if kind == "video" else 32)
    s_rel, w_rel = cfg.get("source_path"), cfg.get("source_safetensors_path")
    if has_cfg and not (kind == "video" and isinstance(s_rel, str) and isinstance(w_rel, str)):
        yield comp_dir, cfg
        return
    if kind == "video":
        s_str, w_str = str(s_rel or "source"), str(w_rel or "model.safetensors")
        s_dir = safe_rel(pack_dir, s_str, roots)
        w_src = safe_rel(comp_dir, w_str if has_cfg else "model.safetensors", roots)
        if has_cfg and safe_rel(s_dir, w_str, roots).is_file():
            yield comp_dir, cfg
            return
        if not s_dir.is_dir() or not w_src.is_file():
            raise FileNotFoundError(f"Duo video_vae missing source/weights: {s_dir} / {w_src}")
    else:
        afns = ("diffusion_pytorch_model.safetensors", "model.safetensors")
        audio_w = next((p for fn in afns if (p := safe_rel(comp_dir, fn, roots)).is_file()), None)
        if audio_w is None:
            raise FileNotFoundError(f"Missing Duo 1.0 audio_vae weights in {comp_dir}")
    with TemporaryDirectory(prefix=f"duo-{kind}-vae-") as tmp:
        staged = Path(tmp)
        if kind == "video":
            _link_entries(pack_dir, staged, roots=roots, skip={s_str}, skip_st=not has_cfg)
            _link_entries(s_dir, staged / s_str, roots=roots, skip={w_str} if has_cfg else set(), skip_st=not has_cfg)
            safe_rel(staged / s_str, w_str, (staged.resolve(),)).symlink_to(w_src.resolve())
        else:
            assert audio_w is not None
            _link_entries(pack_dir, staged, roots=roots, skip_st=True)
            for fn in afns:
                (staged / fn).symlink_to(audio_w.resolve())
        yield staged, cfg


def load_codec(
    kind: str, root: str | Path, *, trust_remote_code: bool, codec_components_root: str | Path | None = None
):
    """Load Duo 1.2 config-bearing or Duo 1.0 configless video/audio VAE in FP32 eval mode."""
    comp = resolve_codec_dir(kind, root)
    with _private_codec_view(kind, comp, codec_components_root=codec_components_root) as (staged, cfg):
        auto_map = cfg.get("auto_map") or {}
        if kind == "audio" and not (isinstance(auto_map, dict) and isinstance(auto_map.get("AutoModel"), str)):
            from diffusers import AutoencoderKLMiniMaxH3Audio

            with torch.device("cpu"):
                model = AutoencoderKLMiniMaxH3Audio.from_pretrained(str(staged))
        else:
            loaded = _load_remote_component(str(staged), cfg, trust_remote_code=trust_remote_code)
            model = getattr(loaded, "model", loaded)
    for name in ("latents_mean", "latents_std"):
        buf_name = f"duo_{name}" if kind == "audio" else name
        model.register_buffer(buf_name, torch.tensor(cfg[name], dtype=torch.float32), persistent=False)
    model = model.float().eval().requires_grad_(False)
    if kind == "video":
        model.parallel_tiling = False
    return model


def cache_bf16_decoder_weights(model) -> None:
    if (p := next(model.parameters(), None)) is not None and p.device.type == "cpu":
        return
    from vllm_omni.diffusion.models.minimax_h3.ops.vae import _decoder_block_linears

    if (decoder := getattr(model, "decoder", None)) is not None:
        for linear in _decoder_block_linears(decoder) or ():
            linear.to(dtype=torch.bfloat16)


class DuoExactVideoDecoder:
    """Low-latency block-local 5-latent video decoder producing 17 RGB uint8 frames."""

    def __init__(self, model) -> None:
        if getattr(model, "causal_decoder", False):
            raise ValueError("Duo 5-latent video decoder expects the released noncausal decoder")
        self.model, self._rgb_host, self._rgb_ready = model, None, None

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        if (
            codes.ndim != 4
            or codes.shape[1] != _BLOCK_LATENTS
            or not codes.is_floating_point()
            or not torch.isfinite(codes).all()
        ):
            raise ValueError("Duo video decoder requires finite floating-point [C, 5, H, W] latents")
        model, device = self.model, next(self.model.parameters()).device
        std, mean = model.latents_std, model.latents_mean
        if not torch.isfinite(std).all() or torch.any(std <= 0) or not torch.isfinite(mean).all():
            raise ValueError("Invalid Duo video VAE latent statistics")
        z = codes[None].to(device).float() * std[None, :, None, None, None] + mean[None, :, None, None, None]
        ctx = torch.autocast(device.type, dtype=torch.bfloat16) if device.type != "cpu" else nullcontext()
        with torch.no_grad(), ctx:
            pixels = model.decode_temporal(z)
            if pixels.ndim != 5 or pixels.shape[2] < _FRAMES or not torch.isfinite(pixels).all():
                raise ValueError("Invalid Duo video decode")
            pixels = model.processor.revert_tensor(pixels[:, :, :_FRAMES].float())
        rgb = (pixels[0].permute(1, 2, 3, 0).clamp(0, 1) * 255).round().to(torch.uint8).contiguous()
        if rgb.device.type == "cpu":
            return rgb.clone()
        h = self._rgb_host
        if h is None or self._rgb_ready is None or h.shape != rgb.shape or h.dtype != rgb.dtype:
            self._rgb_host = torch.empty(rgb.shape, dtype=rgb.dtype, device="cpu", pin_memory=True)
            self._rgb_ready = torch.Event(device=rgb.device)
        assert self._rgb_host is not None and self._rgb_ready is not None
        self._rgb_host.copy_(rgb, non_blocking=True)
        self._rgb_ready.record(torch.accelerator.current_stream(rgb.device))
        self._rgb_ready.synchronize()
        return self._rgb_host.clone()


@dataclass(frozen=True)
class DuoCodecBlock:
    session_id: str
    fence: int
    block: int
    video: torch.Tensor
    audio: torch.Tensor
    final: bool = False
    tenant: str = "local"


def validate_codec_block(c: object) -> None:
    if not isinstance(c, DuoCodecBlock) or type(c.final) is not bool:
        raise ValueError("Native codec needs typed DuoCodecBlock")
    RealizationConditionTicket(c.session_id, c.fence, c.block, c.tenant)
    bad_v = c.video.ndim != 4 or tuple(c.video.shape[:2]) != (24, 5) or any(s < 2 or s % 2 for s in c.video.shape[2:])
    if bad_v or tuple(c.audio.shape) != (2, 32, 29):
        raise ValueError("Invalid Realization codec latent geometry")
    if any(not z.is_floating_point() or not torch.isfinite(z).all() for z in (c.video, c.audio)):
        raise ValueError("Nonfinite/nonfloating normalized codec latent")


def codec_to_wire(block: DuoCodecBlock) -> dict[str, object]:
    return {k: getattr(block, k) for k in block.__dataclass_fields__}


def codec_from_wire(value: dict[str, object]) -> DuoCodecBlock:
    block = DuoCodecBlock(**value)  # type: ignore[arg-type]
    validate_codec_block(block)
    return block


def unpack_duo_latents(
    payload: dict[str, torch.Tensor], *, height: int, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if type(height) is not int or type(width) is not int or height <= 0 or width <= 0 or height % 32 or width % 32:
        raise ValueError("Native Realization packed output geometry mismatch")
    h, w = height // 16, width // 16
    video, audio = payload["video_latent"], payload["audio_latent"]
    if video.shape != (1, 5 * (h // 2) * (w // 2), 96) or audio.shape != (1, 58, 32):
        raise ValueError("Native Realization packed output geometry mismatch")
    if any(not z.is_floating_point() or not torch.isfinite(z).all() for z in (video, audio)):
        raise ValueError("Nonfinite/nonfloating packed Realization latent")
    return (
        video.reshape(5, h // 2, w // 2, 24, 2, 2).permute(3, 0, 1, 4, 2, 5).reshape(24, 5, h, w).contiguous(),
        audio.reshape(2, 29, 32).permute(0, 2, 1).contiguous(),
    )


def _normalize_decoded_audio(decoded) -> torch.Tensor:
    t = getattr(decoded, "sample", decoded)
    if isinstance(t, (tuple, list)):
        if not t:
            raise ValueError("Empty Duo audio decoder output")
        t = t[0]
    if not isinstance(t, torch.Tensor):
        raise ValueError(f"Unsupported Duo audio decoder output type: {type(t).__name__}")
    if t.ndim == 3 and t.shape[:2] in ((2, 1), (1, 2)):
        t = t.squeeze(1 if t.shape[0] == 2 else 0)
    wave = t.float()
    if wave.shape != (2, DECODED_AUDIO_SAMPLES) or not torch.isfinite(wave).all():
        raise ValueError(f"Invalid Duo decoded audio: shape={tuple(wave.shape)}")
    return wave


@dataclass
class _CodecSession:
    fence: int
    tenant: str
    decoder: DuoExactVideoDecoder
    video_shape: torch.Size
    next_block: int = 0


class DuoCodecPipeline(nn.Module):
    _dit_modules: list[str] = []
    _encoder_modules: list[str] = []
    _vae_modules: list[str] = ["video", "audio"]
    weights_sources = ()
    dummy_run_num_frames = 0

    def __init__(self, od_config) -> None:
        super().__init__()
        pc = od_config.parallel_config
        bad = ("step_execution", "enable_cpu_offload", "enable_layerwise_offload", "enable_sleep_mode")
        if (
            od_config.dtype != torch.float32
            or pc.tensor_parallel_size != 1
            or pc.sequence_parallel_size != 1
            or od_config.quantization_config is not None
            or any(getattr(od_config, f) for f in bad)
        ):
            raise ValueError("Duo Codec requires single-device request execution with resident FP32 weights")
        self.od_config, self.options = od_config, dict((od_config.model_config or {}).get("duo_codec", {}))
        self.max_sessions = self.options.get("max_sessions", 4)
        if type(is_reply := self.options.get("is_reply_rank", True)) is not bool:
            raise ValueError(f"Duo Codec is_reply_rank must be explicit bool, got {is_reply!r}")
        self._is_reply_rank = is_reply
        c_root, dev, trc = self.options.get("codec_components_path"), torch.empty(0).device, od_config.trust_remote_code
        self.video = load_codec("video", od_config.model, trust_remote_code=trc, codec_components_root=c_root).to(dev)
        cache_bf16_decoder_weights(self.video)
        self.audio = (
            load_codec("audio", od_config.model, trust_remote_code=trc, codec_components_root=c_root).to(dev)
            if is_reply
            else None
        )
        self.sessions: dict[str, _CodecSession] = {}
        self.admitted_sessions: set[str] = set()

    def load_weights(self, weights):
        if any(True for _ in weights):
            raise ValueError("Original codec weights were already strictly loaded")
        return {n for n, _ in self.named_parameters()}

    @property
    def device(self) -> torch.device:
        return next(self.video.parameters()).device

    def close_session(self, session_id: str, fence: int) -> None:
        if (session := self.sessions.get(session_id)) is not None:
            if session.fence != fence:
                raise ValueError("Stale codec fence")
            self.sessions.pop(session_id)
        self.admitted_sessions.discard(session_id)

    def _decode_audio_wave(self, audio_codes: torch.Tensor) -> torch.Tensor:
        if self.audio is None:
            raise RuntimeError("Audio VAE is only resident on the reply rank")
        std, mean = self.audio.duo_latents_std, self.audio.duo_latents_mean
        if not torch.isfinite(std).all() or torch.any(std <= 0) or not torch.isfinite(mean).all():
            raise ValueError("Invalid Duo audio VAE latent statistics")
        z = audio_codes.to(self.device).float() * std[None, :, None] + mean[None, :, None]
        with torch.jit.optimized_execution(False):
            return _normalize_decoded_audio(self.audio.decode(z))

    def _decode_block(self, block: DuoCodecBlock) -> DiffusionOutput:
        validate_codec_block(block)
        if block.session_id not in self.admitted_sessions:
            raise ValueError("Duo Codec epoch is not admitted")
        if (sess := self.sessions.get(block.session_id)) is None:
            if block.block != 0:
                raise ValueError("Duo Codec requires a fresh block zero")
            if len(self.sessions) >= self.max_sessions:
                raise BufferError("Duo Codec session limit")
            sess = _CodecSession(block.fence, block.tenant, DuoExactVideoDecoder(self.video), block.video.shape)
            self.sessions[block.session_id] = sess
        bad = (sess.fence, sess.tenant, sess.next_block) != (block.fence, block.tenant, block.block)
        if bad or block.video.shape != sess.video_shape:
            raise ValueError("Stale or noncontiguous Duo Codec block")
        is_reply = getattr(self, "_is_reply_rank", True)
        dev_ctx = current_omni_platform.device(self.device) if self.device.type != "cpu" else nullcontext()
        try:
            with torch.inference_mode(), dev_ctx:
                rgb = sess.decoder.decode(block.video)
                wave = self._decode_audio_wave(block.audio) if is_reply else None
            cnt = sample_boundary(block.block + 1) - sample_boundary(block.block)
            payload = encode_av_chunk(rgb, wave[:, :cnt].cpu(), block.block) if is_reply and wave is not None else None
        except Exception:
            self.close_session(block.session_id, block.fence)
            raise
        sess.next_block += 1
        if block.final:
            self.close_session(block.session_id, block.fence)
        meta = {"session_id": block.session_id, "fence": block.fence, "block": block.block}
        return DiffusionOutput(custom_output={"payload": payload, "metadata": meta})

    def forward(self, batch):
        return [self._decode_block(r.prepared_layout) for r in batch.requests]

    def close(self) -> None:
        self.sessions.clear()
        self.admitted_sessions.clear()


def get_duo_codec_pre_process_func(od_config):
    def preprocess(request):
        if request.prepared_layout is None:
            request.prepared_layout = codec_from_wire(request.prompt["additional_information"]["duo_codec"])
        c = request.prepared_layout
        validate_codec_block(c)
        request.batch_compatibility_key = ("duo_codec", tuple(c.video.shape), str(c.video.dtype))
        return request

    return preprocess
