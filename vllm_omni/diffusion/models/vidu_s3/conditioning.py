# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (pipeline.py, stages/audio.py, encoders/speech.py,
# audio_vae/dac.py).
"""Input conditioning: media I/O, avatar audio, and speech encoding.

Contents
--------
* **Media I/O** — avatar portrait images and editing source videos, resized to
  Vidu's half-resolution grid, returned as contiguous ``[1, C, T, H, W]`` RGB
  tensors in ``[-1, 1]``.
* **Avatar audio** — the ``[1, 832, 8 + 25*N_chunks]`` conditioning tensor
  consumed by the Dense and MoE backbone Avatar paths.
* **Speech encoder** — a Wav2Vec2 wrapper that accepts waveforms at 48 kHz,
  resamples to 16 kHz with a windowed-sinc kernel (no torchaudio), and emits
  hidden states at 50 tokens/s aligned to the audio VAE latent grid.
"""

from __future__ import annotations

import itertools
import json
import math
import shutil
import subprocess
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors import safe_open
from torch import nn
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from vllm_omni.platforms import current_omni_platform

from .utils import resolve_gpu_device

# ===========================================================================
# Media I/O
# ===========================================================================

EDITING_FPS = "fps=24:round=up"  # sample the frame at or before each 1/24 s tick
VIDEO_BATCH = 8  # frames decoded per read, bounding the native-size buffer


def read_video(path: Path, filters: str, limit: int | None, output_args: list[str]) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg not found in PATH; Vidu S3 Editing requires ffmpeg")
    args = [
        ffmpeg,
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(path.resolve(strict=True)),
        "-an",
        "-sn",
        "-dn",
        "-vf",
        filters,
    ]
    if limit is not None:
        args.extend(["-frames:v", str(limit)])
    return subprocess.check_output([*args, *output_args, "pipe:1"])


def check_frames(count: int, limit: int | None) -> None:
    """Reject an unreadable video, or one shorter than the requested length.

    A longer source is fine: callers that ask for ``limit`` frames only consume
    that prefix, which is how Editing edits the first ``num_frames`` of a clip.
    """
    if count == 0:
        raise ValueError("Editing source contains no frames at 24 fps")
    if limit is not None and count < limit:
        raise ValueError(f"Editing source has {count} frames at 24 fps, expected at least {limit}")


def _iter_pyav_24fps_frames(path: Path, frame_limit: int | None):
    """Yield 24-fps filtered ``av.VideoFrame`` objects when the ``ffmpeg`` CLI is absent."""
    import av  # noqa: PLC0415

    resolved = str(path.resolve(strict=True))
    try:
        container = av.open(resolved)
    except (OSError, ValueError, av.FFmpegError) as exc:
        raise OSError(f"Could not open Editing source video {resolved}: {exc}") from exc
    try:
        with container:
            if not container.streams.video:
                raise OSError(f"Editing source contains no video stream: {resolved}")
            stream = container.streams.video[0]
            graph = av.filter.Graph()
            src = graph.add_buffer(template=stream)
            fps_filter = graph.add("fps", "24:round=up")
            sink = graph.add("buffersink")
            src.link_to(fps_filter)
            fps_filter.link_to(sink)
            graph.configure()

            emitted = 0
            for frame in container.decode(stream):
                graph.push(frame)
                while True:
                    try:
                        filtered = graph.pull()
                    except (av.BlockingIOError, av.EOFError):
                        break
                    yield filtered
                    emitted += 1
                    if frame_limit is not None and emitted >= frame_limit:
                        return
            graph.push(None)
            while True:
                try:
                    filtered = graph.pull()
                except (av.BlockingIOError, av.EOFError):
                    break
                yield filtered
                emitted += 1
                if frame_limit is not None and emitted >= frame_limit:
                    return
    except av.FFmpegError as exc:
        raise OSError(f"Could not decode Editing source video {resolved}: {exc}") from exc


def probe_editing_source(path: Path, frame_limit: int | None, *, max_frames: int | None = None) -> tuple[int, int, int]:
    """Probe an Editing source at 24 fps: ``(width, height, frames)``.

    Counts at most ``frame_limit`` frames, or the whole source when it is ``None``
    (stopping after ``max_frames + 1`` frames when ``max_frames`` is set).
    """
    read_limit = frame_limit if frame_limit is not None else (max_frames + 1 if max_frames is not None else None)
    if shutil.which("ffmpeg") is None:
        frames = 0
        dims: tuple[int, int] | None = None
        for frame in _iter_pyav_24fps_frames(path, read_limit):
            if dims is None:
                dims = (int(frame.width), int(frame.height))
            frames += 1
        check_frames(frames, frame_limit)
        if dims is None:
            raise ValueError("Could not determine Editing source dimensions")
        return dims[0], dims[1], frames

    records = (
        read_video(path, EDITING_FPS, read_limit, ["-c:v", "wrapped_avframe", "-f", "framecrc"])
        .decode("ascii")
        .splitlines()
    )
    frames = sum(line.startswith("0,") for line in records)
    check_frames(frames, frame_limit)
    for line in records:
        if line.startswith("#dimensions "):
            w, h = line.partition(":")[2].strip().split("x")
            return int(w), int(h), frames
    raise ValueError("Could not determine Editing source dimensions")


def image_size(path: str | Path, label: str = "image") -> tuple[int, int]:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{label} requires a readable local image: {path}")
    try:
        with Image.open(path) as img:
            img.load()
            # A phone photo's orientation tag turns the stored pixels, so the
            # size must describe the image as it is displayed.
            return ImageOps.exif_transpose(img).size  # (width, height)
    except OSError as exc:
        raise ValueError(f"{label} requires a readable local image: {path}") from exc


def canvas_size(side: float, aspect: float) -> tuple[int, int]:
    """Fit a ``side``-squared-area canvas to *aspect* on the 16-pixel grid.

    A preset names the pixel *area* rather than the short side, so preset 384
    is 384x384 square, 512x288 at 16:9 and 336x448 at 3:4. Returns
    ``(width, height)``.
    """
    height = math.sqrt(side * side / aspect)
    return max(16, round(height * aspect / 16) * 16), max(16, round(height / 16) * 16)


def editing_canvas_size(side: float, width: int, height: int) -> tuple[int, int]:
    """Fit the native Editing canvas by rounding each scaled axis down."""
    scale = math.sqrt(side * side / (width * height))
    return max(1, int(width * scale / 16)) * 16, max(1, int(height * scale / 16)) * 16


def load_image(
    path: str | Path,
    size: tuple[int, int] | None = None,
    *,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> torch.Tensor:
    """Load an RGB image as ``[1, 3, 1, H, W]`` in ``[-1, 1]``.

    ``size`` is ``(width, height)``. When omitted the image keeps its own pixel
    dimensions; callers that need the model canvas pass it explicitly.
    """
    with Image.open(path) as source:
        return pil_to_tensor(ImageOps.exif_transpose(source), size, resample=resample)


def pil_to_tensor(image: Image.Image, size: tuple[int, int] | None, *, resample: Image.Resampling) -> torch.Tensor:
    rgb = np.asarray(image.convert("RGB").resize(size or image.size, resample), dtype=np.float32)
    return torch.from_numpy(rgb / 127.5 - 1).permute(2, 0, 1)[None, :, None]


def load_editing_reference(image: str | Image.Image, size: tuple[int, int]) -> torch.Tensor:
    image_context = nullcontext(image) if isinstance(image, Image.Image) else Image.open(image)
    with image_context as source:
        reference = ImageOps.exif_transpose(source)
        if "A" in reference.getbands() or "transparency" in reference.info:
            reference = reference.convert("RGBA")
            background = Image.new("RGB", reference.size, "white")
            background.paste(reference, mask=reference.getchannel("A"))
            reference = background
        return pil_to_tensor(reference, size, resample=Image.Resampling.BILINEAR)


def load_video(
    path: str | Path,
    size: tuple[int, int],
    limit: int,
    source_size: tuple[int, int],
) -> torch.Tensor:
    """Load an Editing source as ``[1, 3, T, H, W]`` in ``[-1, 1]`` at 24 fps.

    Frames are decoded at *source_size* and resampled to *size* with a bilinear
    kernel that antialiases the downsample, as the reference preprocessing
    does. *limit* is the number of frames read.
    """
    width, height = size
    source_width, source_height = source_size
    frame_bytes = source_width * source_height * 3
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        frames = torch.empty((limit, 3, height, width), dtype=torch.float32)
        count = 0
        pending: list[np.ndarray] = []
        for frame in _iter_pyav_24fps_frames(Path(path), limit):
            rgb = frame.to_ndarray(format="rgb24")
            if (rgb.shape[1], rgb.shape[0]) != (source_width, source_height):
                raise ValueError("Editing source changed frame dimensions during decode")
            pending.append(rgb)
            if len(pending) >= VIDEO_BATCH:
                batch = torch.from_numpy(np.stack(pending, axis=0)).permute(0, 3, 1, 2).float()
                batch = F.interpolate(batch, size=(height, width), mode="bilinear", align_corners=False, antialias=True)
                take = min(batch.shape[0], limit - count)
                frames[count : count + take] = batch[:take].div_(127.5).sub_(1)
                count += take
                pending.clear()
        if pending and count < limit:
            batch = torch.from_numpy(np.stack(pending, axis=0)).permute(0, 3, 1, 2).float()
            batch = F.interpolate(batch, size=(height, width), mode="bilinear", align_corners=False, antialias=True)
            take = min(batch.shape[0], limit - count)
            frames[count : count + take] = batch[:take].div_(127.5).sub_(1)
            count += take
        check_frames(count, limit)
        return frames[:count].permute(1, 0, 2, 3).unsqueeze(0)
    command = [
        ffmpeg,
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(Path(path).resolve(strict=True)),
        "-an",
        "-sn",
        "-dn",
        "-vf",
        EDITING_FPS,
        "-frames:v",
        str(limit),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    frames = torch.empty((limit, 3, height, width), dtype=torch.float32)
    count = 0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        while data := decoder.stdout.read(VIDEO_BATCH * frame_bytes):
            if len(data) % frame_bytes:
                raise ValueError("Editing source did not produce complete frames at 24 fps")
            batch = torch.frombuffer(bytearray(data), dtype=torch.uint8)
            batch = batch.reshape(-1, source_height, source_width, 3).permute(0, 3, 1, 2).float()
            batch = F.interpolate(
                batch,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            take = min(batch.shape[0], limit - count)
            frames[count : count + take] = batch[:take].div_(127.5).sub_(1)
            count += take
        if returncode := decoder.wait():
            raise subprocess.CalledProcessError(returncode, command)
    check_frames(count, limit)
    return frames[:count].permute(1, 0, 2, 3).unsqueeze(0)


# ===========================================================================
# Avatar audio conditioning
# ===========================================================================

HEAD_SECONDS = 1 / 6  # 1/6 s silent head window
AUDIO_SAMPLE_RATE = 48_000  # DAC operates at 48 kHz
CHUNK_SAMPLES = 24_000  # 0.5 s = 24 000 samples per body chunk
CHUNK_TOKENS = 25  # 24000 / 960 = 25 tokens per chunk
HEAD_TOKENS = 8  # 8000 samples / 960 ≈ 8 tokens for the head window


def fit_audio(audio: torch.Tensor, duration: float) -> torch.Tensor:
    """Trim/pad ``[1, C, T]`` 48 kHz audio to whole 0.5 s chunks covering *duration*."""
    if audio.ndim != 3 or audio.shape[0] != 1:
        raise ValueError(f"audio must be [1, C, T], got {tuple(audio.shape)}")
    if audio.shape[1] == 1:
        audio = audio.expand(-1, 2, -1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    n_chunks = max(1, math.ceil(duration * 2))
    target = n_chunks * CHUNK_SAMPLES
    audio = audio.clamp(-1.0, 1.0)[..., :target]
    return F.pad(audio, (0, max(0, target - audio.shape[-1])))


def encode_audio_chunks(
    audio_vae: DacAudioVAE,
    waveform: torch.Tensor,
    token_boundaries: Sequence[int],
    *,
    overlap_tokens: int = 0,
) -> torch.Tensor:
    """Encode token intervals of *waveform* independently, cropping overlap."""
    stride = audio_vae.downsampling_ratio
    pieces = []
    for start, stop in itertools.pairwise(token_boundaries):
        left = max(0, (start - overlap_tokens) * stride)
        right = min(waveform.shape[-1], (stop + overlap_tokens) * stride)
        latent = audio_vae.encode(waveform[..., left:right])
        drop = start - left // stride
        pieces.append(latent[..., drop : drop + stop - start])
    return torch.cat(pieces, dim=2)


def build_avatar_audio(
    audio: torch.Tensor,
    duration: float,
    audio_vae: DacAudioVAE,
    wav2vec: Wav2Vec2Encoder,
    device: torch.device,
) -> torch.Tensor:
    """Build ``[1, 832, 8 + 25*N_chunks]`` avatar audio conditioning (fp32).

    Args:
        audio: ``[1, C, T]`` waveform at 48 kHz.
        duration: requested video duration (multiple of 0.5 s).
        audio_vae: DAC VAE with ``encode()`` and ``downsampling_ratio=960``.
        wav2vec: ``Wav2Vec2Encoder`` returning ``[B, T_speech, 768]``.
        device: target device for the output tensor.
    """
    if abs(duration * 2 - round(duration * 2)) > 1e-6:
        raise ValueError("avatar audio requires duration in multiples of 0.5 s")
    if getattr(audio_vae, "downsampling_ratio", None) != 960:
        raise ValueError("avatar audio requires the 48 kHz / 960 DAC grid")

    body = fit_audio(audio, duration)
    head = body.new_zeros(1, body.shape[1], round(AUDIO_SAMPLE_RATE * HEAD_SECONDS))
    n_chunks = body.shape[-1] // CHUNK_SAMPLES
    boundaries = range(0, n_chunks * CHUNK_TOKENS + 1, CHUNK_TOKENS)

    latents = torch.cat(
        [audio_vae.encode(head), encode_audio_chunks(audio_vae, body, boundaries, overlap_tokens=5)],
        dim=2,
    )  # [1, 64, 8 + 25*N]

    speech = wav2vec(torch.cat([head, body], dim=-1)).transpose(1, 2)
    # [1, 768, 8 + 25*N]

    if latents.shape[-1] != speech.shape[-1]:
        raise ValueError(f"audio condition length mismatch: latents={latents.shape[-1]} speech={speech.shape[-1]}")
    return torch.cat([latents.to(device), speech.to(device)], dim=1)


class StreamingAvatarAudioEncoder:
    """Incremental 0.5 s audio condition encoder for unbounded Avatar streaming.

    Maintains a left overlap buffer of ``overlap_tokens`` DAC frames (5 * 960 =
    4,800 samples at 48 kHz) and a rolling Wav2Vec2 context tail so each 0.5 s
    chunk produces ``[1, 832, 25]`` aligned audio conditioning without holding
    the entire session's waveform in memory.
    """

    def __init__(
        self,
        audio_vae: DacAudioVAE,
        wav2vec: Wav2Vec2Encoder,
        *,
        overlap_tokens: int = 5,
        wav2vec_context_chunks: int = 2,
    ) -> None:
        if getattr(audio_vae, "downsampling_ratio", None) != 960:
            raise ValueError("StreamingAvatarAudioEncoder requires the 48 kHz / 960 DAC grid")
        self.audio_vae = audio_vae
        self.wav2vec = wav2vec
        self.overlap_tokens = overlap_tokens
        self.overlap_samples = overlap_tokens * audio_vae.downsampling_ratio
        self.wav2vec_context_samples = max(1, wav2vec_context_chunks) * CHUNK_SAMPLES
        self._dac_tail: torch.Tensor | None = None
        self._w2v_tail: torch.Tensor | None = None
        self._head_emitted = False

    def reset(self) -> None:
        self._dac_tail = None
        self._w2v_tail = None
        self._head_emitted = False

    def _normalize_stereo(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 1:
            audio = audio.unsqueeze(0).unsqueeze(0)
        elif audio.ndim == 2:
            audio = audio.unsqueeze(0)
        if audio.ndim != 3 or audio.shape[0] != 1:
            raise ValueError(f"audio chunk must be [1, C, T], got {tuple(audio.shape)}")
        if audio.shape[1] == 1:
            audio = audio.expand(-1, 2, -1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]
        return audio.float().clamp(-1.0, 1.0)

    def encode_head(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Emit the silent head window ``(audio_ref[1,64,8], speech_cond[1,768,8])``."""
        head = torch.zeros(1, 2, round(AUDIO_SAMPLE_RATE * HEAD_SECONDS), dtype=torch.float32)
        latents = self.audio_vae.encode(head)
        speech = self.wav2vec(head).transpose(1, 2)
        if latents.shape[-1] != HEAD_TOKENS or speech.shape[-1] != HEAD_TOKENS:
            raise ValueError(f"head audio condition mismatch: latents={latents.shape[-1]} speech={speech.shape[-1]}")
        self._w2v_tail = head
        self._head_emitted = True
        return latents.to(device), speech.to(device)

    def encode_chunk(
        self,
        audio_chunk_48k: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode one 0.5 s (24,000-sample) 48 kHz chunk.

        Returns ``(audio_ref[1,64,25], speech_cond[1,768,25], stereo_wave[2,24000])``.
        """
        chunk = self._normalize_stereo(audio_chunk_48k)
        if chunk.shape[-1] < CHUNK_SAMPLES:
            chunk = F.pad(chunk, (0, CHUNK_SAMPLES - chunk.shape[-1]))
        elif chunk.shape[-1] > CHUNK_SAMPLES:
            chunk = chunk[..., :CHUNK_SAMPLES]

        if self._dac_tail is not None:
            dac_in = torch.cat([self._dac_tail, chunk], dim=-1)
            drop_tokens = self._dac_tail.shape[-1] // self.audio_vae.downsampling_ratio
        else:
            dac_in = chunk
            drop_tokens = 0
        dac_full = self.audio_vae.encode(dac_in)
        latents = dac_full[..., drop_tokens : drop_tokens + CHUNK_TOKENS]
        self._dac_tail = chunk[..., -self.overlap_samples :].clone()

        if self._w2v_tail is not None:
            w2v_in = torch.cat([self._w2v_tail, chunk], dim=-1)
        else:
            w2v_in = chunk
        speech_full = self.wav2vec(w2v_in).transpose(1, 2)
        speech = speech_full[..., -CHUNK_TOKENS:]
        self._w2v_tail = w2v_in[..., -self.wav2vec_context_samples :].clone()

        if latents.shape[-1] != CHUNK_TOKENS or speech.shape[-1] != CHUNK_TOKENS:
            raise ValueError(f"chunk audio condition mismatch: latents={latents.shape[-1]} speech={speech.shape[-1]}")
        return latents.to(device), speech.to(device), chunk[0].cpu()


# ===========================================================================
# Wav2Vec2 speech encoder
# ===========================================================================

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
W2V_SAMPLE_RATE = 16_000
W2V_TOKEN_RATE = 50


def sinc_resample(
    waveform: torch.Tensor,
    orig_freq: int,
    new_freq: int,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
) -> torch.Tensor:
    """Windowed-sinc resampler, torch-only (no torchaudio)."""
    if orig_freq == new_freq:
        return waveform
    orig_freq, new_freq = int(orig_freq), int(new_freq)
    gcd = math.gcd(orig_freq, new_freq)
    orig_freq //= gcd
    new_freq //= gcd
    in_shape = waveform.shape
    length = in_shape[-1]
    work = waveform.reshape(-1, 1, length).float()
    device = work.device
    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
    idx = torch.arange(-width, width + orig_freq, device=device, dtype=torch.float32)
    t = (
        torch.arange(0, -new_freq, -1, device=device, dtype=torch.float32)[:, None, None] / new_freq
        + idx[None, None, :] / orig_freq
    )
    t = t * base_freq
    t = t.clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    scale = base_freq / orig_freq
    kernels = torch.where(t == 0, torch.tensor(1.0, device=device), torch.sin(t) / t)
    kernels = kernels * window * scale
    work = F.pad(work, (width, width + orig_freq))
    resampled = F.conv1d(work, kernels, stride=orig_freq)
    resampled = resampled.transpose(1, 2).reshape(work.shape[0], -1)
    target_length = math.ceil(new_freq * length / orig_freq)
    resampled = resampled[..., :target_length]
    return resampled.reshape(*in_shape[:-1], -1).to(waveform.dtype)


def feature_output_length(num_samples: int, conv_kernel, conv_stride) -> int:
    length = num_samples
    for kernel, stride in zip(conv_kernel, conv_stride):
        length = (length - kernel) // stride + 1
    return max(length, 0)


def pad_audio_to_feature_length(audio: torch.Tensor, target_len: int, conv_kernel, conv_stride) -> torch.Tensor:
    cur_len = feature_output_length(audio.shape[-1], conv_kernel, conv_stride)
    if cur_len >= target_len:
        return audio
    lo = audio.shape[-1]
    stride0 = conv_stride[0]
    hi = lo + (target_len - cur_len) * stride0
    while feature_output_length(hi, conv_kernel, conv_stride) < target_len:
        hi += stride0
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if feature_output_length(mid, conv_kernel, conv_stride) >= target_len:
            hi = mid
        else:
            lo = mid
    return F.pad(audio, (0, hi - audio.shape[-1]))


class Wav2Vec2Encoder(torch.nn.Module):
    """Wav2Vec2 wrapper for avatar speech conditioning.

    Accepts ``[T]``, ``[C, T]`` or ``[B, C, T]`` at ``sample_rate`` (48 kHz by
    default); channels are averaged to mono and resampled to 16 kHz.  Returns
    ``[B, T_audio, 768]`` at 50 tokens/s, aligned to the audio VAE grid.
    """

    def __init__(
        self,
        path: str,
        device: str | int | list[int] = "cpu",
        dtype: str | torch.dtype = "bf16",
    ) -> None:
        super().__init__()
        if isinstance(device, (list, tuple)):
            device = device[0]
        self.device = resolve_gpu_device(device)
        self.dtype = DTYPES[dtype.lower()] if isinstance(dtype, str) else dtype
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(path)
        self.model = Wav2Vec2Model.from_pretrained(path, torch_dtype=self.dtype)
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, waveform: torch.Tensor, sample_rate: int = 48_000) -> torch.Tensor:
        if waveform.ndim == 3:
            mono = waveform.detach().float().mean(dim=1)
        elif waveform.ndim == 2:
            mono = waveform.detach().float().mean(dim=0, keepdim=True)
        elif waveform.ndim == 1:
            mono = waveform.detach().float().unsqueeze(0)
        else:
            raise ValueError(f"unexpected waveform shape: {tuple(waveform.shape)}")
        if mono.shape[-1] == 0:
            raise ValueError("waveform is empty")
        target_len = max(1, round(mono.shape[-1] / float(sample_rate) * W2V_TOKEN_RATE))
        conv_kernel = self.model.config.conv_kernel
        conv_stride = self.model.config.conv_stride
        audio = sinc_resample(mono, sample_rate, W2V_SAMPLE_RATE)
        audio = pad_audio_to_feature_length(audio, target_len, conv_kernel, conv_stride)
        input_values = self.feature_extractor(
            [row.cpu().numpy() for row in audio],
            sampling_rate=W2V_SAMPLE_RATE,
            return_tensors="pt",
        ).input_values.to(self.model.feature_projection.projection.weight)
        hidden = self.model(input_values).last_hidden_state
        if hidden.shape[1] < target_len:
            raise ValueError(f"wav2vec produced {hidden.shape[1]} frames < target_len={target_len}")
        return hidden[:, :target_len].contiguous()


# The audio VAE below adapts engine/audio_vae/dac.py. Portions of that
# implementation are adapted from Descript Audio Codec (DAC), Copyright (c)
# 2023-present, Descript, MIT; the 48 kHz stereo adaptation is Copyright (c)
# 2026 Shengshu Vidu S team, MIT. Both licenses ship in the snapshot as
# audio_vae/LICENSE.DAC-MIT and audio_vae/LICENSE.
class Snake1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(shape[0], shape[1], -1)
        x = x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)
        return x.reshape(shape)


def conv(*args, **kwargs) -> nn.Conv1d:
    return nn.utils.weight_norm(nn.Conv1d(*args, **kwargs))


class ResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int = 1):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            conv(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake1d(dim),
            conv(dim, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x + y


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, stride: int):
        super().__init__()
        self.block = nn.Sequential(
            ResidualUnit(dim // 2, dilation=1),
            ResidualUnit(dim // 2, dilation=3),
            ResidualUnit(dim // 2, dilation=9),
            Snake1d(dim // 2),
            conv(
                dim // 2,
                dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, d_model: int, strides: list[int], d_latent: int):
        super().__init__()
        block = [conv(1, d_model, kernel_size=7, padding=3)]
        for stride in strides:
            d_model *= 2
            block.append(EncoderBlock(d_model, stride))
        block += [Snake1d(d_model), conv(d_model, d_latent, kernel_size=3, padding=1)]
        self.block = nn.Sequential(*block)
        self.enc_dim = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DACEncoderWrapper(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        latent_dim: int = 128,
        d_model: int = 128,
        strides: list[int] = (4, 5, 6, 8),
    ):
        super().__init__()
        encoder_out_dim = d_model * 2 ** len(strides)
        self.encoder = Encoder(d_model=d_model, strides=list(strides), d_latent=encoder_out_dim)
        if in_channels != 1:
            self.encoder.block[0] = nn.utils.parametrizations.weight_norm(
                nn.Conv1d(in_channels, d_model, kernel_size=7, padding=3)
            )
        self.proj_out = nn.Conv1d(self.encoder.enc_dim, latent_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(self.encoder(x))


class DacAudioVAE(nn.Module):
    """48 kHz DAC audio VAE encoder for Vidu S3 Avatar conditioning."""

    layer_names = ["encoder.encoder.block"]

    def __init__(
        self,
        path: str,
        device: str | int | list[int] = "cpu",
        dtype: str | torch.dtype = "fp32",
    ) -> None:
        super().__init__()
        if isinstance(device, (list, tuple)):
            device = device[0]
        self.device = resolve_gpu_device(device)
        self.dtype = DTYPES[dtype.lower()] if isinstance(dtype, str) else dtype

        config_path = Path(path) / "config.json"
        weights_path = Path(path) / "model.safetensors"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.sample_rate = int(config.get("sample_rate", 48000))
        self.downsampling_ratio = int(config.get("downsampling_ratio", 960))
        self.io_channels = int(config.get("io_channels", 2))
        self.latent_dim = int(config.get("latent_dim", 64))
        self.norm_latents = bool(config.get("norm_latents", False))

        self.encoder = DACEncoderWrapper(**config["encoder"])
        with safe_open(str(weights_path), framework="pt", device="cpu") as weights:
            encoder_weights = {
                k.removeprefix("encoder."): weights.get_tensor(k)
                for k in weights.keys()  # noqa: SIM118
                if k.startswith("encoder.")
            }
        self.encoder.load_state_dict(encoder_weights, strict=True)
        for module in self.encoder.modules():
            if nn.utils.parametrize.is_parametrized(module, "weight"):
                nn.utils.parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
            elif "weight_g" in module._parameters and "weight_v" in module._parameters:
                nn.utils.remove_weight_norm(module)

        if self.norm_latents:
            mean, var = config.get("latents_mean"), config.get("latents_var")
            if not mean or not var:
                raise ValueError("norm_latents requires latents_mean and latents_var")
            self.register_buffer(
                "latents_mean",
                torch.tensor(mean, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "latents_std",
                torch.tensor(var, dtype=torch.float32).sqrt(),
                persistent=False,
            )

        self.to(self.device, self.dtype)
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 2:
            audio = audio.unsqueeze(0)
        if audio.ndim != 3:
            raise ValueError(f"audio must be [C, L] or [B, C, L], got {tuple(audio.shape)}")
        if audio.shape[1] != self.io_channels:
            raise ValueError(f"audio must have {self.io_channels} channels, got {audio.shape[1]}")
        native_convolutions = (
            torch.backends.cudnn.flags(
                enabled=False, benchmark=None, benchmark_limit=None, deterministic=None, allow_tf32=None
            )
            if current_omni_platform is not None and current_omni_platform.is_rocm()
            else nullcontext()
        )
        with native_convolutions:
            latents = self.encoder(audio.to(self.encoder.proj_out.weight)).chunk(2, dim=1)[0]
        if self.norm_latents:
            latents = (latents - self.latents_mean.view(1, -1, 1)) / self.latents_std.view(1, -1, 1)
        return latents
