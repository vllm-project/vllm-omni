# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 pipeline for vLLM-Omni.

Supports Avatar (audio-driven talking-head) and Editing (reference-guided
video editing) for both the Mini (Dense INT8, 1 GPU or CP4) and Pro
(MoE W4A8, TP4) variants.

Scope: offline, one request at a time, no batching, no step execution, no CFG,
no LoRA, no offload, no CUDA graphs. Avatar runs 3 denoise steps; Editing 2.

Model directory layout (from ``model_index.json``)::

    <root>/
    ├── model_index.json               # _class_name: "ViduS3Pipeline"
    ├── <variant>/backbone/quantized/  # DiT weights (Mini INT8 or Pro W4A8)
    ├── refiner/<task>/quantized/      # Refiner weights
    ├── local/video_vae/Wan2.2_VAE.pth # optional local copy; otherwise fetched from Wan-AI
    ├── lightvae/decoder.safetensors   # LightVAE EMA decoder (student)
    ├── audio_vae/                     # DAC audio VAE
    └── local/
        ├── text_encoder/              # T5Gemma-9B (optional; falls back to HF)
        └── wav2vec/                   # Wav2Vec2 (optional; falls back to HF)

Request extra_args
------------------
Avatar:
  image_path (str):  portrait image for the talking head.
  audio_path (str):  driving audio; resampled to 48 kHz if needed.
  backbone_resolution (str):  "384", "512", "768", "360p", "480p", … (default "512")
Editing:
  video_path (str):  source video to edit.
  reference_image_paths (list[str]):  1-2 reference images.
  backbone_resolution (str):  same presets as above.

Registry (vllm_omni/diffusion/registry.py)::

    "ViduS3Pipeline": ("vidu_s3", "pipeline_vidu_s3", "ViduS3Pipeline")
    "ViduS3Pipeline": "get_vidu_s3_post_process_func"
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
from collections import OrderedDict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from transformers import AutoConfig, AutoTokenizer
from vllm.logger import init_logger

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import get_sp_group, get_world_group
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.models.interface import SupportAudioInput, SupportAudioOutput, SupportImageInput
from vllm_omni.diffusion.utils.media_utils import ChunkedMP4Encoder, mux_video_audio_bytes
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific
from vllm_omni.platforms import current_omni_platform

from .conditioning import (
    DacAudioVAE,
    Wav2Vec2Encoder,
    build_avatar_audio,
    canvas_size,
    image_size,
    load_image,
    load_video,
    probe_editing_source,
)
from .utils import (
    ViduS3AvatarBackboneRequest,
    ViduS3AvatarRefinerRequest,
    ViduS3EditingBackboneRequest,
    ViduS3EditingRefinerRequest,
    ascend_avatar_acceleration,
    parse_prompt_timeline,
    watermark_frames,
)
from .vae import ViduS3VideoCodec
from .weights import ViduS3Checkpoint, export_shards

logger = init_logger(__name__)

HF_TEXT_ENCODER = "google/t5gemma-9b-9b-prefixlm-it"
HF_WAV2VEC = "facebook/wav2vec2-base-960h"
HF_VIDEO_VAE = "Wan-AI/Wan2.2-TI2V-5B"
VIDEO_VAE_FILE = "Wan2.2_VAE.pth"
MAX_TEXT_TOKENS = 4096

# Reading a request's media can fail on the client's side: unreadable files, or
# ffmpeg refusing a stream. Every rank must hear about it, so rank 0 turns these
# into a client error before the other ranks block waiting for the payload.
INPUT_ERRORS = (OSError, subprocess.CalledProcessError)

RESOLUTION_PRESETS: dict[str, int] = {
    "384": 384,
    "512": 512,
    "768": 768,
    "360p": 480,
    "480p": 640,
    "540p": 720,
    "720p": 960,
    "1080p": 1440,
}
MODEL_VARIANTS = ("avatar-pro", "avatar-mini", "editing-pro", "editing-mini")


# ---------------------------------------------------------------------------
# Post-process hook (registered in registry.py)
# ---------------------------------------------------------------------------


def vidu_s3_post_process(output: tuple[bytes, int | None], output_type: str = "np") -> dict:
    """Convert (mp4_bytes, sample_rate|None) to a standard DiffusionOutput payload."""
    del output_type
    video_bytes, sample_rate = output
    result: dict = {"video": [video_bytes], "fps": 24}
    if sample_rate is not None:
        result.update(audio=[None], audio_sample_rate=sample_rate)
    return result


def get_vidu_s3_post_process_func(od_config: OmniDiffusionConfig):
    del od_config
    return vidu_s3_post_process


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class ViduS3Pipeline(nn.Module, SupportImageInput, SupportAudioInput, SupportAudioOutput):
    """Vidu S3 Avatar / Editing pipeline.

    **Loading.**  ``__init__`` only validates the configuration and reads
    ``model_index.json`` to resolve the task/variant, so the pipeline can be
    constructed from a local snapshot without tensor files. A Hub model resolves
    its selected partition during construction. :meth:`ensure_loaded` builds the
    text encoder and the Avatar audio stack.  The VAE, backbone and refiner
    load inside a request one stage at a time.  On a card that cannot hold them
    together each is released after its stage, so only the largest stage is
    resident; on a card that can, they stay loaded for later requests (see
    :meth:`stage_model`).

    **Weight loading.**  Every component reads its own checkpoint and every
    parameter is marked ``is_checkpoint_optional = True``, so the loader's
    strict missing-weight check passes with an empty ``weights_sources``.

    Registered as ``ViduS3Pipeline`` in ``_DIFFUSION_MODELS``.

    Configuration via ``model_config`` (the ``Omni(model_config=...)`` field)::

        model_variant (str):
            "avatar-pro" | "avatar-mini" | "editing-pro" | "editing-mini"
            (default: "avatar-pro")
        text_encoder_device (str | torch.device):
            Where rank 0 keeps the 17 GiB T5Gemma encoder when
            tensor_parallel_size=1; defaults to rank 0's device. "cpu", or a GPU
            that no rank uses, keeps it off the video GPUs. With TP every rank
            keeps its shard on its own device, so the option is rejected.
        keep_models_resident (bool):
            Keep the VAE, backbone and refiner loaded between stages and
            requests. Mini defaults to whether every rank's device has room for
            all three beside the conditioning encoders; Pro defaults to False.
            A rank on that default returns to one stage at a time after it runs
            out of memory. The fallback is best-effort: it is local to the
            rank, an explicit True is kept, and an out-of-memory error inside a
            collective can still leave the other ranks waiting.
        conditioning_cache_size (int):
            How many recent prompts, soundtracks, portraits, Editing sources
            and reference images keep their conditioning, per kind, so that a
            request repeating one skips its encoder. 0 keeps none and hashes no
            media. Defaults to 4 for Mini and 0 for Pro. Under tensor
            parallelism the text encoder runs on every rank and is not cached,
            so on Pro the option covers media only.
    """

    supports_request_batch: ClassVar[bool] = False
    supports_step_execution: ClassVar[bool] = False
    dummy_run_num_frames: ClassVar[int] = 0
    support_image_input: ClassVar[bool] = True
    support_audio_input: ClassVar[bool] = True

    # Empty: all weights loaded lazily; loader skips the strict check.
    weights_sources: ClassVar[list] = []

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        del prefix
        super().__init__()
        self.od_config = od_config
        validate_configuration(od_config)

        cfg = getattr(od_config, "model_config", None) or {}
        variant_str = str(cfg.get("model_variant", "avatar-pro"))
        if variant_str not in MODEL_VARIANTS:
            raise ValueError(f"model_variant must be one of {', '.join(MODEL_VARIANTS)}")
        expected_task = variant_str.split("-", 1)[0]
        if od_config.task_type is not None and od_config.task_type != expected_task:
            raise ValueError(f"task_type={od_config.task_type!r} does not match model_variant={variant_str!r}")
        # T5Gemma splits only over TP ranks. With TP every rank keeps its shard on
        # its own device; one shared device would stack every shard on one card.
        # Without TP it is a single 17 GiB copy on rank 0, which does not fit
        # beside the Mini backbone on a 32 GiB card and may move elsewhere.
        self.text_encoder_sharded = od_config.parallel_config.tensor_parallel_size > 1
        if self.text_encoder_sharded and cfg.get("text_encoder_device") is not None:
            raise ValueError("text_encoder_device requires tensor_parallel_size=1")
        self.text_encoder_device = torch.device(cfg.get("text_encoder_device") or get_local_device())
        self.revision = od_config.revision
        self.model_root = resolve_model_root(str(od_config.model), self.revision, variant_str)

        # Cheap metadata read (no tensor load) so task/variant are available
        # without touching checkpoint files.
        self.checkpoint = ViduS3Checkpoint.from_snapshot(self.model_root, variant_str, validate=False)
        self.task = self.checkpoint.task  # "avatar" | "editing"
        self.variant = self.checkpoint.variant  # "pro" | "mini"
        validate_parallelism(od_config, self.variant)

        self.device = get_local_device()
        self.ascend_avatar_fast = False
        if self.task == "avatar" and self.device.type == "npu":
            from vllm_omni.platforms.npu.models.vidu_s3 import supports_avatar_acceleration

            self.ascend_avatar_fast = supports_avatar_acceleration(self.device)
        self.loaded = False
        resident = cfg.get("keep_models_resident", None if self.variant == "mini" else False)
        if resident is not None and not isinstance(resident, bool):
            raise ValueError("keep_models_resident must be a boolean")
        self.keep_models_resident: bool | None = resident
        self.resident_by_default = resident is None
        self.resident_models: dict[str, nn.Module] = {}
        self.stage_reached = False
        capacity = cfg.get("conditioning_cache_size", 4 if self.variant == "mini" else 0)
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:
            raise ValueError("conditioning_cache_size must be a non-negative integer")
        self.conditioning = ConditioningCache(capacity)

        # Component holders; populated by ensure_loaded().
        self.backbone: nn.Module | None = None
        self.refiner: nn.Module | None = None
        self.vae: ViduS3VideoCodec | None = None
        self.tokenizer = None
        self.text_encoder: nn.Module | None = None
        self.audio_vae: DacAudioVAE | None = None
        self.speech_encoder: Wav2Vec2Encoder | None = None

    # ── lazy component loading ───────────────────────────────────────────────

    def wan_vae_path(self) -> Path:
        """Resolve the Wan2.2 teacher VAE the released snapshot leaves out.

        A downloaded snapshot keeps it at ``local/video_vae/Wan2.2_VAE.pth``, or
        flat at the root; a Hub snapshot resolves the file from its own repository.
        """
        candidates = (
            self.model_root / "local" / "video_vae" / VIDEO_VAE_FILE,
            self.model_root / VIDEO_VAE_FILE,
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        folder = download_weights_from_hf_specific(
            HF_VIDEO_VAE,
            cache_dir=None,
            allow_patterns=[VIDEO_VAE_FILE],
            require_all=True,
        )
        return Path(folder) / VIDEO_VAE_FILE

    def stage_model(self, name: str) -> nn.Module:
        """Return the ``vae``, ``backbone`` or ``refiner``, loading it when it is not resident.

        A resident model serves every later stage and request and is reset to
        the state of a freshly built one, so results do not depend on residency.
        """
        self.stage_reached = True
        model = self.resident_models.get(name)
        if model is not None:
            model.reset()
            return model
        model = {"vae": self.load_vae, "backbone": self.load_backbone, "refiner": self.load_refiner}[name]()
        if self.keep_models_resident:
            self.resident_models[name] = model
        return model

    def release(self) -> None:
        """Return a stage's memory to the driver.

        Without resident models, requests run one stage at a time (encode,
        backbone, refine) and release each model before loading the next, so
        two stages never share a card and only the largest stage is loaded.
        Resident models keep their memory, so there is nothing to return.
        """
        if self.resident_models:
            return
        gc.collect()
        if torch.accelerator.is_available():
            torch.accelerator.synchronize()
            torch.accelerator.empty_cache()

    def ensure_loaded(self) -> None:
        """Build the conditioning encoders (idempotent).

        With TP every rank builds its T5Gemma shard, because the shards encode
        together. Otherwise rank 0 alone builds T5Gemma; it alone builds the
        Avatar audio encoders in either case, and :meth:`run` broadcasts their
        outputs. The video stack (VAE, backbone, refiner) loads inside
        :meth:`run`: per stage, or once when ``keep_models_resident`` holds.
        """
        if self.loaded:
            return
        self.checkpoint.validate()  # check shard files now that we need them
        conditioning_rank = get_world_group().rank_in_group == 0

        # ── text encoder (T5Gemma-9B, reuses vllm_omni t5_gemma_encoder) ──────
        if self.text_encoder_sharded or conditioning_rank:
            te_path = text_encoder_path(self.model_root)
            self.tokenizer = AutoTokenizer.from_pretrained(te_path)
            from vllm_omni.diffusion.models.t5_encoder.t5_gemma_encoder import T5GemmaEncoderModelTP

            # T5Gemma ships an encoder/decoder pair; only the encoder sub-config
            # describes the stack we build.
            te_config = AutoConfig.from_pretrained(te_path).encoder
            self.text_encoder = (
                T5GemmaEncoderModelTP(te_config)
                .to(device=self.text_encoder_device, dtype=torch.bfloat16)
                .eval()
                .requires_grad_(False)
            )
            load_t5gemma_weights(self.text_encoder, te_path)

        # ── audio components (Avatar only) ────────────────────────────────────
        if self.task == "avatar" and conditioning_rank:
            audio_device = self.text_encoder_device if self.ascend_avatar_fast else torch.device("cpu")
            self.audio_vae = DacAudioVAE(self.model_root / "audio_vae", device=audio_device)
            local_w2v = self.model_root / "local" / "wav2vec"
            w2v_path = str(local_w2v) if local_w2v.is_dir() else HF_WAV2VEC
            self.speech_encoder = Wav2Vec2Encoder(w2v_path, device=self.device)

        # Mark every parameter optional so the loader skips the strict check.
        for param in self.parameters():
            param.is_checkpoint_optional = True

        self.loaded = True

    def agree_on_residency(self, group) -> bool:
        """Whether every rank's device has room for the resident stage models.

        The ranks run their collectives together, so one rank that reloads each
        stage sets the pace for all of them: residency is all or none. Only
        CUDA devices are measured; every rank shares the device type, so on
        any other device all of them answer False without a collective. A rank
        that cannot measure its room votes False, so every rank still reaches
        the reduction.
        """
        if self.device.type != "cuda":
            return False
        try:
            fits = models_fit_resident(self.checkpoint, self.device, self.wan_vae_path())
        except Exception:
            logger.warning("Vidu S3 could not measure room for resident stage models on %s", self.device, exc_info=True)
            fits = False
        if group.world_size > 1:
            local = torch.tensor([int(fits)], device=self.device)
            fits = bool(group.all_reduce(local, op=torch.distributed.ReduceOp.MIN).item())
        logger.info("Vidu S3 stage models stay resident on %s: %s", self.device, fits)
        return fits

    def load_vae(self) -> ViduS3VideoCodec:
        return ViduS3VideoCodec(
            self.wan_vae_path(),
            self.model_root / "lightvae" / "decoder.safetensors",
            group=get_world_group().device_group if self.variant == "pro" else None,
            device=self.device,
        )

    def load_backbone(self) -> nn.Module:
        if self.variant == "pro":
            from .moe_backbone import ViduS3MoEBackbone

            return ViduS3MoEBackbone(
                path=self.checkpoint.backbone,
                device=self.device,
                task=self.task,
                tp_group=get_world_group().device_group,
            )
        from .dense_backbone import ViduS3DenseBackbone

        sp_group = get_sp_group()
        cp_group = sp_group.device_group if sp_group.world_size > 1 else None
        return ViduS3DenseBackbone(
            path=self.checkpoint.backbone,
            device=self.device,
            task=self.task,
            cp_group=cp_group,
        )

    def load_refiner(self) -> nn.Module:
        from .dense_refiner import ViduS3DenseRefiner

        # A full Dense INT8 model (6.5-12.9 B) per rank does not fit beside a
        # Pro backbone shard, so the refiner always shards its token sequence
        # over the whole world.
        return ViduS3DenseRefiner(
            path=self.checkpoint.refiner,
            device=self.device,
            task=self.task,
            cp_group=get_world_group().device_group,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Trigger lazy loading and drain the (empty) weight iterator."""
        self.ensure_loaded()
        for weight in weights:
            del weight
        return set()

    # ── forward ──────────────────────────────────────────────────────────────

    def forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        if self.ascend_avatar_fast:
            from vllm_omni.platforms.npu.models.vidu_s3 import fast_runtime_settings

            with ascend_avatar_acceleration(), fast_runtime_settings():
                return self._forward(request)
        return self._forward(request)

    def _forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        self.ensure_loaded()
        if request.is_dummy_run():
            return DiffusionOutput(output=None)

        group = get_world_group()
        try:
            payload = run_on_rank_zero(
                group,
                lambda: build_payload(
                    request,
                    self.task,
                    probe=self.probe_source,
                    digest=file_digest if self.conditioning.capacity else None,
                ),
                client_error=OmniClientError,
            )
        except INPUT_ERRORS as exc:
            raise OmniClientError(str(exc)) from exc

        if self.keep_models_resident is None:
            self.keep_models_resident = self.agree_on_residency(group)
        self.stage_reached = False
        try:
            result = self.run(payload, group)
        except Exception as exc:
            exhausted = out_of_memory(exc)
            if self.stage_reached or exhausted:
                self.resident_models.clear()
            if exhausted and self.keep_models_resident and self.resident_by_default:
                self.keep_models_resident = False
                logger.warning("Vidu S3 ran out of memory on %s: stage models now load one at a time", self.device)
            self.release()
            raise RuntimeError(f"Vidu S3 inference failed: {exc}") from exc

        return DiffusionOutput(output=result, post_process_func=vidu_s3_post_process)

    def probe_source(self, path: Path, frame_limit: int | None, digest: str | None) -> tuple[int, int, int]:
        """Probe an Editing source, reusing the answer for a recent file: the probe decodes all of it."""
        return self.conditioning.get(
            "probe", lambda: (digest, frame_limit), lambda: probe_editing_source(path, frame_limit)
        )

    # ── inference ────────────────────────────────────────────────────────────

    def run(self, payload: dict, group) -> tuple[bytes, int | None]:
        task = payload["task"]
        seed = payload["seed"]
        num_frames = payload["num_frames"]
        duration = (num_frames - 1) / 24.0 if task == "avatar" else num_frames / 24.0

        # The preset names the backbone area. The refiner doubles both axes, and
        # every canvas dimension is rounded to a 16-pixel grid.
        side = float(RESOLUTION_PRESETS[payload["resolution"]])
        w, h = canvas_size(side, payload["aspect"])

        # ── text encode ───────────────────────────────────────────────────────
        segments = parse_prompt_timeline(payload["text"], duration=max(1.0, duration + 0.5))
        if task == "editing" and len(segments) != 1:
            raise ValueError("Editing accepts one static prompt segment")
        prompts = [s.prompt for s in segments]
        if self.text_encoder_sharded:
            # Every TP rank runs its shard and receives the full embeddings.
            prompt_embeds, prompt_masks = encode_prompts(self.tokenizer, self.text_encoder, prompts)
        else:
            prompt_embeds, prompt_masks = run_on_rank_zero(
                group,
                lambda: self.conditioning.get(
                    "text", lambda: tuple(prompts), lambda: encode_prompts(self.tokenizer, self.text_encoder, prompts)
                ),
            )
        intervals = [(s.start, s.end) for s in segments]

        # ── stage: media encode (VAE only) ────────────────────────────────────
        vae = self.stage_model("vae")
        try:
            if task == "avatar":
                cond_latent, ref_latent = self.conditioning.get(
                    "portrait",
                    lambda: (payload["digests"][payload["image_path"]], w, h),
                    lambda codec=vae: encode_portrait(codec, payload["image_path"], (w, h), self.device),
                )

                import soundfile as sf

                audio_np, sr = sf.read(payload["audio_path"], always_2d=True, dtype="float32")
                wave = torch.from_numpy(audio_np.T)[None]
                if sr != 48_000:
                    wave = F.interpolate(
                        wave, size=round(wave.size(-1) * 48_000 / sr), mode="linear", align_corners=False
                    )
                samples = round(duration * 48_000)
                if wave.size(-1) < samples:
                    raise ValueError("Audio shorter than requested video duration")
                wave = wave[..., :samples]
                audio_cond = run_on_rank_zero(
                    group,
                    lambda: self.conditioning.get(
                        "audio",
                        lambda: (duration, hashlib.sha256(wave.numpy().tobytes()).hexdigest()),
                        lambda: build_avatar_audio(
                            wave, duration, self.audio_vae, self.speech_encoder, device=self.device
                        ).cpu(),
                    ),
                ).to(self.device)
                audio_ref = audio_cond[:, :64]
                speech_cond = audio_cond[:, 64:]
                soundtrack = F.pad(wave[0], (2000, 0))  # 1/6 s silent head
            else:
                src_latent = self.conditioning.get(
                    "source",
                    lambda: (
                        payload["digests"][payload["video_path"]],
                        w,
                        h,
                        num_frames,
                        tuple(payload["source_size"]),
                    ),
                    lambda codec=vae: encode_source(
                        codec, payload["video_path"], (w, h), num_frames, payload["source_size"], self.device
                    ),
                )
                # Each reference covers backbone area at its own aspect ratio, like a
                # source frame. The refiner's 2x canvas belongs to Avatar's HR
                # portrait only: a reference encoded at that size quadruples its
                # token count and pushes the backbone prefill out of distribution.
                ref_latents = tuple(
                    self.conditioning.get(
                        "reference",
                        lambda path=path, size=size: (payload["digests"][path], size),
                        lambda codec=vae, path=path, size=size: codec.encode(
                            load_image(path, size=size, resample=Image.Resampling.BILINEAR).to(self.device),
                            image=True,
                        ),
                    )
                    for path, size in (
                        (path, canvas_size(side, aspect))
                        for path, aspect in zip(payload["reference_image_paths"], payload["reference_aspects"])
                    )
                )
                reference = None
        finally:
            del vae
            self.release()

        # ── stage: backbone denoise (backbone only) ───────────────────────────
        # Avatar refines against the HR portrait from the first window; Editing
        # chains the previous decoded frame, so its reference comes from decode.
        if task == "avatar":
            reference = ref_latent
        self.backbone = self.stage_model("backbone")
        try:
            windows = self.run_backbone(
                task=task,
                seed=seed,
                prompt_embeds=prompt_embeds,
                prompt_masks=prompt_masks,
                intervals=intervals,
                duration=duration,
                cond=cond_latent if task == "avatar" else src_latent,
                ref_latents=() if task == "avatar" else ref_latents,
                audio_ref=audio_ref if task == "avatar" else None,
                speech_cond=speech_cond if task == "avatar" else None,
            )
            windows = [window.cpu() for window in windows]
        finally:
            self.backbone = None
            self.release()

        # ── stage: refiner + causal VAE decode ────────────────────────────────
        mp4_bytes = self.refine_to_mp4(
            task=task,
            windows=windows,
            reference=reference,
            audio_ref=audio_ref if task == "avatar" else None,
            seed=seed,
            num_frames=num_frames,
            output_rank=group.rank == 0,
            size=(2 * w, 2 * h),
            soundtrack=soundtrack if task == "avatar" else None,
        )
        if mp4_bytes is None:
            return None, None
        return mp4_bytes, 48_000 if task == "avatar" else None

    def refine_to_mp4(
        self,
        *,
        task: str,
        windows: list[torch.Tensor],
        reference: torch.Tensor | None,
        audio_ref: torch.Tensor | None,
        seed: int,
        num_frames: int,
        output_rank: bool,
        size: tuple[int, int],
        soundtrack: torch.Tensor | None,
    ) -> bytes | None:
        """Refine every backbone window and return the output rank's MP4, ``None`` elsewhere.

        The output rank encodes each window while later ones are refined. Ascend
        keeps muxing once after the last window, except on the accelerated Avatar
        path, until the streaming encoder is validated there. An encoder that
        fails to start is raised only after the last window, like a failure
        while encoding, so the output rank stays in every collective.
        """
        encoder: ChunkedMP4Encoder | BufferedMP4Encoder | None = None
        setup_error: Exception | None = None
        if output_rank:
            settings = {
                "fps": 24,
                "crf": "18",
                "audio_waveform": None if soundtrack is None else soundtrack.cpu().float().numpy(),
                "audio_sample_rate": None if soundtrack is None else 48_000,
            }
            try:
                if self.device.type != "npu" or self.ascend_avatar_fast:
                    encoder = ChunkedMP4Encoder(width=size[0], height=size[1], **settings)
                else:
                    encoder = BufferedMP4Encoder(**settings)
            except Exception as error:
                setup_error = error
        try:
            self.refine_and_decode(
                task=task,
                windows=windows,
                reference=reference,
                audio_ref=audio_ref,
                seed=seed,
                num_frames=num_frames,
                encoder=encoder,
            )
            if setup_error is not None:
                raise setup_error
            return None if encoder is None else encoder.finish()
        finally:
            if encoder is not None:
                encoder.abort()

    def refine_and_decode(
        self,
        *,
        task: str,
        windows: list[torch.Tensor],
        reference: torch.Tensor | None,
        audio_ref: torch.Tensor | None,
        seed: int,
        num_frames: int,
        encoder: ChunkedMP4Encoder | BufferedMP4Encoder | None,
    ) -> None:
        """Refine and causally decode every backbone window.

        The output rank hands the watermarked frames of each window to
        *encoder*, which encodes them while later windows are refined; the
        other ranks pass ``None``. An encoder failure is raised only after the
        last window, so the output rank stays in every collective of the loop.
        The refiner and the VAE load inside the guarded region, so a failure
        while loading either still releases whatever is already resident.
        """
        start = 0
        remaining = num_frames
        encode_error: Exception | None = None
        try:
            self.refiner = self.stage_model("refiner")
            self.vae = self.stage_model("vae")
            for i, lr in enumerate(windows):
                lr = lr.to(self.device)
                if task == "avatar":
                    a = 8 + 25 * i
                    req = ViduS3AvatarRefinerRequest(
                        video_latent=lr,
                        audio_ref=audio_ref[..., a : a + 25],
                        reference_latent=reference,
                        latent_start=start,
                        seed=seed,
                    )
                else:
                    req = ViduS3EditingRefinerRequest(
                        video_latent=lr,
                        reference_latent=reference,
                        latent_start=start,
                        seed=seed,
                    )
                z = self.refiner.infer(req)
                frames = self.vae.decode_chunk(z)
                if i + 1 < len(windows):
                    reference = self.vae.encode(frames[:, :, -1:], image=True)
                if encoder is not None and remaining > 0:
                    n = min(remaining, frames.size(2))
                    if encode_error is None:
                        try:
                            encoder.push(rgb24_frames(watermark_frames(frames[:, :, :n])).cpu().numpy())
                        except Exception as error:
                            encode_error = error
                    remaining -= n
                start += lr.size(2)
        finally:
            self.refiner = self.vae = None
            self.release()
        if encode_error is not None:
            raise encode_error

    def run_backbone(
        self,
        *,
        task,
        seed,
        prompt_embeds,
        prompt_masks,
        intervals,
        duration,
        cond,
        ref_latents,
        audio_ref,
        speech_cond,
    ) -> list[torch.Tensor]:
        self.backbone.reset()
        outputs: list[torch.Tensor] = []
        try:
            if task == "avatar":
                n_chunks = 1 + round(duration * 2)
                idx, last_idx = 0, None
                for i in range(n_chunks):
                    t = max(0.0, (i - 1) * 0.5)
                    while idx + 1 < len(intervals) and intervals[idx + 1][0] <= t:
                        idx += 1
                    supply = last_idx is None or idx != last_idx
                    req = ViduS3AvatarBackboneRequest(
                        resolution=(cond.shape[-2] * 16, cond.shape[-1] * 16),
                        duration=duration,
                        seed=seed,
                        cond_video_latent=cond,
                        audio_ref=audio_ref,
                        speech_cond=speech_cond,
                        mode="prefill" if i == 0 else "decode",
                        prompt=prompt_embeds[idx] if supply else None,
                        prompt_mask=prompt_masks[idx] if supply else None,
                    )
                    outputs.append(self.backbone.infer(req))
                    last_idx = idx
                # Merge head (prefill) + first body chunk.
                if len(outputs) >= 2:
                    outputs = [torch.cat(outputs[:2], dim=2)] + outputs[2:]
            else:
                for i in range(cond.shape[2]):
                    req = ViduS3EditingBackboneRequest(
                        source_latent=cond,
                        reference_latents=ref_latents,
                        seed=seed,
                        mode="prefill" if i == 0 else "decode",
                        prompt=prompt_embeds[0],
                        prompt_mask=prompt_masks[0],
                    )
                    outputs.append(self.backbone.infer(req))
        finally:
            self.backbone.reset()
        return outputs


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def validate_configuration(od_config: OmniDiffusionConfig) -> None:
    if od_config.dtype != torch.bfloat16:
        raise ValueError("Vidu S3 requires BF16")
    if od_config.task_type not in (None, "avatar", "editing"):
        raise ValueError("Vidu S3 task_type must be 'avatar' or 'editing'")
    unsupported = {
        "step execution": od_config.step_execution,
        "batching (max_num_seqs > 1)": od_config.max_num_seqs != 1,
        "LoRA": od_config.lora_path is not None,
        "CFG batching": od_config.enable_cfg_batching,
        "graph compilation": not od_config.enforce_eager or od_config.diffusion_use_graph,
    }
    if bad := [k for k, v in unsupported.items() if v]:
        raise ValueError(f"Vidu S3 does not support: {', '.join(bad)}")


RESIDENT_WORKING_BYTES = 16 << 30


def out_of_memory(error: BaseException) -> bool:
    """Whether *error* reports an exhausted device, as its own type or in a backend's message."""
    return isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower()


def models_fit_resident(checkpoint: ViduS3Checkpoint, device: torch.device, wan_vae: Path) -> bool:
    """Whether *device* can hold this rank's VAE, backbone and refiner at once.

    Measured after the conditioning encoders are loaded, so their share of the
    card is already taken. ``RESIDENT_WORKING_BYTES`` stands for the activations,
    KV windows and allocator slack a request needs beside the weights.
    """
    if device.type != "cuda":
        return False
    weights = wan_vae.stat().st_size
    for directory in (checkpoint.backbone, checkpoint.refiner):
        manifest = json.loads((directory / "export_manifest.json").read_text())
        weights += sum((directory / name).stat().st_size for name in export_shards(directory, manifest))
    return current_omni_platform.get_free_memory(device) >= weights + RESIDENT_WORKING_BYTES


def resolve_model_root(model: str, revision: str | None, model_variant: str) -> Path:
    """Return the snapshot root, fetching what *model_variant* needs from the Hub.

    A local directory is used as it is. Otherwise *model* names a Hub repository,
    and only the requested variant's partition, its refiner and the shared
    decoder are downloaded; the four partitions total hundreds of gibibytes.
    """
    path = Path(model).expanduser()
    if path.is_dir():
        return path.resolve()
    task = model_variant.split("-", 1)[0]
    patterns = ["model_index.json", "lightvae/*", f"{model_variant}/*", f"refiner/{task}/*"]
    if task == "avatar":
        patterns.append("audio_vae/*")
    return Path(
        download_weights_from_hf_specific(
            model,
            cache_dir=None,
            allow_patterns=patterns,
            revision=revision,
            require_all=True,
        )
    )


def validate_parallelism(od_config: OmniDiffusionConfig, variant: str) -> None:
    """Reject a launch whose world group is not the group this variant shards over.

    Every request spreads one clip across all ranks: Mini over the sequence
    group, Pro over the tensor-parallel group. A launch that adds another axis
    (TP beside Ulysses, CFG, pipeline or data parallelism) leaves those groups
    smaller than the world, so ranks would shard over a group the pipeline does
    not use and the backbone would reject the size mid-request.
    """
    parallel = od_config.parallel_config
    if variant == "pro":
        if parallel.tensor_parallel_size != 4 or parallel.world_size != 4:
            raise ValueError(
                "Vidu S3 Pro shards a request over its tensor-parallel group: run it with "
                f"tensor_parallel_size=4 on 4 devices, got tensor_parallel_size="
                f"{parallel.tensor_parallel_size} over {parallel.world_size} devices"
            )
        return
    if parallel.world_size != parallel.sequence_parallel_size:
        raise ValueError(
            "Vidu S3 Mini shards a request over its sequence-parallel group: keep tensor_parallel_size, "
            "pipeline_parallel_size, cfg_parallel_size and data_parallel_size at 1 and pass every GPU "
            f"to ulysses_degree, got a sequence group of {parallel.sequence_parallel_size} over "
            f"{parallel.world_size} devices"
        )
    if parallel.ring_degree != 1 or parallel.allgather_degree != 1:
        raise ValueError("Vidu S3 Mini supports ulysses_degree only: leave ring_degree and allgather_degree at 1")
    if parallel.ulysses_degree not in (1, 2, 4):
        raise ValueError(f"Vidu S3 Mini supports ulysses_degree 1, 2 or 4, got {parallel.ulysses_degree}")


def build_payload(
    request: DiffusionRequestBatch,
    task: str,
    probe: Callable[[Path, int | None, str | None], tuple[int, int, int]] | None = None,
    digest: Callable[[Path], str] | None = None,
) -> dict:
    """Validate a request into the payload every rank runs.

    *probe* replaces the Editing source probe. With *digest*, the payload
    carries the digest of each media file, so the file is hashed once and every
    rank builds the same cache keys.
    """
    if len(request.prompts) != 1:
        raise OmniClientError("Vidu S3 supports one request at a time")
    prompt_obj = request.prompts[0]
    text: str = prompt_obj if isinstance(prompt_obj, str) else (prompt_obj.get("prompt") or "")
    if not text.strip():
        raise OmniClientError("Vidu S3 requires a non-empty text prompt")
    sp = request.sampling_params
    if sp.num_outputs_per_prompt != 1:
        raise OmniClientError("Vidu S3 supports one output per request")
    if sp.fps not in (None, 24) or sp.frame_rate not in (None, 24):
        raise OmniClientError("Vidu S3 runs at 24 FPS")
    if sp.watermarking is False:
        raise OmniClientError("Vidu S3 requires the AI-generated watermark")

    extra = getattr(sp, "extra_args", {}) or {}
    seed = sp.seed if sp.seed is not None else 42
    if task == "avatar":
        # The framework's image-model default is one frame. Treat it as unset
        # here because Avatar requires the initial portrait plus body chunks.
        num_frames = sp.num_frames if sp.num_frames not in (None, 1) else 25
    else:
        num_frames = sp.num_frames or 1
    resolution = str(extra.get("backbone_resolution", "512"))
    if resolution not in RESOLUTION_PRESETS:
        raise OmniClientError(
            f"Unknown backbone_resolution {resolution!r}; expected one of {', '.join(RESOLUTION_PRESETS)}"
        )

    if task == "avatar":
        if not 25 <= num_frames <= 1441:
            raise OmniClientError("Avatar: 25..1441 frames (1..60 s plus reference frame)")
        if (num_frames - 1) % 12:
            raise OmniClientError("Avatar num_frames must be 1 + 12*N at 24 FPS")
        for key in ("image_path", "audio_path"):
            if not extra.get(key):
                raise OmniClientError(f"Avatar requires extra_args.{key}")
        image_path = Path(extra["image_path"]).resolve()
        width, height = image_size(image_path, "Avatar portrait")
        return {
            "task": "avatar",
            "text": text,
            "seed": seed,
            "num_frames": num_frames,
            "resolution": resolution,
            "aspect": width / height,
            "image_path": str(image_path),
            "audio_path": str(Path(extra["audio_path"]).resolve()),
            "digests": {str(image_path): digest(image_path)} if digest else {},
        }
    else:
        if not extra.get("video_path"):
            raise OmniClientError("Editing requires extra_args.video_path")
        refs = extra.get("reference_image_paths", [])
        if not 1 <= len(refs) <= 2:
            raise OmniClientError("Editing requires 1 or 2 reference_image_paths")
        video_path = Path(extra["video_path"]).resolve()
        reference_paths = [Path(p).resolve() for p in refs]
        # Read the reference geometry here so an unreadable image fails the
        # request instead of the stage, and so both ranks size the same canvas.
        reference_aspects = []
        for path in reference_paths:
            ref_width, ref_height = image_size(path, "Editing reference")
            reference_aspects.append(ref_width / ref_height)
        digests = {str(path): digest(path) for path in (video_path, *reference_paths)} if digest else {}
        # num_frames above 1 edits that many leading source frames; the default edits the whole source.
        frame_limit = num_frames if num_frames > 1 else None
        if probe is None:
            width, height, num_frames = probe_editing_source(video_path, frame_limit)
        else:
            width, height, num_frames = probe(video_path, frame_limit, digests.get(str(video_path)))
        return {
            "task": "editing",
            "text": text,
            "seed": seed,
            "num_frames": num_frames,
            "resolution": resolution,
            "aspect": width / height,
            "video_path": str(video_path),
            "source_size": (width, height),
            "reference_image_paths": [str(path) for path in reference_paths],
            "reference_aspects": reference_aspects,
            "digests": digests,
        }


def run_on_rank_zero(group, callback, *, client_error: type[Exception] | None = None):
    """Run ``callback`` on rank 0 only and broadcast its CPU result to every rank.

    A failure on rank 0 reaches the other ranks instead of leaving them waiting
    in the broadcast: rank 0 always re-raises the original, and the other ranks
    raise ``client_error`` when the caller names one, else a ``RuntimeError``.
    """
    if group.world_size == 1:
        return callback()
    result = None
    if group.rank_in_group == 0:
        try:
            result = callback()
        except Exception as exc:
            group.broadcast_object((None, f"{type(exc).__name__}: {exc}"), src=0)
            raise
    result, error = group.broadcast_object((result, None), src=0)
    if error is not None:
        raise (client_error or RuntimeError)(error)
    return result


def text_encoder_path(model_root: Path) -> str:
    """Return the snapshot's T5Gemma directory, or the downloaded Hugging Face snapshot."""
    local = model_root / "local" / "text_encoder"
    if local.is_dir():
        return str(local)
    return download_weights_from_hf_specific(
        HF_TEXT_ENCODER,
        cache_dir=None,
        allow_patterns=["*.json", "*.model", "*.safetensors"],
        require_all=True,
    )


@torch.inference_mode()
def load_t5gemma_weights(model: nn.Module, path: str) -> None:
    """Stream T5Gemma weights from safetensors shards into *model*.

    Uses ``T5GemmaEncoderModelTP.load_weights`` which handles the
    QKV/gate_up merging and ``encoder.*`` prefix stripping.
    """
    import glob

    from safetensors import safe_open

    # Locate all safetensors shards in the checkpoint directory.
    shard_glob = os.path.join(path, "*.safetensors")
    shards = sorted(glob.glob(shard_glob))
    if not shards:
        raise FileNotFoundError(f"No safetensors found at {path}")

    def iter_weights():
        for shard in shards:
            with safe_open(shard, framework="pt") as f:
                for key in f.keys():
                    yield key, f.get_tensor(key).to(torch.bfloat16)

    model.load_weights(iter_weights())


@torch.inference_mode()
def encode_prompts(
    tokenizer,
    text_encoder: nn.Module,
    prompts: list[str],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Tokenise and T5Gemma-encode *prompts*; returns per-prompt (embed, mask)."""
    tokens = tokenizer(
        prompts,
        padding=len(prompts) > 1,
        truncation=True,
        max_length=MAX_TEXT_TOKENS,
        return_tensors="pt",
    )
    device = next(text_encoder.parameters()).device
    tokens = {k: v.to(device) for k, v in tokens.items()}
    hidden = text_encoder(
        input_ids=tokens["input_ids"],
        attention_mask=tokens["attention_mask"],
    ).cpu()  # T5GemmaEncoderModelTP returns last_hidden_state directly
    lengths = tokens["attention_mask"].sum(1).tolist()
    embeds = [hidden[i : i + 1, :n].contiguous() for i, n in enumerate(lengths)]
    masks = [tokens["attention_mask"][i : i + 1, :n].cpu() for i, n in enumerate(lengths)]
    return embeds, masks


def file_digest(path: str | Path) -> str:
    """SHA-256 of a media file, the cache key that follows its content."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def encode_source(
    vae: ViduS3VideoCodec,
    path: str,
    size: tuple[int, int],
    num_frames: int,
    source_size: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    """Encode the first *num_frames* frames of an Editing source at the backbone canvas *size*.

    The causal VAE decodes a head frame plus groups of four, so the source is
    padded to (at least 9 frames, then 1+4N) by repeating its last frame;
    ``num_frames`` crops the padding off the output.
    """
    src = load_video(path, size=size, limit=num_frames, source_size=source_size).to(device)
    inference_frames = max(9, num_frames)
    inference_frames += (1 - inference_frames) % 4
    if padding := inference_frames - num_frames:
        src = torch.cat((src, src[:, :, -1:].expand(-1, -1, padding, -1, -1)), dim=2)
    return vae.encode(src)


def encode_portrait(
    vae: ViduS3VideoCodec, path: str, size: tuple[int, int], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode the Avatar portrait at the backbone canvas *size* and at the refiner's doubled canvas."""
    width, height = size
    low = load_image(path, size=(width, height)).to(device)
    high = load_image(path, size=(2 * width, 2 * height)).to(device)
    return vae.encode(low, image=True), vae.encode(high, image=True)


class ConditioningCache:
    """Recent conditioning results, by their kind and the inputs that determine them.

    Entries are tensors the pipeline reads and never modifies. Each kind keeps
    its *capacity* most recently used entries, so a prompt does not push out a
    soundtrack. With a capacity of zero nothing is kept and no key is built, so
    no media file is hashed.
    """

    def __init__(self, capacity: int = 4) -> None:
        self.capacity = capacity
        self.entries: dict[str, OrderedDict[tuple, object]] = {}

    def get(self, kind: str, key: Callable[[], tuple], compute: Callable[[], object]):
        """Return the *kind* entry for the inputs *key* gives, computing it on a miss.

        *key* is called only when entries are kept.
        """
        if not self.capacity:
            return compute()
        entries = self.entries.setdefault(kind, OrderedDict())
        inputs = key()
        if inputs in entries:
            entries.move_to_end(inputs)
            return entries[inputs]
        value = entries[inputs] = compute()
        while len(entries) > self.capacity:
            entries.popitem(last=False)
        return value


class BufferedMP4Encoder:
    """Collect the refined windows and mux them into one MP4 after the last.

    The interface of ``ChunkedMP4Encoder``, with the output of muxing all frames
    at once through ``mux_video_audio_bytes``.
    """

    def __init__(self, *, fps: int, crf: str, audio_waveform: np.ndarray | None, audio_sample_rate: int | None) -> None:
        self.settings = {"fps": fps, "crf": crf, "audio_sample_rate": audio_sample_rate or 48_000}
        self.audio_waveform = audio_waveform
        self.frames: list[np.ndarray] = []

    def push(self, frames: np.ndarray) -> None:
        """Keep ``[F, H, W, 3]`` uint8 frames."""
        self.frames.append(frames)

    def finish(self) -> bytes:
        return mux_video_audio_bytes(np.concatenate(self.frames), self.audio_waveform, **self.settings)

    def abort(self) -> None:
        self.frames.clear()


def rgb24_frames(video: torch.Tensor) -> torch.Tensor:
    """Convert ``[1, 3, F, H, W]`` float32 ``[-1, 1]`` video to ``[F, H, W, 3]`` uint8 on its device."""
    return video[0].permute(1, 2, 3, 0).clamp(-1.0, 1.0).mul(127.5).add(127.5).byte().contiguous()
