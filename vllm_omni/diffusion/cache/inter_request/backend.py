# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from copy import deepcopy
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, NamedTuple

import torch
from pydantic import BaseModel
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from vllm_omni.diffusion.cache.base import CacheBackend
from vllm_omni.diffusion.cache.inter_request.cache_store import (
    DiTCacheStore,
    StepLatentData,
    build_cache_key_from_request,
)
from vllm_omni.diffusion.cache.inter_request.step_recorder import StepLatentsRecorder
from vllm_omni.diffusion.data import DiffusionCacheConfig, DiffusionOutput
from vllm_omni.diffusion.media import DiffusionMediaOutput, VideoMediaOutput

logger = logging.getLogger(__name__)


def _fingerprint_config_value(value: Any) -> Any:
    """Serialize resolved quantization settings without arbitrary object reprs."""
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, QuantizationConfig):
        state = vars(value)
    elif isinstance(value, BaseModel):
        state = value.model_dump(mode="python")
    elif is_dataclass(value) and not isinstance(value, type):
        state = {field.name: getattr(value, field.name) for field in fields(value)}
    else:
        raise TypeError("Unsupported inference configuration value")
    return {"class": f"{type(value).__module__}.{type(value).__qualname__}", "state": state}


class _CacheHit(NamedTuple):
    key_hash: str
    # Zero denotes a complete cached output; positive values resume denoising.
    resume_step: int
    tensor: torch.Tensor | None = None
    output: DiffusionOutput | None = None


def _agreed_hits(hits: list[_CacheHit | None]) -> list[bool]:
    """Agree before any rank changes its batch or skips denoising steps."""
    dist = torch.distributed
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return [hit is not None for hit in hits]

    from vllm_omni.diffusion.distributed.parallel_state import get_data_parallel_rank, get_world_group

    # The multiproc executor issues the wave to the whole diffusion world.
    # DLO may give different requests to different DP replicas, but weight
    # collectives still require every replica to execute the same step pattern.
    signatures = [None if hit is None else (hit.key_hash, hit.resume_step) for hit in hits]
    group = get_world_group().cpu_group
    votes: list[Any] = [None] * dist.get_world_size(group)
    # Gloo updates receive tensors on its worker threads outside inference mode.
    with torch.inference_mode(False):
        dist.all_gather_object(votes, (get_data_parallel_rank(), signatures), group=group)
    if any(len(batch) != len(hits) for _, batch in votes):
        raise RuntimeError("Inter-request cache received inconsistent distributed batch sizes")

    agreed = []
    for i in range(len(hits)):
        sources_by_replica = {}
        steps = set()
        for replica, batch in votes:
            if batch[i] is None:
                break
            source, step = batch[i]
            if source != sources_by_replica.setdefault(replica, source):
                break
            steps.add(step)
        else:
            agreed.append(len(steps) == 1)
            continue
        agreed.append(False)
    return agreed


class InterRequestCacheBackend(CacheBackend):
    """
    Inter-request cache backend for DiT full reuse (Chorus Stage-1).

    This backend implements the Stage-1 caching strategy from the Chorus paper:
    when two requests have identical inputs (same prompt, dimensions, seed, etc.),
    the DiT computation can be entirely skipped by reusing cached latent features
    from a previous request.

    Unlike intra-request caching backends (cache_dit, TeaCache) that optimize
    within a single denoising process, this backend caches the final latents
    across different requests, enabling complete DiT computation reuse.

    The cache stores:
    - Key: Hash of all inputs that determine the DiT output (prompt, seed, etc.)
    - Value: The completed pipeline tensor, including the media description for decoded video
    - Step latents: Intermediate latents at every denoising step (for future
      partial-resume capability)

    Pipelines with a resumable denoising loop use :class:`StepLatentsRecorder`
    to store intermediate latents alongside the final result.

    Usage:
        omni = Omni(
            model="Qwen/Qwen-Image",
            cache_backend="inter_request",
            cache_config={
                "inter_request_max_entries": 100,
                "inter_request_max_memory_gb": 0.0,
            }
        )
    """

    def __init__(self, config: DiffusionCacheConfig):
        super().__init__(config)
        max_entries = getattr(config, "inter_request_max_entries", 100)
        max_memory_gb = getattr(config, "inter_request_max_memory_gb", 4.0)

        self._lmcache_engine = None
        self._final_spill: tempfile.TemporaryDirectory | None = None
        self._tier_disk_gb = getattr(config, "inter_request_lmcache_max_disk_gb", 100.0) / 2
        self._closed = False
        self._cache_store = DiTCacheStore(
            max_entries=max_entries,
            max_memory_gb=max_memory_gb,
            max_final_disk_gb=self._tier_disk_gb,
            max_stored_steps=getattr(config, "inter_request_max_stored_steps", 0),
        )
        # Shared by rank-local storage paths and request keys.
        self._model_digest = ""
        self._pipeline = None
        self._recorder: StepLatentsRecorder | None = None

        self._persistent_cache_dir = getattr(config, "inter_request_persistent_cache_dir", None)

        self._clip_model_path = getattr(config, "inter_request_clip_model_path", None)
        self._clip_threshold = float(getattr(config, "inter_request_clip_threshold", 0.75))
        self._clip_min_skip = int(getattr(config, "inter_request_clip_min_skip", 5))
        self._clip_max_skip_ratio = float(getattr(config, "inter_request_clip_max_skip_ratio", 0.5))
        self._use_t2i_penalty = bool(getattr(config, "inter_request_use_t2i_penalty", True))
        self._cache_store.set_t2i_penalty(self._use_t2i_penalty)
        self._clip_tokenizer = None
        self._clip_model = None
        self._clip_device = None
        # CLIP sub-attributes are only fully populated inside _init_clip_encoder().
        # Pre-initialize them here so that update_image_embedding / encode_image
        # can safely short-circuit when CLIP is not configured (otherwise they
        # would raise AttributeError on the never-set attributes).
        self._full_clip_model = None
        self._clip_processor = None
        self._clip_image_processor = None
        self._use_fgclip = False

        logger.info(
            "InterRequestCacheBackend initialized: "
            "max_entries=%d, max_memory_gb=%.1f, "
            "persistent_cache_dir=%s, clip_model_path=%s, "
            "clip_threshold=%.2f, clip_min_skip=%d, clip_max_skip_ratio=%.2f",
            max_entries,
            max_memory_gb,
            self._persistent_cache_dir,
            self._clip_model_path,
            self._clip_threshold,
            self._clip_min_skip,
            self._clip_max_skip_ratio,
        )

    def _configure_disk_storage(self) -> None:
        import torch.distributed as dist

        rank = dist.get_rank() if dist.is_initialized() else 0
        namespace = Path(self._model_digest) / f"rank-{rank}"
        snapshot_root = getattr(self.config, "inter_request_persistent_cache_dir", None)
        if snapshot_root is not None:
            self._persistent_cache_dir = Path(snapshot_root) / namespace
        tier_root = getattr(self.config, "inter_request_lmcache_disk_dir", None)
        if not tier_root:
            return

        from lmcache.v1.config import LMCacheEngineConfig
        from lmcache.v1.ec_engine import ECCacheEngine
        from lmcache.v1.metadata import LMCacheMetadata

        tier_dir = Path(tier_root) / namespace
        steps_dir = tier_dir / "steps"
        steps_dir.mkdir(parents=True, exist_ok=True)
        # Each rank owns its own single-worker engine, directory and key space.
        self._lmcache_engine = ECCacheEngine(
            config=LMCacheEngineConfig.from_defaults(
                local_cpu=True,
                max_local_cpu_size=getattr(self.config, "inter_request_lmcache_max_cpu_gb", 5.0),
                local_disk=str(steps_dir),
                max_local_disk_size=self._tier_disk_gb,
                save_decode_cache=True,
            ),
            metadata=LMCacheMetadata(
                model_name=f"vllm_omni_diffusion_{self._model_digest}_rank{rank}",
                world_size=1,
                local_world_size=1,
                worker_id=0,
                local_worker_id=0,
                kv_dtype=torch.float32,
                kv_shape=(1, 1, 1, 1, 1),
            ),
            encoder_dtype=torch.float32,
        )
        final_dir = tier_dir / "final_direct"
        final_dir.mkdir(parents=True, exist_ok=True)
        self._final_spill = tempfile.TemporaryDirectory(dir=final_dir, ignore_cleanup_errors=True)
        self._cache_store.configure_tier(self._lmcache_engine, self._final_spill.name)

    def enable(self, pipeline: Any) -> None:
        register_step_hook = getattr(pipeline, "register_diffuse_step_hook", None)
        if not callable(register_step_hook):
            logger.warning("Inter-request cache disabled for %s: no denoising step hook", type(pipeline).__name__)
            self.enabled = False
            return

        # Sharded decoders need a defined rank-local result on every worker.
        parallel_config = getattr(getattr(pipeline, "od_config", None), "parallel_config", None)
        if getattr(parallel_config, "vae_patch_parallel_size", 1) > 1 and not getattr(
            pipeline, "supports_inter_request_video_placeholders", False
        ):
            logger.warning("Inter-request cache disabled: pipeline has no sharded video replay contract")
            self.enabled = False
            return

        self._pipeline = pipeline
        self._model_digest = self._compute_model_digest(pipeline)
        if self._model_digest:
            self._configure_disk_storage()
        else:
            self._persistent_cache_dir = None
            logger.warning("Inter-request cache uses memory only: model configuration has no stable disk identity")
        # The registration API is shared by pipelines whose loops never call
        # the hooks. Only an opted-in denoiser can consume intermediate latents.
        if callable(getattr(pipeline, "supports_cached_step_resume", None)):
            self._recorder = StepLatentsRecorder()
            register_step_hook(self._recorder)
            pipeline._step_latents_recorder = self._recorder
            if self._clip_model_path is not None:
                self._init_clip_encoder()
        else:
            self._recorder = None
            self._clip_model = None
            logger.info("Inter-request cache uses exact hits only on %s", type(pipeline).__name__)
        self.enabled = True

        # Snapshot files contain complete hot entries saved at a clean shutdown.
        if self._persistent_cache_dir is not None:
            loaded = self._cache_store.load_from_disk(self._persistent_cache_dir)
            if loaded > 0:
                logger.info(
                    "Loaded %d cache entries from persistent storage %s",
                    loaded,
                    self._persistent_cache_dir,
                )

        logger.info(
            "InterRequestCacheBackend enabled on pipeline %s (model_digest=%s)",
            pipeline.__class__.__name__,
            self._model_digest[:8] or "n/a",
        )

    def _denoiser_cache_config(self) -> dict[str, Any] | None:
        return None

    def _compute_model_digest(self, pipeline: Any) -> str:
        """Namespace distributed votes and both disk tiers by inference configuration."""
        od_config = getattr(pipeline, "od_config", None)
        names = (getattr(pipeline, attr, None) for attr in ("name_or_path", "model_name", "_name_or_path"))
        parallel = getattr(od_config, "parallel_config", None)
        lora_path = getattr(od_config, "lora_path", None)
        startup_lora = None
        if lora_path:
            startup_lora = {
                "path": lora_path,
                "scale": getattr(od_config, "lora_scale", 1.0),
                "backend": getattr(od_config, "lora_backend", "peft"),
                "application": getattr(od_config, "lora_application", "runtime"),
                "fixed": getattr(pipeline, "diffusion_lora_fixed_adapter", False) is True,
            }
        identity = {
            "pipeline": f"{type(pipeline).__module__}.{type(pipeline).__qualname__}",
            "name": next((name for name in names if isinstance(name, str) and name), None),
            "model": getattr(od_config, "model", None),
            "revision": getattr(od_config, "revision", None),
            "dtype": getattr(od_config, "dtype", None),
            "quantization": getattr(od_config, "quantization_config", None),
            "auto_quantization": getattr(od_config, "quantization_config_is_auto_detected", False),
            "topology": vars(parallel) if parallel is not None and not is_dataclass(parallel) else parallel,
            "world_size": torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1,
            "cache_dit": self._denoiser_cache_config(),
            # Old snapshots may contain fixed or fused weights even for a request without an adapter.
            "startup_lora": startup_lora,
        }
        try:
            payload = json.dumps(identity, sort_keys=True, allow_nan=False, default=_fingerprint_config_value)
        except (TypeError, ValueError, RecursionError):
            # A plugin may keep device state inside its quantization config.
            # Its cache remains usable within this pipeline instance.
            return ""
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def _init_clip_encoder(self) -> None:
        try:
            self._clip_device = torch.device("cpu")
            logger.info("Loading CLIP model from %s on %s", self._clip_model_path, self._clip_device)

            # Verify the path exists before passing to from_pretrained,
            # otherwise transformers treats it as a repo id and fails confusingly.
            config_path = Path(self._clip_model_path)
            if not config_path.exists():
                logger.warning("CLIP model path does not exist: %s, semantic matching disabled", self._clip_model_path)
                self._clip_model = None
                self._clip_tokenizer = None
                return

            config_path = Path(self._clip_model_path)
            fgclip_config = config_path / "modeling_fgclip.py"
            if fgclip_config.exists():
                from transformers import AutoModelForCausalLM, AutoTokenizer

                self._clip_tokenizer = AutoTokenizer.from_pretrained(self._clip_model_path)
                self._clip_model = AutoModelForCausalLM.from_pretrained(self._clip_model_path, trust_remote_code=True)
                self._clip_model.to(self._clip_device)
                self._clip_model.eval()
                self._use_fgclip = True
                self._clip_image_processor = None
                self._full_clip_model = None
                logger.info("FG-CLIP text encoder loaded successfully (text-only mode)")
            else:
                from transformers import CLIPModel, CLIPProcessor

                self._full_clip_model = CLIPModel.from_pretrained(self._clip_model_path)
                self._full_clip_model.to(self._clip_device)
                self._full_clip_model.eval()
                self._clip_processor = CLIPProcessor.from_pretrained(self._clip_model_path)
                self._clip_model = self._full_clip_model
                self._clip_tokenizer = self._clip_processor.tokenizer
                self._clip_image_processor = self._clip_processor.image_processor
                self._use_fgclip = False
                logger.info("CLIP model loaded successfully (text+image mode)")
        except Exception as e:
            logger.warning("Failed to load CLIP encoder: %s, semantic matching disabled", e)
            self._clip_model = None
            self._clip_tokenizer = None

    def encode_prompt(self, prompt: str) -> torch.Tensor | None:
        if self._clip_model is None or self._clip_tokenizer is None:
            return None
        try:
            if getattr(self, "_use_fgclip", False):
                inputs = self._clip_tokenizer(
                    [prompt], max_length=77, padding="max_length", truncation=True, return_tensors="pt"
                ).to(self._clip_device)
                with torch.no_grad():
                    text_features = self._clip_model.get_text_features(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs.get("attention_mask"),
                        walk_short_pos=True,
                    )
                feat = text_features.squeeze(0)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                return feat
            else:
                inputs = self._clip_tokenizer([prompt], padding=True, return_tensors="pt").to(self._clip_device)
                with torch.no_grad():
                    text_features = self._full_clip_model.get_text_features(**inputs)
                # Handle both raw tensor (older transformers) and HF model output.
                # Newer transformers return BaseModelOutputWithPooling where the
                # text embedding is in pooler_output.
                if hasattr(text_features, "pooler_output"):
                    feat = text_features.pooler_output.squeeze(0)
                elif hasattr(text_features, "text_embeds"):
                    feat = text_features.text_embeds.squeeze(0)
                elif torch.is_tensor(text_features):
                    feat = text_features.squeeze(0)
                else:
                    feat = text_features.last_hidden_state.mean(dim=1).squeeze(0)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                return feat
        except Exception as e:
            logger.warning("CLIP encoding failed: %s", e)
            return None

    def _encode_image_cpu(self, image_tensor: torch.Tensor) -> torch.Tensor | None:
        """Encode image on CPU to avoid NPU async issues."""
        if image_tensor.dim() != 4 or image_tensor.shape[1] != 3:
            return None
        try:
            from PIL import Image

            img = image_tensor[0].float().cpu()  # [3, H, W]
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            img = (img * 255).clamp(0, 255).to(torch.uint8)
            pil_image = Image.fromarray(img.permute(1, 2, 0).numpy())
            inputs = self._clip_image_processor(images=[pil_image], return_tensors="pt")
            with torch.no_grad():
                feats = self._full_clip_model.get_image_features(**inputs)
            if hasattr(feats, "pooler_output"):
                feat = feats.pooler_output.squeeze(0)
            elif torch.is_tensor(feats):
                feat = feats.squeeze(0)
            else:
                feat = feats.last_hidden_state.mean(dim=1).squeeze(0)
            return feat / feat.norm(dim=-1, keepdim=True)
        except Exception as e:
            logger.debug("encode_image_cpu failed: %s", e)
            return None

    def _decode_latent_to_image(self, latent: torch.Tensor, height: int, width: int) -> torch.Tensor | None:
        """Best-effort decode of a final latent to a pixel image [B, 3, H, W].

        The t2i image-similarity penalty needs the *generated image*, but the
        runner only hands us the pre-VAE latent. Decode via the pipeline's VAE
        on its native device; on any failure return None (the entry then stays
        in the text-only matching group — no penalty, but matching still works).
        """
        if self._pipeline is None:
            return None
        try:
            decoded = None
            decode = getattr(self._pipeline, "_decode_latents", None)
            if decode is not None:
                decoded = decode(latent.to(next(self._pipeline.vae.parameters()).device), height, width, "pt")
            vae = getattr(self._pipeline, "vae", None)
            if (decoded is None) and (vae is not None):
                scale = getattr(getattr(vae, "config", None), "scaling_factor", None)
                scaled = latent / scale if scale else latent
                decoded = vae.decode(scaled.to(next(vae.parameters()).device)).sample
            if decoded is None:
                return None
            if decoded.dim() == 4 and decoded.shape[1] != 3:
                return None
            return decoded.detach()
        except Exception as e:
            logger.debug("latent decode for image embedding failed: %s", e)
            return None

    def update_image_embedding(self, cache_key_hash: str | None, image_or_latent: torch.Tensor) -> None:
        """Store the image embedding for a cache entry (t2i hybrid penalty).

        Accepts either a pixel image [B, 3, H, W] or a final latent; latents
        are decoded through the pipeline VAE first. Runs on the background
        final-latent executor to keep decode off the request path.
        """
        if cache_key_hash is None:
            return
        if getattr(self, "_use_fgclip", False) or self._full_clip_model is None:
            return
        t = image_or_latent
        is_pixel_image = t.dim() == 4 and t.shape[1] == 3
        if is_pixel_image:
            image = t
        else:
            # Latent: decode in the background so VAE cost stays off the
            # request path; dimensions come from the stored cache key.
            entry_key = self._cache_store._store.get(cache_key_hash)
            h = entry_key.cache_key.height if entry_key is not None and entry_key.cache_key else None
            w = entry_key.cache_key.width if entry_key is not None and entry_key.cache_key else None
            if h is None or w is None:
                return
            image = self._decode_latent_to_image(t.detach().cpu(), h, w)
            if image is None:
                logger.debug("no image embedding for %s: latent decode unavailable", cache_key_hash[:8])
                return

        def _encode_and_store():
            # Force CPU for image embedding to avoid NPU async issues in executor threads
            image_emb = self._encode_image_cpu(image)
            if image_emb is not None and self._cache_store.update_image_embedding(cache_key_hash, image_emb):
                logger.debug("stored image embedding for %s", cache_key_hash[:8])

        self._cache_store._embedding_executor.submit(_encode_and_store)

    def semantic_lookup(
        self, req: Any, target_device: torch.device | str | None = None, *, return_key_hash: bool = False
    ) -> tuple[torch.Tensor | None, list[StepLatentData] | None, float, str | None, str | None]:
        if not self.enabled or self._clip_model is None or not self._supports_step_resume(req):
            return None, None, 0.0, None, None

        cache_key = build_cache_key_from_request(req, self._pipeline, model_digest=self._model_digest)
        if cache_key is None:
            return None, None, 0.0, None, None

        query_emb = self.encode_prompt(cache_key.prompt)
        if query_emb is None:
            return None, None, 0.0, None, None

        return self._cache_store.semantic_search(
            query_emb,
            threshold=self._clip_threshold,
            target_device=target_device,
            required_key=cache_key,
            return_key_hash=return_key_hash,
        )

    def compute_skip_steps(
        self,
        similarity: float,
        total_steps: int,
    ) -> int:
        if total_steps <= 1 or similarity < self._clip_threshold:
            return 0
        # Semantic matches must leave at least one denoising step for this prompt.
        max_skip = max(0, min(total_steps - 1, int(total_steps * self._clip_max_skip_ratio)))
        min_skip = min(max(0, self._clip_min_skip), max_skip)
        ratio = 1.0
        if self._clip_threshold < 1.0:
            ratio = min(1.0, (similarity - self._clip_threshold) / (1.0 - self._clip_threshold))
        skip = min_skip + int(ratio * (max_skip - min_skip))
        max_stored = self._cache_store._max_stored_steps
        return min(skip, max_stored) if max_stored > 0 else skip

    @property
    def clip_enabled(self) -> bool:
        return self._clip_model is not None

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._cache_store.close()
            if self._persistent_cache_dir is not None and self._cache_store.size:
                self._cache_store.save_to_disk(self._persistent_cache_dir)
        finally:
            if self._final_spill is not None:
                self._final_spill.cleanup()
            if self._lmcache_engine is not None:
                self._lmcache_engine.close()

    def refresh(self, pipeline: Any, num_inference_steps: int, verbose: bool = True) -> None:
        pass

    def before_diffuse(self, is_dummy: bool = False) -> None:
        if self._recorder is not None and not is_dummy:
            self._recorder.clear()
            self._recorder.enable()

    def after_diffuse(self, is_dummy: bool = False) -> None:
        """Reset the step-latents recorder after each forward pass."""
        if self._recorder is None or is_dummy:
            return
        self._recorder.disable()
        self._recorder.clear()

    def lookup(self, req: Any, target_device: torch.device | str | None = None) -> torch.Tensor | None:
        if not self.enabled or self._pipeline is None:
            return None

        cache_key = build_cache_key_from_request(req, self._pipeline, model_digest=self._model_digest)
        if cache_key is None:
            return None

        return self._cache_store.get(cache_key, target_device=target_device)

    def lookup_step_latents(
        self, req: Any, target_device: torch.device | str | None = None
    ) -> list[StepLatentData] | None:
        if not self.enabled or self._pipeline is None:
            return None

        cache_key = build_cache_key_from_request(req, self._pipeline, model_digest=self._model_digest)
        if cache_key is None:
            return None

        return self._cache_store.get_step_latents(cache_key, target_device=target_device)

    def store(
        self,
        req: Any,
        latents: torch.Tensor,
        step_latents: list[StepLatentData] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str | None:
        if not self.enabled or self._pipeline is None:
            return None

        cache_key = build_cache_key_from_request(req, self._pipeline, model_digest=self._model_digest)
        if cache_key is None:
            return None

        clip_emb = None
        if self._clip_model is not None:
            prompt = cache_key.prompt
            clip_emb = self.encode_prompt(prompt)

        stored = self._cache_store.put(
            cache_key, latents, step_latents=step_latents, metadata=metadata, clip_embedding=clip_emb
        )
        return cache_key.to_hash() if stored else None

    @property
    def cache_store(self) -> DiTCacheStore:
        return self._cache_store

    @property
    def recorder(self) -> StepLatentsRecorder | None:
        return self._recorder

    def stats(self) -> dict[str, Any]:
        return self._cache_store.stats()

    def similarity_stats(self) -> dict:
        return self._cache_store.get_similarity_stats()

    def reset_similarity_stats(self) -> None:
        self._cache_store.reset_similarity_stats()

    def clear(self) -> None:
        self._cache_store.clear()

    # ------------------------------------------------------------------
    # Cross-request polymorphic hooks (override CacheBackend no-ops).
    # These encapsulate the runner logic so the runner can call every
    # backend uniformly without isinstance() checks.
    # ------------------------------------------------------------------
    def _cacheable_output(self, output: DiffusionOutput) -> tuple[torch.Tensor, dict | None] | None:
        """Capture the pipeline representation, before request-specific video transport."""
        if output.error or output.aborted or not output.finished:
            return None
        if output.media is not None:
            media = output.media
            media.validate()
            if media.prepared_for_transport or output.output is not None:
                raise ValueError("Expected unprepared diffusion media as the sole pipeline output")
            return media.video.tensor, {
                "video": media.video.describe_tensor(),
                "media_metadata": deepcopy(media.metadata),
            }
        tensor = output.output
        if isinstance(tensor, torch.Tensor) and tensor.numel() > 0:
            return tensor, None
        if self._is_video_non_owner(tensor):
            # The store persists a tensor on every rank, including PP ranks
            # whose decode wrapper returns None.
            if tensor is None:
                return torch.empty(0), {"non_owner": "none"}
            return tensor, {"non_owner": "empty"}
        return None

    def _is_video_non_owner(self, tensor: Any) -> bool:
        if not getattr(self._pipeline, "supports_inter_request_video_placeholders", False):
            return False
        if not torch.distributed.is_initialized():
            return False
        parallel = self._pipeline.od_config.parallel_config
        if isinstance(tensor, torch.Tensor) and tensor.numel() == 0:
            # DistributedVaeExecutor gathers decoded pixels onto WORLD rank zero.
            return parallel.vae_patch_parallel_size > 1 and torch.distributed.get_rank() != 0
        if tensor is None and parallel.pipeline_parallel_size > 1:
            from vllm_omni.diffusion.distributed.parallel_state import is_pipeline_first_stage

            return not is_pipeline_first_stage()
        return False

    def _supports_step_resume(self, req: Any) -> bool:
        return self._recorder is not None and self._pipeline.supports_cached_step_resume(req)

    def _local_hit(self, req: Any, target_device: Any) -> _CacheHit | None:
        key = build_cache_key_from_request(req, self._pipeline, model_digest=self._model_digest)
        if key is None:
            return None

        step = getattr(req.sampling_params, "resume_from_step", 0) or 0
        if step > 0:
            if not self._supports_step_resume(req):
                return None
            steps = self._cache_store.get_step_latents(key, target_device)
            source = key.to_hash()
        else:
            cached = self._cache_store.get_with_metadata(key, target_device)
            if cached is not None:
                tensor, metadata = cached
                if metadata and "video" in metadata:
                    media = DiffusionMediaOutput(
                        video=VideoMediaOutput.from_tensor_description(tensor, metadata["video"]),
                        metadata=metadata["media_metadata"],
                    )
                    media.validate()
                    output = DiffusionOutput(media=media)
                elif tensor.numel() == 0:
                    kind = (metadata or {}).get("non_owner")
                    placeholder = None if kind == "none" else tensor
                    if kind not in ("none", "empty") or not self._is_video_non_owner(placeholder):
                        return None
                    output = DiffusionOutput(output=placeholder)
                else:
                    output = DiffusionOutput(output=tensor)
                return _CacheHit(key.to_hash(), 0, output=output)
            if not self.clip_enabled:
                return None
            _, steps, similarity, source, _ = self.semantic_lookup(req, target_device, return_key_hash=True)
            if not steps or source is None:
                return None
            total = req.sampling_params.num_inference_steps or len(steps)
            step = min(len(steps), self.compute_skip_steps(similarity, total))

        if not steps or not (0 < step <= len(steps)) or steps[step - 1].step_index != step - 1:
            return None
        latent = steps[step - 1].latent
        if latent.ndim == 0 or latent.shape[0] != key.num_images_per_prompt:
            return None
        return _CacheHit(source, step, latent)

    def short_circuit_requests(self, reqs: list, target_device: Any) -> tuple[list, list]:
        """Apply a cache hit only after every participating rank can use it."""
        if not self.enabled or self._pipeline is None:
            return [], reqs

        candidates = []
        for req in reqs:
            try:
                is_dummy = getattr(req, "is_dummy_run", None)
                hit = None if callable(is_dummy) and is_dummy() else self._local_hit(req, target_device)
            except Exception:
                # Local disk, transfer or encoder failure must still enter the
                # vote: a peer may otherwise skip its next forward collective.
                logger.warning("Inter-request cache lookup failed; running full denoising", exc_info=True)
                hit = None
            candidates.append(hit)
        hit_outputs = []
        remaining_reqs = []
        for idx, (req, hit, agreed) in enumerate(zip(reqs, candidates, _agreed_hits(candidates))):
            if agreed and hit is not None:
                if hit.output is not None:
                    logger.info("Inter-request cache HIT: skipping DiT computation entirely")
                    hit_outputs.append((idx, hit.output))
                    continue
                logger.info("Inter-request cache: resuming from step %d", hit.resume_step)
                req.sampling_params.resume_from_step = hit.resume_step
                req.sampling_params.resume_latents = hit.tensor
            else:
                req.sampling_params.resume_from_step = 0
                req.sampling_params.resume_latents = None
            remaining_reqs.append(req)
        return hit_outputs, remaining_reqs

    def post_forward_store(
        self,
        reqs: list,
        outputs: list,
        target_device: Any,
        runner: Any,
        is_dummy: bool = False,
    ) -> list:
        """Store computed outputs for future reuse; annotate outputs with cache hashes.

        For semantic-hit requests that resumed from a cached step, the final
        latent is complete and worth caching, but the step latents are partial
        (only the post-resume steps were recorded) so they are skipped.
        """
        if not self.enabled or self._pipeline is None or is_dummy:
            return outputs
        # The recorder's resume_from_step survives across forward(); use it to
        # detect whether this batch was a resume. req.sampling_params may have
        # been reset by the pipeline between short_circuit and here.
        recorder = self._recorder
        recorder_resumed = recorder is not None and recorder.resume_from_step > 0
        output_counts = [max(1, req.sampling_params.num_outputs_per_prompt) for req in reqs]
        batch_size = sum(output_counts)
        records = recorder.records if recorder is not None and not recorder_resumed else []
        # A pipeline records one latent tensor for the batch. Each cache
        # entry must store only the slice belonging to its own request.
        if any(record.latent.ndim == 0 or record.latent.shape[0] != batch_size for record in records):
            records = []
        offset = 0
        for req, output, count in zip(reqs, outputs, output_counts, strict=True):
            start = offset
            offset += count
            cached = self._cacheable_output(output)
            if cached is None:
                continue
            tensor, metadata = cached
            # Skip step latents when this was a resume (incomplete step history).
            step_latents_data = None
            if records:
                step_latents_data = [
                    StepLatentData(
                        step_index=r.step_index,
                        timestep=r.timestep,
                        latent=r.latent[start:offset],
                    )
                    for r in records
                ]
            cache_key_hash = self.store(req, tensor, step_latents=step_latents_data, metadata=metadata)
            if recorder_resumed:
                steps_desc = "skipped(resumed)"
            else:
                steps_desc = f"{len(step_latents_data) if step_latents_data else 0} steps"
            logger.debug(
                "Inter-request cache: stored %s (step_latents=%s)",
                cache_key_hash[:8] if cache_key_hash else "n/a",
                steps_desc,
            )
            if cache_key_hash is not None and metadata is None and hasattr(runner, "_update_cache_image_embedding"):
                runner._update_cache_image_embedding(cache_key_hash, output.output)
        return outputs

    def merge_hit_outputs(self, outputs: list, hit_outputs: list) -> list:
        """Merge cache-hit outputs back into their original positions."""
        if not hit_outputs:
            return outputs
        merged: list = []
        computed_iter = iter(outputs)
        hit_map = dict(hit_outputs)
        total = max(max(hit_map.keys()) + 1, len(outputs) + len(hit_outputs))
        for i in range(total):
            if i in hit_map:
                merged.append(hit_map[i])
            else:
                merged.append(next(computed_iter))
        return merged
