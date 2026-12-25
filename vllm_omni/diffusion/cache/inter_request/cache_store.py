# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
import time
import weakref
from collections import OrderedDict, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from operator import attrgetter
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch

logger = logging.getLogger(__name__)

# ---- Module constants ----
_MB = 1024**2
_SIM_STATS_MAX_SAMPLES = 100_000  # per-metric sliding window for similarity stats
_GB = 1024**3
_SIM_STATS_FLUSH_INTERVAL = 50  # flush similarity stats to file every N searches


@dataclass(frozen=True)
class CacheKey:
    prompt: str
    negative_prompt: str | None
    height: int | None
    width: int | None
    num_inference_steps: int | None
    guidance_scale: float | None
    true_cfg_scale: float | None
    seed: int
    sigmas: tuple[float, ...] | None
    max_sequence_length: int | None
    num_images_per_prompt: int
    num_frames: int | None = 1
    # Fingerprint of model checkpoint + TP world size; namespaces persisted
    # caches so a dir written by a different model/topology never matches.
    model_digest: str = ""
    # Active LoRA adapter identity + scale; requests differing only in the
    # adapter must not share cache entries (different adapted weights).
    lora_digest: str = ""
    # Requested output representation ("default", "latent", ...); reusing an
    # entry stored under a different representation would hand decoded
    # images to latent consumers or vice versa.
    output_type: str = "default"

    guidance_scale_2: float | None = None
    boundary_ratio: float | None = None
    fps: float | None = None
    generator_device: str | None = None
    # Canonical JSON for model-specific options, including Wan flow_shift and sample_solver.
    extra_args_json: str = "{}"

    def to_hash(self) -> str:
        # Adding identity fields changes the hash and isolates older disk/LMCache entries.
        serialized = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(serialized.encode()).hexdigest()


# CLIP may substitute the positive text and starting noise. All other inputs
# must describe the same denoising trajectory. Include new key fields by default.
_trajectory_parameters = attrgetter(*(f.name for f in fields(CacheKey) if f.name not in {"prompt", "seed"}))


@dataclass
class StepLatentData:
    step_index: int
    timestep: float
    latent: torch.Tensor


@dataclass
class CacheEntry:
    latents: torch.Tensor | None
    cache_key_hash: str
    step_latents: list[StepLatentData] | None = None
    metadata: dict[str, Any] | None = None
    clip_embedding: torch.Tensor | None = None
    cache_key: CacheKey | None = None
    image_embedding: torch.Tensor | None = None
    tier_ready: bool = False
    step_storage_key: str | None = None
    final_disk_bytes: int = 0


def _atomic_tensor_save(value: Any, path: Path, *, max_bytes: int | None = None) -> int:
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        torch.save(value, temp_path)
        size = temp_path.stat().st_size
        if max_bytes is not None and size > max_bytes:
            return 0
        os.replace(temp_path, path)
        return size
    finally:
        temp_path.unlink(missing_ok=True)


class DiTCacheStore:
    def __init__(
        self,
        max_entries: int = 100,
        max_memory_gb: float = 4.0,
        lmcache_engine: Any | None = None,
        max_stored_steps: int = 0,
        final_disk_dir: str | None = None,
        max_final_disk_gb: float = 50.0,
    ):
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()
        self._max_entries = max_entries
        self._max_memory_bytes = max_memory_gb * _GB
        self._current_memory_bytes = 0
        self._max_final_disk_bytes = int(max_final_disk_gb * _GB)
        self._final_disk_bytes = 0
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        # Bounded sliding window of similarity samples. Unbounded retention
        # would grow as O(entries * queries) independently of the memory
        # budget and eventually exhaust host memory on a long-running service.
        self._all_sims: deque[float] = deque(maxlen=_SIM_STATS_MAX_SAMPLES)
        self._all_t2t_sims: deque[float] = deque(maxlen=_SIM_STATS_MAX_SAMPLES)
        self._search_count: int = 0  # throttle for _flush_sim_stats_to_file
        self._use_t2i_penalty: bool = True  # enable t2i sigmoid penalty in hybrid matching

        # ---- LMCache-backed tiered storage ----
        # When lmcache_engine is set, put() also writes step latents to LMCache
        # (which manages CPU→Disk tiering + LRU internally). On CPU eviction the
        # entry's latents are set to None (lightweight shell kept for
        # semantic_search); a subsequent get() recovers them via engine.get().
        self.configure_tier(lmcache_engine, final_disk_dir)
        # Serialize tier writes in put order, including successive writes for the
        # same key. Bound the number of CPU tensor snapshots held by the worker.
        self._tier_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cache-tier")
        self._tier_slots = threading.BoundedSemaphore(2)
        self._closed = False
        self._embedding_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cache-embedding")
        self._embedding_slots = threading.BoundedSemaphore(2)

        # Max number of step latents to store (0 = all steps).
        # Limits per-entry size; semantic-hit resume beyond this is clamped.
        self._max_stored_steps = max_stored_steps

        # ---- Pre-stacked embedding matrices for fast vectorized retrieval ----
        # Instead of torch.stack()-ing all embeddings on every semantic_search()
        # call (O(N) copy each time), we maintain two growable matrices that are
        # updated incrementally on put()/update/evict. Eviction makes a row
        # available to the next insertion, so churn does not grow the matrices.
        self._emb_dim: int | None = None  # embedding dim (set on first put)
        self._txt_matrix: torch.Tensor | None = None  # [rows, dim] text embeddings
        self._img_matrix: torch.Tensor | None = None  # [rows, dim] image embeddings (None row = absent)
        self._row_keys: list[str | None] = []  # row_idx -> key_hash (None = freed row)
        self._key_rows: dict[str, int] = {}  # key_hash -> row_idx
        self._free_rows: list[int] = []
        self._next_row: int = 0  # next free row to append to
        self._capacity: int = 0  # allocated row capacity (grows in chunks)

    def configure_tier(self, engine: Any | None, final_disk_dir: str | Path | None) -> None:
        self._lmcache = engine
        self._final_disk_dir = Path(final_disk_dir) if final_disk_dir else None
        if self._final_disk_dir is not None:
            self._final_disk_dir.mkdir(parents=True, exist_ok=True)
        self._patch_lmcache_busy_loop(engine)

    def set_t2i_penalty(self, enabled: bool) -> None:
        """Enable or disable t2i sigmoid penalty in hybrid matching."""
        self._use_t2i_penalty = enabled
        logger.info("t2i penalty %s", "enabled" if enabled else "disabled")

    # ---- Matrix maintenance helpers ----
    _ROW_CHUNK = 512  # rows to allocate per growth event

    def _ensure_capacity(self, extra: int = 1) -> None:
        """Grow the embedding matrices if needed to hold at least _next_row+extra rows."""
        needed = self._next_row + extra
        if needed <= self._capacity:
            return
        new_cap = max(needed, self._capacity + self._ROW_CHUNK)
        if self._txt_matrix is None:
            # first allocation
            self._txt_matrix = torch.zeros(new_cap, self._emb_dim)
            self._img_matrix = torch.zeros(new_cap, self._emb_dim)
            self._row_keys = [None] * new_cap
        else:
            pad = new_cap - self._capacity
            self._txt_matrix = torch.cat([self._txt_matrix, torch.zeros(pad, self._emb_dim)], dim=0)
            self._img_matrix = torch.cat([self._img_matrix, torch.zeros(pad, self._emb_dim)], dim=0)
            # keep the row-key array the same length as the matrices
            self._row_keys.extend([None] * pad)
        self._capacity = new_cap

    def _matrix_add(self, key_hash: str, clip_embedding: torch.Tensor | None) -> None:
        """Add/overwrite a row in the text embedding matrix for key_hash."""
        self._matrix_free(key_hash)
        if clip_embedding is None:
            return
        emb = clip_embedding.detach().cpu()
        if emb.dim() == 2:
            emb = emb.squeeze(0)
        if self._emb_dim is None:
            self._emb_dim = emb.shape[0]
        elif emb.shape[0] != self._emb_dim:
            logger.warning("Embedding dim mismatch: got %d, expected %d, skipping", emb.shape[0], self._emb_dim)
            return
        if self._free_rows:
            row = self._free_rows.pop()
            self._img_matrix[row].zero_()
        else:
            self._ensure_capacity(1)
            row = self._next_row
            self._next_row += 1
        self._txt_matrix[row] = emb
        # Assign by matrix row (append would desync after capacity growth:
        # _ensure_capacity pads _row_keys to matrix length, so appending
        # would place the key past the padded region while its embedding
        # lands at `row`).
        self._row_keys[row] = key_hash
        self._key_rows[key_hash] = row

    def _matrix_update_image(self, key_hash: str, image_embedding: torch.Tensor) -> bool:
        """Set the image embedding for an existing row. Returns False if key absent."""
        row = self._key_rows.get(key_hash)
        if row is None:
            return False
        emb = image_embedding.detach().cpu()
        if emb.dim() == 2:
            emb = emb.squeeze(0)
        self._img_matrix[row] = emb
        return True

    def _matrix_free(self, key_hash: str) -> None:
        """Lazily free a row (mark invalid); no matrix rebuild."""
        row = self._key_rows.pop(key_hash, None)
        if row is not None:
            self._row_keys[row] = None  # mark as freed
            self._free_rows.append(row)

    def _estimate_tensor_bytes(self, tensor: torch.Tensor) -> int:
        return tensor.nelement() * tensor.element_size()

    def _estimate_step_latents_bytes(self, step_latents: list[StepLatentData]) -> int:
        return sum(self._estimate_tensor_bytes(s.latent) for s in step_latents)

    def _estimate_entry_bytes(self, entry: CacheEntry) -> int:
        total = 0
        if entry.latents is not None:
            total += self._estimate_tensor_bytes(entry.latents)
        if entry.step_latents is not None:
            total += self._estimate_step_latents_bytes(entry.step_latents)
        if entry.clip_embedding is not None:
            total += self._estimate_tensor_bytes(entry.clip_embedding)
        if entry.image_embedding is not None:
            total += self._estimate_tensor_bytes(entry.image_embedding)
        return total

    def _estimate_heavy_bytes(self, entry: CacheEntry) -> int:
        """Bytes of heavy tensors only (latents + step_latents), excluding embeddings."""
        total = 0
        if entry.latents is not None:
            total += self._estimate_tensor_bytes(entry.latents)
        if entry.step_latents is not None:
            total += self._estimate_step_latents_bytes(entry.step_latents)
        return total

    def _unlink_final(self, path: Path, size: int) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            # Unreclaimed space must still count against this process's quota.
            logger.warning("Cannot remove spilled latent %s", path, exc_info=True)
        else:
            self._final_disk_bytes -= size

    def _discard(self, key_hash: str) -> None:
        entry = self._store.pop(key_hash)
        self._current_memory_bytes -= self._estimate_entry_bytes(entry)
        self._matrix_free(key_hash)
        if entry.final_disk_bytes and self._final_disk_dir is not None:
            self._unlink_final(self._final_disk_dir / f"{key_hash}.pt", entry.final_disk_bytes)

    def _trim(self) -> None:
        """Bound the index first. Only byte pressure should demote hot entries."""
        while len(self._store) > self._max_entries:
            self._discard(next(iter(self._store)))
        if self._lmcache is None:
            while self._store and self._current_memory_bytes > self._max_memory_bytes:
                self._discard(next(iter(self._store)))
            return
        for entry in self._store.values():
            if self._current_memory_bytes <= self._max_memory_bytes:
                break
            self._current_memory_bytes -= self._estimate_heavy_bytes(entry)
            entry.latents = None
            entry.step_latents = None

    def _can_store(self, size: int, *, can_spill: bool) -> bool:
        return self._max_entries > 0 and (can_spill or size <= self._max_memory_bytes)

    def _insert(self, entry: CacheEntry, size: int) -> None:
        key_hash = entry.cache_key_hash
        if key_hash in self._store:
            self._discard(key_hash)
        self._store[key_hash] = entry
        self._current_memory_bytes += size
        self._trim()
        self._matrix_add(key_hash, entry.clip_embedding)
        if entry.image_embedding is not None:
            self._matrix_update_image(key_hash, entry.image_embedding)

    def put(
        self,
        key: CacheKey,
        latents: torch.Tensor,
        step_latents: list[StepLatentData] | None = None,
        metadata: dict[str, Any] | None = None,
        clip_embedding: torch.Tensor | None = None,
        *,
        image_encoder: Callable[[torch.Tensor], torch.Tensor | None] | None = None,
    ) -> bool:
        key_hash = key.to_hash()
        stored_steps = step_latents
        if step_latents is not None and self._max_stored_steps > 0:
            stored_steps = step_latents[: self._max_stored_steps]
        entry = CacheEntry(latents, key_hash, stored_steps, metadata, clip_embedding, key)
        tensor_bytes = self._estimate_entry_bytes(entry)
        if not self._can_store(tensor_bytes, can_spill=self._lmcache is not None):
            return False

        final = latents.detach().to(device="cpu", copy=True)
        steps = (
            [
                StepLatentData(s.step_index, s.timestep, s.latent.detach().to(device="cpu", copy=True))
                for s in stored_steps
            ]
            if stored_steps is not None
            else None
        )
        entry.latents = final
        entry.step_latents = steps
        if clip_embedding is not None:
            entry.clip_embedding = clip_embedding.detach().to(device="cpu", copy=True)

        with self._lock:
            if self._closed:
                return False
            self._insert(entry, tensor_bytes)
            needs_write = self._final_disk_dir is not None or (self._lmcache is not None and bool(steps))
            if needs_write and self._tier_slots.acquire(blocking=False):
                # Submit under the index lock to preserve publication order.
                # The job owns the snapshots even if the entry is evicted now.
                self._tier_writer.submit(self._persist_tier, entry, final, steps)
            # Reuse the CPU pixels without retaining evicted step tensors.
            # Under load, keep text matching instead of queueing more images.
            if image_encoder is not None and self._embedding_slots.acquire(blocking=False):
                self._embedding_executor.submit(self._encode_image, weakref.ref(entry), final, image_encoder)
            return True

    def _encode_image(
        self,
        entry_ref: weakref.ReferenceType[CacheEntry],
        image: torch.Tensor,
        encoder: Callable[[torch.Tensor], torch.Tensor | None],
    ) -> None:
        try:
            embedding = encoder(image)
            entry = entry_ref()
            if embedding is not None and entry is not None:
                self.update_image_embedding(entry.cache_key_hash, embedding, expected_entry=entry)
        except Exception:
            logger.debug("Failed to cache image embedding", exc_info=True)
        finally:
            self._embedding_slots.release()

    def _persist_tier(self, entry: CacheEntry, final: torch.Tensor, steps: list[StepLatentData] | None) -> None:
        key_hash = entry.cache_key_hash
        path = self._final_disk_dir / f"{key_hash}.pt" if self._final_disk_dir is not None else None
        written = 0
        try:
            with self._lock:
                if self._store.get(key_hash) is not entry:
                    return
                available = self._max_final_disk_bytes - self._final_disk_bytes
            if path is not None:
                if self._estimate_tensor_bytes(final) > available:
                    return
                written = _atomic_tensor_save(final, path, max_bytes=available)
                if not written:
                    return
                with self._lock:
                    self._final_disk_bytes += written
                    if self._store.get(key_hash) is not entry:
                        return
            step_storage_key = None
            if self._lmcache is not None and steps:
                # ECCache can retain an earlier write to an existing key. Each
                # complete step trajectory gets a single immutable generation.
                step_storage_key = f"{key_hash}:{uuid4().hex}"
                for step in steps:
                    if not self._lmcache.put(f"{step_storage_key}:step_{step.step_index:04d}", step.latent):
                        return
                meta = torch.tensor([[s.step_index, s.timestep] for s in steps], dtype=torch.float32)
                if not self._lmcache.put(f"{step_storage_key}:steps_meta", meta):
                    return

            with self._lock:
                if self._store.get(key_hash) is entry:
                    entry.tier_ready = True
                    entry.step_storage_key = step_storage_key
                    entry.final_disk_bytes = written
        except Exception:
            logger.warning("Failed to persist cache entry %s", key_hash[:8], exc_info=True)
        finally:
            # The single writer cannot start the next generation until this one returns.
            if written and path is not None and not entry.tier_ready:
                with self._lock:
                    self._unlink_final(path, written)
            self._tier_slots.release()

    def close(self) -> None:
        """Stop accepting puts and drain work before the LMCache engine closes."""
        with self._lock:
            self._closed = True
        self._embedding_executor.shutdown(wait=True)
        self._tier_writer.shutdown(wait=True)

    def _recover_latents_from_lmcache(self, entry: CacheEntry, key_hash: str) -> bool:
        """Recover entry.latents if it was evicted to None.
        Called inside self._lock. Returns True if latents are now available."""
        if entry.latents is not None:
            return True
        # Final latents are only persisted via torch.save (never written to
        # the LMCache steps engine), so recovery is disk-only.
        if not entry.tier_ready or self._final_disk_dir is None:
            return False
        path = self._final_disk_dir / f"{key_hash}.pt"
        try:
            recovered = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(recovered, torch.Tensor):
                return False
        except Exception as exc:
            logger.warning("Cannot read cached latent %s: %s", key_hash[:8], exc)
            return False
        entry.latents = recovered
        self._current_memory_bytes += self._estimate_tensor_bytes(recovered)
        return True

    def get(self, key: CacheKey, target_device: torch.device | str | None = None) -> torch.Tensor | None:
        cached = self.get_with_metadata(key, target_device)
        return None if cached is None else cached[0]

    def get_with_metadata(
        self, key: CacheKey, target_device: torch.device | str | None = None
    ) -> tuple[torch.Tensor, dict[str, Any] | None] | None:
        """Read the tensor and its output description from the same cache entry."""
        key_hash = key.to_hash()

        with self._lock:
            entry = self._store.get(key_hash)
            if entry is None:
                self._misses += 1
                logger.debug("Cache MISS for key %s", key_hash[:8])
                return None

            # LMCache recovery: if heavy tensors were evicted from CPU, recover.
            was_shell = entry.latents is None
            if not self._recover_latents_from_lmcache(entry, key_hash):
                self._misses += 1
                logger.warning("LMCache miss for key %s, treating as miss", key_hash[:8])
                return None

            self._store.move_to_end(key_hash)
            self._hits += 1

            latents = entry.latents
            if target_device is not None:
                latents = latents.to(device=target_device, copy=True)
            else:
                latents = latents.clone()

            # In tiered mode, a recovered final must not stay resident: reads
            # alone would otherwise pull every entry back into RAM with no
            # put() to trigger eviction. Demote the entry back to a shell —
            # the returned copy keeps this hit valid.
            if was_shell and self._lmcache is not None:
                self._current_memory_bytes -= self._estimate_tensor_bytes(entry.latents)
                entry.latents = None

            logger.debug(
                "Cache HIT for key %s (hits=%d, misses=%d, hit_rate=%.2f%%)",
                key_hash[:8],
                self._hits,
                self._misses,
                self.hit_rate * 100,
            )
            return latents, deepcopy(entry.metadata)

    # The runner allocates embedding matrices inside inference mode. The CLIP
    # callback runs on a different thread, where that mode is not inherited.
    @torch.inference_mode()
    def update_image_embedding(
        self, key_hash: str, image_embedding: torch.Tensor, *, expected_entry: CacheEntry | None = None
    ) -> bool:
        with self._lock:
            entry = self._store.get(key_hash)
            # A later put can replace the same key while CLIP is running.
            if entry is None or (expected_entry is not None and entry is not expected_entry):
                return False
            img_emb = image_embedding.detach().clone().cpu()
            previous = entry.image_embedding
            delta = self._estimate_tensor_bytes(img_emb)
            if previous is not None:
                delta -= self._estimate_tensor_bytes(previous)
            if self._lmcache is None and self._current_memory_bytes + delta > self._max_memory_bytes:
                return False
            self._matrix_update_image(key_hash, img_emb)
            entry.image_embedding = img_emb
            self._current_memory_bytes += delta
            self._trim()
            return True

    def semantic_search(
        self,
        query_embedding: torch.Tensor,
        threshold: float = 0.75,
        target_device: torch.device | str | None = None,
        required_height: int | None = None,
        required_width: int | None = None,
        required_num_inference_steps: int | None = None,
        required_num_frames: int | None = None,
        required_sigmas: tuple[float, ...] | None = None,
        required_lora_digest: str | None = None,
        *,
        required_key: CacheKey | None = None,
        return_key_hash: bool = False,
    ) -> tuple[torch.Tensor | None, list[StepLatentData] | None, float, str | None, str | None]:
        if query_embedding.dim() == 1:
            query_embedding = query_embedding.unsqueeze(0)
        query_norm = query_embedding / query_embedding.norm(dim=-1, keepdim=True)
        best_sim = 0.0
        best_key_hash = None
        best_t2t = 0.0
        best_t2i = 0.0
        best_penalty = 1.0
        required_parameters = _trajectory_parameters(required_key) if required_key is not None else None

        with self._lock:
            # ---- Vectorized retrieval using pre-stacked matrices ----
            # The text embedding matrix (_txt_matrix) is maintained incrementally
            # on put()/evict(), so we avoid torch.stack() on every search.
            # We iterate over rows to build dimension/step-filtered index lists,
            # then slice the matrices and compute all similarities in batch.
            # Rows fall into:
            #   hybrid: has image embedding -> sim = t2t * sigmoid_penalty(t2i)
            #   text_only: no image embedding -> sim = t2t
            if self._txt_matrix is None or self._next_row == 0:
                # empty cache
                self._misses += 1
                logger.debug(
                    "CLIP semantic search: no match (cache empty, threshold=%.2f)",
                    threshold,
                )
                return None, None, 0.0, None, None

            # Build filtered index lists (row indices) + track which are hybrid
            hybrid_row_idxs: list[int] = []
            text_row_idxs: list[int] = []
            for row_idx in range(self._next_row):
                kh = self._row_keys[row_idx]
                if kh is None:
                    continue  # freed row
                entry = self._store.get(kh)
                if entry is None:
                    continue
                if required_parameters is not None and (
                    entry.cache_key is None or _trajectory_parameters(entry.cache_key) != required_parameters
                ):
                    continue
                if entry.cache_key is not None:
                    if required_height is not None and entry.cache_key.height != required_height:
                        continue
                    if required_width is not None and entry.cache_key.width != required_width:
                        continue
                    if (
                        required_num_inference_steps is not None
                        and entry.cache_key.num_inference_steps != required_num_inference_steps
                    ):
                        # Resume indices map to noise levels via the schedule;
                        # a trajectory from a different-length schedule would
                        # resume at the wrong noise level.
                        continue
                    if required_sigmas is not None and entry.cache_key.sigmas != required_sigmas:
                        # Custom sigmas define a different schedule entirely.
                        continue
                    if required_lora_digest is not None and entry.cache_key.lora_digest != required_lora_digest:
                        # Entries cached under a different (or no) LoRA adapter
                        # come from different adapted weights.
                        continue
                    if required_num_frames is not None and entry.cache_key.num_frames != required_num_frames:
                        continue
                if entry.image_embedding is not None and entry.clip_embedding is not None:
                    hybrid_row_idxs.append(row_idx)
                elif entry.clip_embedding is not None:
                    text_row_idxs.append(row_idx)

            q_cpu = query_norm.cpu()  # [1, dim]
            best_row = self._next_row

            # --- Hybrid group: sim = t2t * sigmoid_penalty(t2i) ---
            # Embeddings already L2-normalized at encode time (backend.py),
            # so cosine similarity = dot product directly — no re-normalization.
            if hybrid_row_idxs:
                idx_t = torch.tensor(hybrid_row_idxs, dtype=torch.long)
                txt_sub = self._txt_matrix.index_select(0, idx_t)  # [M, dim]
                img_sub = self._img_matrix.index_select(0, idx_t)  # [M, dim]
                t2t = (q_cpu * txt_sub).sum(dim=-1)  # [M]
                t2i = (q_cpu * img_sub).sum(dim=-1)  # [M]
                if self._use_t2i_penalty:
                    penalty = torch.sigmoid((t2i - 0.10) * 10)  # [M]
                else:
                    penalty = torch.ones_like(t2t)  # no t2i penalty
                sims = t2t * penalty  # [M]

                self._all_sims.extend(sims.tolist())
                self._all_t2t_sims.extend(t2t.tolist())
                best_local = int(torch.argmax(sims).item())
                best_sim = float(sims[best_local].item())
                best_row = hybrid_row_idxs[best_local]
                best_key_hash = self._row_keys[best_row]
                best_t2t = float(t2t[best_local].item())
                best_t2i = float(t2i[best_local].item())
                best_penalty = float(penalty[best_local].item())

            # --- Text-only group: sim = t2t ---
            if text_row_idxs:
                idx_t = torch.tensor(text_row_idxs, dtype=torch.long)
                txt_sub = self._txt_matrix.index_select(0, idx_t)  # [K, dim]
                t2t = (q_cpu * txt_sub).sum(dim=-1)  # [K]
                sims = t2t  # sim == t2t for text-only

                self._all_sims.extend(sims.tolist())
                self._all_t2t_sims.extend(t2t.tolist())
                best_local = int(torch.argmax(sims).item())
                top_sim = float(sims[best_local].item())
                # argmax picks the first row within each group. Preserve that order across groups too.
                text_row = text_row_idxs[best_local]
                if top_sim > best_sim or (top_sim == best_sim and text_row < best_row):
                    best_sim = top_sim
                    best_row = text_row
                    best_key_hash = self._row_keys[best_row]
                    best_t2t = float(t2t[best_local].item())
                    best_t2i = 0.0
                    best_penalty = 1.0

            # The original loop only accepted scores strictly greater than its initial 0.0.
            if best_sim <= 0.0:
                best_sim = 0.0
                best_key_hash = None
                best_t2t = 0.0
                best_t2i = 0.0
                best_penalty = 1.0

            # Throttle stats flushing: only every N searches to avoid O(total)
            # numpy computation + disk write on every single query.
            self._search_count += 1
            if self._search_count % _SIM_STATS_FLUSH_INTERVAL == 0:
                self._flush_sim_stats_to_file()

            if best_key_hash is not None and self._store[best_key_hash].image_embedding is not None:
                match_type = "hybrid"
            else:
                match_type = "text-text"

            if best_key_hash is None or best_sim < threshold:
                self._misses += 1
                logger.debug(
                    "CLIP semantic search: no match (t2t=%.4f, t2i=%.4f, penalty=%.4f, final=%.4f, threshold=%.2f)",
                    best_t2t,
                    best_t2i,
                    best_penalty,
                    best_sim,
                    threshold,
                )
                return None, None, best_sim, None, None

            self._store.move_to_end(best_key_hash)
            self._hits += 1
            entry = self._store[best_key_hash]

            # LMCache recovery: if heavy tensors were evicted from CPU, recover.
            was_shell = entry.latents is None
            if not self._recover_latents_from_lmcache(entry, best_key_hash):
                self._misses += 1
                logger.warning(
                    "LMCache miss for semantic hit %s, treating as miss",
                    best_key_hash[:8],
                )
                return None, None, best_sim, None, None

            cached_prompt = entry.cache_key.prompt if entry.cache_key is not None else None

            latents = entry.latents
            if target_device is not None:
                latents = latents.to(device=target_device)
            else:
                latents = latents.clone()

            # Tiered mode: demote a recovered final back to a shell so reads
            # don't accumulate resident tensors (same rationale as get()).
            if was_shell and self._lmcache is not None:
                self._current_memory_bytes -= self._estimate_tensor_bytes(entry.latents)
                entry.latents = None

            # Recover the trajectory for the winning entry, whose key can
            # differ from the query even when the prompt strings coincide.
            stored_steps = self._read_step_latents(entry)
            step_latents = None
            if stored_steps is not None:
                step_latents = [
                    StepLatentData(
                        step_index=s.step_index,
                        timestep=s.timestep,
                        latent=s.latent.to(target_device) if target_device is not None else s.latent.clone(),
                    )
                    for s in stored_steps
                ]

            logger.debug("CLIP semantic HIT [%s]: key=%s similarity=%.4f", match_type, best_key_hash[:8], best_sim)
            return latents, step_latents, best_sim, best_key_hash if return_key_hash else cached_prompt, match_type

    def get_step_latents(
        self, key: CacheKey, target_device: torch.device | str | None = None
    ) -> list[StepLatentData] | None:
        key_hash = key.to_hash()

        with self._lock:
            entry = self._store.get(key_hash)
            if entry is None:
                return None

            steps = self._read_step_latents(entry)
            if not steps:
                return None
            self._store.move_to_end(key_hash)
            return [
                StepLatentData(
                    s.step_index,
                    s.timestep,
                    s.latent.to(device=target_device) if target_device is not None else s.latent.clone(),
                )
                for s in steps
            ]

    def _read_tier_tensor(self, key: str) -> torch.Tensor | None:
        tensor = self._lmcache.get(key, device="cpu")
        if tensor is not None:
            return tensor
        # LMCache 0.5.1's ECCacheEngine.get uses batched_get([key]). A CPU
        # miss can return [None], ending that search before its disk tier.
        # The pinned engine's single-key read can target the disk backend.
        manager = getattr(self._lmcache, "_storage_manager", None)
        if manager is None:
            return None
        memory = manager.get(self._lmcache._make_cache_key(key), location="LocalDiskBackend")
        if memory is None:
            return None
        try:
            value = memory.tensor
            return value.clone() if value is not None else None
        finally:
            memory.ref_count_down()

    def _read_step_latents(self, entry: CacheEntry) -> list[StepLatentData] | None:
        if entry.step_latents is not None:
            return entry.step_latents
        if not entry.tier_ready or entry.step_storage_key is None:
            return None
        key_hash = entry.cache_key_hash
        try:
            meta = self._read_tier_tensor(f"{entry.step_storage_key}:steps_meta")
            if meta is None:
                return None
            steps = []
            for row in meta:
                index = int(row[0].item())
                latent = self._read_tier_tensor(f"{entry.step_storage_key}:step_{index:04d}")
                if not isinstance(latent, torch.Tensor):
                    return None
                steps.append(StepLatentData(index, float(row[1].item()), latent))
            return steps
        except Exception as exc:
            logger.warning("Cannot recover step latents for %s: %s", key_hash[:8], exc)
            return None

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        if total == 0:
            return 0.0
        return self._hits / total

    def get_similarity_stats(self) -> dict:
        """Return distribution stats of the similarity values seen so far.

        In-process stats are returned directly; the optional shared JSON dump
        (env ``INTER_REQUEST_SIM_STATS_PATH``) is written periodically by
        ``_flush_sim_stats_to_file`` if configured.
        """
        with self._lock:
            return self._compute_similarity_stats()

    def reset_similarity_stats(self) -> None:
        """Clear collected similarity values."""
        with self._lock:
            self._all_sims.clear()
            self._all_t2t_sims.clear()

    def _compute_similarity_stats(self) -> dict:
        def _compute_stats(values):
            if not values:
                return {"total_comparisons": 0}
            arr = np.array(values)
            return {
                "total_comparisons": len(values),
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "median": float(np.median(arr)),
                "gte_0.9": int(np.sum(arr >= 0.9)),
                "gte_0.8": int(np.sum(arr >= 0.8)),
                "gte_0.7": int(np.sum(arr >= 0.7)),
                "gte_0.6": int(np.sum(arr >= 0.6)),
                "gte_0.5": int(np.sum(arr >= 0.5)),
            }

        return {
            "final_sim": _compute_stats(self._all_sims),
            "t2t_sim": _compute_stats(self._all_t2t_sims),
        }

    def _flush_sim_stats_to_file(self) -> None:
        """Optionally dump sim stats to a file (called from within lock).

        Disabled by default: a fixed path would be clobbered by every rank /
        worker process. Set ``INTER_REQUEST_SIM_STATS_PATH`` to enable, and
        give each rank its own path (e.g. suffix by rank) to avoid conflicts.
        """
        path = os.environ.get("INTER_REQUEST_SIM_STATS_PATH")
        if not path:
            return
        try:
            with open(path, "w") as f:
                json.dump(self._compute_similarity_stats(), f)
        except Exception:
            pass

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._store)

    def clear(self):
        with self._lock:
            while self._store:
                self._discard(next(iter(self._store)))
            self._current_memory_bytes = 0
            self._hits = 0
            self._misses = 0
            # reset embedding matrices
            self._emb_dim = None
            self._txt_matrix = None
            self._img_matrix = None
            self._row_keys = []
            self._key_rows = {}
            self._free_rows.clear()
            self._next_row = 0
            self._capacity = 0
            logger.info("DiT cache store cleared")

    def stats(self) -> dict[str, Any]:
        with self._lock:
            shell_count = sum(1 for e in self._store.values() if e.latents is None)
            return {
                "entries": len(self._store),
                "max_entries": self._max_entries,
                "memory_mb": self._current_memory_bytes / _MB,
                "max_memory_gb": self._max_memory_bytes / _GB,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": self.hit_rate,
                "lmcache_enabled": self._lmcache is not None,
                "shells_latents_evicted": shell_count,
            }

    # ==================================================================
    # Persistent storage (save_to_disk / load_from_disk — for cross-process
    # reuse without LMCache; kept for backward compatibility)
    # ==================================================================

    def save_to_disk(self, cache_dir: str | Path) -> int:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        saved_count = 0
        with self._lock:
            for key_hash, entry in self._store.items():
                # Skip shells whose heavy data was evicted to LMCache —
                # they have no latents to save (data lives in LMCache, not
                # persistent_cache_dir). Without this guard, entry.latents.cpu()
                # would raise AttributeError on None and be silently swallowed.
                if entry.latents is None:
                    continue
                try:
                    snapshot = {
                        "cache_key": asdict(entry.cache_key),
                        "latents": entry.latents,
                        "metadata": entry.metadata,
                        "clip_embedding": entry.clip_embedding,
                        "image_embedding": entry.image_embedding,
                        "step_latents": [
                            {"step_index": s.step_index, "timestep": s.timestep, "latent": s.latent}
                            for s in entry.step_latents or []
                        ],
                    }
                    _atomic_tensor_save(snapshot, cache_dir / f"{key_hash}.pt")
                    saved_count += 1
                except Exception as e:
                    logger.warning(
                        "Failed to save cache entry %s to disk: %s",
                        key_hash[:8],
                        e,
                    )

        logger.info(
            "Saved %d cache entries to %s (%.2f MB)",
            saved_count,
            cache_dir,
            self._current_memory_bytes / _MB,
        )
        return saved_count

    def load_from_disk(self, cache_dir: str | Path) -> int:
        cache_dir = Path(cache_dir)
        if not cache_dir.exists():
            logger.info("Cache directory %s does not exist, skipping load", cache_dir)
            return 0

        loaded_count = 0
        with self._lock:
            for path in sorted(cache_dir.glob("*.pt")):
                try:
                    snapshot = torch.load(path, map_location="cpu", weights_only=True)
                    key = CacheKey(**snapshot["cache_key"])
                    key_hash = key.to_hash()
                    if key_hash != path.stem:
                        logger.warning("Skipping cache snapshot with mismatched key: %s", path)
                        continue
                    entry = CacheEntry(
                        latents=snapshot["latents"],
                        cache_key_hash=key_hash,
                        step_latents=[StepLatentData(**s) for s in snapshot["step_latents"]] or None,
                        metadata=snapshot["metadata"],
                        clip_embedding=snapshot["clip_embedding"],
                        cache_key=key,
                        image_embedding=snapshot["image_embedding"],
                    )
                    size = self._estimate_entry_bytes(entry)
                    # Restored snapshots have no backing file in this process's spill tier.
                    if not self._can_store(size, can_spill=False):
                        continue
                    self._insert(entry, size)
                    loaded_count += 1
                except Exception as exc:
                    logger.warning("Failed to restore cache snapshot %s: %s", path, exc)

        logger.info(
            "Loaded %d cache entries from %s (%.2f MB)",
            loaded_count,
            cache_dir,
            self._current_memory_bytes / _MB,
        )
        return loaded_count

    # Bounded wait for LMCache allocation under pool pressure. A put() that
    # cannot get memory within this budget degrades to a no-store instead of
    # blocking the request path indefinitely.
    _LMCACHE_ALLOC_TIMEOUT_S = 30.0

    @classmethod
    def _patch_lmcache_busy_loop(cls, engine):
        """Bound LMCache's allocator wait on pool pressure.

        LMCache's put() calls allocate() with busy_loop=False, which gives up
        immediately when the CPU pool is full (before LRU eviction can free
        space). We wrap allocate() with our own bounded retry loop: retry the
        non-blocking allocation every 0.1s while eviction drains the pool, and
        give up (return None) after ``_LMCACHE_ALLOC_TIMEOUT_S`` so put()
        degrades to a no-store rather than hanging the request path.

        NOTE: reaches into engine._storage_manager.allocator_backend (private
        LMCache internals); verified against lmcache 0.5.1, which the
        ``inter_request`` extra pins.
        """
        if engine is None:
            return
        try:
            alloc_backend = engine._storage_manager.allocator_backend
        except AttributeError:
            # Engine without the expected private layout (test doubles, or a
            # future LMCache reshaping its internals): skip the bound, put()
            # keeps LMCache's own give-up-immediately allocation semantics.
            logger.debug(
                "LMCache allocator layout not found on %s; skipping bounded-wait patch",
                type(engine).__name__,
            )
            return
        original_allocate = alloc_backend.allocate

        def patched_allocate(shapes, dtypes, fmt=None, eviction=True, busy_loop=True):
            deadline = time.monotonic() + cls._LMCACHE_ALLOC_TIMEOUT_S
            while True:
                mem_obj = original_allocate(shapes, dtypes, fmt, eviction=eviction, busy_loop=False)
                if mem_obj is not None:
                    return mem_obj
                if time.monotonic() >= deadline:
                    logger.warning(
                        "LMCache allocation timed out after %.0fs (sustained pool pressure); skipping store",
                        cls._LMCACHE_ALLOC_TIMEOUT_S,
                    )
                    return None
                time.sleep(0.1)

        alloc_backend.allocate = patched_allocate


def build_cache_key_from_request(
    req: Any,
    pipeline: Any,
    model_digest: str = "",
) -> CacheKey | None:
    """Build a cache key from a diffusion request.

    Returns None (cache disabled for this request) when the request cannot be
    identified deterministically or safely reused:

    - non text prompts (tokens/embedding/custom prompt objects) have no stable
      text identity and would cross-collide;
    - image-conditioned requests (``multi_modal_data`` in the prompt dict,
      e.g. Qwen-Image-Edit / Wan2.2-i2v) are not keyed on the conditioning
      image, so reuse could return an edit of the wrong source image;
    - a list of LoRA adapters has no single adapter identity or scale;
    - unseeded requests and requests with caller-supplied generators do not
      have a seed that uniquely identifies their starting RNG state.

    Args:
        model_digest: fingerprint of model checkpoint + TP world size,
            namespacing persisted caches so a dir written by a different
            model or topology never serves foreign latents.
    """
    try:
        prompt_item = getattr(req, "prompt", None)
        if prompt_item is None:
            return None

        prompt_text = ""
        negative_prompt_text = None
        if isinstance(prompt_item, str):
            prompt_text = prompt_item
        elif isinstance(prompt_item, dict):
            if prompt_item.get("multi_modal_data") or prompt_item.get("additional_information"):
                # External conditioning is not part of the text identity.
                return None
            if any(
                prompt_item.get(name) is not None
                for name in (
                    "prompt_embeds",
                    "negative_prompt_embeds",
                    "prompt_embeds_mask",
                    "negative_prompt_embeds_mask",
                )
            ):
                # Embedding prompts have no stable text identity.
                return None
            prompt_text = prompt_item.get("prompt")
            if not isinstance(prompt_text, str) or not prompt_text:
                # Token dicts / structured payloads without a text prompt
                # have no stable text identity either.
                return None
            negative_prompt_text = prompt_item.get("negative_prompt")
            if negative_prompt_text is not None and not isinstance(negative_prompt_text, str):
                return None
        else:
            # OmniTokensPrompt / OmniCustomPrompt / other structured forms:
            # no stable text identity.
            return None

        sampling = req.sampling_params
        lora_request = getattr(sampling, "lora_request", None)
        if isinstance(lora_request, (list, tuple)):
            return None

        # Preserve omission: the pipelines own their defaults. In particular,
        # OmniDiffusionRequest populates both CFG fields even when omitted.
        guidance_scale = sampling.guidance_scale if sampling.guidance_scale_provided else None
        guidance_scale_2 = sampling.guidance_scale_2 if getattr(sampling, "guidance_scale_2_provided", False) else None
        # A seed does not identify caller-supplied noise or custom tensor inputs.
        if any(
            getattr(sampling, name, None) is not None
            for name in ("latents", "timesteps", "attention_schedule", "attention_sigma_schedule")
        ):
            return None
        extra_args = dict(getattr(sampling, "extra_args", None) or {})
        default_shift = getattr(getattr(pipeline, "od_config", None), "flow_shift", None)
        if default_shift is not None and extra_args.get("flow_shift") is None:
            extra_args["flow_shift"] = default_shift
        boundary_ratio = getattr(pipeline, "boundary_ratio", None)
        if boundary_ratio is None:
            boundary_ratio = getattr(sampling, "boundary_ratio", None)
        seed = sampling.seed
        uses_request_seed = getattr(
            req, "uses_request_seed", sampling.generator is None and not getattr(sampling, "generator_provided", False)
        )
        if seed is None or not uses_request_seed:
            # initial_seed() cannot identify a stateful generator. A caller can
            # advance it, supply a list, or override the seed with another RNG.
            return None

        sigmas = tuple(sampling.sigmas) if sampling.sigmas is not None else None
        max_sequence_length = sampling.max_sequence_length
        num_images_per_prompt = sampling.num_outputs_per_prompt if sampling.num_outputs_per_prompt > 0 else 1
        num_frames = getattr(sampling, "num_frames", 1)
        generator_device = getattr(sampling, "generator_device", None)

        # Active LoRA adapter identity + scale (requests differing only in the
        # adapter run different adapted weights and must not share entries).
        lora_digest = ""
        if lora_request is not None:
            adapter = (lora_request.lora_name, lora_request.lora_int_id, lora_request.lora_path, sampling.lora_scale)
            lora_digest = hashlib.sha256(json.dumps(adapter, allow_nan=False).encode()).hexdigest()
        output_type = getattr(sampling, "output_type", None) or "default"

        return CacheKey(
            prompt=prompt_text,
            negative_prompt=negative_prompt_text,
            height=sampling.height,
            width=sampling.width,
            num_inference_steps=sampling.num_inference_steps,
            guidance_scale=guidance_scale,
            true_cfg_scale=sampling.true_cfg_scale,
            guidance_scale_2=guidance_scale_2,
            boundary_ratio=boundary_ratio,
            fps=getattr(sampling, "fps", None),
            generator_device=str(generator_device) if generator_device is not None else None,
            extra_args_json=json.dumps(extra_args, sort_keys=True, allow_nan=False),
            seed=seed,
            sigmas=sigmas,
            max_sequence_length=max_sequence_length,
            num_images_per_prompt=num_images_per_prompt,
            num_frames=num_frames,
            model_digest=model_digest,
            lora_digest=lora_digest,
            output_type=output_type,
        )
    except Exception as e:
        logger.warning("Failed to build cache key: %s", e)
        return None
