# SPDX-License-Identifier: Apache-2.0
"""Fold runtime LoRA adapters into MiniMax-H3 weights at adapter-bind time.

vLLM's runtime LoRA path applies each adapter as a per-forward low-rank delta
on top of the base output (``lora_a_stacked`` shrink + ``addmm`` expand into
the base output). On the hybrid-int8 H3 DiT that costs ~12 % of e2e because the
expand rewrites the base activation on every linear of every denoising step.

The customer ComfyUI runtime instead merges LoRA into the model weights before
sampling and keeps CPU snapshots for switching recipes. This module implements
the same contract for the MiniMax-H3 serving pipeline through vLLM-Omni's
``_create_diffusion_merged_lora`` bank hook:

* on adapter activation, merge ``sum_i B_i @ A_i`` (the runtime-mode weights
  already carry alpha/rank scaling and the request scale in B) into the base
  weights, then suspend the per-forward LoRA masks via the manager;
* hybrid-int8 convrot linears: rotate the LoRA A by the block Hadamard
  (``A' = A @ H^T``), add ``B @ A'`` to the dequantized int8 rows and
  requantize each row with a fresh per-channel scale;
* dense bf16/fp16/fp32 linears: plain ``W += B @ A``;
* keep CPU snapshots of the pristine and folded weights so the manager's
  suspend / activate / close lifecycle restores either state without
  recomputing the merge.

Single switch (``U24_LORA_FOLD``, default unset = off, i.e. the patched tree
behaves exactly like the upstream per-forward LoRA runtime):

* ``U24_LORA_FOLD=sr`` (or 1/on/true/yes) -- fold LoRA into the int8 convrot
  weights and requantize with **seeded stochastic rounding**
  (``floor(x/s + u)``, u from a fixed per-(layer, slice) seed). This mirrors
  ComfyUI's ``QuantizedTensor.set_weight`` -> ``requantize_from_float(
  scale="recalculate", stochastic_rounding=seed)``: unbiased (E[q*s] == W + dW)
  and keeps sub-quantum LoRA deltas alive.
* unset / ``0`` / off -- fold disabled (per-forward runtime LoRA, the baseline
  path).

Deterministic rounding is intentionally not implemented: for small-scale
adapters the LoRA delta is far below the per-row int8 quantum, so
round-to-nearest would erase the adapter.

Curve-native AdaLN sidecar (2026-12-18): H3 LoRAs in the customer
``*_curveproj1025_compat`` format also carry ``blocks.N.adaln_proj.linear``
A [r,8] / B [out,r] / optional ``diff_b`` tensors (51 sites: 50 blocks + the
final layer). Those targets are ``MiniMaxH3AdalnProj`` modules, not linears,
so the safetensors parser (lora.py) stashes them on the LoRAModel as
``h3_curve_native`` and this module attaches/detaches them through
``set_curve_lora_native`` on the same bank lifecycle as the weight fold.
Curve deltas are structurally forward-time (the 8-dim curve input feeds them),
so unlike the linear parts they are not folded into any stored weight.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

_GROUP_SIZE = 256
_INT8_MAX = 127.0


def _fold_mode() -> str:
    """Return ``"off"`` or ``"sr"`` (seeded stochastic-rounding fold).

    Controlled by ``U24_LORA_FOLD`` (unset = off): ``sr``/1/on/true/yes enables
    the folded path; ``0``/false/off/no disables it. Deterministic rounding is
    rejected explicitly: it erases sub-quantum LoRA deltas.
    """
    raw = os.environ.get("U24_LORA_FOLD", "").strip().lower()
    if raw in ("det", "rr", "round", "deterministic", "old"):
        raise ValueError(
            "Deterministic LoRA folding was removed: it erases small-scale LoRA "
            "deltas. Use U24_LORA_FOLD=sr or leave folding off."
        )
    if raw in ("", "0", "false", "off", "no", "none"):
        return "off"
    if raw in ("1", "on", "true", "yes", "sr", "new"):
        return "sr"
    raise ValueError(
        f"Unsupported U24_LORA_FOLD value {raw!r}; use sr/1/on/true/yes to enable "
        "stochastic-rounding fold or 0/off/false/no to disable it."
    )


def _enabled() -> bool:
    return _fold_mode() != "off"


def _sr_enabled() -> bool:
    return _fold_mode() == "sr"


def _dlo_host_view(tensor):
    """Return the host-master view for a DLO-cleared parameter, else None."""
    if tensor is None:
        return None
    try:
        if tensor.numel() != 0:
            return None
        from vllm_omni.diffusion.offloader.distributed_layerwise_backend import lookup_dlo_host_view

        return lookup_dlo_host_view(tensor)
    except Exception:
        return None


def _rotate_lora_a(a: torch.Tensor, group_size: int) -> torch.Tensor:
    """Rotate LoRA A (r, K) by the regular Hadamard exactly like the ConvRot
    weight quantizer: returns ``a @ H_block^T`` in fp32."""
    from vllm_omni.quantization.convrot_config import regular_hadamard

    h = regular_hadamard(group_size).to(device=a.device, dtype=torch.float32)
    a_fp32 = a.to(torch.float32)
    out_features, in_features = a_fp32.shape
    grouped = a_fp32.reshape(out_features, in_features // group_size, group_size)
    return torch.matmul(grouped, h.T).reshape(out_features, in_features)


def _slice_lora_ab(layer, slice_idx: int):
    """Return trimmed (A, B) fp32 for one LoRA slice, or None if inactive."""
    a_full = layer.lora_a_stacked[slice_idx][0, 0].detach()
    b_full = layer.lora_b_stacked[slice_idx][0, 0].detach()
    # reset_lora zeroes the slot; the active rank fills leading rows of A.
    rows = a_full.abs().sum(dim=1) > 0
    if not bool(rows.any()):
        return None
    rank = int(torch.nonzero(rows, as_tuple=False).flatten()[-1].item()) + 1
    a = a_full[:rank].to(torch.float32)
    b = b_full[:, :rank].to(torch.float32)
    return a, b


class _Entry:
    __slots__ = (
        "kind",
        "weight",
        "scale",
        "orig_w",
        "orig_s",
        "folded_w",
        "folded_s",
        "weight_restore_device",
        "scale_restore_device",
        "fold_device",
    )

    def __init__(
        self,
        kind,
        weight,
        scale,
        orig_w,
        orig_s,
        folded_w,
        folded_s,
        *,
        weight_restore_device=None,
        scale_restore_device=None,
        fold_device=None,
    ):
        self.kind = kind
        self.weight = weight
        self.scale = scale
        self.orig_w = orig_w
        self.orig_s = orig_s
        self.folded_w = folded_w
        self.folded_s = folded_s
        self.weight_restore_device = weight_restore_device
        self.scale_restore_device = scale_restore_device
        self.fold_device = fold_device


class HybridInt8MergedBank:
    """Merged LoRA bank for MiniMax-H3 hybrid-int8 (+dense) weights."""

    def __init__(self, modules, log=None):
        self._entries: dict[str, _Entry] = {}
        self._pending_moves: list[list] = []
        self._state = "folded"  # constructor writes folded values into live weights
        self._log = log or logger
        try:
            for name, layer in modules.items():
                active = tuple(getattr(layer, "_diffusion_lora_active_slices", ()) or ())
                if not any(active):
                    continue
                self._fold_layer(name, layer, active)
        except BaseException:
            self.close()
            raise
        total = sum(
            e.folded_w.numel() * e.folded_w.element_size() for e in self._entries.values()
        )
        self._log.info(
            "HybridInt8MergedBank: folded %d layers (%.1f MB folded weights, CPU snapshots)",
            len(self._entries),
            total / 1e6,
        )

    # -- construction -----------------------------------------------------
    @torch.no_grad()
    def _fold_layer(self, name: str, layer, active: tuple[bool, ...]):
        base = getattr(layer, "base_layer", None)
        if base is None:
            raise RuntimeError(f"LoRA layer {name} has no base_layer to fold into")
        raw_weight = getattr(base, "weight", None)
        if raw_weight is None:
            raise RuntimeError(f"LoRA layer {name} base has no weight")
        host_weight = _dlo_host_view(raw_weight)
        if host_weight is None and raw_weight.numel() == 0:
            raise RuntimeError(
                f"{name}: base weight is a DLO-cleared placeholder without a "
                "host-master view (rank-local DLO requires --dlo-no-use-allgather, dp_size<=1)"
            )
        weight = host_weight if host_weight is not None else raw_weight
        lora_a = getattr(layer, "lora_a_stacked", None)
        lora_b = getattr(layer, "lora_b_stacked", None)
        if not lora_a or not lora_b:
            return
        n_slices = len(lora_a)
        out_slices = getattr(layer, "output_slices", None)
        if out_slices is None:
            out_slices = tuple(b.shape[2] for b in lora_b)
        out_slices = tuple(int(x) for x in out_slices)
        if len(out_slices) != n_slices or sum(out_slices) != weight.shape[0]:
            raise RuntimeError(
                f"LoRA slice layout mismatch for {name}: slices={out_slices} "
                f"weight={tuple(weight.shape)} n_slices={n_slices}"
            )

        lora_device = None
        for tensor in (*lora_a, *lora_b):
            if isinstance(tensor, torch.Tensor):
                lora_device = tensor.device
                break

        weight_restore_device = None
        scale_restore_device = None
        fold_device = None
        pending_index = None
        if host_weight is not None:
            # DLO path: the parameter is a zero-element placeholder; read/write
            # the host-master view and compute the merge on the adapter device.
            compute_device = lora_device if lora_device is not None else weight.device
        else:
            # CPU-offload path (e.g. text_encoder module offload): base weights
            # may sit on CPU while the LoRA buffers are on the execution device.
            # Move the base slice (and its int8 scale) onto the adapter device
            # before folding so the merge matches the resident-weight path, and
            # remember the original devices so suspend/close can restore them.
            scale_param = getattr(base, "weight_scale", None)
            if lora_device is not None:
                if weight.device != lora_device:
                    weight_restore_device = weight.device
                    weight.data = weight.data.to(lora_device)
                if isinstance(scale_param, torch.Tensor) and scale_param.device != lora_device:
                    scale_restore_device = scale_param.device
                    scale_param.data = scale_param.data.to(lora_device)
            if weight_restore_device is not None or scale_restore_device is not None:
                fold_device = lora_device
                self._pending_moves.append(
                    [weight, weight_restore_device, scale_param, scale_restore_device, fold_device]
                )
                pending_index = len(self._pending_moves) - 1
            compute_device = weight.device

        is_int8 = weight.dtype == torch.int8
        if is_int8:
            raw_scale = getattr(base, "weight_scale", None)
            if raw_scale is None:
                raise RuntimeError(f"{name}: int8 base weight without weight_scale")
            host_scale = _dlo_host_view(raw_scale)
            scale_target = host_scale if host_scale is not None else raw_scale
            scale = scale_target.detach().to(torch.float32).reshape(-1)
            if scale.numel() != weight.shape[0]:
                raise RuntimeError(
                    f"{name}: weight_scale length {scale.numel()} != rows {weight.shape[0]}"
                )
            quant_method = getattr(base, "quant_method", None)
            group = int(getattr(quant_method, "group", _GROUP_SIZE))
            if weight.shape[1] % group != 0:
                raise RuntimeError(
                    f"{name}: in_features {weight.shape[1]} not divisible by convrot group {group}"
                )

            new_w = weight.detach().to(compute_device).clone()
            new_s = scale.to(compute_device).clone()
            offset = 0
            for s_idx in range(n_slices):
                rows = out_slices[s_idx]
                on = s_idx < len(active) and bool(active[s_idx])
                ab = _slice_lora_ab(layer, s_idx) if on else None
                if ab is not None:
                    a, b = ab
                    if weight.shape[1] % group != 0:
                        raise RuntimeError(
                            f"{name}: in_features {weight.shape[1]} not divisible by group {group}"
                        )
                    a_rot = _rotate_lora_a(a, group)
                    delta = b @ a_rot  # (rows, K) fp32
                    if tuple(delta.shape) != (rows, weight.shape[1]):
                        raise RuntimeError(
                            f"{name}: delta shape {tuple(delta.shape)} != {(rows, weight.shape[1])}"
                        )
                    if delta.device != new_w.device:
                        delta = delta.to(new_w.device)
                    w_rows = new_w[offset : offset + rows].to(torch.float32)
                    s_rows = new_s[offset : offset + rows]
                    merged = w_rows * s_rows.unsqueeze(1) + delta
                    amax = merged.abs().amax(dim=1)
                    s_new = (amax / _INT8_MAX).clamp(min=1e-8)
                    # Seeded stochastic rounding (unbiased, E[q*s] == merged),
                    # so sub-quantum LoRA deltas survive requantization.
                    import hashlib

                    seed = int.from_bytes(
                        hashlib.blake2b(f"{name}:{s_idx}".encode(), digest_size=4).digest(),
                        "little",
                    ) & 0x7FFFFFFF
                    try:
                        gen = torch.Generator(device=merged.device)
                        gen.manual_seed(seed)
                        u = torch.rand(
                            merged.shape,
                            dtype=torch.float32,
                            device=merged.device,
                            generator=gen,
                        )
                    except Exception:
                        gen = torch.Generator(device="cpu").manual_seed(seed)
                        u = torch.rand(merged.shape, dtype=torch.float32, generator=gen).to(merged.device)
                    q = torch.floor(merged / s_new.unsqueeze(1) + u).clamp(-_INT8_MAX, _INT8_MAX)
                    new_w[offset : offset + rows] = q.to(torch.int8)
                    new_s[offset : offset + rows] = s_new
                offset += rows
            entry = _Entry(
                "int8",
                weight,
                scale_target,
                weight.detach().to("cpu", copy=True),
                scale_target.detach().to("cpu", copy=True),
                new_w.to("cpu", copy=True),
                new_s.to("cpu", copy=True),
                weight_restore_device=weight_restore_device,
                scale_restore_device=scale_restore_device,
                fold_device=fold_device,
            )
            if host_weight is not None:
                host_weight.copy_(new_w.to("cpu"))
                host_scale.copy_(new_s.reshape(host_scale.shape).to("cpu"))
            else:
                weight.data.copy_(new_w)
                raw_scale.data.copy_(new_s.reshape(raw_scale.shape))
        elif weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
            new_w = weight.detach().to(compute_device).clone()
            offset = 0
            for s_idx in range(n_slices):
                rows = out_slices[s_idx]
                on = s_idx < len(active) and bool(active[s_idx])
                ab = _slice_lora_ab(layer, s_idx) if on else None
                if ab is not None:
                    a, b = ab
                    delta = b @ a
                    if tuple(delta.shape) != (rows, weight.shape[1]):
                        raise RuntimeError(
                            f"{name}: dense delta shape {tuple(delta.shape)} != {(rows, weight.shape[1])}"
                        )
                    if delta.device != new_w.device:
                        delta = delta.to(new_w.device)
                    blk = new_w[offset : offset + rows].to(torch.float32) + delta
                    new_w[offset : offset + rows] = blk.to(weight.dtype)
                offset += rows
            entry = _Entry(
                "dense",
                weight,
                None,
                weight.detach().to("cpu", copy=True),
                None,
                new_w.to("cpu", copy=True),
                None,
                weight_restore_device=weight_restore_device,
                fold_device=fold_device,
            )
            if host_weight is not None:
                host_weight.copy_(new_w.to("cpu"))
            else:
                weight.data.copy_(new_w)
        else:
            raise RuntimeError(f"{name}: unsupported base weight dtype {weight.dtype}")
        self._entries[name] = entry
        if pending_index is not None:
            self._pending_moves.pop(pending_index)

    # -- lifecycle ----------------------------------------------------------
    def _restore_pending_moves(self) -> None:
        for weight, weight_dev, scale, scale_dev, _fold_dev in self._pending_moves:
            if weight_dev is not None and weight.device != weight_dev:
                weight.data = weight.data.to(weight_dev)
            if isinstance(scale, torch.Tensor) and scale_dev is not None and scale.device != scale_dev:
                scale.data = scale.data.to(scale_dev)
        self._pending_moves.clear()

    @torch.no_grad()
    def _install(self, state: str) -> None:
        if self._state == state:
            return
        for entry in self._entries.values():
            if state == "folded":
                if (
                    entry.fold_device is not None
                    and entry.weight_restore_device is not None
                    and entry.weight.device != entry.fold_device
                ):
                    entry.weight.data = entry.weight.data.to(entry.fold_device)
                if (
                    entry.scale is not None
                    and entry.fold_device is not None
                    and entry.scale_restore_device is not None
                    and entry.scale.device != entry.fold_device
                ):
                    entry.scale.data = entry.scale.data.to(entry.fold_device)
                entry.weight.data.copy_(entry.folded_w.to(entry.weight.device, non_blocking=True))
                if entry.scale is not None:
                    entry.scale.data.copy_(entry.folded_s.to(entry.scale.device).reshape(entry.scale.shape))
            else:
                if (
                    entry.weight_restore_device is not None
                    and entry.weight.device != entry.weight_restore_device
                ):
                    entry.weight.data = entry.weight.data.to(entry.weight_restore_device)
                if (
                    entry.scale is not None
                    and entry.scale_restore_device is not None
                    and entry.scale.device != entry.scale_restore_device
                ):
                    entry.scale.data = entry.scale.data.to(entry.scale_restore_device)
                entry.weight.data.copy_(entry.orig_w.to(entry.weight.device, non_blocking=True))
                if entry.scale is not None:
                    entry.scale.data.copy_(entry.orig_s.to(entry.scale.device).reshape(entry.scale.shape))
        self._state = state

    def activate(self) -> None:
        self._install("folded")

    def suspend(self) -> None:
        self._install("orig")

    def close(self) -> None:
        try:
            self._install("orig")
        finally:
            self._restore_pending_moves()
            self._entries.clear()


def try_create_bank(*, modules, log=None):
    if not _enabled():
        return None
    return HybridInt8MergedBank(modules, log=log)


def _resolve_adaln_module(transformer, name: str):
    """Map a stripped curve target name to its MiniMaxH3AdalnProj module."""
    base = name[: -len(".linear")] if name.endswith(".linear") else name
    if base.startswith("norm_out") or base.startswith("final_layer"):
        module = getattr(transformer.final_layer, "adaln_proj", None)
    else:
        parts = base.split(".")
        if parts[0] != "blocks" or len(parts) < 2 or not parts[1].isdigit():
            module = None
        else:
            blocks = getattr(transformer, "blocks", None)
            module = None if blocks is None else getattr(blocks[int(parts[1])], "adaln_proj", None)
    if module is None or not callable(getattr(module, "set_curve_lora_native", None)):
        raise RuntimeError(f"MiniMax-H3 curve LoRA target {name!r} has no AdaLN projection")
    return module


class CurveNativeBank:
    """Attach/detach curve-native AdaLN LoRAs on the merged-bank lifecycle."""

    def __init__(self, transformer, payload, scale: float, log=None):
        self._transformer = transformer
        self._payload = payload
        self._scale = float(scale)
        self._log = log or logger
        self._state = "attached"  # constructor attaches, like HybridInt8MergedBank
        self._install()

    def _install(self) -> None:
        attached = 0
        for name, entry in self._payload.items():
            a, b, diff_b, factor = entry
            module = _resolve_adaln_module(self._transformer, name)
            module.set_curve_lora_native(a, b, diff_b, float(factor) * self._scale)
            attached += 1
        self._log.info(
            "CurveNativeBank: attached %d adaln sites (scale=%.3f)", attached, self._scale
        )

    def _detach(self) -> None:
        for name in self._payload:
            module = _resolve_adaln_module(self._transformer, name)
            clear = getattr(module, "clear_curve_lora_native", None)
            if callable(clear):
                clear()
            else:
                module._curve_native_a = None
                module._curve_native_b = None
                module._curve_native_diff_b = None
                module._curve_native_scale = 0.0
                cache = getattr(module, "_adaln_cache", None)
                if cache is not None:
                    cache.clear()

    def activate(self) -> None:
        if self._state == "attached":
            return
        self._install()
        self._state = "attached"

    def suspend(self) -> None:
        if self._state == "detached":
            return
        self._detach()
        self._state = "detached"

    def close(self) -> None:
        try:
            self._detach()
        finally:
            self._payload = {}
        self._state = "detached"


class CombinedMergedBank:
    """Linear weight-fold bank + curve-native bank under one manager handle.

    When the weight fold is disabled (``U24_LORA_FOLD=0``) the linear half is
    None and the manager has just suspended the per-forward linear LoRA masks
    (it does that for every non-None bank); ``resume_modules`` re-arms them in
    ``activate()`` so the runtime LoRA path stays live alongside the curve
    sidecar.
    """

    def __init__(self, linear_bank, curve_bank, resume_modules=None):
        self._linear = linear_bank
        self._curve = curve_bank
        self._resume_modules = resume_modules

    def _resume_linear(self) -> None:
        if self._linear is not None:
            self._linear.activate()
        elif self._resume_modules:
            for layer in self._resume_modules.values():
                resume = getattr(layer, "resume_lora", None)
                if callable(resume):
                    resume()

    def activate(self) -> None:
        self._resume_linear()
        if self._curve is not None:
            self._curve.activate()

    def suspend(self) -> None:
        if self._linear is not None:
            self._linear.suspend()
        if self._curve is not None:
            self._curve.suspend()

    def close(self) -> None:
        try:
            if self._linear is not None:
                self._linear.close()
        finally:
            if self._curve is not None:
                self._curve.close()


def install_manager_hook() -> None:
    """Merge ``h3_curve_native`` sidecars when the manager composes adapters.

    ``_compose_lora_models`` rank-sums the linear layers only; the wrapper
    concatenates the curve payloads (A along rank, scale-weighted B along the
    output dim, diff_b summed) so the composed model carries one merged
    sidecar with the request scales already folded in.
    """
    try:
        from vllm_omni.lora.manager import LoRAManager
    except BaseException:
        logger.exception("CurveNativeBank compose hook: LoRAManager import failed")
        return
    if getattr(LoRAManager, "_h3_curve_compose_hooked", False):
        return
    original = LoRAManager._compose_lora_models

    def _compose_with_curve(self, composed_id, specs):
        composed_model, peft_helper = original(self, composed_id, specs)
        merged: dict[str, tuple] = {}
        sources = 0
        for model, scale in specs:
            payload = getattr(model, "h3_curve_native", None)
            if not payload:
                continue
            sources += 1
            request_scale = float(scale)
            for name, (a, b, diff_b, factor) in payload.items():
                b_scaled = b * (float(factor) * request_scale)
                diff_scaled = None if diff_b is None else diff_b * request_scale
                if name not in merged:
                    merged[name] = (a, b_scaled, diff_scaled, 1.0)
                    continue
                a0, b0, db0, _ = merged[name]
                if db0 is None and diff_scaled is None:
                    diff_merged = None
                else:
                    if db0 is None:
                        db0 = torch.zeros_like(diff_scaled)
                    if diff_scaled is None:
                        diff_scaled = torch.zeros_like(db0)
                    diff_merged = db0 + diff_scaled
                merged[name] = (
                    torch.cat([a0, a], dim=0),
                    torch.cat([b0, b_scaled], dim=1),
                    diff_merged,
                    1.0,
                )
        if merged:
            composed_model.h3_curve_native = merged  # type: ignore[attr-defined]
            logger.info(
                "CurveNativeBank compose: merged %d adaln sites from %d source adapter(s)",
                len(merged),
                sources,
            )
        return composed_model, peft_helper

    LoRAManager._compose_lora_models = _compose_with_curve
    LoRAManager._h3_curve_compose_hooked = True


def install_pipeline_hook(pipeline_cls) -> None:
    """Attach ``_create_diffusion_merged_lora`` to the MiniMax-H3 pipeline."""

    def _create_diffusion_merged_lora(self, *, lora_model=None, modules=None, scale=1.0):
        curve_payload = getattr(lora_model, "h3_curve_native", None) if lora_model is not None else None
        if (modules is None or not modules) and not curve_payload:
            return None
        if modules is None or not modules:
            raise ValueError(
                "MiniMax-H3 curve-native LoRA needs standard linear targets alongside the "
                "curve parts; fold the linear path with U24_LORA_FOLD=sr"
            )
        try:
            linear_bank = try_create_bank(modules=modules, log=logger)
        except BaseException:
            logger.exception("HybridInt8MergedBank creation failed; request will fall back")
            raise
        if curve_payload is not None:
            curve_bank = CurveNativeBank(self.transformer, curve_payload, float(scale), log=logger)
            if linear_bank is None:
                # U24_LORA_FOLD=0: keep the per-forward linear LoRA path active.
                return CombinedMergedBank(None, curve_bank, resume_modules=modules)
            return CombinedMergedBank(linear_bank, curve_bank)
        return linear_bank

    pipeline_cls._create_diffusion_merged_lora = _create_diffusion_merged_lora
