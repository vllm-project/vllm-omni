# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Runtime backport of MiniCPM-o 5.5 vLLM model support onto vLLM 0.36.0.

Backports the model-layer changes from upstream ``vllm-project/vllm`` PR #76852
(commit ``d3e0270018e5f77054b3de951855007238176cd9``) lazily via a
``sys.meta_path`` hook so ``vllm-omni`` works on pinned vLLM 0.36.0 without
modifying Docker images or mutating site-packages on disk.

Self-extinguishing: when the installed ``vllm`` already ships
``vllm/model_executor/models/minicpmo5_5.py`` (vLLM >= 0.37.0),
:func:`install_minicpmo5_5_vllm_patch` is a no-op and installs no import hooks.

Scope:
- Lazily patches ``vllm.model_executor.models.minicpmo`` (``MiniCPMOAudioMixin``,
  ``MiniCPMOProcessingInfo.get_audio_chunk_input``, ``chunk_input`` forwarding in
  ``MiniCPMOMultiModalProcessor``), ``minicpmv4_6`` (``qwen3_5_moe_text`` /
  ``Qwen3_5MoeForCausalLM`` selection), and ``minicpmv4_7`` (audio-only
  ``get_mrope_input_positions`` fallback and trailing-newline canvas M-RoPE fix).
- Synthesizes ``vllm.model_executor.models.minicpmo5_5`` on demand with
  ``MiniCPMO5_5ImageProcessor``, ``MiniCPMO5_5ProcessingInfo``,
  ``MiniCPMO5_5MultiModalProcessor``, and ``MiniCPMO5_5``.
- Upstream ``MiniCPMO5_5Config`` / ``MiniCPMO5_5Renderer`` are intentionally
  omitted; full multimodal HTTP chat-template support arrives with vLLM >= 0.37.0.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import logging
import sys
import threading
import types
from collections.abc import Callable, Iterable, Mapping
from functools import cached_property
from pathlib import Path
from types import ModuleType
from typing import Any

_LOGGER = logging.getLogger("vllm_omni.patch")

_MINICPMO_MODULE = "vllm.model_executor.models.minicpmo"
_MINICPMV4_6_MODULE = "vllm.model_executor.models.minicpmv4_6"
_MINICPMV4_7_MODULE = "vllm.model_executor.models.minicpmv4_7"
_MINICPMO55_MODULE = "vllm.model_executor.models.minicpmo5_5"


def _upstream_has_minicpmo5_5() -> bool:
    """Return True if installed vLLM already provides ``minicpmo5_5.py``."""
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        return False
    for location in spec.submodule_search_locations:
        if (Path(location) / "model_executor" / "models" / "minicpmo5_5.py").is_file():
            return True
    return False


def _ensure_subscriptable(cls: type) -> None:
    """Allow runtime ``cls[T]`` subscripting on non-generic vLLM 0.36.0 subclasses."""
    try:
        _ = cls[object]  # type: ignore[index]
    except TypeError:
        cls.__class_getitem__ = classmethod(types.GenericAlias)  # type: ignore[attr-defined]


def _patch_minicpmo_module(module: ModuleType) -> None:
    """Add ``MiniCPMOAudioMixin`` and ``get_audio_chunk_input`` to ``minicpmo``."""
    if not hasattr(module, "MiniCPMOAudioMixin"):
        base = module.MiniCPMOBaseModel

        class MiniCPMOAudioMixin:
            """Audio tower shared by the legacy and Qwen3.5 vision backbones."""

            init_audio_module = base.init_audio_module
            subsequent_chunk_mask = base.subsequent_chunk_mask
            _get_feat_extract_output_lengths = base._get_feat_extract_output_lengths
            get_audio_hidden_states = base.get_audio_hidden_states
            _parse_and_validate_audio_input = base._parse_and_validate_audio_input
            _process_audio_input = base._process_audio_input

        MiniCPMOAudioMixin.__module__ = module.__name__
        MiniCPMOAudioMixin.__qualname__ = "MiniCPMOAudioMixin"
        module.MiniCPMOAudioMixin = MiniCPMOAudioMixin  # type: ignore[attr-defined]

    info_cls = module.MiniCPMOProcessingInfo
    if not hasattr(info_cls, "get_audio_chunk_input"):

        def get_audio_chunk_input(self: Any, mm_kwargs: Mapping[str, object]) -> bool:
            # Non-streaming chat uses one pair of markers per clip from 4.5 on.
            return bool(mm_kwargs.get("chunk_input", self.get_model_version() < (4, 5)))

        info_cls.get_audio_chunk_input = get_audio_chunk_input

    proc_cls = module.MiniCPMOMultiModalProcessor
    if not getattr(proc_cls.process_audios, "_omni_minicpmo5_5_patched", False):
        import torch

        def process_audios(
            self: Any,
            mm_data: Mapping[str, object],
            mm_kwargs: Mapping[str, object],
        ) -> Mapping[str, Any]:
            if (audios := mm_data.get("audio")) is None:
                return {}

            mm_items = self.info.parse_mm_data({"audio": audios}, validate=False)
            parsed_audios = mm_items.get_items(
                "audio",
                (module.MiniCPMOAudioEmbeddingItems, module.AudioProcessorItems),
            )

            if isinstance(parsed_audios, module.MiniCPMOAudioEmbeddingItems):
                return {}

            audio_inputs = self._call_hf_processor_on_prompts(
                prompts=[self.info.audio_pattern] * len(parsed_audios),
                mm_data={"audios": [[audio] for audio in parsed_audios]},
                mm_kwargs={
                    **mm_kwargs,
                    "chunk_input": self.info.get_audio_chunk_input(mm_kwargs),
                },
                out_keys={"audio_features", "audio_feature_lens"},
            )

            flat_feature_lens: list[int] = []
            for lens in audio_inputs["audio_feature_lens"]:
                if isinstance(lens, torch.Tensor):
                    flat_feature_lens.extend(lens.flatten().tolist())
                else:
                    assert isinstance(lens, int)
                    flat_feature_lens.append(lens)
            audio_inputs["audio_features"] = [
                feat[:, :length] for feat, length in zip(audio_inputs["audio_features"], flat_feature_lens)
            ]
            return audio_inputs

        process_audios._omni_minicpmo5_5_patched = True  # type: ignore[attr-defined]
        proc_cls.process_audios = process_audios

    if not getattr(proc_cls._get_prompt_updates, "_omni_minicpmo5_5_patched", False):

        def _get_prompt_updates(
            self: Any,
            mm_items: Any,
            hf_processor_mm_kwargs: Mapping[str, object],
            out_mm_kwargs: Any,
        ) -> Any:
            base_updates = super(proc_cls, self)._get_prompt_updates(
                mm_items=mm_items,
                hf_processor_mm_kwargs=hf_processor_mm_kwargs,
                out_mm_kwargs=out_mm_kwargs,
            )

            tokenizer = self.info.get_tokenizer()
            vocab = tokenizer.get_vocab()
            audio_placeholder = module.cached_encode(tokenizer, self.info.audio_pattern, add_special_tokens=False)
            unk_token_ids = [vocab["<unk>"]]

            def get_audio_replacement(item_idx: int) -> Any:
                audios = mm_items.get_items(
                    "audio",
                    (module.MiniCPMOAudioEmbeddingItems, module.AudioProcessorItems),
                )
                assert isinstance(audios, (module.MiniCPMOAudioEmbeddingItems, module.AudioProcessorItems))

                if isinstance(audios, module.MiniCPMOAudioEmbeddingItems):
                    single_audio_embeds = audios.get(item_idx)["audio_embeds"]
                    audio_len = self.info.get_audio_len_by_num_chunks(sum(map(len, single_audio_embeds)))
                else:
                    audio_len = audios.get_audio_length(item_idx)

                chunk_input = self.info.get_audio_chunk_input(hf_processor_mm_kwargs)
                return module.PromptUpdateDetails.select_token_ids(
                    module.cached_encode(
                        tokenizer,
                        self.info.get_audio_placeholder(audio_len, chunk_input=chunk_input),
                        add_special_tokens=False,
                    ),
                    unk_token_ids,
                )

            return [
                *base_updates,
                module.PromptReplacement(
                    modality="audio",
                    target=audio_placeholder,
                    replacement=get_audio_replacement,
                ),
            ]

        _get_prompt_updates._omni_minicpmo5_5_patched = True  # type: ignore[attr-defined]
        proc_cls._get_prompt_updates = _get_prompt_updates


def _patch_minicpmv4_6_module(module: ModuleType) -> None:
    """Enable ``qwen3_5_moe_text`` selection in ``MiniCPMV4_6ForConditionalGeneration``."""
    _ensure_subscriptable(module.MiniCPMV4_6MultiModalProcessor)

    model_cls = module.MiniCPMV4_6ForConditionalGeneration
    orig_init = model_cls.__init__
    if getattr(orig_init, "_omni_minicpmo5_5_moe_patched", False):
        return

    from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForCausalLM

    moe_lm_cls: Any = Qwen3_5MoeForCausalLM

    def _patched_init(self: Any, *, vllm_config: Any, prefix: str = "") -> None:
        hf_text_config = getattr(vllm_config.model_config, "hf_text_config", None)
        if getattr(hf_text_config, "model_type", None) != "qwen3_5_moe_text":
            orig_init(self, vllm_config=vllm_config, prefix=prefix)
            return

        super(model_cls, self).__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        assert multimodal_config is not None

        self.config = config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.vpm = module.Idefics2VisionTransformer(
                config.vision_config,
                quant_config=quant_config,
                apply_encoder_attention_mask=True,
                prefix=module.maybe_prefix(prefix, "vpm"),
            )
            if self._drop_vision_last_layer():
                self.vpm.encoder.layers = self.vpm.encoder.layers[:-1]
            if hasattr(module, "build_mm_input_norm"):
                self.input_norm = module.build_mm_input_norm(vllm_config.model_config, layout="bchw")

            self.vit_merger = module.MiniCPMV4_6ViTWindowAttentionMerger(
                config.vision_config,
                quant_config=quant_config,
                prefix=module.maybe_prefix(prefix, "vit_merger"),
            )
            self.merger = module.MiniCPMV4_6Merger(
                hidden_size=config.vision_config.hidden_size,
                llm_embed_dim=config.text_config.hidden_size,
            )

        with self._mark_language_model(vllm_config):
            saved_model_type = config.model_type
            config.model_type = "qwen3_5_moe_text"
            try:
                self.language_model = moe_lm_cls(
                    vllm_config=vllm_config,
                    prefix=module.maybe_prefix(prefix, "language_model"),
                )
            finally:
                config.model_type = saved_model_type

        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    _patched_init._omni_minicpmo5_5_moe_patched = True  # type: ignore[attr-defined]
    _patched_init.__wrapped__ = orig_init  # type: ignore[attr-defined]
    model_cls.__init__ = _patched_init


def _canvas_packed_swallows_trailing_newline(compute_fn: Callable[..., Any]) -> bool:
    """Probe whether ``_compute_canvas_packed`` absorbs a trailing newline into the image canvas."""
    import torch

    with torch.device("cpu"):
        # Sequence: [<im_start>=20, <unk>=0, <im_end>=21, '\n'=24, text=1]
        input_ids = torch.tensor([[20, 0, 21, 24, 1]], dtype=torch.long)
        pos2d = torch.arange(5, dtype=torch.long).unsqueeze(0)
        cu_seqlens = torch.tensor([0, 5], dtype=torch.long)
        image_bound = torch.tensor([[1, 2]], dtype=torch.long)
        target_sizes = torch.tensor([[1, 1]], dtype=torch.long)
        special_ids = {
            "im_start_id": 20,
            "im_end_id": 21,
            "slice_start_id": 22,
            "slice_end_id": 23,
            "newline_id": 24,
        }
        pos3d = compute_fn(pos2d, cu_seqlens, image_bound, target_sizes, input_ids, special_ids)
        nl_pos = pos3d[:, 0, 3]
        text_pos = pos3d[:, 0, 4]
        return not bool(torch.equal(nl_pos + 1, text_pos))


def _make_canvas_packed_without_trailing_newline(assign_canvas_span: Callable[..., int]) -> Callable[..., Any]:
    """Build ``_compute_canvas_packed`` where ``_group_end_pos`` stops before trailing newlines."""
    import torch

    def _compute_canvas_packed(
        position_ids_2d: Any,
        cu_seqlens: Any,
        image_bound: Any,
        target_sizes: Any,
        input_ids: Any,
        special_token_ids: Mapping[str, int | None],
    ) -> Any:
        if position_ids_2d.ndim == 1:
            position_ids_2d = position_ids_2d.unsqueeze(0)
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)

        has_images = (
            isinstance(image_bound, torch.Tensor)
            and image_bound.numel() > 0
            and isinstance(target_sizes, torch.Tensor)
            and target_sizes.numel() > 0
        )
        if not has_images:
            return position_ids_2d.unsqueeze(0).expand(3, -1, -1).contiguous()

        device = position_ids_2d.device
        pos3d = position_ids_2d.unsqueeze(0).expand(3, -1, -1).clone()
        ids_flat = input_ids.view(-1)

        im_start_id = special_token_ids.get("im_start_id")
        im_end_id = special_token_ids.get("im_end_id")
        slice_start_id = special_token_ids.get("slice_start_id")
        slice_end_id = special_token_ids.get("slice_end_id")

        structural_ids = {v for v in (im_start_id, im_end_id, slice_start_id, slice_end_id) if v is not None}

        num_seqs = len(cu_seqlens) - 1
        img_ptr = 0
        num_imgs = len(image_bound)

        newline_id = special_token_ids.get("newline_id")
        gap_ok_ids = structural_ids | ({newline_id} if newline_id is not None else set())

        def _group_end_pos(g: dict[str, Any], s_end: int) -> int:
            """Stop before any trailing newline so it gets a text position."""
            le = g["slices"][-1][1] if g["slices"] else g["thumbnail"][1]
            ge = le
            while ge < s_end and ids_flat[ge].item() in structural_ids:
                ge += 1
            return min(ge, s_end)

        def _is_tight_gap(g_prev: dict[str, Any], g_next: dict[str, Any], s_end: int) -> bool:
            """Check if only structural/nl tokens sit between two groups."""
            ge = _group_end_pos(g_prev, s_end)
            ns = g_next["thumbnail"][0] - 1
            return all(ids_flat[p].item() in gap_ok_ids for p in range(ge, ns))

        for si in range(num_seqs):
            s_start = cu_seqlens[si].item()
            s_end = cu_seqlens[si + 1].item()
            if s_start >= s_end:
                continue

            seq_imgs = []
            while img_ptr < num_imgs:
                bs_ = image_bound[img_ptr, 0].item()
                be_ = image_bound[img_ptr, 1].item()
                if bs_ >= s_start and be_ <= s_end:
                    seq_imgs.append((bs_, be_, img_ptr))
                    img_ptr += 1
                else:
                    break
            if not seq_imgs:
                continue

            raw_groups = []
            cur_group: dict[str, Any] | None = None
            for bs_, be_, gi in seq_imgs:
                marker_pos = bs_ - 1
                is_slice = (
                    slice_start_id is not None
                    and marker_pos >= s_start
                    and ids_flat[marker_pos].item() == slice_start_id
                )
                if is_slice and cur_group is not None:
                    cur_group["slices"].append((bs_, be_, gi))
                else:
                    if cur_group is not None:
                        raw_groups.append(cur_group)
                    cur_group = {"thumbnail": (bs_, be_, gi), "slices": []}
            if cur_group is not None:
                raw_groups.append(cur_group)

            groups = []
            i_g = 0
            while i_g < len(raw_groups):
                video_frames = [raw_groups[i_g]]
                j_g = i_g + 1
                while j_g < len(raw_groups) and _is_tight_gap(raw_groups[j_g - 1], raw_groups[j_g], s_end):
                    video_frames.append(raw_groups[j_g])
                    j_g += 1
                if len(video_frames) == 1:
                    groups.append(raw_groups[i_g])
                else:
                    groups.append({"video_frames": video_frames})
                i_g = j_g

            pos = 0
            cursor = s_start

            for group in groups:
                if "video_frames" in group:
                    frames = group["video_frames"]
                    first_frame = frames[0]
                    last_frame = frames[-1]
                    group_start = first_frame["thumbnail"][0] - 1
                    group_end = _group_end_pos(last_frame, s_end)

                    text_len = group_start - cursor
                    if text_len > 0:
                        t_pos = torch.arange(text_len, device=device, dtype=torch.long) + pos
                        for d in range(3):
                            pos3d[d, 0, cursor:group_start] = t_pos
                        pos += text_len

                    frame_cursor = group_start
                    for vf in frames:
                        t_bs = vf["thumbnail"][0]
                        vf_slices = vf["slices"]
                        im_start_pos = t_bs - 1

                        gap_len = im_start_pos - frame_cursor
                        if gap_len > 0:
                            t_pos = torch.arange(gap_len, device=device, dtype=torch.long) + pos
                            for d in range(3):
                                pos3d[d, 0, frame_cursor:im_start_pos] = t_pos
                            pos += gap_len + 1

                        base_f = pos
                        frame_end = _group_end_pos(vf, group_end)
                        pos = base_f + assign_canvas_span(
                            pos3d,
                            thumbnail=vf["thumbnail"],
                            span_end=frame_end,
                            slices=vf_slices,
                            base=base_f,
                            target_sizes=target_sizes,
                        )
                        frame_cursor = frame_end

                    if frame_cursor < group_end:
                        trail_len = group_end - frame_cursor
                        t_pos = torch.arange(trail_len, device=device, dtype=torch.long) + pos
                        for d in range(3):
                            pos3d[d, 0, frame_cursor:group_end] = t_pos
                        pos += trail_len

                    cursor = group_end
                else:
                    slices = group["slices"]
                    group_start = group["thumbnail"][0] - 1
                    group_end = _group_end_pos(group, s_end)

                    text_len = group_start - cursor
                    if text_len > 0:
                        t_pos = torch.arange(text_len, device=device, dtype=torch.long) + pos
                        for d in range(3):
                            pos3d[d, 0, cursor:group_start] = t_pos
                        pos += text_len

                    base = pos
                    pos = base + assign_canvas_span(
                        pos3d,
                        thumbnail=group["thumbnail"],
                        span_end=group_end,
                        slices=slices,
                        base=base,
                        target_sizes=target_sizes,
                    )
                    cursor = group_end

            rem = s_end - cursor
            if rem > 0:
                t_pos = torch.arange(rem, device=device, dtype=torch.long) + pos
                for d in range(3):
                    pos3d[d, 0, cursor:s_end] = t_pos

        return pos3d

    _compute_canvas_packed._omni_minicpmo5_5_patched = True  # type: ignore[attr-defined]
    return _compute_canvas_packed


def _patch_minicpmv4_7_module(module: ModuleType) -> None:
    """Skip canvas M-RoPE on audio-only prompts and fix trailing-newline canvas span."""
    _ensure_subscriptable(module.MiniCPMV4_7MultiModalProcessor)

    model_cls = module.MiniCPMV4_7ForConditionalGeneration
    orig_mrope = model_cls.get_mrope_input_positions
    if not getattr(orig_mrope, "_omni_minicpmo5_5_patched", False):

        def get_mrope_input_positions(
            self: Any,
            input_tokens: list[int],
            mm_features: list[Any],
        ) -> tuple[Any, int]:
            if not any(f.modality in ("image", "video") for f in mm_features):
                return module._sequential_positions(len(input_tokens)), 0
            return orig_mrope(self, input_tokens, mm_features)

        get_mrope_input_positions._omni_minicpmo5_5_patched = True  # type: ignore[attr-defined]
        get_mrope_input_positions.__wrapped__ = orig_mrope  # type: ignore[attr-defined]
        model_cls.get_mrope_input_positions = get_mrope_input_positions

    orig_canvas = getattr(module, "_compute_canvas_packed", None)
    if (
        callable(orig_canvas)
        and not getattr(orig_canvas, "_omni_minicpmo5_5_patched", False)
        and hasattr(module, "_assign_canvas_span")
        and _canvas_packed_swallows_trailing_newline(orig_canvas)
    ):
        setattr(
            module,
            "_compute_canvas_packed",
            _make_canvas_packed_without_trailing_newline(module._assign_canvas_span),
        )


_MODULE_PATCHERS: dict[str, Callable[[ModuleType], None]] = {
    _MINICPMO_MODULE: _patch_minicpmo_module,
    _MINICPMV4_6_MODULE: _patch_minicpmv4_6_module,
    _MINICPMV4_7_MODULE: _patch_minicpmv4_7_module,
}
_WATCHED_MODULES = frozenset((*_MODULE_PATCHERS, _MINICPMO55_MODULE))


def _populate_minicpmo5_5_module(module: ModuleType) -> None:
    """Populate ``vllm.model_executor.models.minicpmo5_5`` from upstream PR #76852."""
    import torch
    from transformers import MiniCPMV4_6ImageProcessor
    from vllm.config import VllmConfig
    from vllm.model_executor.models import minicpmo, minicpmv, minicpmv4_6, minicpmv4_7
    from vllm.model_executor.models.interfaces import MultiModalEmbeddings
    from vllm.model_executor.models.minicpmo import (
        MiniCPMODummyInputsBuilder,
        MiniCPMOMultiModalProcessor,
        MiniCPMOProcessingInfo,
        _minicpmo_field_config,
    )
    from vllm.model_executor.models.minicpmv4_7 import (
        MiniCPMV4_7ForConditionalGeneration,
        MiniCPMV4_7MultiModalProcessor,
        MiniCPMV4_7ProcessingInfo,
    )
    from vllm.model_executor.models.module_mapping import MultiModelKeys
    from vllm.model_executor.models.qwen3_5 import Qwen3_5_MoeMixtureOfExperts
    from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.multimodal.inputs import MultiModalFieldConfig

    # Ensure sibling modules are patched even if imported before this finder was installed.
    _patch_minicpmo_module(minicpmo)
    _patch_minicpmv4_6_module(minicpmv4_6)
    _patch_minicpmv4_7_module(minicpmv4_7)

    audio_mixin_base: Any = getattr(minicpmo, "MiniCPMOAudioMixin")
    image_kwargs_from_video: Any = getattr(minicpmv, "_image_kwargs_from_video")

    class MiniCPMO5_5ImageProcessor(MiniCPMV4_6ImageProcessor):
        def find_best_resize(  # type: ignore[override]
            self,
            image_size: Any,
            scale_resolution: Any,
            patch_size: Any,
            **kwargs: Any,
        ) -> Any:
            # MiniCPM-o 5.5 aligns both dimensions to four patches. The requested
            # downsampling changes the token count, not the input pixel grid.
            if "downsample_mode" in kwargs:
                kwargs["downsample_mode"] = "16x"
            return super().find_best_resize(image_size, scale_resolution, patch_size, **kwargs)

    class MiniCPMO5_5ProcessingInfo(MiniCPMOProcessingInfo, MiniCPMV4_7ProcessingInfo):
        def _get_checkpoint_image_processor(self, **kwargs: object) -> Any:
            return self.get_image_processor(**kwargs)

        def get_supported_mm_processor_kwargs(self) -> dict[str, set[str]]:
            # Video frames go through the same image processor as still images.
            vision = set(self.get_image_processor().valid_kwargs.__annotations__)
            return {
                "images_kwargs": vision,
                "videos_kwargs": vision,
                "text_kwargs": set(),
                "audio_kwargs": {"chunk_input"},
            }

        def get_mm_max_tokens_per_item(self, seq_len: int, mm_counts: Mapping[str, int]) -> Mapping[str, int]:
            return {
                **super().get_mm_max_tokens_per_item(seq_len, mm_counts),
                "audio": self.get_max_audio_tokens_per_chunk() * self.get_max_audio_chunks_with_most_features(),
            }

        @cached_property
        def _image_processor(self) -> MiniCPMV4_6ImageProcessor:
            # The vision path expects fused NaViT patches and target_sizes, while
            # the checkpoint's omni processor returns a nested per-image list.
            config = self.get_hf_config()
            return MiniCPMO5_5ImageProcessor(
                patch_size=config.vision_config.patch_size,
                scale_resolution=config.slice_config.scale_resolution,
                max_slice_nums=self.get_image_max_slice_num(),
                downsample_mode=config.downsample_mode,
            )

        def get_image_processor(self, **kwargs: object) -> Any:
            return self._image_processor

    class MiniCPMO5_5MultiModalProcessor(MiniCPMOMultiModalProcessor, MiniCPMV4_7MultiModalProcessor):
        def _get_mm_fields_config(
            self, hf_inputs: Any, hf_processor_mm_kwargs: Mapping[str, object]
        ) -> Mapping[str, MultiModalFieldConfig]:
            fields = _minicpmo_field_config(hf_inputs)
            fields.update(MiniCPMV4_7MultiModalProcessor._get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs))
            return fields

    class MiniCPMO5_5(
        audio_mixin_base,
        MiniCPMV4_7ForConditionalGeneration,
        Qwen3_5_MoeMixtureOfExperts,
    ):
        # The omni processor uses norm_mean/norm_std, which the device path ignores.
        supports_mm_device_do_normalize = False
        packed_modules_mapping = MiniCPMV4_7ForConditionalGeneration.packed_modules_mapping
        hf_to_vllm_mapper = WeightsMapper(
            orig_to_new_prefix={
                "llm.": "language_model.",
                "vpm.vit_merger.": "vit_merger.",
                "resampler.": "merger.",
                "tts.": None,
            }
        )

        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            self.embed_dim = vllm_config.model_config.hf_text_config.hidden_size
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            with self._mark_tower_model(vllm_config, "audio"):
                self.apm = self.init_audio_module(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "apm"))
            self.set_moe_parameters()

        @classmethod
        def get_placeholder_str(cls, modality: str, i: int) -> str | None:
            if modality.startswith("audio"):
                return MiniCPMO5_5ProcessingInfo.audio_pattern
            return MiniCPMV4_7ForConditionalGeneration.get_placeholder_str(modality, i)

        def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
            embeddings: list[torch.Tensor] = []
            for key, value in kwargs.items():
                if value is None:
                    continue
                if key in ("audio_features", "audio_embeds"):
                    audio = self._parse_and_validate_audio_input(**kwargs)
                    assert audio is not None
                    embeddings.extend(self._process_audio_input(audio))
                elif key in ("pixel_values", "image_embeds"):
                    image = self._parse_and_validate_vision_input(**kwargs)
                    assert image is not None
                    embeddings.extend(self._process_vision_input(image, kwargs.get("use_vit_merger")))
                elif key in ("video_pixel_values", "video_embeds"):
                    video = self._parse_and_validate_vision_input(**image_kwargs_from_video(kwargs))
                    assert video is not None
                    embeddings.extend(self._process_vision_input(video, kwargs.get("video_use_vit_merger")))
            return embeddings

        def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
            return MiniCPMV4_7ForConditionalGeneration.load_weights(self, weights)

        def get_mm_mapping(self) -> MultiModelKeys:
            return MultiModelKeys.from_string_field(
                language_model="language_model",
                connector=["vit_merger", "merger", "audio_projection_layer"],
                tower_model=["vpm", "apm"],
            )

    exported = (
        MiniCPMO5_5ImageProcessor,
        MiniCPMO5_5ProcessingInfo,
        MiniCPMO5_5MultiModalProcessor,
        MiniCPMO5_5,
    )
    for cls in exported:
        cls.__module__ = module.__name__
        cls.__qualname__ = cls.__name__
        setattr(module, cls.__name__, cls)

    MULTIMODAL_REGISTRY.register_processor(
        MiniCPMO5_5MultiModalProcessor,
        info=MiniCPMO5_5ProcessingInfo,
        dummy_inputs=MiniCPMODummyInputsBuilder,
    )(MiniCPMO5_5)
    module.__doc__ = "MiniCPM-o 5.5 multimodal understanding with a Qwen3.5 MoE backbone (vllm-omni 0.36.0 compat)."
    setattr(module, "__all__", [cls.__name__ for cls in exported])


class _PostExecPatchLoader(importlib.abc.Loader):
    """Wrap an upstream loader to apply a compatibility patch right after exec."""

    def __init__(self, wrapped: Any, patch_fn: Callable[[ModuleType], None]) -> None:
        self._wrapped = wrapped
        self._patch_fn = patch_fn

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType | None:
        create = getattr(self._wrapped, "create_module", None)
        return create(spec) if callable(create) else None

    def exec_module(self, module: ModuleType) -> None:
        self._wrapped.exec_module(module)
        self._patch_fn(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _MiniCPMO55Loader(importlib.abc.Loader):
    """Synthesize ``vllm.model_executor.models.minicpmo5_5`` on vLLM 0.36.0."""

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType | None:
        return None

    def exec_module(self, module: ModuleType) -> None:
        _populate_minicpmo5_5_module(module)


def _find_spec_via_other_finders(
    skip: Any,
    fullname: str,
    path: Any,
    target: Any,
) -> importlib.machinery.ModuleSpec | None:
    for finder in list(sys.meta_path):
        if finder is skip:
            continue
        find_spec = getattr(finder, "find_spec", None)
        if not callable(find_spec):
            continue
        spec = find_spec(fullname, path, target)
        if spec is not None:
            return spec
    return None


class _MiniCPMO55VllmFinder(importlib.abc.MetaPathFinder):
    """Lazy import hook for MiniCPM-o 5.5 compatibility on vLLM 0.36.0."""

    def __init__(self) -> None:
        self._local = threading.local()

    def find_spec(
        self,
        fullname: str,
        path: Any,
        target: Any = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname not in _WATCHED_MODULES:
            return None
        active: set[str] = getattr(self._local, "active", None) or set()
        if fullname in active:
            return None
        active.add(fullname)
        self._local.active = active
        try:
            real_spec = _find_spec_via_other_finders(self, fullname, path, target)
            if fullname == _MINICPMO55_MODULE:
                if real_spec is not None:
                    return real_spec
                return importlib.machinery.ModuleSpec(fullname, _MiniCPMO55Loader(), origin=__file__)
            if real_spec is not None and real_spec.loader is not None:
                patch_fn = _MODULE_PATCHERS[fullname]
                if not isinstance(real_spec.loader, _PostExecPatchLoader):
                    real_spec.loader = _PostExecPatchLoader(real_spec.loader, patch_fn)
            return real_spec
        finally:
            active.discard(fullname)


def install_minicpmo5_5_vllm_patch() -> bool:
    """Install lazy MiniCPM-o 5.5 compatibility hooks when vLLM lacks ``minicpmo5_5.py``.

    Returns ``True`` when the compat hook is active and ``False`` on no-op
    (e.g. vLLM >= 0.37.0 already ships ``minicpmo5_5.py``).
    """
    if _upstream_has_minicpmo5_5():
        return False

    for module_name, patch_fn in _MODULE_PATCHERS.items():
        loaded = sys.modules.get(module_name)
        if loaded is not None:
            patch_fn(loaded)

    if not any(isinstance(finder, _MiniCPMO55VllmFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _MiniCPMO55VllmFinder())
        _LOGGER.debug("Installed lazy MiniCPM-o 5.5 vLLM 0.36.0 compatibility hook.")
    return True
