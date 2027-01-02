# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Dependency-neutral lookup for canonical and legacy model capabilities."""

from typing import Any

__all__ = [
    "LEGACY_MODEL_ATTRIBUTES",
    "get_model_capability",
]

LEGACY_MODEL_ATTRIBUTES: dict[str, str] = {
    "create_custom_sampler": "mrv2_custom_sampler",
    "create_model_state": "create_mrv2_model_state",
    "decode_preprocess_is_identity": "mrv2_decode_preprocess_is_identity",
    "forward_returns_native_aux": "mrv2_forward_returns_native_aux",
    "forward_returns_tensor": "mrv2_forward_returns_tensor",
    "make_omni_output_from_batch": "make_omni_output_mrv2",
    "postprocess_batch": "postprocess_batch_mrv2",
    "prepare_input_positions": "prepare_positions_mrv2",
    "prepare_prefill_batch": "preprocess_batch_mrv2",
    "preprocess_decode_rows": "preprocess_decode_batch_mrv2",
    "preprocess_prefill_rows": "preprocess_prefill_rows_mrv2",
    "sampling_context": "mrv2_sampling_context",
    "sampling_needs_runtime_info": "mrv2_sampling_needs_runtime_info",
    "supports_full_graph_aux_outputs": "supports_mrv2_full_graph_aux_outputs",
    "supports_prefix_cache_outputs": "supports_mrv2_prefix_cache_outputs",
}
_MISSING = object()


def get_model_capability(model: object, name: str) -> Any:
    """Prefer the canonical attribute at each instance/MRO level, including False or None."""
    legacy = LEGACY_MODEL_ATTRIBUTES.get(name)
    if legacy is None:
        return getattr(model, name, None)

    if not isinstance(model, type):
        try:
            inst_dict = object.__getattribute__(model, "__dict__")
        except AttributeError:
            inst_dict = None
        if inst_dict is not None:
            for attr in (name, legacy):
                if attr in inst_dict:
                    value = getattr(model, attr, _MISSING)
                    if value is not _MISSING:
                        return value

    mro = model.__mro__ if isinstance(model, type) else type(model).__mro__
    for cls in mro:
        cls_dict = cls.__dict__
        for attr in (name, legacy):
            if attr in cls_dict:
                value = getattr(model, attr, _MISSING)
                if value is not _MISSING:
                    return value

    value = getattr(model, name, _MISSING)
    if value is not _MISSING:
        return value
    return getattr(model, legacy, None)
