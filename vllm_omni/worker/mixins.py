# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ParallelConfig

logger = init_logger(__name__)


class OmniWorkerMixin:
    """Shared Omni plugin and native KV connector setup for workers."""

    model_runner: Any
    parallel_config: ParallelConfig
    rank: int

    def get_stage_post_warmup_memory_stats(self) -> dict[str, int] | None:
        super_probe = getattr(super(), "get_stage_post_warmup_memory_stats", None)
        if callable(super_probe):
            return super_probe()
        if self.rank != 0:
            return None
        model = self.model_runner.get_model()
        get_stats = getattr(model, "get_stage_post_warmup_memory_stats", None)
        if get_stats is None:
            return None

        stats = get_stats()
        if stats is None:
            return None

        return {
            "allocated_bytes": stats.allocated_bytes,
            "reserved_bytes": stats.reserved_bytes,
        }

    def reset_weights(self) -> None:
        invalidate = getattr(self.model_runner.get_model(), "invalidate_weight_caches", None)
        if callable(invalidate):
            invalidate()
        super().reset_weights()  # type: ignore[misc]

    def prepare_first_frame_weight_change(self, has_active_requests: bool) -> bool:
        """Switch future requests to the downstream codec before either copy changes."""
        model = self.model_runner.get_model()
        decoder = getattr(model, "first_frame_decoder", None)
        if decoder is not None:
            # Each API frontend can only attest to its own outstanding requests.
            if self.parallel_config._api_process_count > 1:
                raise RuntimeError(
                    "Cannot change Talker or Code2Wav weights with multiple API frontends "
                    "while first-frame delivery is active"
                )
            if has_active_requests:
                raise RuntimeError("Drain active requests before changing first-frame decoder weights")
            self.model_runner.model_state.close_first_audio_sender()
            decoder.release()
            # An in-flight weight update can carry a kernel-format snapshot
            # taken before preflight retired this copy of the codec.
            model.retired_weight_names = {f"first_frame_decoder.{name}" for name, _ in decoder.named_parameters()}
            model.first_frame_decoder = None
            logger.warning(
                "Disabled Talker first-frame delivery for a weight change; the Code2Wav stage renders "
                "all audio until the stage restarts."
            )
        return True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        from vllm_omni.plugins import load_omni_general_plugins

        load_omni_general_plugins()

    def initialize_from_config(self, kv_cache_config) -> None:
        # The concrete GPU/NPU/XPU worker supplies this method through the MRO.
        super().initialize_from_config(kv_cache_config)  # type: ignore[misc]
        from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group

        if has_kv_transfer_group():
            from vllm_omni.diffusion.diffusion_kv.kv_connector import install_mooncake_cfg_fanout

            install_mooncake_cfg_fanout(get_kv_transfer_group())


def maybe_unpad_input_ids(model, input_ids, num_tokens_unpadded):
    """Trim cudagraph-bucket padding for models that split a flat ``input_ids``
    by per-request ``seq_token_counts``. See #6712."""
    if input_ids is not None and getattr(model, "requires_exact_input_shape", False):
        return input_ids[:num_tokens_unpadded]
    return input_ids
