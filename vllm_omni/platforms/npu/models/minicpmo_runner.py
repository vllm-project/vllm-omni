# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 4.5 autoregressive runner on Ascend MRv2."""

from __future__ import annotations

import importlib
import os
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_omni.model_executor.models.minicpmo_4_5.config import (
    MINICPMO_NATIVE_ROPE_CONTEXT,
    resolve_prefill_graph_startup,
)
from vllm_omni.model_executor.models.minicpmo_4_5.talker_kstep_contract import (
    MINICPMO_TALKER_FRAMES_MAX,
    talker_kstep_frames,
)
from vllm_omni.platforms.npu import is_a5
from vllm_omni.platforms.npu.minicpmo_shared_kv import install_minicpmo_shared_kv
from vllm_omni.platforms.npu.models.minicpmo_talker_context import is_minicpmo_talker
from vllm_omni.platforms.npu.worker.npu_omni_model_runner import NPUOmniARModelRunner
from vllm_omni.worker.warmup import is_warmup_request

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch

logger = init_logger(__name__)

_RETIRED_PREFILL_DECODE_OPTIONS = {
    "minicpmo_long_prefill_eager",
    "minicpmo_talker_short_prefill_eager",
    "minicpmo_talker_hybrid_context",
    "minicpmo_talker_compact_decode",
    "minicpmo_talker_fused_decode",
}


def _supports_talker_fused_frame(config: VllmConfig) -> bool:
    """Return True when the Talker can capture TND attention with ``pse_shift``."""
    # Ascend 950 FIA rejects pse_shift with the TND layout (EZ0037); keep per-frame replay there.
    return is_minicpmo_talker(config) and not is_a5()


def _minicpmo_mixed_long_prefill(config: VllmConfig, batch: AscendInputBatch) -> bool:
    model = config.model_config
    if (
        model.model_stage != "llm"
        or "MiniCPMO45OmniForConditionalGeneration" not in (model.architectures or ())
        or not batch.has_prefill
        or batch.is_dummy
    ):
        return False
    prefill = batch.is_prefilling_np
    long_prefill = (batch.prefill_len_np > config.scheduler_config.max_num_batched_tokens) & prefill
    return bool(long_prefill.any() and (~prefill).any())


def _optional_import(module_name: str):
    """Import ``module_name``, returning None only when that module is absent.

    A failure raised while the found module executes its own imports is a real
    problem in the installed package, so it propagates instead of being
    mistaken for a revision that simply does not ship the module.
    """
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name or (exc.name is not None and module_name.startswith(f"{exc.name}.")):
            return None
        raise


def _install_talker_static_kernel_blacklist() -> None:
    from vllm_ascend.compilation import compiler_interface

    prefix = "MiniCPM-o Talker static kernel keeps ScatterPaKvCache on the default path"
    set_blacklist = getattr(compiler_interface, "_set_static_kernel_blacklist", None)
    if callable(set_blacklist):
        if getattr(set_blacklist, "_minicpmo_talker_blacklist", False) is True:
            return

        def set_talker_blacklist(blacklist):
            if "ScatterPaKvCache" not in blacklist:
                blacklist = [*blacklist, "ScatterPaKvCache"]
            set_blacklist(blacklist)

        setattr(set_talker_blacklist, "_minicpmo_talker_blacklist", True)
        compiler_interface._set_static_kernel_blacklist = set_talker_blacklist
        logger.info(prefix)
        return

    # Current vllm_ascend drops the setter. The runtime expands
    # STATIC_KERNEL_BLACKLIST on every initialize_static_kernel_runtime call, so
    # extending that tuple reaches the same decision point.
    static_kernel = _optional_import("vllm_ascend.compilation.static_kernel")
    blacklist = getattr(static_kernel, "STATIC_KERNEL_BLACKLIST", None)
    if not isinstance(blacklist, tuple):
        logger.warning_once(
            "MiniCPM-o Talker cannot exclude ScatterPaKvCache: vLLM-Ascend provides neither "
            "compiler_interface._set_static_kernel_blacklist nor a supported static_kernel.STATIC_KERNEL_BLACKLIST "
            "tuple. Using stock kernels."
        )
        return
    if "ScatterPaKvCache" in blacklist:
        return
    static_kernel.STATIC_KERNEL_BLACKLIST = (*blacklist, "ScatterPaKvCache")
    logger.info(prefix)


class MiniCPMONPUARModelRunner(NPUOmniARModelRunner):
    """Ascend Thinker and Talker execution policy."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        cfg = kwargs.get("vllm_config") or (args[0] if args else None)
        if cfg is not None:
            install_minicpmo_shared_kv(cfg)
        architectures = getattr(getattr(cfg, "model_config", None), "architectures", None) or []
        if cfg is not None and is_minicpmo_talker(cfg):
            _install_talker_static_kernel_blacklist()
        if (
            any("MiniCPMO45" in str(a) for a in architectures)
            and os.environ.get("VLLM_OMNI_STATIC_SHAPE_V2", "1") == "1"
        ):
            try:
                from vllm_omni.platforms.npu.attention import static_shape_decode

                static_shape_decode.install_into_ascend_backend()
                logger.info_once(
                    "[minicpmo] v2 static-shape decode backend installed (arch=%s)",
                    tuple(architectures),
                )
            except Exception:
                logger.exception("[minicpmo] v2 static-shape install failed; stock backend kept")
        super().__init__(*args, **kwargs)
        retired = _RETIRED_PREFILL_DECODE_OPTIONS.intersection(self.vllm_config.additional_config or {})
        if retired:
            logger.warning_once(
                "Ignoring retired MiniCPM-o Ascend options %s; the runner selects these paths at runtime.",
                ", ".join(sorted(retired)),
            )
        self._minicpmo_native_rope_reqs: set[str] = set()
        self._minicpmo_rope_offsets_dirty = False
        self._visual_a16_prefill = (
            self.model_config.model_stage == "llm"
            and (self.vllm_config.additional_config or {}).get("minicpmo_visual_a16_prefill") is True
        )
        self._visual_a16_reqs: set[str] = set()

    def _minicpmo_rope_model(self):
        thinker = getattr(self.model, "thinker", None)
        return thinker if getattr(thinker, "rope_row_offsets", None) is not None else None

    def _thinker_can_replay_prefill_rope(self, request_id: str) -> bool:
        if request_id in self._minicpmo_native_rope_reqs:
            return True
        thinker = getattr(self.model, "thinker", None)
        if thinker is None or thinker.rope_row_offsets is not None:
            return False
        if self.model_config.session_mode == "turn":
            return True
        config = thinker.llm.config
        rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        return rope.get("rope_type", rope.get("type", "default")) == "default"

    def add_requests(self, scheduler_output):
        if self._visual_a16_prefill:
            for data in scheduler_output.scheduled_new_reqs:
                if not getattr(data, "resumable", False) and any(
                    feature.modality in {"image", "video"} for feature in (data.mm_features or ())
                ):
                    self._visual_a16_reqs.add(data.req_id)
        if self._minicpmo_rope_model() is not None:
            for data in scheduler_output.scheduled_new_reqs:
                params = data.sampling_params
                prompt = data.prompt_token_ids
                if (
                    not getattr(data, "resumable", False)
                    and params is not None
                    and params.max_tokens is not None
                    and prompt is not None
                    and len(prompt) + params.max_tokens <= MINICPMO_NATIVE_ROPE_CONTEXT
                ):
                    self._minicpmo_native_rope_reqs.add(data.req_id)
        super().add_requests(scheduler_output)

    def finish_requests(self, scheduler_output):
        self._minicpmo_native_rope_reqs.difference_update(scheduler_output.finished_req_ids)
        self._visual_a16_reqs.difference_update(scheduler_output.finished_req_ids)
        super().finish_requests(scheduler_output)

    def _prepare_minicpmo_rope(self, batch):
        model = self._minicpmo_rope_model()
        if model is None:
            return
        offsets = model.rope_row_offsets
        long_rows = [rid not in self._minicpmo_native_rope_reqs for rid in batch.req_ids]
        if not any(long_rows):
            if self._minicpmo_rope_offsets_dirty:
                offsets.zero_()
                self._minicpmo_rope_offsets_dirty = False
            return
        values = np.zeros(batch.num_tokens_after_padding, dtype=np.int64)
        starts = batch.query_start_loc_np
        for i, is_long in enumerate(long_rows):
            if is_long:
                values[starts[i] : starts[i + 1]] = model.rope_long_offset
        async_tensor_h2d(values, out=offsets[: len(values)])
        self._minicpmo_rope_offsets_dirty = True

    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
        batch = super().prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras)
        self._prepare_minicpmo_rope(batch)
        return batch

    def _kstep_active(self) -> bool:
        """Talker K-step block armed, per the shared contract."""
        cfg = getattr(self, "vllm_config", None)
        stage = getattr(getattr(cfg, "model_config", None), "model_stage", None)
        return talker_kstep_frames(stage, getattr(cfg, "speculative_config", None)) > 0

    def _dummy_sampler_run(self, hidden_states: Any) -> None:
        # The upstream warmup asks for 20 logprobs; K-step control rows contain two logits.
        if self._kstep_active():
            return
        return super()._dummy_sampler_run(hidden_states)

    def _dummy_run(self, num_tokens: int, *args: Any, **kwargs: Any):
        was_profile = getattr(self, "_omni_kstep_dummy_profile", False)
        self._omni_kstep_dummy_profile = bool(kwargs.get("is_profile", False))
        try:
            return super()._dummy_run(num_tokens, *args, **kwargs)
        finally:
            self._omni_kstep_dummy_profile = was_profile

    def capture_model(self, *, profile_only: bool = False) -> int:
        from vllm_omni.platforms.npu.worker.prefill_graph import THINKER_PREFILL_LENGTHS

        max_length = THINKER_PREFILL_LENGTHS[-1]
        config = self.vllm_config
        startup = resolve_prefill_graph_startup(config.additional_config or {}, self.model_config.model_stage)
        result = super().capture_model(profile_only=profile_only)
        if (
            not startup
            or profile_only
            or self.model_config.model_stage != "llm"
            or self.model_config.session_mode != "turn"
            or self.model_config.enforce_eager
            or not config.cache_config.enable_prefix_caching
            or self.lora_config is not None
            or config.parallel_config.world_size != 1
            or config.parallel_config.data_parallel_size != 1
            or config.speculative_config is None
            or config.speculative_config.method != "ngram"
            or config.speculative_config.num_speculative_tokens != 15
            or self.max_num_tokens < max_length
            or self._visual_a16_prefill
            or self._minicpmo_rope_model() is not None
            or getattr(self, "_exact_prefill_graphs", None) is not None
        ):
            return result

        import torch

        with torch.inference_mode():
            torch.npu.synchronize()
            start = time.perf_counter()
            free = torch.npu.mem_get_info()[0]
            self._capture_thinker_prefills = True
            try:
                self._dummy_run(max_length, skip_eplb=True)
            finally:
                self._capture_thinker_prefills = False
            torch.npu.synchronize()
            delta = free - torch.npu.mem_get_info()[0]
            logger.info(
                "Thinker prefill: %d shapes qualified in %.3f s, free memory delta %.1f MiB",
                len(getattr(self, "_exact_prefill_passed", ())),
                time.perf_counter() - start,
                delta / 2**20,
            )
        return result + max(delta, 0)

    def _call_model(self, model_inputs, *, input_batch, batch_desc):
        if getattr(self, "_capture_thinker_prefills", False) and input_batch.is_dummy:
            from vllm_omni.platforms.npu.worker.prefill_graph import capture_thinker_prefills

            self._capture_thinker_prefills = False
            capture_thinker_prefills(self)
        if (
            self._visual_a16_prefill
            and input_batch.has_prefill
            and not input_batch.is_dummy
            and input_batch.req_ids
            and all(req_id in self._visual_a16_reqs for req_id in input_batch.req_ids)
        ):
            from vllm_omni.platforms.npu.models import minicpmo_visual_precision

            context = get_forward_context()
            previous = context.skip_compiled
            context.skip_compiled = True
            minicpmo_visual_precision.visual_prefill_active = True
            logger.info_once("MiniCPM-o uses W8A16 for all-visual prefill")
            try:
                return super()._call_model(model_inputs, input_batch=input_batch, batch_desc=batch_desc)
            finally:
                minicpmo_visual_precision.visual_prefill_active = False
                context.skip_compiled = previous
        if (
            self.model_config.model_stage == "llm"
            and not self.model_config.enforce_eager
            and input_batch.has_prefill
            and input_batch.num_reqs == 1
            and self._thinker_can_replay_prefill_rope(input_batch.req_ids[0])
        ):
            from vllm_omni.platforms.npu.worker.prefill_graph import run_prefill

            output = run_prefill(
                self,
                model_inputs,
                input_batch,
                batch_desc,
                thinker=True,
            )
            if output is not None:
                return output
        if self._kstep_active():
            if input_batch.has_prefill:
                output = self._call_talker_prefill(model_inputs, input_batch, batch_desc)
                if output is not None:
                    return output
            kstep_output = self._run_kstep_frames(model_inputs, input_batch)
            if kstep_output is not None:
                return kstep_output
        if _minicpmo_mixed_long_prefill(self.vllm_config, input_batch):
            # Pure prefill stays compiled. The mixed shape can change the point
            # at which a near-limit request emits its stop token.
            logger.info_once("MiniCPM-o Thinker uses eager execution for mixed long prefill")
            context = get_forward_context()
            previous = context.skip_compiled
            context.skip_compiled = True
            try:
                return super()._call_model(model_inputs, input_batch=input_batch, batch_desc=batch_desc)
            finally:
                context.skip_compiled = previous
        return super()._call_model(model_inputs, input_batch=input_batch, batch_desc=batch_desc)

    def _call_talker_prefill(self, model_inputs, input_batch, batch_desc):
        short_turn = False
        if (
            is_minicpmo_talker(self.vllm_config)
            and not input_batch.is_dummy
            and input_batch.num_reqs == 1
            and input_batch.num_tokens >= 2
        ):
            infos = model_inputs.get("model_intermediate_buffer")
            if infos and len(infos) == 1 and isinstance(infos[0], dict):
                duplex = infos[0].get("duplex")
                short_turn = not infos[0].get("native_duplex") and not (
                    isinstance(duplex, dict) and duplex.get("data_plane") is True
                )
        use_eager = short_turn and input_batch.num_tokens <= 32
        if use_eager:
            logger.info_once("MiniCPM-o Talker uses eager prefill for short single-request turns")
        context = get_forward_context() if use_eager else None
        if context is not None:
            # Avoid blocking the Talker worker on first-use static kernel
            # compilation. Prefill graphs qualify against eager.
            previous = context.skip_compiled
            context.skip_compiled = True
        try:
            if short_turn and not self.model_config.enforce_eager:
                from vllm_omni.platforms.npu.worker.prefill_graph import run_prefill

                output = run_prefill(
                    self,
                    model_inputs,
                    input_batch,
                    batch_desc,
                )
                if output is not None:
                    self._kstep_ran_last = False
                    return output
            if use_eager:
                self._kstep_ran_last = False
                return super()._call_model(model_inputs, input_batch=input_batch, batch_desc=batch_desc)
            return None
        finally:
            if context is not None:
                context.skip_compiled = previous

    def _full_graph_step_output(self, batch_desc, *, model_inputs, input_batch):
        """Drive the K-step frame loop on top of FULL graph replays."""
        if not self._kstep_active() or getattr(self, "cudagraph_manager", None) is None:
            return None

        from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
        from vllm_ascend.compilation.updatable_graph import UpdatableGraph

        # FULL replay skips Talker.forward, including its per-request cleanup.
        talker = getattr(self.model, "talker", self.model)
        if talker is not None and getattr(talker, "_deferred_cleanup_ids", None):
            talker._flush_deferred_cleanup()

        manager = self.cudagraph_manager
        graph = manager.graphs.get(batch_desc)
        static_replay = (
            isinstance(graph, UpdatableGraph)
            and not graph.tasks
            and not graph.provider_sizes
            and getattr(self.model_state, "device_metadata", None) is None
            and not callable(getattr(self.model_state, "prepare_engram", None))
        )
        if static_replay:
            logger.info_once("MiniCPM-o MRv2 Talker static graph replays without an update stream")

        def run_model():
            # Preserve vLLM's offload barrier and output buffer handling. A
            # static graph has no attention parameters for Ascend to refresh.
            replayed = (
                ModelCudaGraphManager.run_fullgraph(manager, batch_desc)
                if static_replay
                else manager.run_fullgraph(batch_desc)
            )
            if self.use_aux_hidden_state_outputs:
                replayed, _draft_aux = replayed
            hidden, _aux = self._split_fullgraph_output(replayed)
            return hidden

        if static_replay and _supports_talker_fused_frame(self.vllm_config):
            if input_batch.num_reqs == 1:
                from vllm_omni.platforms.npu.models.minicpmo_talker_fused_decode import run_fused_step

                return run_fused_step(self, batch_desc, model_inputs, input_batch, run_model)
            options = self.vllm_config.additional_config or {}
            fused_max_rows = 16 if options.get("fused_batch_buckets") else 8
            if HAS_TRITON and 2 <= input_batch.num_reqs <= fused_max_rows and options.get("fused_batch_decode") is True:
                from vllm_omni.platforms.npu.models.minicpmo_talker_fused_batch import run_fused_batch_step

                return run_fused_batch_step(self, batch_desc, model_inputs, input_batch, run_model)
        return self._run_kstep_frames(model_inputs, input_batch, run_model=run_model)

    def _run_kstep_frames(self, model_inputs, input_batch, run_model=None):
        """Replay one codec frame for each booked query position.

        Each replay feeds the prior sampled codec into the persistent input
        row. The causal mask isolates later rows, while replay rewrites the
        booked KV slots. run_model may be eager or a graph replay."""
        from vllm_omni.model_executor.models.output_templates import OmniOutput
        from vllm_omni.worker import talker_multiframe as multiframe

        cfg = getattr(self, "vllm_config", None)
        stage = getattr(getattr(cfg, "model_config", None), "model_stage", None)
        frames = talker_kstep_frames(stage, getattr(cfg, "speculative_config", None))
        if frames <= 1 or getattr(self, "model_state", None) is None:
            return None
        spans = self.model_state._request_token_spans(input_batch)
        infos = model_inputs.get("model_intermediate_buffer") or []
        widths = [int(e) - int(s) for s, e in spans]
        uniform = bool(widths) and len(set(widths)) == 1
        width = widths[0] if uniform else 0
        prefill = bool(getattr(input_batch, "has_prefill", False))
        if prefill:
            self._kstep_decline_logs = getattr(self, "_kstep_decline_logs", 0) + 1
            if self._kstep_decline_logs <= 5:
                logger.warning(
                    "[kstep] frame loop declined (prefill step): infos=%d spans=%d width=%d",
                    len(infos),
                    len(spans),
                    width,
                )
            self._kstep_ran_last = False
            return None
        if not uniform or len(infos) != len(spans):
            # RC0 warms speculative and single-token rows together. Only
            # synthetic batches can safely run a plain forward on uneven spans.
            req_ids = getattr(input_batch, "req_ids", ())
            warmup = (
                bool(req_ids)
                and len(req_ids) == len(spans) == len(infos)
                and all(is_warmup_request(rid) for rid in req_ids)
            )
            if not uniform and (getattr(self, "_omni_kstep_dummy_profile", False) or warmup):
                self._kstep_ran_last = False
                return None
            # Plain forward would sample one frame per span and desync codec and scheduler rows.
            raise RuntimeError(
                "[kstep] multi-token decode step cannot run through the frame "
                f"loop: uniform={uniform} infos={len(infos)} spans={len(spans)} width={width}"
            )
        if width < 2 or width > MINICPMO_TALKER_FRAMES_MAX:
            self._kstep_decline_logs = getattr(self, "_kstep_decline_logs", 0) + 1
            if self._kstep_decline_logs <= 5:
                logger.warning(
                    "[kstep] frame loop declined (width outside K window): width=%d max=%d",
                    width,
                    MINICPMO_TALKER_FRAMES_MAX,
                )
            self._kstep_ran_last = False
            return None
        using_full_graph = run_model is not None
        if run_model is None:

            def run_model():
                out = self.model(**model_inputs)
                if isinstance(out, OmniOutput):
                    return out.text_hidden_states
                if isinstance(out, (list, tuple)):
                    return out[0]
                return out

        # make_omni_output reads its per-request info from the extra kwargs;
        # forwarding the whole forward-input dict duplicates that key.
        model_kwargs = {
            "runtime_additional_information": infos,
            "intermediate_tensors": model_inputs.get("intermediate_tensors"),
        }
        model_kwargs_extra = {
            "request_token_spans": spans,
            "model_intermediate_buffer": infos,
            "request_sampling_params": [
                info.get("sampling_params") if isinstance(info, dict) else None for info in infos
            ],
        }
        # The frame loop uses hooks on the inner Talker.
        codec_model = getattr(self.model, "talker", self.model)
        frame_forward = None
        if using_full_graph and _supports_talker_fused_frame(self.vllm_config):
            from vllm_omni.platforms.npu.models.minicpmo_talker_batched_decode import prepare

            frame_forward = prepare(self, codec_model, model_inputs, input_batch, width)
        out = multiframe.run(
            model=codec_model,
            run_model=run_model,
            after_forward=lambda: None,
            inputs_embeds=model_inputs.get("inputs_embeds"),
            input_ids=model_inputs.get("input_ids"),
            frames=width,
            model_kwargs=model_kwargs,
            model_kwargs_extra=model_kwargs_extra,
            narrow=None,
            frame_forward=frame_forward,
            skip_terminal_tail=is_minicpmo_talker(cfg),
        )
        self._kstep_ran_last = True
        return out

    def _propose_draft_tokens(self, input_batch, draft, num_sampled, num_rejected, mm_inputs):
        if self._scheduler_ngram or not getattr(self, "_kstep_ran_last", False):
            return super()._propose_draft_tokens(input_batch, draft, num_sampled, num_rejected, mm_inputs)
        n = int(draft.num_spec_tokens or 0)
        if n > 0:
            # CONTINUE tokens reserve the next step's extra codec rows.
            self.req_states.draft_tokens[input_batch.idx_mapping, :n] = 0
        self.draft_tokens_handler.set_draft_tokens(
            input_batch,
            self.req_states.draft_tokens[input_batch.idx_mapping, :n],
        )
