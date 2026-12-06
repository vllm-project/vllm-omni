# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Observe YuE2 lifecycle contracts inside a real engine worker."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_omni.worker_v2.omni_ar_model_runner import OmniARModelRunner


class Yue2LifecycleWorkerExtension:
    model_runner: "OmniARModelRunner"

    def start_yue2_probe(self):
        from unittest.mock import patch

        from vllm.compilation.cuda_graph import CUDAGraphWrapper
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context, is_forward_context_available

        model = self.model_runner.get_model()
        self.yue2_probe = {
            "preemptions": 0,
            "checked_rows": 0,
            "mixed_steps": 0,
            "synthesis_started": False,
            "ar_full_replays": 0,
            "ar_piecewise_replays": 0,
        }
        graph_call = CUDAGraphWrapper.__call__

        def count_ar_replays(wrapper, *args, **kwargs):
            if is_forward_context_available():
                context = get_forward_context()
                mode = context.cudagraph_runtime_mode
                entry = wrapper.concrete_cudagraph_entries.get(context.batch_descriptor)
                if mode == wrapper.runtime_mode and entry is not None and entry.cudagraph is not None:
                    if mode == CUDAGraphMode.FULL:
                        self.yue2_probe["ar_full_replays"] += 1
                    elif mode == CUDAGraphMode.PIECEWISE:
                        self.yue2_probe["ar_piecewise_replays"] += 1
            return graph_call(wrapper, *args, **kwargs)

        # This worker is created for this test and exits with the engine.
        # Count vLLM AR replays, separately from model-owned sampler/NAR graphs.
        self.yue2_graph_patch = patch.object(CUDAGraphWrapper, "__call__", count_ar_replays)
        self.yue2_graph_patch.start()
        # V2 replays FULL graphs through its manager, outside CUDAGraphWrapper.
        manager = self.model_runner.cudagraph_manager
        run_fullgraph = manager.run_fullgraph

        def count_full_replays(*args, **kwargs):
            result = run_fullgraph(*args, **kwargs)
            self.yue2_probe["ar_full_replays"] += 1
            return result

        self.yue2_full_graph_patch = patch.object(manager, "run_fullgraph", count_full_replays)
        self.yue2_full_graph_patch.start()
        self.yue2_cancel_id = None
        previous: dict[str, int] = {}
        prepare = model.prepare_runner_inputs
        sample = model.sample
        queue = model._synthesis
        velocity_step = queue._velocity_step
        cancel_request = queue.cancel_request

        def sample_tokens(logits, sampling_metadata, **kwargs):
            phases = {model._states[rid].constants.phase for rid, _, _ in model._step_rows if rid in model._states}
            if len(phases) == 2:
                self.yue2_probe["mixed_steps"] += 1
            self.yue2_probe["checked_rows"] += len(model._step_rows)
            return sample(logits, sampling_metadata, **kwargs)

        def prepare_inputs(**kwargs):
            for rid, computed in zip(kwargs["req_ids"], kwargs["num_computed_tokens"], strict=True):
                if int(computed) < previous.get(rid, 0):
                    self.yue2_probe["preemptions"] += 1
                previous[rid] = int(computed)
            return prepare(**kwargs)

        def step(rows):
            active = [slot for slot in rows if slot.state.request_id != self.yue2_cancel_id]
            if not active:
                return
            velocity_step(active)
            for slot in active:
                if "cancel-synthesis" in slot.state.request_id:
                    self.yue2_cancel_id = slot.state.request_id
                    self.yue2_probe["synthesis_started"] = True

        def cancel(request_id):
            result = cancel_request(request_id)
            if request_id == self.yue2_cancel_id:
                self.yue2_probe["cancelled"] = True
            return result

        model.prepare_runner_inputs = prepare_inputs
        model.sample = sample_tokens
        queue._velocity_step = step
        queue.cancel_request = cancel
        return True

    def get_yue2_probe(self):
        result = dict(self.yue2_probe)
        request_id = self.yue2_cancel_id
        if request_id is not None:
            model = self.model_runner.get_model()
            queue = model._synthesis
            result["released"] = request_id not in queue.nar_tail and not any(
                rid == request_id for _, _, rid in queue.releasing
            )
            result["removed"] = (
                result["released"]
                and request_id not in model._states
                and not any(slot is not None and slot.state.request_id == request_id for slot in queue.slots)
            )
        return result
