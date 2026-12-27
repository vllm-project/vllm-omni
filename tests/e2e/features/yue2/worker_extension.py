# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Observe YuE2 lifecycle contracts inside a real engine worker."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner


class Yue2LifecycleWorkerExtension:
    model_runner: "OmniARModelRunner"

    def start_yue2_probe(self):
        from unittest.mock import patch

        from vllm.compilation.cuda_graph import CUDAGraphWrapper
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context, is_forward_context_available

        from vllm_omni.model_executor.models.yue2.batched_nar import BatchedCachedNAR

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
        self.yue2_cancel_job = None
        previous: dict[str, int] = {}
        histories: dict[str, list[int]] = {}
        postprocess = self.model_runner.postprocess_sampled
        queue = model._synthesis
        velocity = BatchedCachedNAR.velocity

        def check_history(idx_mapping, sampled_tokens, num_sampled, *args, **kwargs):
            # This probe runs non-speculative requests. Observe the
            # final tokens after forced rows have been applied, including EOS.
            rows = model._step_rows
            states = self.model_runner.req_states
            slots = idx_mapping.tolist()
            counts = num_sampled.tolist()
            tokens = sampled_tokens[:, 0].tolist()
            postprocess(idx_mapping, sampled_tokens, num_sampled, *args, **kwargs)
            phases = set()
            for (rid, computed, span), slot, count, token in zip(rows, slots, counts, tokens, strict=True):
                assert states.req_id_to_index[rid] == slot
                state = model._states[rid]
                phases.add(state.constants.phase)
                # Keep the oracle by request ID across preemption and slot reuse.
                # Replayed prompt/output chunks must not append a second draw.
                if rid not in histories:
                    histories[rid] = list(state.prefix_ids)
                expected = histories[rid]
                assert computed + span <= len(expected), (rid, computed, span, len(expected))
                assert count == int(computed + span == len(expected)), (rid, computed, span, count)
                if count:
                    expected.append(token)
                length = int(states.total_len.gpu[slot])
                assert length == len(expected), (rid, length, len(expected))
                assert states.all_token_ids.gpu[slot, :length].tolist() == expected, rid
                if computed < previous.get(rid, 0):
                    self.yue2_probe["preemptions"] += 1
                previous[rid] = computed
                self.yue2_probe["checked_rows"] += 1
            if len(phases) == 2:
                self.yue2_probe["mixed_steps"] += 1

        def observe_velocity(engine, *args, **kwargs):
            result = velocity(engine, *args, **kwargs)
            # The cancellation song runs alone. A contiguous job may yield
            # prefill work first, so pause only after an actual velocity call.
            job = queue.active
            if job is not None and "cancel-synthesis" in job.request_id:
                assert len(queue.members) == 1
                self.yue2_cancel_job = job
                # Stop advance() at its next yield. pump() still handles
                # cancellation and records the real completion event.
                job.MAX_INFLIGHT = 0
                self.yue2_probe["synthesis_started"] = True
            return result

        self.model_runner.postprocess_sampled = check_history
        self.yue2_velocity_patch = patch.object(BatchedCachedNAR, "velocity", observe_velocity)
        self.yue2_velocity_patch.start()
        return True

    def get_yue2_probe(self):
        result = dict(self.yue2_probe)
        job = self.yue2_cancel_job
        if job is not None:
            request_id = job.request_id
            result["cancelled"] = job.cancelled
            if job._released:
                # Undo the probe's pause so it cannot hide work after release.
                job.MAX_INFLIGHT = type(job).MAX_INFLIGHT
                submitted = job.submitted_work
                job.advance()
                assert job.submitted_work == submitted
            model = self.model_runner.get_model()
            queue = model._synthesis
            result["released"] = (
                job._released
                and job.work is None
                and not job.keep
                and job.stream is None
                and queue.active is not job
                and request_id not in queue.nar_tail
                and all(state.request_id != request_id for state in queue.members)
            )
            result["removed"] = (
                result["released"]
                and request_id not in model._states
                and request_id not in queue.ready
                and request_id not in queue.cancelled
                and all(state.request_id != request_id for state in (*queue.waiting, *queue.retrying))
            )
        return result
