# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-owned Realization state through the official diffusion session lifecycle RPC."""

from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner


class DuoModelRunner(DiffusionModelRunner):
    def _prepare_batch_inputs(self, states, new_request_ids, use_mixfusion=False):
        from vllm_omni.diffusion.data import DiffusionOutput
        from vllm_omni.diffusion.worker.diffusion_model_runner import _dit_any_rank_failed
        from vllm_omni.diffusion.worker.utils import RunnerOutput

        live, aborted = [], []
        for state in states:
            c = state.prepared_layout
            sid, fence = getattr(c, "session_id", None), getattr(c, "fence", None)
            retired = type(fence) is int and sid not in self.pipeline.admitted_sessions
            # Cancellation can retire the executing chunk before the engine
            # dequeues an already-prefetched successor. Agree across TP ranks
            # before skipping preparation, so no stale KV or collectives escape.
            if _dit_any_rank_failed(retired):
                self.state_cache.pop(state.request_id, None)
                aborted.append(
                    RunnerOutput(
                        request_id=state.request_id,
                        step_index=state.step_index,
                        finished=True,
                        result=DiffusionOutput(aborted=True, abort_message="Realization epoch retired"),
                    )
                )
            else:
                live.append(state)
        prepared, batch, errors = super()._prepare_batch_inputs(live, new_request_ids, use_mixfusion)
        return prepared, batch, aborted + errors

    def close_session(self, session_id):
        session = self.pipeline.sessions.get(session_id)
        if session is not None:
            self.pipeline.close_session(session_id, session.fence)
        self.pipeline.admitted_sessions.discard(session_id)

    def reset_session(self, session_id):
        self.close_session(session_id)
        self.pipeline.admitted_sessions.add(session_id)
