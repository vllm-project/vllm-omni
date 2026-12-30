# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-owned Realization state through the official diffusion session lifecycle RPC."""

from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner


class DuoModelRunner(DiffusionModelRunner):
    def _prepare_batch_inputs(self, states, new_request_ids, use_mixfusion=False):
        from vllm_omni.diffusion.data import DiffusionOutput
        from vllm_omni.diffusion.worker.diffusion_model_runner import _dit_any_rank_failed
        from vllm_omni.diffusion.worker.utils import RunnerOutput

        live, aborted, retired_ids = [], [], []
        for s in states:
            c = s.prepared_layout
            if _dit_any_rank_failed(
                type(getattr(c, "fence", None)) is int
                and getattr(c, "session_id", None) not in self.pipeline.admitted_sessions
            ):
                retired_ids.append(s.request_id)
                aborted.append(
                    RunnerOutput(
                        request_id=s.request_id,
                        step_index=s.step_index,
                        finished=True,
                        result=DiffusionOutput(aborted=True, abort_message="Realization epoch retired"),
                    )
                )
            else:
                live.append(s)
        if retired_ids:
            self.release_step_requests(retired_ids)
        prepared, batch, errors = super()._prepare_batch_inputs(live, new_request_ids, use_mixfusion)
        return prepared, batch, aborted + errors

    def close_session(self, session_id: str) -> None:
        if (session := self.pipeline.sessions.get(session_id)) is not None:
            self.pipeline.close_session(session_id, session.fence)
        self.pipeline.admitted_sessions.discard(session_id)

    def reset_session(self, session_id: str) -> None:
        self.close_session(session_id)
        self.pipeline.admitted_sessions.add(session_id)
