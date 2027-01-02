# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Select a homogeneous batch before the native scheduler assigns KV blocks."""

from vllm_omni.core.sched.omni_ar_scheduler import OmniARAsyncScheduler


def _abc(request):
    return (request.sampling_params.extra_args or {}).get("groova_phase") == "abc"


class GroovaMusicScheduler(OmniARAsyncScheduler):
    _prefer_abc = True

    def schedule(self, throttle_prefills=False):
        self._drop_aborted_queued_requests()
        queues = (self.waiting, self.kv_holding_waiting, self.async_kv_waiting)
        available = {_abc(req) for req in self.running}
        if len(self.running) < self.max_num_active_reqs:
            available.update(_abc(req) for q in queues for req in q)
        abc = self._prefer_abc if self._prefer_abc in available else not self._prefer_abc
        paused = [req for req in self.running if _abc(req) != abc]
        hidden = [(q, [r for r in q if _abc(r) != abc]) for q in queues]
        limit = self.max_num_active_reqs
        # Parked requests retain their slots, KV pages and async token reservations.
        try:
            self.running[:] = [req for req in self.running if _abc(req) == abc]
            self.max_num_active_reqs = limit - len(paused)
            for queue, rows in hidden:
                queue.remove_requests(rows)
            result = super().schedule(throttle_prefills)
        finally:
            self.running.extend(paused)
            self.max_num_active_reqs = limit
            for queue, rows in hidden:
                for req in reversed(rows):
                    queue.prepend_request(req)
        self._prefer_abc = not abc
        return result
