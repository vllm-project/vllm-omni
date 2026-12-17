# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
from queue import Queue
from threading import Event, Thread
from urllib.parse import urlsplit

import requests
import torch

CALLBACK_ORIGIN = "VLLM_OMNI_COSMOS3_ACTION_CALLBACK_BASE_URL"


def callback_url(channel: object) -> str:
    if not isinstance(channel, dict) or channel.keys() != {"version", "token"}:
        raise ValueError("Expected only version and token in action_stream")
    if type(channel["version"]) is not int or channel["version"] != 1:
        raise ValueError("Unsupported action_stream version")
    token = channel["token"]
    if not isinstance(token, str) or len(token) != 32 or token.strip("0123456789abcdef"):
        raise ValueError("Invalid action_stream token")
    origin = os.environ.get(CALLBACK_ORIGIN, "")
    url = urlsplit(origin)
    if (
        url.scheme not in {"https", "http"}
        or not url.hostname
        or url.port == 0
        or url.username is not None
        or origin not in {f"{url.scheme}://{url.netloc}", f"{url.scheme}://{url.netloc}/"}
        or not origin.isprintable()
        or " " in origin
    ):
        raise ValueError(f"Set {CALLBACK_ORIGIN} to a trusted HTTP(S) origin")
    return f"{origin.rstrip('/')}/internal/action_events/{token}"


class ActionPublisher:
    """Publish immutable CPU snapshots of consecutive, finalized HAS positions."""

    def __init__(self, channel: object, grid: torch.Tensor):
        self.url = callback_url(channel)
        self.ends = (grid[1:] == 0).sum(dim=1).tolist()
        self.next_index = 0
        self.pending: Queue[dict | None] = Queue(maxsize=17)
        self.cancelled = Event()
        self.failure: Exception | None = None
        self.sender = Thread(target=self._deliver, daemon=True)

    def publish(self, step: int, actions: torch.Tensor) -> None:
        if self.failure is not None:
            raise self.failure
        start, end = self.next_index, self.ends[step]
        if start == end:
            return
        snapshot = actions[0, start:end, :10].detach().float().cpu().tolist()
        if start == 0:
            self.sender.start()
        self.pending.put_nowait(
            dict(
                type="partial",
                action_stream_version=1,
                policy_profile="libero10_native_nonstream_v1",
                step=step + 1,
                total_steps=len(self.ends),
                action_indices=list(range(start, end)),
                actions=snapshot,
            )
        )
        self.next_index = end

    def _deliver(self) -> None:
        try:
            with requests.Session() as session:
                session.trust_env = False
                while (payload := self.pending.get()) is not None and not self.cancelled.is_set():
                    response = session.post(self.url, json=payload, allow_redirects=False, timeout=(0.2, 0.5))
                    if not 200 <= response.status_code < 300:
                        raise RuntimeError(f"Action callback failed: HTTP {response.status_code}")
        except Exception as exc:
            self.failure = exc

    def finish(self) -> None:
        if self.next_index != 16:
            raise RuntimeError("Incomplete HAS action chunk")
        self.pending.put_nowait(None)
        self.sender.join(timeout=1)
        if self.sender.is_alive():
            raise TimeoutError("Timed out draining action callbacks")
        if self.failure is not None:
            raise self.failure

    def close(self) -> None:
        self.cancelled.set()
        if self.sender.is_alive():
            self.pending.put_nowait(None)
