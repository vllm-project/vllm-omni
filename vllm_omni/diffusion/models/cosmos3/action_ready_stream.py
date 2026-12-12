# SPDX-License-Identifier: Apache-2.0 AND OpenMDW-1.1
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Publish completed action positions without changing the model's denoising state."""

import os
from queue import Queue
from threading import Event, Thread
from urllib.parse import urlsplit

import requests
import torch

POLICY_PROFILE = "libero10_native_nonstream_v1"
BASELINE_PROFILE = "libero10_native_constant_v1"


CALLBACK_BASE_URL_ENV = "VLLM_OMNI_COSMOS3_ACTION_CALLBACK_BASE_URL"


def validate_action_stream(stream: object) -> str:
    """Public metadata may select a channel, never an HTTP destination."""
    if (
        not isinstance(stream, dict)
        or set(stream) != {"version", "token"}
        or type(stream["version"]) is not int
        or stream["version"] != 1
    ):
        raise ValueError("Unsupported Cosmos3 action stream protocol; expected version and token only")
    token = stream["token"]
    if not isinstance(token, str) or len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
        raise ValueError("Invalid Cosmos3 action stream token")
    return token


def action_callback_url(token: str) -> str:
    """Use only the administrator-configured worker origin for callbacks."""
    validate_action_stream({"version": 1, "token": token})
    base = os.environ.get(CALLBACK_BASE_URL_ENV, "")
    url = urlsplit(base)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
        or "?" in base
        or "#" in base
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in base)
    ):
        raise ValueError(f"Streaming requires a trusted HTTP(S) origin in {CALLBACK_BASE_URL_ENV}")

    if url.port == 0:
        raise ValueError("Invalid policy action callback port")
    return f"{url.scheme}://{url.netloc}/internal/action_events/{token}"


class ActionReadyPublisher:
    """Publish actions after the Euler update that completes their local schedule."""

    def __init__(self, token: str, total_steps: int) -> None:
        self.callback_url = action_callback_url(token)
        self.total_steps = total_steps
        self.seen = torch.zeros(16, dtype=torch.bool)
        self._queued = torch.zeros_like(self.seen)
        self._events: Queue[dict | None] = Queue(maxsize=17)
        self._cancel = Event()
        self._error: Exception | None = None
        self._sender = Thread(target=self._send, daemon=True)
        self.session = requests.Session()
        self.session.trust_env = False

    def _send(self) -> None:
        try:
            while (event := self._events.get()) is not None:
                if self._cancel.is_set():
                    return
                response = self.session.post(self.callback_url, json=event, timeout=(0.2, 0.5), allow_redirects=False)
                response.raise_for_status()
                if not 200 <= response.status_code < 300:
                    raise RuntimeError(f"Policy callback returned HTTP {response.status_code}; redirects are disabled")
                self.seen[event["action_indices"]] = True
                if self.seen.all():
                    return
        except Exception as exc:
            self._error = exc
        finally:
            self.session.close()

    def after_step(self, step: int, actions: torch.Tensor, ready: torch.Tensor) -> None:
        if self._error is not None:
            raise self._error
        if actions.ndim != 3 or actions.shape[0] != 1 or actions.shape[1] != 16 or actions.shape[2] < 10:
            raise ValueError("Streaming requires [1,16,D>=10] native action latents")
        newly_ready = ready.detach().to(device="cpu") & ~self._queued
        indices = torch.nonzero(newly_ready, as_tuple=False).flatten()
        if indices.numel() == 0:
            return
        values = actions[0].index_select(0, indices.to(actions.device))[:, :10].detach().float().cpu()
        if self._sender.ident is None:
            self._sender.start()
        self._events.put_nowait(
            {
                "type": "partial",
                "step": step + 1,
                "total_steps": self.total_steps,
                "action_indices": indices.tolist(),
                "actions": values.tolist(),
                "policy_profile": POLICY_PROFILE,
                "action_stream_version": 1,
            }
        )
        self._queued |= newly_ready

    def verify_complete(self) -> None:
        """A successful full-chunk stream must finalize every position in-loop."""
        if not self._queued.all():
            raise RuntimeError("HAS denoising did not finalize every action")
        self._sender.join(timeout=1.0)
        if self._sender.is_alive():
            raise TimeoutError("Timed out draining Cosmos3 action callbacks")
        if self._error is not None:
            raise self._error
        if not self.seen.all():
            raise RuntimeError("HAS denoising did not publish every completed action")

    def close(self) -> None:
        if self._sender.ident is None:
            self.session.close()
        elif self._sender.is_alive():
            self._cancel.set()
            self._events.put_nowait(None)
