# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Deterministic CPU backend for lifecycle and memory tests."""

from vllm_omni.diffusion.vae_tile_admission import SignatureCost
from vllm_omni.diffusion.vae_tile_runner import EagerTileBackend, packed_signature


class ControlledBackend(EagerTileBackend):
    def __init__(self, *, cost=None, on_measure=None):
        super().__init__("cpu")
        self.cost = cost or (lambda x: SignatureCost(100 * len(x), 0))
        self.on_measure = on_measure
        self.measure_calls = 0
        self.events = []
        self.releases = []
        self.graphs = {}

    def measure(self, example, execute, authorization):
        authorization.require_active()
        self.measure_calls += 1
        if self.on_measure:
            self.on_measure(authorization)
        return self.cost(example)

    def synchronize(self):
        self.events.append("sync")

    def release(self, reason):
        self.events.append("release:" + reason)
        self.graphs.clear()
        self.releases.append(reason)

    def capture(self, example, execute, authorization):
        authorization.require_active()
        self.graphs[packed_signature(example)] = execute
        return 0

    def replay(self, tensor):
        return self.graphs[packed_signature(tensor)](tensor)
