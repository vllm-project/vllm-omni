# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-scoped causal VAE decode with asynchronous CPU return or a per-chunk sink."""

from collections.abc import Callable

import torch


class CausalDecodeQueue:
    """Keep Wan's causal feature cache ordered on one auxiliary CUDA stream.

    The producer records readiness before clean KV refresh. Only the decoder
    waits on that dependency. Without a sink, decoded chunks are copied to
    pinned CPU memory and returned by finish(); they remain owned and unread
    until the stream has drained, including on errors. With a sink, submit()
    passes each decoded chunk to the sink under the decode stream, so a slow
    sink blocks submit(), and finish() returns an empty list. A queue serves
    one fresh full-video request, not streaming ticks.
    """

    def __init__(
        self,
        decode: Callable[[torch.Tensor], torch.Tensor],
        device: torch.device,
        *,
        stream: torch.cuda.Stream | None = None,
        sink: Callable[[torch.Tensor], None] | None = None,
    ) -> None:
        """Decode latents with ``decode`` on ``stream`` or on a new stream on ``device``.

        A ``sink`` receives each decoded chunk in place of the CPU copy.
        """
        self.decode = decode
        self.stream = stream if stream is not None else torch.cuda.Stream(device=device)
        self.sink = sink
        self.outputs: list[torch.Tensor] = []
        self.closed = False

    def submit(self, latents: torch.Tensor) -> None:
        """Decode ``latents`` on the queue stream, then pass the chunk to the sink or start its CPU copy.

        Raises RuntimeError on a closed queue and passes on errors of ``decode`` and the sink.
        """
        if self.closed:
            raise RuntimeError("Cannot submit to a closed decode queue")
        self.stream.wait_stream(torch.cuda.current_stream(latents.device))
        latents.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            video = self.decode(latents).clamp(-1, 1)
            if self.sink is not None:
                self.sink(video)
                return
            host = torch.empty(video.shape, dtype=video.dtype, device="cpu", pin_memory=True)
            # Hold the destination before copying so an exception cannot free
            # its storage while an already-enqueued transfer is still using it.
            self.outputs.append(host)
            host.copy_(video, non_blocking=True)

    def close(self) -> None:
        if not self.closed:
            self.stream.synchronize()
            self.closed = True

    def finish(self) -> list[torch.Tensor]:
        self.close()
        return self.outputs
