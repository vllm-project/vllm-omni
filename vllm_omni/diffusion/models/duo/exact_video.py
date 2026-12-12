# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Decode the current five video latents into seventeen frames."""

import torch


class DuoExactVideoDecoder:
    def __init__(self, model):
        if model.causal_decoder:
            raise ValueError("Exact duo_5_17 expects the released noncausal decoder")
        self.model = model
        self._rgb_host = self._rgb_ready = None

    def decode(self, codes):
        model = self.model
        device = next(model.parameters()).device
        z = codes[None].to(device).float()
        z = z * model.latents_std[None, :, None, None, None] + model.latents_mean[None, :, None, None, None]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pixels = model.decode_temporal(z)
            if pixels.shape[2] != 17 or not torch.isfinite(pixels).all():
                raise ValueError("Invalid Duo video decode")
            pixels = model.processor.revert_tensor(pixels.float())
        rgb = (pixels[0].permute(1, 2, 3, 0).clamp(0, 1) * 255).round().to(torch.uint8).contiguous()
        return self._copy_rgb_to_cpu(rgb)

    def _copy_rgb_to_cpu(self, rgb: torch.Tensor) -> torch.Tensor:
        # Keep pageable allocation/staging out of CUDA D2H. The returned clone
        # is packet-owned; a later push may immediately overwrite the staging area.
        if rgb.device.type == "cpu":
            return rgb
        if self._rgb_host is None:
            self._rgb_host = torch.empty(rgb.shape, dtype=rgb.dtype, device="cpu", pin_memory=True)
            self._rgb_ready = torch.Event(device=rgb.device)
        self._rgb_host.copy_(rgb, non_blocking=True)
        self._rgb_ready.record(torch.accelerator.current_stream(rgb.device))
        self._rgb_ready.synchronize()
        return self._rgb_host.clone()
