# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace

from vllm_omni.diffusion.interaction.proxy import ProxyStreamSpec


def invoker_render_proxy_stream_spec(model: str) -> ProxyStreamSpec:
    from vllm_omni.diffusion.models.invoker_render.assets import proxy_canvas, read_manifest
    from vllm_omni.diffusion.models.invoker_render.proxy import PAIRED_PACKETS_KEY, invoker_render_proxy_spec

    manifest = read_manifest(model)
    spec = invoker_render_proxy_spec(proxy_canvas(manifest), paired_packets=manifest["codec"]["encoder"] == "tae")
    return replace(spec, continuation_option=PAIRED_PACKETS_KEY)
