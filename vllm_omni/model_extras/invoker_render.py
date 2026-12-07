# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace

from vllm_omni.diffusion.models.interface import ProxyStreamSpec


def invoker_render_proxy_stream_spec(*, model: str | None, revision: str | None = None) -> ProxyStreamSpec:
    del revision
    from vllm_omni.diffusion.models.invoker_render.assets import InvokerRenderAssets
    from vllm_omni.diffusion.models.invoker_render.proxy import PAIRED_PACKETS_KEY, invoker_render_proxy_spec

    if not model:
        raise RuntimeError("Missing prepared Invoker-Render bundle for streaming")
    assets = InvokerRenderAssets.read(model)
    spec = invoker_render_proxy_spec(assets.proxy_size, paired_packets=assets.tae_weights is not None)
    return replace(spec, continuation_option=PAIRED_PACKETS_KEY)
