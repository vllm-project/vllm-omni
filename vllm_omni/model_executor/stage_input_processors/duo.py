# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Official stage adapters for computed H50 -> Realization -> codec."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def multimodal_payload(output: Any) -> Mapping[str, Any]:
    mm = getattr(output, "custom_output", None) or getattr(output, "multimodal_output", None)
    if isinstance(mm, Mapping):
        return mm
    outs: Sequence[Any] = getattr(output, "outputs", ()) or ()
    if len(outs) == 1 and isinstance(getattr(outs[0], "multimodal_output", None), Mapping):
        return outs[0].multimodal_output
    raise ValueError("Realization stage has no inline multimodal handoff")


def intent_to_realization(source_outputs: Sequence[Any], prompt=None, requires_multimodal_data: bool = False) -> dict:
    del prompt, requires_multimodal_data
    cond = multimodal_payload(source_outputs[0]).get("realization_condition") if len(source_outputs) == 1 else None
    _req(isinstance(cond, Mapping), "Realization requires one computed Intent condition")
    return {"prompt": "frame-v5 Realization block", "additional_information": {"duo_condition": cond}}


def realization_to_codec(source_outputs: Sequence[Any], prompt=None, requires_multimodal_data: bool = False) -> dict:
    del prompt, requires_multimodal_data
    from vllm_omni.diffusion.models.duo.codec import DuoCodecBlock, codec_to_wire, unpack_duo_latents

    _req(len(source_outputs) == 1, "Codec requires one final Euler latent snapshot")
    src = source_outputs[0]
    mm = multimodal_payload(src)
    meta, route, payload = mm.get("metadata"), mm.get("realization_codec_route"), mm.get("payload", mm)
    _req(isinstance(meta, Mapping) and isinstance(route, Mapping) and isinstance(payload, Mapping), "Missing handoff")
    assert isinstance(meta, Mapping) and isinstance(route, Mapping) and isinstance(payload, Mapping)
    sh = meta.get("flow_shift")
    ok_sh = not isinstance(sh, bool) and isinstance(sh, (int, float)) and float(sh) == 1.0
    ok_m = (
        meta.get("phase") == "clean_committed"
        and meta.get("clean_committed") is True
        and type(meta.get("commit_nfe")) is int
        and meta["commit_nfe"] == 1
        and meta.get("sampling_stage") == "causal"
        and type(meta.get("denoise_nfe")) is int
        and meta["denoise_nfe"] == 50
        and ok_sh
    )
    _req(ok_m, "Realization output violates causal/50/1.0/clean_committed contract")
    ok_s = all(isinstance(route.get(k), str) and route[k] for k in ("session_id", "tenant", "child_request_id"))
    ok_i = all(type(route.get(k)) is int for k in ("fence", "block", "height", "width", "expected_denoise_nfe"))
    _req(ok_s and ok_i and route["expected_denoise_nfe"] == 50 and type(route.get("final")) is bool, "Bad route")
    same = (meta.get("session_id"), meta.get("fence"), meta.get("block")) == (
        route["session_id"],
        route["fence"],
        route["block"],
    )
    _req(type(meta.get("fence")) is int and type(meta.get("block")) is int and same, "Ticket/route mismatch")
    _req(getattr(src, "request_id", None) == route["child_request_id"], "Child request ID mismatch")
    _req("video_latent" in payload and "audio_latent" in payload, "Codec dispatch requires video and audio latents")
    video, audio = unpack_duo_latents(dict(payload), height=route["height"], width=route["width"])
    blk = DuoCodecBlock(
        route["session_id"], route["fence"], route["block"], video, audio, final=route["final"], tenant=route["tenant"]
    )
    return {"prompt": "Realization codec block", "additional_information": {"duo_codec": codec_to_wire(blk)}}
