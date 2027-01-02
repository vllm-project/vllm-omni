# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-owned stage metadata and CPU tensor snapshots for request handoff."""

from collections.abc import Sequence

import torch

# Speech boundaries are independent of dialogue turn boundaries.
SPEECH_FLUSH_KEY = "speech_flush"
TEXT_WITHOUT_AUDIO_KEY = "text_without_audio"
TURN_TTS_BOS_TOKEN_ID = 151703
TURN_TTS_END_TOKEN_IDS = (151704, 151645)


def pack_handoff_tensor(value: torch.Tensor) -> bytes:
    """Keep legacy list-to-float32 values without creating Python scalar lists.

    EngineCore's ``model_intermediate_buffer`` has Any-valued fields, so raw
    tensors would lose their type on its msgpack wire. The existing Omni codec
    packs an owned byte snapshot and restores the dtype/shape at the consumer.
    """
    # NPU platform bootstrap imports the metadata constants before connector
    # initialization is safe. Load the codec only when transferring a tensor.
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer

    tensor = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if tensor.numel() == 0:
        # Empty transposed tensors may report contiguous with a nonunit last
        # stride; the shared codec reinterprets that dimension as bytes.
        tensor = torch.empty(tensor.shape, dtype=torch.float32)
    return OmniSerializer.serialize(tensor)


def unpack_handoff_tensor(value: object) -> object:
    """Accept existing local tensors/lists as well as packed turn handoffs."""
    if not isinstance(value, bytes):
        return value
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer

    tensor = OmniSerializer.deserialize(value)
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32 or tensor.device.type != "cpu":
        raise ValueError("MiniCPM-o packed handoff must contain a CPU float32 tensor")
    return tensor


def ends_with_own_row(payload: object, position: int, token_id: int) -> bool:
    """Whether a forward's rows end at ``token_id``'s own row at ``position``.

    The rows must be one per consecutive input position, so a row predicting
    the token, a duplicated row or a rejected draft's row does not qualify.
    """
    if not isinstance(payload, dict):
        return False
    ids, positions, latent = (payload.get(k) for k in ("latent_input_ids", "latent_positions", "latent"))
    if not all(isinstance(v, torch.Tensor) for v in (ids, positions, latent)):
        return False
    ids, positions = ids.reshape(-1).tolist(), positions.reshape(-1).tolist()
    n = len(ids)
    return (
        n > 0
        and len(positions) == latent.shape[0] == n
        and positions == list(range(position - n + 1, position + 1))
        and int(ids[-1]) == token_id
    )


def has_no_rows(payload: object) -> bool:
    """Whether a forward's ledger is present and empty: every row was already delivered."""
    if not isinstance(payload, dict):
        return False
    rows = [payload.get(k) for k in ("latent_input_ids", "latent_positions", "latent")]
    return all(isinstance(v, torch.Tensor) and v.shape[0] == 0 for v in rows)


def caches_turn_outputs(vllm_config: object) -> bool:
    """Whether the turn-mode Thinker opts into the MRv2 stage output prefix cache.

    The output cache refuses speculative decoding, so with a draft the Thinker
    reuses native KV only. The model's opt-in and the scheduler's acceptance of
    a trimmed recompute both read this, so they cannot disagree.
    """
    model_config = getattr(vllm_config, "model_config", None)
    return (
        getattr(model_config, "model_stage", None) == "llm"
        and getattr(model_config, "session_mode", None) == "turn"
        and getattr(vllm_config, "speculative_config", None) is None
    )


def turn_reply_start(prompt_token_ids: Sequence[int]) -> int | None:
    """Where the prompt opens the spoken reply: the position after its last ``<|tts_bos|>``.

    A template may put the start of the reply after the marker. None when the
    prompt has no marker, or ``<|tts_eos|>`` or ``<|im_end|>`` closes the last one.
    """
    for position in range(len(prompt_token_ids) - 1, -1, -1):
        if prompt_token_ids[position] in TURN_TTS_END_TOKEN_IDS:
            return None
        if prompt_token_ids[position] == TURN_TTS_BOS_TOKEN_ID:
            return position + 1
    return None


def turn_reply_hit_limit(prompt_token_ids: Sequence[int]) -> int | None:
    """Longest prefix-cache hit that still forwards every turn Talker row.

    llm2tts conditions the Talker on the Thinker rows from ``turn_reply_start``
    on, and a native KV hit restores no rows. None when the hit cannot reach
    past that start (vLLM recomputes the last prompt token).
    """
    start = turn_reply_start(prompt_token_ids)
    return start if start is not None and start < len(prompt_token_ids) - 1 else None
