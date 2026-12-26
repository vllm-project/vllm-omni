# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Nemotron VoiceChat full-duplex model plugin: engine policy and session policy in one class.

Engine policy (frame-locked resumable Stage-0 prompt, greedy 1-token sampling,
Stage-2 direct audio output) and session policy (tool rendering, function-channel
injection, per-session PCM state) both run engine-side, so one class owns them.

Timeline contract (see ``nemotron_voicechat_thinker.py``): the Stage-0 prompt is
``[bos] + instructions + [eos]`` with the PAD text token fused over acoustic
frame 0; every scheduler append afterwards carries exactly one 80 ms acoustic
frame and decodes exactly one token. ``ignore_eos`` keeps the request alive;
the tokenizer's EOS *is* the model's "end of speech" signal, and the PAD token
(``<SPECIAL_12>``) its "keep listening" signal.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.engine.duplex.config import (
    FUNCTION_CALL_INTERRUPT_POLICY_KEY,
    DuplexCapabilities,
    DuplexSessionConfig,
    resolve_function_call_policy,
)
from vllm_omni.engine.duplex.contracts import (
    DuplexAppendPlan,
    DuplexFence,
    DuplexOutputAction,
    DuplexOutputDecision,
    ToolCallAbandonReason,
    abandoned_tool_call_notice,
)
from vllm_omni.engine.duplex.intermediate import build_duplex_append_prompt
from vllm_omni.engine.duplex.plugin import (
    DefaultDuplexModelSessionState,
    DuplexModelPlugin,
    DuplexRuntimeConfigError,
    EncodeAudio,
    reject_private_runtime_keys,
)
from vllm_omni.model_executor.models.nemotron_voicechat.duplex.capabilities import (
    MAX_SESSION_TOOLS,
    nemotron_voicechat_capabilities,
)
from vllm_omni.model_executor.models.nemotron_voicechat.duplex.data_plane import (
    NemotronVoiceChatDataPlaneContext,
    NemotronVoiceChatDataPlaneSession,
)
from vllm_omni.model_executor.models.nemotron_voicechat.duplex.input import (
    NEMOTRON_VOICECHAT_FRAME_SAMPLES,
    NemotronVoiceChatPcmAppendBuffer,
    decode_pcm_f32le,
)
from vllm_omni.model_executor.models.nemotron_voicechat.runtime_info import FAST_PATH_CALL, FAST_PATH_RESPONSE

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase
    from vllm.config import ModelConfig

    from vllm_omni.engine.duplex.session.tool_calls import ToolCallAbandonment


_DEFAULT_SYSTEM_PROMPT = (
    "You are an AI voice assistant developed by NVIDIA. "
    "Your name is NVIDIA Voice Chat. "
    "Answer in a spoken, conversational style rather than a written one. "
    "Do not repeat the same sentence over and over again. "
    "Start the conversation by greeting the user."
)

#: Server-owned runtime_config keys a client must not override through extra_body.
PRIVATE_RUNTIME_CONFIG_KEYS = frozenset(
    {
        "nvc_prompt_token_ids",
        "nvc_text_bos_id",
        "nvc_text_eos_id",
        "nvc_text_pad_id",
        "nvc_function_sotc_id",
        "nvc_function_eotc_id",
        "nvc_function_eotr_id",
        "nvc_max_model_len",
        "nvc_tokenizer_ref",
        "nvc_tools_signature",
        "nvc_function_response_generation",
        "nvc_function_response_batches",
        "nvc_function_response_token_count",
        "nvc_function_response_floor_generation",
        "nvc_tool_input_policy",
        "nvc_tool_ack_tokens",
        "nvc_tool_ack_generation",
        "nvc_tool_ack_batch",
        "nvc_tool_ack_batches",
        "nvc_function_publication_generation",
        "nvc_outstanding_tool_calls",
    }
)

logger = init_logger(__name__)


class NemotronVoiceChatClientRuntimeConfigError(DuplexRuntimeConfigError):
    pass


def _tool_input_policy(config: DuplexSessionConfig) -> str:
    extra = config.extra_body
    policy = extra.get("tool_input_policy", "realtime")
    if not isinstance(policy, str) or policy not in {"buffer", "realtime"}:
        raise NemotronVoiceChatClientRuntimeConfigError("tool_input_policy must be buffer or realtime")
    if policy == "buffer" and extra.get("silence_continuation") is False:
        raise NemotronVoiceChatClientRuntimeConfigError("buffered tool input requires silence_continuation")
    return str(policy)


#: Bound batches awaiting worker ownership so per-append runtime snapshots
#: stay bounded. Once acknowledged, their tokens remain in the model-owned
#: queue and drain back to back on the fast path.
_MAX_PENDING_FUNCTION_RESPONSE_BATCHES = 8

#: Back-to-back silence frames one tool call may decode, like NVIDIA's
#: ``MAX_TOOL_TOKENS``. Past it the call finishes at the client frame rate again.
_FAST_PATH_MAX_STEPS = 512

#: Paced ACK no-progress frames are bounded independently of client input.
#: Spoken BOS/word frames do not consume this budget; only waiting PADs and
#: publication fences do. The smallest ACK clip has 64 trailing PADs, so 128
#: leaves headroom without letting a malformed queue spin forever.
_ACK_PATH_MAX_STEPS = 128


def _stt_config(model_config: Any) -> dict[str, Any]:
    hf_config = getattr(model_config, "hf_config", None)
    stt_cfg = getattr(hf_config, "stt_cfg", None)
    if not isinstance(stt_cfg, dict):
        raise NemotronVoiceChatClientRuntimeConfigError(
            "Nemotron VoiceChat checkpoint STT configuration is unavailable"
        )
    return stt_cfg


def _normalized_tools(config: DuplexSessionConfig) -> tuple[list[dict[str, object]], str]:
    raw_tools = config.extra_body.get("realtime_tools")
    if raw_tools is None:
        return [], "[]"
    if not isinstance(raw_tools, list):
        raise NemotronVoiceChatClientRuntimeConfigError("Nemotron VoiceChat tools must be a list")
    if len(raw_tools) > MAX_SESSION_TOOLS:
        raise NemotronVoiceChatClientRuntimeConfigError(
            f"Nemotron VoiceChat supports at most {MAX_SESSION_TOOLS} tools per session"
        )

    normalized: list[dict[str, object]] = []
    for index, tool in enumerate(raw_tools):
        if not isinstance(tool, dict):
            raise NemotronVoiceChatClientRuntimeConfigError(f"Nemotron VoiceChat tool {index} must be an object")
        function = tool.get("function", tool)
        if not isinstance(function, dict):
            raise NemotronVoiceChatClientRuntimeConfigError(
                f"Nemotron VoiceChat tool {index} has no function definition"
            )
        definition = {key: value for key, value in function.items() if key != "type"}
        if not isinstance(definition.get("name"), str) or not str(definition["name"]).strip():
            raise NemotronVoiceChatClientRuntimeConfigError(f"Nemotron VoiceChat tool {index} requires a name")
        normalized.append(definition)
    signature = json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return normalized, signature


def _render_tool_prompt(instructions: str, tools: list[dict[str, object]]) -> str:
    if not tools:
        return instructions
    available = json.dumps(tools, ensure_ascii=False, sort_keys=True)
    return (
        f"{instructions}\n\n"
        "You can use the following tools to assist the user if required:"
        f"\n<AVAILABLE_TOOLS>{available}</AVAILABLE_TOOLS>\n\n"
        "If you decide to call any tool(s), use the following format:\n"
        '<TOOLCALL>[{"name": "tool_name1", "arguments": "tool_args1"}, '
        '{"name": "tool_name2", "arguments": "tool_args2"}]</TOOLCALL>\n\n'
        "The user will execute tool-calls and return responses from tool(s) in this format:\n"
        '<TOOL_RESPONSE>[{"tool_response1"}, {"tool_response2"}]</TOOL_RESPONSE>\n\n'
        "Based on the tool responses, you can call additional tools if needed, correct tool calls if any "
        "errors are found, or just respond to the user."
    )


def _tool_on_hold_messages(definition: Mapping[str, object]) -> tuple[str, ...]:
    """Read the on-hold phrases a client attached to one tool definition.

    Clients attach ``ack_messages`` to a tool (the Realtime shape) to say what
    the agent should say out loud while the call runs.
    """
    raw = definition.get("ack_messages")
    if raw is None:
        return ()
    if isinstance(raw, str):
        text = raw.strip()
        return (text,) if text else ()
    if not isinstance(raw, list | tuple):
        raise NemotronVoiceChatClientRuntimeConfigError(
            "Nemotron VoiceChat ack_messages must be a string or a list of strings"
        )
    phrases: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise NemotronVoiceChatClientRuntimeConfigError("Nemotron VoiceChat ack_messages entries must be strings")
        text = item.strip()
        if text:
            phrases.append(text)
    return tuple(phrases)


#: A spoken on-hold message is padded so the phrase is followed by silence while
#: the client's tool is still running. A five-second delayed tool needs a longer
#: hold window than NeMo's original 17-frame pause; 64 frames keep the sampler
#: on silence until the tool result can arrive.
_MIN_ACK_PAD_TOKENS = 64
_ACK_PAD_RATIO = 0.5


def _model_visible_tools(tools: list[dict[str, object]]) -> list[dict[str, object]]:
    """Return the tool schema rendered into Stage 0's prompt.

    ``ack_messages`` is session-owned waiting speech, not model context. It is
    retained in the normalized tools and session signature, but excluded from
    the prompt copy exactly as NeMo's realtime server does.
    """
    return [{key: value for key, value in tool.items() if key != "ack_messages"} for tool in tools]


def _tool_ack_phrases(tools: list[dict[str, object]]) -> dict[str, list[str]]:
    """Map each tool to the on-hold phrases its client declared."""
    phrases: dict[str, list[str]] = {}
    for tool in tools:
        name = tool.get("name")
        messages = _tool_on_hold_messages(tool)
        if isinstance(name, str) and name and messages:
            phrases[name] = list(messages)
    return phrases


def _ack_token_sequence(
    tokenizer: Any,
    phrase: str,
    *,
    bos_id: int,
    eos_id: int,
    pad_id: int,
) -> list[int]:
    """Tokenise one on-hold phrase into the text timeline the talker speaks."""
    ids = [int(token_id) for token_id in tokenizer.encode(phrase, add_special_tokens=False)]
    if not ids:
        return []
    if not {bos_id, eos_id, pad_id}.isdisjoint(ids):
        raise NemotronVoiceChatClientRuntimeConfigError("ack_messages must not contain speech control tokens")
    pads = max(_MIN_ACK_PAD_TOKENS, int(math.ceil(_ACK_PAD_RATIO * len(phrase))))
    return [bos_id, *ids, *([pad_id] * pads)]


def _render_tool_response(output: str) -> str:
    """Serialize one Realtime function result using NVIDIA's function channel."""
    try:
        value = json.loads(output)
    except json.JSONDecodeError:
        value = output
    payload = json.dumps([value], ensure_ascii=True, separators=(",", ":"))
    return f"<TOOL_RESPONSE>{payload}</TOOL_RESPONSE>"


def _require_native_full_duplex(config: DuplexSessionConfig) -> None:
    extra_body = config.extra_body
    enabled = extra_body.get("auto_response") is True or extra_body.get("full_duplex") is True
    if not enabled:
        raise NemotronVoiceChatClientRuntimeConfigError(
            "Nemotron VoiceChat currently supports model-native full-duplex streaming only; "
            "set extra_body.auto_response=true",
            code="unsupported_nemotron_duplex_mode",
        )


def _load_tokenizer_runtime(model_config: Any) -> tuple[dict[str, object], Any]:
    """Load the session tokenizer and resolve the checkpoint's special-token ids."""
    from transformers import AutoTokenizer

    stt_cfg = _stt_config(model_config)
    tokenizer_ref = os.environ.get("NEMOTRON_VOICECHAT_LLM_PATH") or stt_cfg.get(
        "pretrained_llm", "nvidia/NVIDIA-Nemotron-Nano-9B-v2"
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_ref, trust_remote_code=False)

    def token(name: str, default: str) -> int:
        value = tokenizer.convert_tokens_to_ids(stt_cfg.get(name, default))
        if value is None:
            raise NemotronVoiceChatClientRuntimeConfigError(f"Nemotron VoiceChat tokenizer does not define {name}")
        return int(value)

    runtime = {
        "nvc_text_bos_id": token("bos_token", "<s>"),
        "nvc_text_eos_id": token("eos_token", "</s>"),
        "nvc_text_pad_id": token("pad_token", "<SPECIAL_12>"),
        "nvc_function_sotc_id": int(tokenizer.convert_tokens_to_ids("<SPECIAL_20>")),
        "nvc_function_eotc_id": int(tokenizer.convert_tokens_to_ids("<SPECIAL_21>")),
        "nvc_function_eotr_id": int(tokenizer.convert_tokens_to_ids("<SPECIAL_22>")),
        "nvc_tokenizer_ref": str(tokenizer_ref),
    }
    return runtime, tokenizer


def _render_prompt_ids(
    tokenizer: PreTrainedTokenizerBase,
    rendered_prompt: str,
    bos_id: int,
    eos_id: int,
) -> list[int]:
    return [bos_id] + list(tokenizer.encode(rendered_prompt, add_special_tokens=False)) + [eos_id]


def _plain_token_ids(value: object, *, name: str) -> list[int]:
    if not isinstance(value, list | tuple) or not value:
        raise ValueError(f"Nemotron VoiceChat runtime requires non-empty {name}")
    try:
        return [int(token_id) for token_id in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Nemotron VoiceChat {name} must contain token ids") from exc


def _positive_int(value: object, *, name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Nemotron VoiceChat requires a positive {name}") from exc
    if parsed <= 0:
        raise ValueError(f"Nemotron VoiceChat requires a positive {name}")
    return parsed


class NemotronVoiceChatDuplexPlugin(DuplexModelPlugin):
    """Nemotron-owned sampling policy, append planning, session state and output projection."""

    #: A batch belongs to one request, and an epoch cancellation replaced it.
    abandoned_tool_call_reasons = frozenset(
        {
            ToolCallAbandonReason.TIMEOUT,
            ToolCallAbandonReason.CLIENT_CANCELLED,
            ToolCallAbandonReason.CLIENT_FAILED,
            ToolCallAbandonReason.SUPPRESSED,
        }
    )

    plugin_id = "nemotron_voicechat"
    private_runtime_config_keys = PRIVATE_RUNTIME_CONFIG_KEYS
    #: One silence continuation unit is one 80 ms acoustic frame at 16 kHz.
    silence_continuation_samples = NEMOTRON_VOICECHAT_FRAME_SAMPLES
    auto_response_max_continuation_units = 128

    def __init__(self, encode_audio: EncodeAudio) -> None:
        super().__init__(encode_audio)
        self.data_plane = NemotronVoiceChatDataPlaneSession(encode_audio)
        # The tokenizer only resolves the special-token ids and renders tool
        # prompts; it is the same for every session of a checkpoint, so load it
        # once per tokenizer ref, off the orchestrator loop.
        self._tokenizers: dict[str, Any] = {}
        self._tokenizer_lock = asyncio.Lock()
        # Fast-path steps already issued per request, reset when its call ends.
        self._fast_path_steps: dict[str, int] = {}

    # ---- engine policy (the frame-locked resumable Stage-0 request) ----

    def configure_sampling_params(
        self,
        *,
        runtime_config: dict[str, object],
        defaults: tuple[object, ...],
    ) -> tuple[object, ...]:
        del runtime_config
        if not defaults:
            return defaults
        # Every scheduler segment is one transport wake of a long-lived
        # request.  CUMULATIVE output makes the multimodal output processor
        # concatenate all earlier Stage-2 waveforms and resend them on every
        # wake (80, 160, 240, ... ms), causing O(n^2) audio replay.  Duplex
        # consumers require per-wake deltas at every stage.
        configured = [params.clone() if isinstance(params, SamplingParams) else params for params in defaults]
        for params in configured:
            if isinstance(params, SamplingParams):
                params.output_kind = RequestOutputKind.DELTA
        stage0 = configured[0]
        if isinstance(stage0, SamplingParams):
            stage0.temperature = 0.0
            stage0.top_p = 1.0
            stage0.top_k = 0
            stage0.max_tokens = 1
            stage0.ignore_eos = True
        return tuple(configured)

    def plan_append(
        self,
        *,
        request_id: str,
        fence: DuplexFence,
        session_config: dict[str, object],
        runtime_config: dict[str, object],
        seq: int,
        turn_seq: int,
        payload: object,
        final: bool,
        sampling_params: object,
    ) -> DuplexAppendPlan:
        del sampling_params
        decode_pcm_f32le(payload, exact_frame=True)
        normalized_payload = dict(payload)
        prompt_ids = _plain_token_ids(
            runtime_config.get("nvc_prompt_token_ids"),
            name="nvc_prompt_token_ids",
        )
        max_model_len = _positive_int(
            runtime_config.get("nvc_max_model_len"),
            name="nvc_max_model_len",
        )
        # ``seq`` is the per-epoch frame counter; the worker maps it 1:1 onto
        # timeline positions of the resumable Stage-0 request.
        required_model_len = len(prompt_ids) + seq + 1
        if required_model_len > max_model_len:
            raise ValueError(
                "Nemotron VoiceChat native duplex session exceeds the Stage-0 "
                f"max_model_len: prompt_tokens={len(prompt_ids)} + input_frames={seq} + "
                f"sampled_token=1 gives {required_model_len} > {max_model_len}; "
                "start a new session or raise Stage 0 max_model_len"
            )
        try:
            pad_id = int(runtime_config["nvc_text_pad_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Nemotron VoiceChat runtime requires nvc_text_pad_id") from exc
        scheduler_prompt = prompt_ids + [pad_id] if seq <= 1 else [pad_id]
        return DuplexAppendPlan(
            prompt=build_duplex_append_prompt(
                request_id=request_id,
                fence=fence,
                session_config=session_config,
                runtime_config=runtime_config,
                seq=seq,
                turn_seq=turn_seq,
                payload=normalized_payload,
                final=final,
                prompt_token_ids=scheduler_prompt,
                model_fields={"source_input_seq": seq},
            )
        )

    def decide_output(
        self,
        *,
        stage_id: int,
        final_stage_id: int,
        segment_finished: bool,
        segment_token_ids: tuple[int, ...],
        segment_output_metadata: dict[str, object],
        output: object,
        streaming_context: object | None = None,
    ) -> DuplexOutputDecision | None:
        del final_stage_id, segment_finished, output
        if stage_id != 0:
            return None
        metadata = dict(segment_output_metadata)
        metadata["nvc_text_token_ids"] = list(segment_token_ids)
        # Stage 0 is a client-visible side channel even though Stage 2 is the
        # configured audio response stage. Mark it explicitly so the shared
        # collector does not discard it while waiting for the final stage.
        metadata["duplex_direct_response"] = True
        return DuplexOutputDecision(
            action=DuplexOutputAction.DIRECT_RESPONSE,
            metadata=metadata,
            final_output_type="text",
        )

    def fast_path_active(self, request_id: str, output_metadata: Mapping[str, object]) -> bool:
        """Decode back to back on silence frames inside a tool call or its response injection.

        The thinker publishes ``nvc_function_fast_path`` as the call state the
        frame was decoded in, so the first frame inside the call opens the
        stretch and the frame that decodes ``EOTC`` closes it. One call may
        issue at most ``_FAST_PATH_MAX_STEPS`` such frames: a model that never
        leaves the call degrades to one token per client frame again instead of
        spinning unbounded. The count is per request and resets when the flag
        drops, which is also the frame that ends the stretch. Frames that inject
        a forced tool-response token carry ``FAST_PATH_RESPONSE`` instead: the
        queued response already bounds them, so they decode back to back
        without counting toward the budget.
        """
        flag = output_metadata.get("nvc_function_fast_path")
        if isinstance(flag, list | tuple):
            flag = flag[-1] if flag else 0
        item = getattr(flag, "item", None)
        if callable(item):
            flag = item()
        try:
            value = int(flag)
        except (TypeError, ValueError):
            value = 0
        if value == FAST_PATH_RESPONSE:
            return True
        if value != FAST_PATH_CALL:
            self._fast_path_steps.pop(request_id, None)
            return False
        steps = self._fast_path_steps.get(request_id, 0)
        if steps >= _FAST_PATH_MAX_STEPS:
            return False
        self._fast_path_steps[request_id] = steps + 1
        return True

    def ack_path_active(self, request_id: str, output_metadata: Mapping[str, object]) -> bool:
        """Whether the current ACK clip needs another paced model frame.

        Unlike the tool-call fast path, this path is paced and yields to real
        microphone input. The flag is separate from
        ``nvc_function_fast_path`` so the data plane does not suppress the ACK
        audio it is supposed to play.
        """
        flag = output_metadata.get("nvc_ack_continuation")
        if isinstance(flag, list | tuple):
            flag = flag[-1] if flag else 0
        item = getattr(flag, "item", None)
        if callable(item):
            flag = item()
        try:
            active = int(flag) == 1
        except (TypeError, ValueError):
            active = False
        progress_flag = output_metadata.get("nvc_ack_progress")
        if isinstance(progress_flag, list | tuple):
            progress_flag = progress_flag[-1] if progress_flag else 0
        progress_item = getattr(progress_flag, "item", None)
        if callable(progress_item):
            progress_flag = progress_item()
        try:
            progress = active and int(progress_flag) == 1
        except (TypeError, ValueError):
            progress = False
        return self.data_plane.advance_ack_path(
            request_id, active=active, progress=progress, max_steps=_ACK_PATH_MAX_STEPS
        )

    # ---- session policy ----

    def create_session_state(self) -> DefaultDuplexModelSessionState:
        return DefaultDuplexModelSessionState(audio_buffer=NemotronVoiceChatPcmAppendBuffer())

    def buffers_native_tool_input(self, config: DuplexSessionConfig) -> bool:
        return bool(config.extra_body.get("realtime_tools")) and _tool_input_policy(config) == "buffer"

    def native_tool_input_mode(
        self, request_id: str | None, runtime_config: Mapping[str, object], *, pending_calls: bool
    ) -> str:
        return self.data_plane.tool_input_mode(request_id, runtime_config, pending_calls=pending_calls)

    def native_tool_input_step_finished(self, metadata: Mapping[str, object]) -> bool:
        return metadata.get("nvc_function_token") is not None

    def native_tool_input_injection_units(self, runtime_config: Mapping[str, object]) -> int:
        return int(runtime_config.get("nvc_function_response_token_count", 0))

    def capabilities(self, *, max_sessions: int) -> DuplexCapabilities:
        return nemotron_voicechat_capabilities(max_sessions=max_sessions)

    def validate_client_extra_body(self, extra_body: object) -> None:
        reject_private_runtime_keys(
            extra_body,
            self.private_runtime_config_keys,
            message="Nemotron VoiceChat runtime configuration is server-owned: ",
            error_cls=NemotronVoiceChatClientRuntimeConfigError,
        )

    async def prepare_runtime_config(
        self,
        config: DuplexSessionConfig,
        *,
        model_config: ModelConfig | None,
    ) -> dict[str, object]:
        self.validate_client_extra_body(config.extra_body)
        _require_native_full_duplex(config)
        instructions = str(config.instructions or _DEFAULT_SYSTEM_PROMPT)
        tools, tools_signature = _normalized_tools(config)
        if _tool_input_policy(config) == "buffer" and _tool_ack_phrases(tools):
            raise NemotronVoiceChatClientRuntimeConfigError(
                "Nemotron VoiceChat buffered tool input does not support ack_messages; "
                "use tool_input_policy=realtime or omit ack_messages"
            )
        rendered_prompt = _render_tool_prompt(instructions, _model_visible_tools(tools))
        special, tokenizer = await self._tokenizer_runtime(model_config)
        prompt_ids = await asyncio.to_thread(
            _render_prompt_ids,
            tokenizer,
            rendered_prompt,
            int(special["nvc_text_bos_id"]),
            int(special["nvc_text_eos_id"]),
        )
        max_model_len = getattr(model_config, "max_model_len", None)
        if not isinstance(max_model_len, int) or max_model_len <= 0:
            raise NemotronVoiceChatClientRuntimeConfigError(
                "Nemotron VoiceChat requires a positive Stage-0 max_model_len"
            )
        runtime: dict[str, object] = dict(special)
        runtime["nvc_prompt_token_ids"] = prompt_ids
        runtime["nvc_max_model_len"] = max_model_len
        # Keep raw session values for immutable-in-epoch update checks; only
        # the rendered prompt token ids enter Stage-0 KV.
        runtime["instructions"] = instructions
        runtime["nvc_tools_signature"] = tools_signature
        runtime["nvc_tool_input_policy"] = _tool_input_policy(config)
        ack_phrases = _tool_ack_phrases(tools)
        if ack_phrases:
            # Tokenise once per session: the publish path runs inside the
            # session mailbox and must not touch the tokenizer.
            bos_id = int(special["nvc_text_bos_id"])
            eos_id = int(special["nvc_text_eos_id"])
            pad_id = int(special["nvc_text_pad_id"])
            tokenized = await asyncio.to_thread(
                lambda: {
                    name: [
                        tokens
                        for tokens in (
                            _ack_token_sequence(tokenizer, phrase, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id)
                            for phrase in phrases
                        )
                        if tokens
                    ]
                    for name, phrases in ack_phrases.items()
                }
            )
            tokenized = {name: sequences for name, sequences in tokenized.items() if sequences}
            if tokenized:
                runtime["nvc_tool_ack_tokens"] = tokenized
        self.data_plane.configure_runtime(runtime, tokenizer=tokenizer)
        return runtime

    async def _tokenizer_runtime(self, model_config: ModelConfig | None) -> tuple[dict[str, object], Any]:
        """Return the (special ids, tokenizer) pair for this checkpoint, cached per tokenizer ref."""
        stt_cfg = _stt_config(model_config)
        tokenizer_ref = str(
            os.environ.get("NEMOTRON_VOICECHAT_LLM_PATH")
            or stt_cfg.get("pretrained_llm", "nvidia/NVIDIA-Nemotron-Nano-9B-v2")
        )
        cached = self._tokenizers.get(tokenizer_ref)
        if cached is not None:
            return cached
        async with self._tokenizer_lock:
            cached = self._tokenizers.get(tokenizer_ref)
            if cached is None:
                cached = await asyncio.to_thread(_load_tokenizer_runtime, model_config)
                self._tokenizers[tokenizer_ref] = cached
        return cached

    def runtime_config_for_update(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
    ) -> dict[str, object]:
        self.validate_client_extra_body(config.extra_body)
        _require_native_full_duplex(config)
        runtime = deepcopy(dict(current))
        instructions = str(config.instructions or _DEFAULT_SYSTEM_PROMPT)
        _, tools_signature = _normalized_tools(config)
        if tools_signature != "[]" and current.get(
            "nvc_tool_input_policy", _tool_input_policy(config)
        ) != _tool_input_policy(config):
            raise NemotronVoiceChatClientRuntimeConfigError(
                "Nemotron VoiceChat tool_input_policy cannot change in a session"
            )
        runtime["nvc_tool_input_policy"] = _tool_input_policy(config)
        # The system/tool prompt is already resident in Stage-0 KV. Updating it
        # without a new epoch would make the advertised config disagree with
        # model state, so reject such updates explicitly.
        if runtime and instructions != runtime.get("instructions"):
            raise NemotronVoiceChatClientRuntimeConfigError(
                "Nemotron VoiceChat instructions cannot change inside an active duplex session"
            )
        if runtime and tools_signature != runtime.get("nvc_tools_signature", "[]"):
            raise NemotronVoiceChatClientRuntimeConfigError(
                "Nemotron VoiceChat tools cannot change inside an active duplex session"
            )
        return runtime

    def parse_function_call(self, model_result: Mapping[str, object]) -> dict[str, str] | None:
        """Read one call the data plane projected from function-channel tokens.

        ``data_plane`` already decoded ``sotc`` … ``eotc`` into ``call_id``,
        ``name``, and ``arguments`` and set ``function_call``. This hook is the
        session's view of that event. A non-call output returns ``None``.
        """
        if model_result.get("function_call") is not True:
            return None
        call_id = model_result.get("call_id")
        name = model_result.get("name")
        arguments = model_result.get("arguments", "")
        if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
            return None
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
        return {"call_id": call_id, "name": name, "arguments": arguments}

    def has_pending_tool_ack(self, runtime_config: Mapping[str, object]) -> bool:
        """Whether publication should bootstrap paced ACK playback."""
        batches = runtime_config.get("nvc_tool_ack_batches")
        batch = runtime_config.get("nvc_tool_ack_batch")
        return (isinstance(batches, list) and any(isinstance(item, dict) for item in batches)) or isinstance(
            batch, dict
        )

    def note_function_call_decision(self, runtime_config: Mapping[str, object]) -> dict[str, object]:
        """Record that the session decided one projected function-call span.

        The decision may accept, suppress, reject, or fail to register the
        call. Every outcome advances the publication fence so a worker holding
        a pre-EOTC runtime snapshot can stop waiting once a newer snapshot
        reaches it; accepted-call bookkeeping is layered on top of this result.
        """
        updated = dict(runtime_config)
        updated["nvc_function_publication_generation"] = int(updated.get("nvc_function_publication_generation", 0)) + 1
        return updated

    def note_published_function_call(
        self,
        runtime_config: Mapping[str, object],
        *,
        call_id: str,
        history_len: int,
        source_id: int | None = None,
        name: str | None = None,
    ) -> dict[str, object] | None:
        """Queue the called tool's on-hold message and mark the call outstanding.

        The checkpoint can emit a call and then keep talking; it cannot be
        told (by prompt or by sampling) to stay quiet while the client runs
        the tool -- the on-hold block NeMo-Speech.cpp writes into the prompt is
        stripped before the model sees it. So the wait is filled here instead:
        the phrase the client declared for this tool is tokenised at session
        start and, from this frame on, replaces the model's own text token in
        the talker timeline until it has been spoken.

        The call is recorded as outstanding even when no ack phrase is
        configured. Once an ack clip drains, the sampler must continue emitting
        PAD until the result, cancellation, or timeout clears that call; without
        this bookkeeping a slow tool can make the model answer before its result
        arrives.
        """
        del history_len, source_id
        updated = dict(runtime_config)
        outstanding = updated.get("nvc_outstanding_tool_calls")
        calls = [call for call in outstanding if isinstance(call, str)] if isinstance(outstanding, list) else []
        if call_id not in calls:
            calls.append(call_id)
        updated["nvc_outstanding_tool_calls"] = calls

        if not name:
            return updated
        table = runtime_config.get("nvc_tool_ack_tokens")
        if not isinstance(table, Mapping):
            return updated
        candidates = table.get(name)
        if not isinstance(candidates, list) or not candidates:
            return updated
        selected = candidates[random.randrange(len(candidates))]
        if not isinstance(selected, list | tuple) or not selected:
            return updated

        generation = int(updated.get("nvc_tool_ack_generation", 0)) + 1
        prior = updated.get("nvc_tool_ack_batches")
        batches = [batch for batch in prior if isinstance(batch, dict)] if isinstance(prior, list) else []
        batch = {
            "generation": generation,
            "call_id": call_id,
            "name": name,
            "tokens": [int(token_id) for token_id in selected],
        }
        updated["nvc_tool_ack_generation"] = generation
        updated["nvc_tool_ack_batches"] = [*batches, batch]
        updated["nvc_tool_ack_batch"] = batch
        return updated

    def runtime_config_for_function_output(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
        item: Mapping[str, object],
        *,
        history_len: int | None = None,
    ) -> dict[str, object]:
        """Queue a client tool result for frame-locked function-channel injection."""
        del config, history_len
        call_id = item.get("call_id")
        output = item.get("output")
        if not isinstance(call_id, str) or not call_id:
            raise NemotronVoiceChatClientRuntimeConfigError(
                "function_call_output requires call_id",
                code="invalid_function_call_output",
            )
        if not isinstance(output, str):
            raise NemotronVoiceChatClientRuntimeConfigError(
                "function_call_output requires a string output",
                code="invalid_function_call_output",
            )
        return self._queue_function_response(current, output, call_id)

    def runtime_config_for_abandoned_tool_call(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
        abandonment: ToolCallAbandonment,
        *,
        history_len: int,
    ) -> dict[str, object] | None:
        """Queue a terminal notice, but always retire the settled call.

        A full function-response queue must not strand a call that the ledger
        has already settled. If the notice cannot be queued, remove that call's
        outstanding marker and on-hold speech while leaving other pending calls
        and the existing response queue untouched.
        """
        if abandonment.reason not in self.abandoned_tool_call_reasons:
            return None
        origin = abandonment.origin
        item: dict[str, object] = {
            "type": "function_call_output",
            "call_id": origin.call_id,
            "output": abandoned_tool_call_notice(abandonment.reason),
        }
        if origin.name is not None:
            item["name"] = origin.name
        if origin.arguments is not None:
            item["arguments"] = origin.arguments
        try:
            return self.runtime_config_for_function_output(config, current, item, history_len=history_len)
        except DuplexRuntimeConfigError:
            return self._retire_outstanding_call(current, origin.call_id)

    def _retire_outstanding_call(self, current: Mapping[str, object], call_id: str) -> dict[str, object]:
        """Remove one settled call's wait state without touching response batches."""
        runtime = deepcopy(dict(current))
        outstanding = runtime.get("nvc_outstanding_tool_calls")
        calls = [call for call in outstanding if isinstance(call, str)] if isinstance(outstanding, list) else []
        runtime["nvc_outstanding_tool_calls"] = [call for call in calls if call != call_id]
        batches = runtime.get("nvc_tool_ack_batches")
        if isinstance(batches, list):
            runtime["nvc_tool_ack_batches"] = [
                batch for batch in batches if not (isinstance(batch, dict) and batch.get("call_id") == call_id)
            ]
        prior_batch = runtime.get("nvc_tool_ack_batch")
        if isinstance(prior_batch, dict) and prior_batch.get("call_id") == call_id:
            runtime.pop("nvc_tool_ack_batch", None)
        return runtime

    def _queue_function_response(self, current: Mapping[str, object], output: str, call_id: str) -> dict[str, object]:
        """Tokenize one function-channel response and queue it for a later frame."""
        tokenizer_ref = current.get("nvc_tokenizer_ref")
        cached = self._tokenizers.get(str(tokenizer_ref)) if tokenizer_ref else None
        tokenizer = cached[1] if cached is not None else None
        if tokenizer is None:
            raise NemotronVoiceChatClientRuntimeConfigError(
                "Nemotron VoiceChat tokenizer is unavailable for function output",
                code="invalid_function_call_output",
            )
        response_token_ids = list(
            tokenizer.encode(
                _render_tool_response(output),
                add_special_tokens=False,
            )
        )
        if not response_token_ids:
            raise NemotronVoiceChatClientRuntimeConfigError(
                "function_call_output tokenized to an empty response",
                code="invalid_function_call_output",
            )
        runtime = self._retire_outstanding_call(current, call_id)
        generation = int(runtime.get("nvc_function_response_generation", 0)) + 1
        token_ids = [int(token_id) for token_id in response_token_ids]
        batches = runtime.get("nvc_function_response_batches")
        if not isinstance(batches, list):
            batches = []
        if len(batches) >= _MAX_PENDING_FUNCTION_RESPONSE_BATCHES:
            raise NemotronVoiceChatClientRuntimeConfigError(
                "Nemotron VoiceChat received function results faster than the frame-locked "
                f"channel drains them (>{_MAX_PENDING_FUNCTION_RESPONSE_BATCHES} pending batches); "
                "return tool results after the model has consumed the previous one",
                code="function_response_backlog",
            )
        batches = [*batches, {"generation": generation, "token_ids": token_ids}]
        runtime["nvc_function_response_generation"] = generation
        runtime["nvc_function_response_batches"] = batches
        runtime["nvc_function_response_token_count"] = self.native_tool_input_injection_units(current) + len(token_ids)
        return runtime

    def runtime_config_after_model_output(
        self,
        current: Mapping[str, object],
        output_metadata: Mapping[str, object],
    ) -> dict[str, object] | None:
        """Retire batches after the thinker takes ownership of their tokens.

        The generation it took is recorded in the floor (see
        :meth:`_function_response_floor`): a batch is per *request*, and the
        fence a cancelled session moves to is a different request, so the next
        worker session cannot learn from its own state which generations the
        previous one already took.
        """
        consumed = output_metadata.get("nvc_function_response_consumed_generation")
        try:
            consumed_generation = int(consumed)
        except (TypeError, ValueError):
            return None
        if consumed_generation <= 0:
            return None
        batches = current.get("nvc_function_response_batches")
        remaining: list[object] | None = None
        if isinstance(batches, list):
            remaining = [
                batch
                for batch in batches
                if isinstance(batch, dict) and int(batch.get("generation", 0)) > consumed_generation
            ]
        floor = self._function_response_floor(current)
        if consumed_generation <= floor and (remaining is None or len(remaining) == len(batches)):
            return None
        runtime = deepcopy(dict(current))
        runtime["nvc_function_response_floor_generation"] = max(floor, consumed_generation)
        if remaining is not None:
            runtime["nvc_function_response_batches"] = remaining
        return runtime

    @staticmethod
    def _function_response_floor(current: Mapping[str, object]) -> int:
        """Highest generation this session's runtime no longer holds a batch for.

        Everything at or below the floor has left the runtime's queue: the
        thinker took it (reported back as ``nvc_function_response_consumed_generation``)
        or a cancellation dropped it. The worker steps its watermark over the
        floor and over nothing else -- a gap above it is a lost batch, not a
        consumption.
        """
        raw = current.get("nvc_function_response_floor_generation")
        if raw is None:
            return 0
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            # A floor that is present but unreadable is not "no floor": reading
            # it as zero would silently re-open generations the runtime has
            # already dropped and let a stale batch be spoken.
            raise NemotronVoiceChatClientRuntimeConfigError(
                "Nemotron VoiceChat function-response floor must be a nonnegative integer",
                code="invalid_function_call_output",
            )
        return raw

    def retire_pending_function_output(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
        *,
        pending_call_ids: frozenset[str] | None = None,
    ) -> dict[str, object] | None:
        """Drop function batches the cancelled epoch never let the thinker consume.

        ``nvc_function_response_generation`` is left alone: the worker copies
        batches whose generation is above its consumed watermark, so lowering it
        would make a batch that was already taken into model state eligible for
        a second application. The dropped generation is raised onto the floor
        instead -- even when no batch is left to drop, so that a result that was
        accepted and then acknowledged before the cancellation is still named --
        which is what lets the next epoch's worker session step its own
        watermark over that generation with nothing queued, and still refuse a
        generation that neither a batch nor the floor accounts for (a lost
        batch). The next result is therefore contiguous, and the cancelled
        epoch's tokens are not speakable in the next one. Under the keep policy,
        only IDs still pending in the reconciled ledger survive; a settlement
        that raced the epoch bump cannot leave the sampler muted forever.
        """
        keep_pending_calls = (
            resolve_function_call_policy(config.extra_body, FUNCTION_CALL_INTERRUPT_POLICY_KEY) == "keep"
        )
        try:
            generation = int(current.get("nvc_function_response_generation", 0))
        except (TypeError, ValueError) as exc:
            raise NemotronVoiceChatClientRuntimeConfigError(
                "Nemotron VoiceChat cannot retire a function result without a readable generation",
                code="invalid_function_call_output",
            ) from exc
        floor = self._function_response_floor(current)
        batches = current.get("nvc_function_response_batches")
        has_batches = isinstance(batches, list) and bool(batches)
        if not has_batches and generation <= floor:
            # Nothing is queued and the floor already names the newest
            # generation: the runtime already holds what this would write.
            # A pending on-hold batch must still be dropped: the next epoch's
            # worker session has no ack watermark, so it would adopt the old
            # batch and replay the phrase over the new turn.
            if (
                "nvc_tool_ack_batch" in current
                or "nvc_tool_ack_batches" in current
                or "nvc_outstanding_tool_calls" in current
            ):
                runtime = deepcopy(dict(current))
                runtime.pop("nvc_tool_ack_batch", None)
                runtime.pop("nvc_tool_ack_batches", None)
                calls = [call for call in current.get("nvc_outstanding_tool_calls", []) if isinstance(call, str)]
                if keep_pending_calls and pending_call_ids is not None:
                    calls = [call for call in calls if call in pending_call_ids]
                runtime["nvc_outstanding_tool_calls"] = calls if keep_pending_calls else []
                return runtime
            return None
        runtime = deepcopy(dict(current))
        runtime["nvc_function_response_batches"] = []
        runtime["nvc_function_response_floor_generation"] = max(floor, generation)
        calls = [call for call in current.get("nvc_outstanding_tool_calls", []) if isinstance(call, str)]
        if keep_pending_calls and pending_call_ids is not None:
            calls = [call for call in calls if call in pending_call_ids]
        runtime["nvc_outstanding_tool_calls"] = calls if keep_pending_calls else []
        runtime.pop("nvc_tool_ack_batch", None)
        runtime.pop("nvc_tool_ack_batches", None)
        return runtime

    def data_plane_context(
        self,
        *,
        epoch: int,
        turn_id: int,
        active_response_turn_id: int | None,
        active_response_id: str | None,
        auto_responds: bool,
        response_format: str,
        speed: float | None,
        modalities: tuple[str, ...],
    ) -> NemotronVoiceChatDataPlaneContext:
        del active_response_turn_id, active_response_id
        return NemotronVoiceChatDataPlaneContext(
            epoch=epoch,
            turn_id=turn_id,
            auto_responds=auto_responds,
            response_format=response_format,
            speed=speed,
            modalities=modalities,
        )


__all__ = [
    "PRIVATE_RUNTIME_CONFIG_KEYS",
    "NemotronVoiceChatClientRuntimeConfigError",
    "NemotronVoiceChatDuplexPlugin",
]
