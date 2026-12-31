# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""PD (Prefill-Decode) disaggregation helpers.

Mixin for OmniBase — keeps omni.py focused on orchestration.
"""

import copy
import logging
import os
import threading
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from vllm import SamplingParams

_DEFAULT_MOONCAKE_BOOTSTRAP_PORT = 25201

logger = logging.getLogger(__name__)


def get_pd_decode_stage_index(engine: Any) -> int | None:
    """Return the Decode stage index when engine is PD-disaggregated, else ``None``."""
    get_pair = getattr(engine, "_get_pd_separation_pair", None)
    pair = get_pair() if callable(get_pair) else getattr(engine, "_pd_separation_pair", None)
    if pair is None:
        return None
    return pair[1]


class PDDisaggregationMixin:
    """Mixin supplying PD disaggregation helpers to OmniBase."""

    stage_configs: Any
    _name: str

    def _get_pd_separation_pair(self) -> tuple[int, int] | None:
        """PD prefill/decode indices when ``_init_pd_state`` ran; else ``None``.

        Partial test doubles may skip ``OmniBase.__init__``; treat missing state as
        no PD disaggregation instead of raising ``AttributeError``.
        """
        return getattr(self, "_pd_separation_pair", None)

    def _init_pd_state(self) -> None:
        """Initialise PD disaggregation state."""
        self._pd_separation_pair: tuple[int, int] | None = self.detect_pd_separation_from_stage_configs(
            self.stage_configs
        )
        self._pd_connector_info: dict[str, Any] | None = None
        self._pd_kv_params_by_req: dict[str, dict[str, Any]] = {}
        self._pd_kv_params_lock = threading.Lock()
        if self._pd_separation_pair is not None:
            self._validate_pd_separation_config()
            self._pd_connector_info = self._get_pd_connector_info()
            p_id, d_id = self._pd_separation_pair
            logger.info(
                "[%s] PD disaggregation detected: prefill=stage-%d, decode=stage-%d",
                self._name,
                p_id,
                d_id,
            )

    @staticmethod
    def detect_pd_separation_from_stage_configs(stage_configs: list[Any]) -> tuple[int, int] | None:
        """Scan stage configs for a prefill/decode pair.

        Returns:
            (prefill_idx, decode_idx) if one pair exists, None if not found.

        Raises:
            ValueError: if multiple candidate PD pairs are found.
        """
        prefill_by_id: dict[int, int] = {}
        decode_indices: list[int] = []
        for i, stage in enumerate(stage_configs):
            pd_role = getattr(stage, "pd_role", None)
            pd_role_value = getattr(pd_role, "value", pd_role)
            is_prefill = pd_role_value == "prefill"
            is_decode = pd_role_value == "decode"

            # Keep the community boolean markers as a compatibility fallback
            # until their structured-config projection is implemented.
            if pd_role_value is None:
                is_prefill = bool(getattr(stage, "is_prefill_only", False))
                is_decode = bool(getattr(stage, "is_decode_only", False))

            if is_prefill:
                prefill_by_id[i] = i
                sid = getattr(stage, "stage_id", i)
                if sid != i:
                    prefill_by_id[sid] = i
            if is_decode:
                decode_indices.append(i)

        pd_pairs: list[tuple[int, int]] = []
        for j in decode_indices:
            decode_stage = stage_configs[j]
            source_ids = getattr(decode_stage, "engine_input_source", None)
            if source_ids is None:
                source_ids = getattr(decode_stage, "input_sources", [])
            for src in source_ids:
                if src in prefill_by_id:
                    pd_pairs.append((prefill_by_id[src], j))
                    break

        if len(pd_pairs) > 1:
            raise ValueError(
                f"Multiple PD pairs detected ({pd_pairs}); only a single PD pair per pipeline is supported"
            )
        return pd_pairs[0] if pd_pairs else None

    @staticmethod
    def _to_dict(obj: Any, default: Any = None) -> dict[str, Any] | None:
        """Convert obj to a plain dict, trying several strategies."""
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj
        if is_dataclass(obj):
            try:
                return asdict(cast(Any, obj))
            except Exception:
                return default
        for attr in ("model_dump", "dict"):
            if hasattr(obj, attr):
                try:
                    return getattr(obj, attr)()
                except Exception:
                    pass
        if hasattr(obj, "items"):
            try:
                return dict(obj)
            except Exception:
                pass
        try:
            return dict(obj)
        except Exception:
            try:
                return vars(obj)
            except Exception:
                logger.debug("Unable to convert %s to dict", type(obj))
                return default

    def _kv_cfg_to_dict(self, kv_cfg: Any) -> dict[str, Any]:
        return self._to_dict(kv_cfg, default={}) or {}

    def _normalize_kv_transfer_params(self, kv_params: Any) -> dict[str, Any] | None:
        return self._to_dict(kv_params)

    @staticmethod
    def _stage_tensor_parallel_size(stage: Any) -> int:
        """Return the effective TP size from structured or legacy stage configs."""
        for holder in (getattr(stage, "parallel_config", None), getattr(stage, "engine_args", None)):
            if holder is None:
                continue
            tp = getattr(holder, "tensor_parallel_size", None)
            if tp is None and hasattr(holder, "get"):
                tp = holder.get("tensor_parallel_size")
            if tp is not None:
                return int(tp)
        return 1

    @staticmethod
    def get_mooncake_bootstrap_addr(stage: Any) -> str | None:
        """Return the HTTP bootstrap address advertised by a Mooncake stage."""
        engine_args = getattr(stage, "engine_args", None)
        kv_cfg = getattr(engine_args, "kv_transfer_config", None)
        if kv_cfg is None and engine_args is not None and hasattr(engine_args, "get"):
            kv_cfg = engine_args.get("kv_transfer_config")

        # Structured stage configs keep vLLM KV transfer settings under the
        # connector config instead of the legacy engine_args projection.
        if kv_cfg is None:
            connector_config = getattr(stage, "connector_config", None)
            kv_cfg = getattr(connector_config, "kv_transfer_config", None)

        kv_cfg_dict = PDDisaggregationMixin._to_dict(kv_cfg, default={}) or {}
        connector = str(kv_cfg_dict.get("kv_connector", "") or "")
        omni_kv = PDDisaggregationMixin._get_omni_kv_plane(stage)
        if "mooncake" not in connector.lower():
            # Omni-connector flavor: the KV plane lives under omni_kv_config
            # (connector_config.type = MooncakeStoreConnector) instead of the
            # native kv_transfer_config.
            omni_type = PDDisaggregationMixin._omni_connector_type(omni_kv)
            if "mooncake" in omni_type.lower():
                connector = omni_type
            else:
                return None

        extra_cfg = (
            PDDisaggregationMixin._to_dict(
                kv_cfg_dict.get("kv_connector_extra_config"),
                default={},
            )
            or {}
        )

        runtime = getattr(stage, "runtime", None)
        if runtime is None:
            runtime = getattr(stage, "runtime_config", None)
        runtime_dict = PDDisaggregationMixin._to_dict(runtime, default={}) or {}
        stage_env = PDDisaggregationMixin._to_dict(runtime_dict.get("env"), default={}) or {}

        bootstrap_port = extra_cfg.get("mooncake_bootstrap_port")
        if bootstrap_port is None:
            bootstrap_port = omni_kv.get("mooncake_bootstrap_port")
        if bootstrap_port is None:
            bootstrap_port = stage_env.get("VLLM_MOONCAKE_BOOTSTRAP_PORT")
        if bootstrap_port is None:
            bootstrap_port = os.getenv(
                "VLLM_MOONCAKE_BOOTSTRAP_PORT",
                str(_DEFAULT_MOONCAKE_BOOTSTRAP_PORT),
            )

        kv_ip = kv_cfg_dict.get("kv_ip") or stage_env.get("VLLM_HOST_IP") or os.getenv("VLLM_HOST_IP")
        if not kv_ip:
            kv_ip = "127.0.0.1"
        return f"http://{kv_ip}:{bootstrap_port}"

    @staticmethod
    def _get_omni_kv_plane(stage: Any) -> dict[str, Any]:
        """Return the per-edge ``omni_kv_config`` carried by *stage*, if any."""
        candidates = (
            stage,
            getattr(stage, "config", None),
            getattr(stage, "stage_config", None),
            getattr(stage, "engine_extras", None),
            getattr(stage, "connector_config", None),
            getattr(stage, "engine_args", None),
            getattr(stage, "yaml_engine_args", None),
        )
        for holder in candidates:
            if holder is None:
                continue
            if isinstance(holder, Mapping):
                raw = holder.get("omni_kv_config")
            else:
                raw = getattr(holder, "omni_kv_config", None)
            if raw:
                return PDDisaggregationMixin._to_dict(raw, default={}) or {}
        # Unit-test/config-dict stubs keep the original mapping here.
        raw_cfg = getattr(stage, "_config_dict", None)
        if isinstance(raw_cfg, Mapping) and raw_cfg.get("omni_kv_config"):
            return PDDisaggregationMixin._to_dict(raw_cfg["omni_kv_config"], default={}) or {}
        return {}

    @staticmethod
    def _omni_connector_type(omni_cfg: Mapping[str, Any]) -> str:
        connector = omni_cfg.get("connector_config") or {}
        if isinstance(connector, Mapping):
            return str(connector.get("type") or connector.get("name") or "")
        return str(getattr(connector, "type", "") or getattr(connector, "name", "") or "")

    def _get_stage_by_stage_id(self, stage_id: Any) -> Any | None:
        for index, stage in enumerate(self.stage_configs):
            candidate_id = getattr(stage, "stage_id", index)
            if str(candidate_id) == str(stage_id):
                return stage
        return None

    def _validate_omni_pd_downstream_plane(self, p_id: Any, d_id: Any, d_cfg: dict[str, Any]) -> None:
        need_send = bool(d_cfg.get("need_send_cache"))
        target_id = d_cfg.get("omni_to_stage")
        if target_id is None:
            if need_send:
                raise ValueError(
                    f"Decode stage-{d_id} omni_kv_config sets need_send_cache=true but has no omni_to_stage"
                )
            return
        if str(target_id) == str(d_id):
            if need_send:
                raise ValueError(f"Decode stage-{d_id} omni_to_stage={target_id!r} must point to a downstream stage")
            return
        if str(target_id) == str(p_id):
            raise ValueError(f"Decode stage-{d_id} omni_to_stage={target_id!r} must not point to prefill stage-{p_id}")

        target_stage = self._get_stage_by_stage_id(target_id)
        if target_stage is None:
            raise ValueError(f"Decode stage-{d_id} omni_to_stage={target_id!r} has no matching downstream stage")
        if not need_send:
            raise ValueError(f"Decode stage-{d_id} omni_kv_config must set need_send_cache=true for stage-{target_id}")

        send_cfg = self._to_dict(d_cfg.get("send_connector_config"), default={}) or {}
        send_type = str(send_cfg.get("type") or send_cfg.get("name") or "")
        if not send_type:
            raise ValueError(
                f"Decode stage-{d_id} omni_kv_config requires send_connector_config.type for stage-{target_id}"
            )

        target_cfg = self._get_omni_kv_plane(target_stage)
        if not target_cfg:
            raise ValueError(f"Downstream stage-{target_id} has no omni_kv_config for Decode stage-{d_id}")
        if not target_cfg.get("need_recv_cache"):
            raise ValueError(f"Downstream stage-{target_id} omni_kv_config must set need_recv_cache=true")
        target_from = target_cfg.get("omni_from_stage")
        if target_from is not None and str(target_from) != str(d_id):
            raise ValueError(
                f"Downstream stage-{target_id} omni_from_stage={target_from!r} does not match Decode stage-{d_id}"
            )

        target_type = self._omni_connector_type(target_cfg)
        if target_type != send_type:
            raise ValueError(
                f"Decode stage-{d_id} send connector '{send_type}' does not match downstream "
                f"stage-{target_id} receive connector '{target_type}'"
            )

    def _validate_omni_pd_plane(self, p_stage: Any, d_stage: Any, p_cfg: dict[str, Any], d_cfg: dict[str, Any]) -> None:
        """Validate the per-edge Mooncake/shared-memory PD plane.

        The native ``kv_transfer_config`` checks cannot see this flavor: the
        P->D edge is expressed by ``omni_kv_config`` instead. Validate the same
        invariants here so a typo in the deployed YAML fails at startup rather
        than as a receive timeout on the first request.
        """
        p_id, d_id = p_stage.stage_id, d_stage.stage_id
        if not p_cfg:
            raise ValueError(f"Prefill stage-{p_id} is marked for PD but has no omni_kv_config")
        if not d_cfg:
            raise ValueError(f"Decode stage-{d_id} is marked for PD but has no omni_kv_config")
        if not p_cfg.get("need_send_cache"):
            raise ValueError(f"Prefill stage-{p_id} omni_kv_config must set need_send_cache=true")
        if p_cfg.get("omni_from_stage") is None or p_cfg.get("omni_to_stage") is None:
            raise ValueError(f"Prefill stage-{p_id} omni_kv_config must set omni_from_stage and omni_to_stage")
        if not d_cfg.get("need_recv_cache"):
            raise ValueError(f"Decode stage-{d_id} omni_kv_config must set need_recv_cache=true")

        target = d_cfg.get("omni_from_stage")
        # D can carry two edges: receive P->D (omni_from_stage == p_id) or
        # send D->DiT (omni_from_stage == d_id, omni_to_stage == DiT id).
        if target is not None and str(target) not in (str(p_id), str(d_id)):
            raise ValueError(
                f"Decode stage-{d_id} omni_from_stage={target!r} is neither "
                f"the prefill stage-{p_id} nor decode stage-{d_id}"
            )
        target = p_cfg.get("omni_to_stage")
        if target is not None and str(target) != str(d_id):
            raise ValueError(f"Prefill stage-{p_id} omni_to_stage={target!r} does not match decode stage-{d_id}")

        p_conn = self._omni_connector_type(p_cfg)
        d_conn = self._omni_connector_type(d_cfg)
        if not p_conn or not d_conn:
            raise ValueError(
                f"PD omni_kv_config requires connector_config.type on both stages ({p_conn!r}, {d_conn!r})"
            )
        if p_conn != d_conn:
            raise ValueError(f"PD connector mismatch: prefill uses '{p_conn}', decode uses '{d_conn}'")

        self._validate_omni_pd_downstream_plane(p_id, d_id, d_cfg)

    def _validate_pd_separation_config(self) -> None:
        """Validate PD stage configurations are consistent."""
        pair = self._get_pd_separation_pair()
        assert pair is not None
        p_id, d_id = pair
        p_stage = self.stage_configs[p_id]
        d_stage = self.stage_configs[d_id]

        d_sources = list(getattr(d_stage, "engine_input_source", None) or getattr(d_stage, "input_sources", []) or [])
        if p_id not in d_sources and p_stage.stage_id not in d_sources:
            raise ValueError(f"Decode stage-{d_id} must list prefill stage-{p_id} in engine_input_source")

        p_tp = self._stage_tensor_parallel_size(p_stage)
        d_tp = self._stage_tensor_parallel_size(d_stage)
        if p_tp != d_tp:
            raise ValueError(f"PD stages must have matching tensor_parallel_size: prefill={p_tp}, decode={d_tp}")

        def _get_kv_cfg(stage: Any) -> dict[str, Any]:
            ea = getattr(stage, "engine_args", None)
            cfg = getattr(ea, "kv_transfer_config", None) if ea is not None else None
            if cfg is None and ea is not None and hasattr(ea, "get"):
                cfg = ea.get("kv_transfer_config", None)
            if cfg is None:
                # New stage-config schema carries native kv_transfer_config on
                # connector_config (legacy schema used engine_args / a plain dict).
                connector_config = getattr(stage, "connector_config", None)
                cfg = getattr(connector_config, "kv_transfer_config", None)
            if cfg is None:
                raise ValueError(f"Stage-{stage.stage_id} is marked for PD but has no 'kv_transfer_config'")
            cfg_dict = self._kv_cfg_to_dict(cfg)
            if not cfg_dict:
                raise ValueError(f"Stage-{stage.stage_id} kv_transfer_config could not be parsed")
            return cfg_dict

        try:
            p_cfg = _get_kv_cfg(p_stage)
            d_cfg = _get_kv_cfg(d_stage)
        except ValueError:
            # Legacy/omni per-edge connector flavor: the KV plane lives under
            # omni_kv_config, not native kv_transfer_config. Validate that plane
            # explicitly instead of silently skipping startup checks.
            p_omni = self._get_omni_kv_plane(p_stage)
            d_omni = self._get_omni_kv_plane(d_stage)
            if not p_omni and not d_omni:
                raise
            self._validate_omni_pd_plane(p_stage, d_stage, p_omni, d_omni)
            return

        p_role = p_cfg.get("kv_role")
        d_role = d_cfg.get("kv_role")
        if p_role not in ("kv_producer", "kv_both"):
            raise ValueError(f"Prefill stage-{p_id} kv_role must be 'kv_producer' or 'kv_both', got '{p_role}'")
        if d_role not in ("kv_consumer", "kv_both"):
            raise ValueError(f"Decode stage-{d_id} kv_role must be 'kv_consumer' or 'kv_both', got '{d_role}'")

        p_conn = p_cfg.get("kv_connector")
        d_conn = d_cfg.get("kv_connector")
        if p_conn != d_conn:
            raise ValueError(f"PD connector mismatch: prefill uses '{p_conn}', decode uses '{d_conn}'")
        if not p_conn:
            raise ValueError("PD requires kv_connector in kv_transfer_config")

        for key in ("kv_buffer_device", "kv_buffer_size"):
            p_val = p_cfg.get(key)
            d_val = d_cfg.get(key)
            if p_val is not None and d_val is not None and p_val != d_val:
                raise ValueError(f"PD {key} mismatch: prefill='{p_val}', decode='{d_val}'")

    def _get_pd_connector_info(self) -> dict[str, Any] | None:
        """Extract prefill engine KV connector info."""
        pair = self._get_pd_separation_pair()
        if pair is None:
            return None

        p_id, _ = pair
        p_stage = self.stage_configs[p_id]

        bootstrap_addr = self.get_mooncake_bootstrap_addr(p_stage)
        if bootstrap_addr is None:
            return {}
        return {"prefill_bootstrap_addr": bootstrap_addr}

    _PD_DECODE_CONTRACT_FIELDS = (
        "seed",
        "detokenize",
        "skip_special_tokens",
        "include_stop_str_in_output",
        "stop",
        "stop_token_ids",
        "spaces_between_special_tokens",
    )

    @classmethod
    def _clone_sampling_params_with_decode_contract(cls, user_params, decode_default):
        """Clone a bare logical AR param while retaining Decode-owned defaults.

        The bare Python API accepts a fully constructed ``SamplingParams`` and
        therefore has no explicit "field omitted" marker. A field is treated as
        omitted when it still equals a fresh ``SamplingParams`` default. Only
        Decode-owned output/continuation contract fields are filled from the
        YAML default; core request controls (temperature, max_tokens, penalties,
        ...) remain exactly what the caller supplied. This mirrors how the HTTP
        path preserves YAML defaults and lets a request override them.
        """
        from vllm.sampling_params import SamplingParams

        if isinstance(user_params, SamplingParams) and isinstance(decode_default, SamplingParams):
            fields = {name: copy.deepcopy(getattr(user_params, name)) for name in user_params.__struct_fields__}
            baseline = SamplingParams()
            for name in cls._PD_DECODE_CONTRACT_FIELDS:
                if getattr(user_params, name) == getattr(baseline, name):
                    fields[name] = copy.deepcopy(getattr(decode_default, name))
            if fields.get("stop") and not fields.get("detokenize"):
                if getattr(user_params, "stop") != getattr(baseline, "stop"):
                    # Caller-supplied stop strings require detokenization.
                    fields["detokenize"] = True
                else:
                    # Do not inherit Decode stop strings while detokenization is off.
                    fields["stop"] = []

            # Decode owns the PD handoff contract; request extra_args add to it.
            merged_extra = dict(user_params.extra_args or {})
            merged_extra.update(decode_default.extra_args or {})
            fields["extra_args"] = copy.deepcopy(merged_extra) if merged_extra else None

            # Let __post_init__ rebuild caches derived from the merged values.
            for derived in ("output_text_buffer_length", "_all_stop_token_ids", "_stop_token_ids_set"):
                fields.pop(derived, None)
            if fields.get("skip_reading_prefix_cache") is None:
                fields.pop("skip_reading_prefix_cache", None)
            return SamplingParams(**fields)

        if hasattr(user_params, "clone"):
            return user_params.clone()
        return copy.deepcopy(user_params)

    @staticmethod
    def _resolve_pd_sampling_params(sampling_params_list: list, pair: tuple[int, int] | None) -> list:
        """D owns logical AR defaults and request overrides; P derives a copy.

        Apply both to exposed defaults and at submission, so independently
        configured P sampling defaults cannot silently win over D's settings.
        Transport-only changes are applied later by prefill preparation.
        """
        from vllm_omni.engine.pd_continuation import PD_RESUME_KEY

        result = list(sampling_params_list)
        if pair is not None:
            p_id, d_id = pair
            decode_params = result[d_id]
            if (decode_params.extra_args or {}).get(PD_RESUME_KEY):
                result[p_id] = decode_params.clone()
        return result

    @staticmethod
    def _prepare_prefill_sampling_params(req_id: str, sp: "SamplingParams") -> "SamplingParams":
        sp = sp.clone()
        from vllm_omni.engine.pd_continuation import PD_PREFILL_KEY, PD_RESUME_KEY, validate_pd_sampling

        if (sp.extra_args or {}).get(PD_RESUME_KEY):
            validate_pd_sampling(sp)
            sp.extra_args = dict(sp.extra_args or {})
            sp.extra_args[PD_PREFILL_KEY] = True
            sp.extra_args["kv_transfer_params"] = {
                **(PDDisaggregationMixin._to_dict(sp.extra_args.get("kv_transfer_params")) or {}),
                "do_remote_decode": True,
                "do_remote_prefill": False,
                "transfer_id": f"xfer-{req_id}",
            }
            # The scheduler ends the producer after ONE sample. Preserve the
            # logical min/max/EOS masks; the transport's finish reason is length.
            # Stop strings are evaluated by D against the original parameters.
            sp.stop = []
            sp.detokenize = False
            return sp
        sp.max_tokens = 1
        if hasattr(sp, "min_tokens"):
            try:
                sp.min_tokens = 1
            except Exception:
                pass
        # MooncakeConnector cancels KV transfer unless finish_reason='length'
        sp.stop = []
        sp.stop_token_ids = []
        # vLLM 0.35 caches this set on SamplingParams at construction time.
        if hasattr(sp, "_stop_token_ids_set"):
            sp._stop_token_ids_set = frozenset()
        sp.include_stop_str_in_output = False
        if sp.extra_args is None:
            sp.extra_args = {}
        kv_params = PDDisaggregationMixin._to_dict(sp.extra_args.get("kv_transfer_params"))
        merged: dict[str, Any] = {}
        if kv_params:
            merged.update(kv_params)
        merged.update(
            {
                "do_remote_decode": True,
                "do_remote_prefill": False,
                "transfer_id": f"xfer-{req_id}",
            }
        )
        sp.extra_args["kv_transfer_params"] = merged
        logger.debug("[PD] prefill SP: req=%s kv_transfer_params=%s", req_id, merged)
        return sp

    def _pop_pd_kv_params(self, req_id: str, fallback: Any | None = None) -> dict[str, Any] | None:
        kv_params = self._normalize_kv_transfer_params(fallback)
        with self._pd_kv_params_lock:
            stored = self._pd_kv_params_by_req.pop(req_id, None)
        if kv_params is None:
            kv_params = stored
        return kv_params

    def _drop_pd_kv_params(self, req_id: str) -> None:
        with self._pd_kv_params_lock:
            self._pd_kv_params_by_req.pop(req_id, None)

    def _extract_kv_transfer_params(self, engine_outputs: Any) -> dict[str, Any] | None:
        """Extract kv_transfer_params from engine outputs (if available)."""
        outputs = engine_outputs if isinstance(engine_outputs, list) else [engine_outputs]
        for output in outputs:
            kv_params = getattr(output, "kv_transfer_params", None)
            if kv_params is not None:
                return self._normalize_kv_transfer_params(kv_params)
        return None

    def _is_pd_routing(self, stage_id: int, next_stage_id: int) -> bool:
        """True when edge stage_id → next_stage_id is the prefill→decode boundary."""
        pair = self._get_pd_separation_pair()
        return pair is not None and pair == (stage_id, next_stage_id)

    def _maybe_expand_sampling_params(self, sampling_params_list: list) -> list:
        """Auto-duplicate thinker SP for decode stage when user provides N-1 params."""
        pair = self._get_pd_separation_pair()
        if pair is None:
            return sampling_params_list
        if len(sampling_params_list) != len(self.stage_configs) - 1:
            return sampling_params_list
        p_id, d_id = pair
        sp_list = list(sampling_params_list)
        decode_default = None
        defaults = getattr(self, "default_sampling_params_list", None)
        if isinstance(defaults, list) and d_id < len(defaults):
            decode_default = defaults[d_id]
        if decode_default is not None:
            decode_params = self._clone_sampling_params_with_decode_contract(sp_list[p_id], decode_default)
        elif hasattr(sp_list[p_id], "clone"):
            decode_params = sp_list[p_id].clone()
        else:
            decode_params = copy.deepcopy(sp_list[p_id])
        sp_list.insert(d_id, decode_params)
        return sp_list

    def _build_decode_kv_params(
        self,
        req_id: str,
        sp_next: "SamplingParams",
        prefill_kv_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build decode-side kv_transfer_params dict."""
        decode_kv_params: dict[str, Any] = {
            "do_remote_decode": False,
            "do_remote_prefill": True,
            "transfer_id": f"xfer-{req_id}",
        }

        if sp_next.extra_args:
            existing = self._normalize_kv_transfer_params(sp_next.extra_args.get("kv_transfer_params"))
            if existing:
                decode_kv_params.update(existing)

        if self._pd_connector_info:
            baddr = self._pd_connector_info.get("prefill_bootstrap_addr")
            if baddr is not None and "remote_bootstrap_addr" not in decode_kv_params:
                decode_kv_params["remote_bootstrap_addr"] = baddr

        if prefill_kv_params:
            decode_kv_params.update(prefill_kv_params)

        decode_kv_params["do_remote_prefill"] = True
        decode_kv_params["do_remote_decode"] = False
        if not decode_kv_params.get("transfer_id"):
            decode_kv_params["transfer_id"] = f"xfer-{req_id}"

        return decode_kv_params

    def _prepare_pd_decode_routing(
        self,
        req_id: str,
        prompt: Any,
        sp_template: "SamplingParams",
        prefill_kv_fallback: Any | None = None,
        engine_outputs: Any | None = None,
    ) -> tuple[list, "SamplingParams"]:
        """Prepare next_inputs and sampling params for prefill→decode routing.

        Used by both sync (omni.py) and async (async_omni.py) paths.

        Returns:
            (next_inputs, sp_next) ready to submit to the decode stage.
        """
        next_inputs = [prompt] if not isinstance(prompt, list) else prompt

        sp_next = sp_template.clone()
        if sp_next.extra_args is None:
            sp_next.extra_args = {}

        if engine_outputs is not None:
            prefill_kv = self._extract_kv_transfer_params(engine_outputs)
        else:
            prefill_kv = self._pop_pd_kv_params(req_id, prefill_kv_fallback)

        decode_kv_params = self._build_decode_kv_params(req_id, sp_next, prefill_kv)
        sp_next.extra_args["kv_transfer_params"] = decode_kv_params

        logger.debug(
            "[PD] routing req=%s, remote_request_id=%s",
            req_id,
            decode_kv_params.get("remote_request_id", "NOT SET"),
        )
        if "remote_request_id" not in decode_kv_params:
            logger.warning(
                "[PD] remote_request_id is not set for req %s; forwarding connector metadata without field validation",
                req_id,
            )

        return next_inputs, sp_next
