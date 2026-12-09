# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""PD (Prefill-Decode) disaggregation helpers.

Mixin for OmniBase — keeps omni.py focused on orchestration.
"""

import logging
import os
import threading
from dataclasses import asdict, is_dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm import SamplingParams

_DEFAULT_MOONCAKE_BOOTSTRAP_PORT = 25201

logger = logging.getLogger(__name__)


class PDDisaggregationMixin:
    """Mixin supplying PD disaggregation helpers to OmniBase."""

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
                return asdict(obj)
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
    def get_mooncake_bootstrap_addr(stage: Any) -> str | None:
        """Return the HTTP bootstrap address advertised by a Mooncake stage."""
        engine_args = getattr(stage, "engine_args", None)
        kv_cfg = getattr(engine_args, "kv_transfer_config", None)
        if kv_cfg is None and hasattr(engine_args, "get"):
            kv_cfg = engine_args.get("kv_transfer_config")

        # Structured stage configs keep vLLM KV transfer settings under the
        # connector config instead of the legacy engine_args projection.
        if kv_cfg is None:
            connector_config = getattr(stage, "connector_config", None)
            kv_cfg = getattr(connector_config, "kv_transfer_config", None)

        kv_cfg_dict = PDDisaggregationMixin._to_dict(kv_cfg, default={}) or {}
        connector = str(kv_cfg_dict.get("kv_connector", "") or "")
        if "mooncake" not in connector.lower():
            # Omni-connector flavor: the KV plane lives under omni_kv_config
            # (connector_config.type = MooncakeStoreConnector) instead of the
            # native kv_transfer_config; keep that shape discoverable here.
            # After pipeline merging omni_kv_config sits in engine_args; on raw
            # stage configs it is a top-level (or OmegaConf) attribute.
            omni_kv_raw = None
            ea = getattr(stage, "engine_args", None)
            if ea is not None:
                omni_kv_raw = getattr(ea, "omni_kv_config", None)
                if omni_kv_raw is None and hasattr(ea, "get"):
                    omni_kv_raw = ea.get("omni_kv_config")
            if omni_kv_raw is None:
                omni_kv_raw = getattr(stage, "omni_kv_config", None)
            omni_kv = PDDisaggregationMixin._to_dict(omni_kv_raw, default={}) or {}
            connector_cfg = PDDisaggregationMixin._to_dict(omni_kv.get("connector_config"), default={}) or {}
            omni_type = str(connector_cfg.get("type", "") or connector_cfg.get("name", "") or "")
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

    def _validate_pd_separation_config(self) -> None:
        """Validate PD stage configurations are consistent."""
        pair = self._get_pd_separation_pair()
        assert pair is not None
        p_id, d_id = pair
        p_stage = self.stage_configs[p_id]
        d_stage = self.stage_configs[d_id]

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
            # PD pair exists but the KV plane is carried by omni_kv_config with
            # per-edge connectors (e.g. MooncakeConnector for P->D, SharedMemory
            # for D->DiT): no native kv_transfer_config to validate against.
            # Only allow that when omni_kv_config is actually present, so a
            # misconfigured stage (nothing to fall back to) still surfaces the
            # validation error instead of being silently skipped.
            # Legacy PD plane carried by per-edge connectors: the resolver moved
            # omni_kv_config into engine_extras, so accept either location.
            # Legacy PD plane carried by per-edge connectors: the resolver moved
            # omni_kv_config into engine_extras / connector_config, so accept
            # any of the historical locations before falling back to the native
            # kv_transfer_config validation error.
            def _has_legacy_plane(stg: Any) -> bool:
                if getattr(stg, "omni_kv_config", None):
                    return True
                if (getattr(stg, "engine_extras", None) or {}).get("omni_kv_config"):
                    return True
                cc = getattr(stg, "connector_config", None)
                if cc is not None:
                    kv = getattr(cc, "omni_kv_config", None)
                    if kv is None and isinstance(cc, dict):
                        kv = cc.get("omni_kv_config")
                    if kv:
                        return True
                ea = getattr(stg, "engine_args", None)
                if ea is not None:
                    val = ea.get("omni_kv_config") if isinstance(ea, dict) else getattr(ea, "omni_kv_config", None)
                    if val:
                        return True
                return False

            logger.debug(
                "PD validation fallback: stage types=%s",
                [type(stg).__name__ for stg in (getattr(self, "stage_configs", []) or [])],
            )
            if any(_has_legacy_plane(stg) for stg in getattr(self, "stage_configs", []) or []):
                return
            raise

        p_role = p_cfg.get("kv_role")
        d_role = d_cfg.get("kv_role")
        if p_role not in ("kv_producer", "kv_both"):
            raise ValueError(f"Prefill stage-{p_id} kv_role must be 'kv_producer' or 'kv_both', got '{p_role}'")
        if d_role not in ("kv_consumer", "kv_both"):
            raise ValueError(f"Decode stage-{d_id} kv_role must be 'kv_consumer' or 'kv_both', got '{d_role}'")

        d_sources = list(getattr(d_stage, "engine_input_source", None) or getattr(d_stage, "input_sources", []) or [])
        if p_id not in d_sources and p_stage.stage_id not in d_sources:
            raise ValueError(f"Decode stage-{d_id} must list prefill stage-{p_id} in engine_input_source")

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

        p_tp = getattr(getattr(p_stage, "engine_args", None), "tensor_parallel_size", 1)
        d_tp = getattr(getattr(d_stage, "engine_args", None), "tensor_parallel_size", 1)
        if p_tp != d_tp:
            raise ValueError(f"PD stages must have matching tensor_parallel_size: prefill={p_tp}, decode={d_tp}")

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
        sp_list.insert(d_id, sp_list[p_id])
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

        from vllm_omni.engine.pd_continuation import PD_RNG_STATE_KEY

        # RNG travels in the handoff envelope, not in Mooncake's parameters.
        decode_kv_params.pop(PD_RNG_STATE_KEY, None)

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
