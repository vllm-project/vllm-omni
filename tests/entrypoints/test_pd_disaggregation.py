# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Frontend validation and sampling for prefill/decode disaggregation."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from vllm import SamplingParams

from vllm_omni.entrypoints.pd_utils import PDDisaggregationMixin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Frontend(PDDisaggregationMixin):
    _name = "test"

    def __init__(self, *stages):
        self._stages = list(stages)
        self._init_pd_state()

    @property
    def stage_configs(self):
        return self._stages


def _stage(stage_id, role=None, sources=()):
    return SimpleNamespace(
        stage_id=stage_id,
        is_prefill_only=role == "kv_producer",
        is_decode_only=role == "kv_consumer",
        engine_input_source=list(sources),
        engine_args=SimpleNamespace(
            tensor_parallel_size=2,
            kv_transfer_config={"kv_connector": "MooncakeConnector", "kv_role": role},
        ),
    )


@pytest.fixture
def pair():
    return _stage(0, "kv_producer"), _stage(1, "kv_consumer", [0])


def test_no_connected_pair_keeps_sampling_params():
    params = [SamplingParams()]
    for frontend in (_Frontend(_stage(0), _stage(1)), _Frontend(_stage(0, "kv_producer"), _stage(1, "kv_consumer"))):
        assert frontend._get_pd_separation_pair() is None
        assert frontend._maybe_expand_sampling_params(params) is params


def test_multiple_pairs_rejected(pair):
    with pytest.raises(ValueError, match="Multiple PD pairs"):
        _Frontend(*pair, _stage(2, "kv_consumer", [0]))


@pytest.mark.parametrize("source", [1, 10])
def test_expand_missing_decode_params_by_index_or_stage_id(source):
    frontend = _Frontend(_stage(0), _stage(10, "kv_producer"), _stage(20, "kv_consumer", [source]), _stage(30))
    assert frontend._get_pd_separation_pair() == (1, 2)
    params = [SamplingParams(max_tokens=n) for n in (5, 42, 10)]
    expanded = frontend._maybe_expand_sampling_params(params)
    assert [sp.max_tokens for sp in expanded] == [5, 42, 42, 10]
    assert len(params) == 3
    assert frontend._maybe_expand_sampling_params(expanded) is expanded


@pytest.mark.parametrize(
    ("field", "prefill", "decode", "error"),
    [
        ("kv_connector", "MooncakeConnector", "NixlConnector", "connector mismatch"),
        ("kv_connector", None, None, "requires kv_connector"),
        ("kv_role", "kv_consumer", "kv_consumer", "Prefill stage-0 kv_role"),
        ("kv_role", "kv_producer", "kv_producer", "Decode stage-1 kv_role"),
        ("kv_buffer_device", "cuda", "cpu", "kv_buffer_device mismatch"),
        ("kv_buffer_size", 1024, 2048, "kv_buffer_size mismatch"),
    ],
)
def test_incompatible_kv_configs(pair, field, prefill, decode, error):
    pair[0].engine_args.kv_transfer_config[field] = prefill
    pair[1].engine_args.kv_transfer_config[field] = decode
    with pytest.raises(ValueError, match=error):
        _Frontend(*pair)


def test_missing_transfer_config(pair):
    pair[0].engine_args.kv_transfer_config = None
    with pytest.raises(ValueError, match="Stage-0.*kv_transfer_config"):
        _Frontend(*pair)


def test_mismatched_tensor_parallel_sizes(pair):
    pair[1].engine_args.tensor_parallel_size = 1
    with pytest.raises(ValueError, match="matching tensor_parallel_size"):
        _Frontend(*pair)


def test_prefill_preserves_decode_settings_and_merges_transfer_params(pair):
    frontend = _Frontend(*pair)
    params = SamplingParams(
        max_tokens=42,
        min_tokens=2,
        stop=["END"],
        stop_token_ids=[123],
        include_stop_str_in_output=True,
        extra_args={"custom": 7, "kv_transfer_params": {"custom_kv": 8, "do_remote_prefill": True}},
    )
    prefill = frontend._prepare_prefill_sampling_params("req", params)
    assert prefill.max_tokens == prefill.min_tokens == 1
    assert not prefill.stop and not prefill.stop_token_ids
    assert not prefill.include_stop_str_in_output
    assert prefill.extra_args == {
        "custom": 7,
        "kv_transfer_params": {
            "custom_kv": 8,
            "do_remote_prefill": False,
            "do_remote_decode": True,
            "transfer_id": "xfer-req",
        },
    }
    assert (params.max_tokens, params.min_tokens) == (42, 2)
    assert params.stop == ["END"] and params.stop_token_ids == [123]
    assert params.include_stop_str_in_output
    assert params.extra_args == {"custom": 7, "kv_transfer_params": {"custom_kv": 8, "do_remote_prefill": True}}


def test_dataclass_kv_config_and_default_transfer_params(pair):
    @dataclass
    class KVConfig:
        kv_connector: str = "MooncakeConnector"
        kv_role: str = "kv_both"

    pair[0].engine_args.kv_transfer_config = KVConfig()
    frontend = _Frontend(*pair)
    prefill = frontend._prepare_prefill_sampling_params("req", SamplingParams())
    assert prefill.extra_args["kv_transfer_params"]["transfer_id"] == "xfer-req"
