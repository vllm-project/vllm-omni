# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from itertools import product

import jsonschema
import pytest

from vllm_omni.diffusion.weight_management.errors import ConfigError
from vllm_omni.diffusion.weight_management.policy import json_schema, parse_policy_document

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_schema_matches_parser_combinations_and_is_returned_without_shared_state():
    schema = json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    for default, mode, transfer, count, units in product(
        (None, "module", "layer", "bad"),
        (None, "module", "layer", "bad"),
        (None, "rank-local", "allgather", "bad"),
        (None, 0, 1, -1, True),
        (None, [], "adaln", "", ["adaln", "adaln"], [""], [1]),
    ):
        setting = {
            key: value
            for key, value in (
                ("mode", mode),
                ("weight_transfer", transfer),
                ("resident_layers", count),
                ("units", units),
            )
            if value is not None
        }
        document: dict[str, object] = {"components": {"dit": setting, "vae": None}}
        if default is not None:
            document["mode"] = default
        try:
            parse_policy_document(document)
        except ConfigError:
            accepted = False
        else:
            accepted = True
        assert validator.is_valid(document) == accepted, document
    schema.clear()
    assert json_schema()["title"] == "diffusion_offload_policy"


@pytest.mark.parametrize(
    "document",
    [
        None,
        [],
        {},
        {"components": {}},
        {"extra": 1, "components": {"dit": None}},
        {"components": {"": None}},
        {"components": {"other": None}},
        {"components": {"dit": []}},
        {"components": {"dit": {"mode": "layer", "extra": 1}}},
    ],
)
def test_schema_matches_structural_rejections(document):
    assert not jsonschema.Draft202012Validator(json_schema()).is_valid(document)
    with pytest.raises(ConfigError):
        parse_policy_document(document)


def test_schema_integer_has_the_documented_numeric_representation_difference():
    document = {"mode": "layer", "components": {"dit": {"resident_layers": 1.0}}}
    assert jsonschema.Draft202012Validator(json_schema()).is_valid(document)
    with pytest.raises(ConfigError, match="non-negative integer"):
        parse_policy_document(document)
