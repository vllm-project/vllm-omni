# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checkpoint selection shared by the offline and online S2V smoke tests."""

import os
from pathlib import Path

import pytest
from huggingface_hub import try_to_load_from_cache
from huggingface_hub.errors import HFValidationError

from tests.helpers.runtime import get_model_prefix


def has_s2v_checkpoint(model: str) -> bool:
    """Check the model index at the path the Omni fixtures will load."""
    prefix = get_model_prefix()
    path = Path(prefix + model)
    index = "modular_model_index.json"
    if prefix or path.is_dir():
        found = (path / index).is_file()
    else:
        try:
            found = isinstance(try_to_load_from_cache(model, index), str)
        except HFValidationError:
            found = False

    if not found and os.environ.get("KANDINSKY_S2V_REQUIRE_WEIGHTS") == "1":
        raise pytest.UsageError(f"Required S2V checkpoint {model} is missing. Expected {index} under {path}.")
    return found
