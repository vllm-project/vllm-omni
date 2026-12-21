# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.weight_management.components import CatalogEntry, ComponentCatalog, ComponentDecl, TensorDecl
from vllm_omni.diffusion.weight_management.errors import PlanningError

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_catalog_indexes_aliases_without_changing_declaration_order():
    tensor = TensorDecl("dit.weight", ("tied.weight",), "dit", "parameter", (2, 3), torch.float16, (5, 1), True, None)
    dit = CatalogEntry(ComponentDecl("dit", "dit", "dit"), ("dit",), (), (tensor,), (), False, True, (), None)
    audio = CatalogEntry(ComponentDecl("audio", "vae", "audio"), ("audio",), (), (), (), False, True, (), None)
    catalog = ComponentCatalog({"dit": dit, "audio": audio}, ("dit", "audio"), module_owners={"tied": "dit"})
    catalog.require_complete()
    assert tuple(catalog.entries) == ("audio", "dit")
    assert catalog.declaration_order == ("dit", "audio")
    assert catalog.owner("dit.weight") == catalog.owner("tied.weight") == catalog.module_owner("tied") == "dit"
    assert tensor.nbytes == 16
    with pytest.raises(PlanningError, match="unknown"):
        catalog.owner("unknown")


def test_catalog_reports_all_deferred_violations():
    catalog = ComponentCatalog({}, (), ownership_violations=("missing.weight",), dtype_violations=("bad.dtype",))
    with pytest.raises(PlanningError) as caught:
        catalog.require_complete()
    assert "missing.weight" in str(caught.value)
    assert "bad.dtype" in str(caught.value)
