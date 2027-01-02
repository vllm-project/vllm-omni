# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
import weakref
from types import SimpleNamespace

import pytest
from torch import nn

from tests.diffusion.weight_management.offload.conftest import commit, manifest_for, prepare, topology
from vllm_omni.diffusion.weight_management.components import ComponentDecl, bump_weight_generation, declare_components
from vllm_omni.diffusion.weight_management.errors import CommitError
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class GenerationAware:
    def __init__(self, fail=False):
        self.source = lambda: 0
        self.calls = 0
        self.fail = fail

    def bind_weight_generation(self, source):
        self.source = source
        self.calls += 1
        if self.fail:
            self.fail = False
            raise ValueError("cache binding failed")


class Opaque:
    @property
    def __class__(self):
        raise AssertionError("opaque __class__ inspected")

    @__class__.setter
    def __class__(self, value):
        raise AssertionError("opaque __class__ assigned")

    @property
    def bind_weight_generation(self):
        raise AssertionError("opaque descriptor resolved")

    def __getattr__(self, name):
        raise AssertionError("opaque attribute resolved: " + name)


@pytest.mark.parametrize("ordinary", [False, True])
def test_commit_binds_ordinary_cache_once_without_probing_proxy_and_releases_owner(unified, resident, ordinary):
    r = resident
    if ordinary:
        root = r.model.body
        r.model = nn.Module()
        r.model.box = SimpleNamespace(root=root)
        declare_components(r.model, (ComponentDecl("body", "dit", "box.root"),))
        r.catalog = build_catalog(r.model)
        r.plan = r.offloader.plan(r.catalog, topology(), None)
    root = r.model.box.root if ordinary else r.model.body
    cache = GenerationAware()
    root.adaln_cache = cache
    root.cache_alias = cache
    object.__setattr__(root, "opaque", Opaque())
    runtime = commit(r)
    assert cache.calls == 1 and cache.source() == 0
    bump_weight_generation(r.model)
    assert cache.source() == 1
    model_ref = weakref.ref(r.model)
    del r.model
    gc.collect()
    assert model_ref() is not None
    runtime.close()
    assert cache.calls == 2 and cache.source() == 0
    gc.collect()
    assert model_ref() is None


def test_failed_commit_unbinds_every_started_generation_binding(unified, resident):
    r = resident
    first, failing = GenerationAware(), GenerationAware(fail=True)
    r.model.body.first = first
    r.model.body.failing = failing
    tx = prepare(r)
    with pytest.raises(CommitError) as caught:
        tx.commit(manifest_for(r.model, r.catalog))
    assert isinstance(caught.value.__cause__, ValueError)
    tx.abort()
    assert first.calls == failing.calls == 2
    assert first.source() == failing.source() == 0
    assert all("_apply" not in vars(module) for module in r.model.modules())
