# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.models.minimax_h3.fasth3_checkpoint import FastH3CheckpointSpec, FastH3OmniCheckpointSpec

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def config():
    rf = SimpleNamespace(parallel={}, image_sparsity=0.9, sparse_type="rf_v3", precision="mix")
    spec = SimpleNamespace(backend="RAINFUSION_ATTN", block_sparse=rf)
    return SimpleNamespace(
        diffusion_attention_config=SimpleNamespace(resolve_with_source=lambda *_: (spec, None)),
        parallel_config=SimpleNamespace(ulysses_degree=2, ring_degree=1, allgather_degree=1),
    )


def test_omni_ref_opt_in(monkeypatch):
    cfg = config()
    omni = FastH3OmniCheckpointSpec()
    monkeypatch.delenv("FASTH3_OMNI_RAINFUSION", raising=False)
    with pytest.raises(ValueError, match="FASTVIDEO_VSA"):
        omni.check_serving_contract(partition="ref2va", od_config=cfg)
    monkeypatch.setenv("FASTH3_OMNI_RAINFUSION", "1")
    omni.check_serving_contract(partition="ref2va", od_config=cfg)
    with pytest.raises(ValueError, match="FASTVIDEO_VSA"):
        FastH3CheckpointSpec().check_serving_contract(partition="fl2va", od_config=cfg)
    with pytest.raises(ValueError, match="task-type"):
        omni.check_serving_contract(partition="fl2va", od_config=cfg)


@pytest.mark.parametrize("bad", ["no_image", "wire", "ring", "cp", "dtype", "local"])
def test_reject_ineligible_ref(monkeypatch, bad):
    monkeypatch.setenv("FASTH3_OMNI_RAINFUSION", "1")
    cfg = config()
    rf = cfg.diffusion_attention_config.resolve_with_source()[0].block_sparse
    if bad == "no_image":
        rf.image_sparsity = 0
    elif bad == "wire":
        rf.parallel["quantized_comm"] = True
    elif bad == "ring":
        cfg.parallel_config.ring_degree = 2
    elif bad == "cp":
        cfg.parallel_config.allgather_degree = 2
    elif bad == "dtype":
        rf.precision = "bf16"
    else:
        cfg.parallel_config.ulysses_degree = 1
    with pytest.raises(ValueError, match="FastH3 Ref requires"):
        FastH3OmniCheckpointSpec().check_serving_contract(partition="ref2va", od_config=cfg)
