# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear

from vllm_omni.config.resolver import resolve_omni_config
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3
from vllm_omni.diffusion.models.minimax_h3.npu import lora_expand
from vllm_omni.engine import stage_init_utils
from vllm_omni.entrypoints.cli.serve import OmniServeCommand
from vllm_omni.entrypoints.utils import prepare_stage_config_inputs
from vllm_omni.utils.tracking_parser import TrackingArgumentParser

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "rows,compiling,counts",
    [
        (4104, False, [4104]),
        (4256, False, [1024] * 4 + [160]),
        (4312, False, [1024] * 4 + [216]),
        (5120, False, [5120]),
        (4312, True, [4312]),
    ],
)
def test_default_expand_only_tiles_validated_rows(monkeypatch, rows, compiling, counts):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    monkeypatch.setattr(lora_expand, "_eligible_layout", lambda *args: True)
    calls = []
    addmm = torch.addmm

    def record(dst, a, b, *, out):
        calls.append(len(dst))
        return addmm(dst, a, b, out=out)

    monkeypatch.setattr(torch, "addmm", record)
    y = torch.ones(rows, 8)
    lora_expand.expand_default(y, torch.ones(rows, 2), torch.ones(8, 2))
    assert calls == counts
    assert torch.equal(y, torch.full_like(y, 3))


@pytest.mark.parametrize(
    "enabled,npu,expected,raises,dtype,partition,fused",
    [
        (None, True, "expand_default", False, torch.bfloat16, "fl2va", False),
        (True, True, "expand", False, torch.bfloat16, "fl2va", False),
        (False, True, None, False, torch.bfloat16, "fl2va", False),
        ("yes", True, None, True, torch.bfloat16, "fl2va", False),
        (None, False, None, False, torch.bfloat16, "fl2va", False),
        (None, True, None, False, torch.float16, "fl2va", False),
        (None, True, None, False, torch.bfloat16, "ref2va", False),
        (None, True, None, False, torch.bfloat16, "fl2va", True),
    ],
)
def test_h3_pipeline_installs_expand_hook(
    tmp_path, monkeypatch, mocker, enabled, npu, expected, raises, dtype, partition, fused
):
    model = tmp_path / ("Ref2VA" if partition == "ref2va" else "FL2VA")
    (model / "transformer").mkdir(parents=True)
    (model / "transformer" / "config.json").write_text("{}")
    (model / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "MiniMaxH3Pipeline",
                "_minimax_h3": {"partition": partition, "tasks": ["t2va", partition]},
            }
        )
    )
    parser = TrackingArgumentParser()
    OmniServeCommand().subparser_init(parser.add_subparsers(dest="command"))
    argv = ["serve", str(model), "--omni"]
    if enabled is not None:
        argv.extend(["--additional-config", json.dumps({"minimax_h3_npu_lora_expand": enabled})])
    args = parser.parse_args(argv)
    inputs = prepare_stage_config_inputs(
        str(model), args.get_explicit_kwargs_dict(), trust_remote_code=False, snapshot_model=True
    )
    resolved = resolve_omni_config(
        inputs.model,
        cli_overrides=inputs.kwargs,
        trust_remote_code=inputs.trust_remote_code,
        deploy_config_path=inputs.deploy_config_path,
        stage_overrides=inputs.stage_overrides,
        strategy_config_path=inputs.strategy_config_path,
    )
    (stage,) = resolved.stage_configs
    monkeypatch.setattr(stage_init_utils.current_omni_platform, "get_device_count", lambda: 1)
    metadata = SimpleNamespace(stage_id=0, cfg_kv_collect_func=None, default_sampling_params=None)
    config = stage_init_utils.build_diffusion_config(inputs.model, stage, metadata)
    config.dtype = dtype

    for mod in (linear, parameter):
        monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(linear, "dispatch_unquantized_gemm", lambda *a, **kw: nn.functional.linear)
    monkeypatch.setattr("vllm.distributed.get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda _: "Ascend910B2"))
    )
    monkeypatch.setattr(h3, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        h3, "current_omni_platform", SimpleNamespace(is_npu=lambda: npu, supports_torch_inductor=lambda: False)
    )
    mocker.patch.object(h3.MiniMaxH3Pipeline, "_configure_enrc_partitions")
    if fused:
        monkeypatch.setattr(h3.MiniMaxH3Pipeline, "lora_is_fused", property(lambda self: True))
    for name in ("MiniMaxH3Qwen3VLEncoder", "MiniMaxH3VideoVAE", "MiniMaxH3AudioVAE"):
        mocker.patch.object(h3, name, return_value=nn.Module())
    mocker.patch.object(h3.Qwen2TokenizerFast, "from_pretrained")
    mocker.patch.object(h3.Qwen3VLProcessor, "from_pretrained")

    with set_current_vllm_config(VllmConfig()):
        block = nn.Module()
        block.attn, block.mlp = nn.Module(), nn.Module()
        block.attn.qkv_proj, block.mlp.fc1, block.mlp.fc2 = nn.Module(), nn.Module(), nn.Module()
        block.attn.out_proj = linear.RowParallelLinear(8, 8, bias=False, params_dtype=torch.bfloat16)
        dit = nn.Module()
        dit.blocks = nn.ModuleList([block])
        mocker.patch.object(h3, "MiniMaxH3DiTModel", return_value=dit)
        if raises:
            with pytest.raises(ValueError):
                h3.MiniMaxH3Pipeline(od_config=config)
            return
        h3.MiniMaxH3Pipeline(od_config=config)
        hook = getattr(lora_expand, expected) if expected else None
        for projection in (block.attn.qkv_proj, block.attn.out_proj, block.mlp.fc1, block.mlp.fc2):
            assert vars(projection).get("_omni_lora_expand") is hook
