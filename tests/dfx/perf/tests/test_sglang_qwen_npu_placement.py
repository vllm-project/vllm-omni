# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_manual_qwen_npu_replica_placement():
    pytest.importorskip("sglang_omni")
    from sglang_omni.config import build_process_topology_plan, build_stage_placement_plan, compile_logical_processes
    from sglang_omni.config.resolver import ConfigResolver
    from sglang_omni.config.sources import sources_from_config_file
    from sglang_omni.pipeline.replicas import expand_replica_stages

    path = Path(__file__).parents[1] / "deploy" / "sgl_qwen3_omni_seed_tts_npu_replica2.yaml"
    defaults, patches = sources_from_config_file(str(path))
    config = ConfigResolver(defaults).resolve(patches).config
    logical, stages = compile_logical_processes(config)
    stages, replicas = expand_replica_stages(stages, logical)
    placement = build_stage_placement_plan(config, stages_cfg=stages, replica_instances=replicas.replicas)
    processes = build_process_topology_plan(config, placement, stages_cfg=stages)

    assert placement.stages["thinker"].gpu_ids == (0, 1)
    assert len(processes.tp_stage_to_processes["thinker"]) == 2
    assert placement.stages["talker_ar"].gpu_ids == (2,)
    vocoders = replicas.instances("code2wav")
    assert len(vocoders) == 2
    assert [placement.stages[name].gpu_ids for name in vocoders] == [(2,), (2,)]
    assert len({processes.stage_to_process[name] for name in vocoders}) == 2
    for name in ("thinker", "talker_ar"):
        assert config.stage_named(name).engine.attention_backend == "ascend"
        assert config.stage_named(name).engine.disable_radix_cache is True
