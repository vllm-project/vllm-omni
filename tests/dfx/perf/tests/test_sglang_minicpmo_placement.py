# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the manual Seed-TTS deployments with SGLang-Omni's CPU topology planner."""

from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

pytest.importorskip("sglang_omni")


@pytest.mark.parametrize(
    ("platform", "code2wav_devices"),
    [("h100", [0, 0]), ("h100_spec", [0, 0]), ("ascend", [1])],
)
def test_minicpm_seed_tts_process_placement(platform, code2wav_devices):
    from sglang_omni.config import build_process_topology_plan, build_stage_placement_plan, compile_logical_processes
    from sglang_omni.config.resolver import ConfigResolver
    from sglang_omni.config.sources import sources_from_config_file
    from sglang_omni.pipeline.replicas import expand_replica_stages

    path = Path(__file__).parents[1] / "deploy" / f"sgl_minicpmo_seed_tts_{platform}.yaml"
    defaults, patches = sources_from_config_file(str(path))
    config = ConfigResolver(defaults).resolve(patches).config
    logical, stages = compile_logical_processes(config)
    stages, replicas = expand_replica_stages(stages, logical)
    placement = build_stage_placement_plan(config, stages_cfg=stages, replica_instances=replicas.replicas)
    processes = build_process_topology_plan(config, placement, stages_cfg=stages)
    vocoders = replicas.instances("code2wav")
    assert [placement.stages[name].gpu_ids for name in vocoders] == [(device,) for device in code2wav_devices]
    for name in ("thinker", "talker"):
        assert replicas.instances(name) == (name,)
        assert placement.stages[name].gpu_ids == (0,)
    for name in vocoders:
        assert any(tuple(group.stage_names) == (name,) for group in processes.groups)
    assert config.stage_named("thinker").engine.disable_radix_cache is False
    if platform == "h100_spec":
        from sglang_omni.speculative.draft_registry import DRAFT_REGISTRY

        for name in ("thinker", "talker"):
            engine = config.stage_named(name).engine.overrides()
            draft = next(
                d
                for d in DRAFT_REGISTRY
                if d.model_path == config.model_path
                and d.stage == name
                and d.draft_model_path == engine["speculative_draft_model_path"]
            )
            assert engine["speculative_algorithm"] == draft.algorithm == "DSPARK"
            assert engine["speculative_draft_model_revision"] == draft.draft_model_revision
        assert config.stage_named("thinker").engine.overrides()["enable_mixed_chunk"] is False
        assert config.stage_named("talker").engine.overrides()["sampling_backend"] == "pytorch"
    else:
        assert all(config.stage_named(stage).engine.disable_speculative_decoding for stage in ("thinker", "talker"))
    # Turn speech sends the completed codec payload. Text can stream to the
    # decoder, but chunk-based audio metrics need a Talker -> Code2Wav stream.
    assert config.stage_named("talker").next == "code2wav"
    assert not config.stage_named("talker").stream_to
    if platform == "ascend":
        assert all(config.stage_named(name).engine.attention_backend == "ascend" for name in ("thinker", "talker"))


def test_minicpm_duplex_npu_keeps_two_replicas_on_one_device():
    from sglang_omni.config import build_process_topology_plan, build_stage_placement_plan, compile_logical_processes
    from sglang_omni.config.resolver import ConfigResolver
    from sglang_omni.config.sources import sources_from_config_file
    from sglang_omni.pipeline.replicas import expand_replica_stages

    path = Path(__file__).parents[1] / "deploy" / "sgl_minicpmo_duplex_eval_npu_c1.yaml"
    defaults, patches = sources_from_config_file(str(path))
    config = ConfigResolver(defaults).resolve(patches).config
    logical, stages = compile_logical_processes(config)
    stages, replicas = expand_replica_stages(stages, logical)
    placement = build_stage_placement_plan(config, stages_cfg=stages, replica_instances=replicas.replicas)
    build_process_topology_plan(config, placement, stages_cfg=stages)
    vocoders = replicas.instances("code2wav")
    assert [placement.stages[name].gpu_ids for name in vocoders] == [(0,), (0,)]
    for name in ("thinker", "talker"):
        assert placement.stages[name].gpu_ids == (0,)
    assert all(config.stage_named(name).engine.attention_backend == "ascend" for name in ("thinker", "talker"))
