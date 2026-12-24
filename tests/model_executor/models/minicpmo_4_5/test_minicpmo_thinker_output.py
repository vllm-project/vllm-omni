# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 Thinker preserves multimodal encoding and the llm2tts row ledger."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5 import minicpmo_4_5_omni as omni
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.duplex_prompt_snapshot import unpack_duplex_prompt_ids
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import _MiniCPMO45Stage0SessionState
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_native_input_item_identity_is_per_row_and_cleared_by_next_unit():
    from vllm_omni.utils.mm_outputs import partition_flat_payload, to_payload_element
    from vllm_omni.worker.omni_ar_model_runner import _ensure_tensor_values

    first = omni._duplex_row_outputs(
        [
            {"duplex": {"data_plane": True, "payload": {"realtime_item_id": "first"}}},
            {"duplex": {"data_plane": True, "payload": {"realtime_item_id": "second"}}},
        ],
        completes_prefill=[True, True],
    )
    for index, expected in enumerate(["first", "second"]):
        payload = to_payload_element(first["meta"], idx=index, start=index, end=index + 1)
        inter_stage, client = partition_flat_payload({f"meta.{key}": value for key, value in payload.items()})
        # A client payload would make the output processor drop the Thinker's
        # pooling_output, including the latent llm2tts needs.
        assert client == {}
        wire = _ensure_tensor_values(inter_stage)
        encoded = wire["meta.duplex_input_item_id_utf8"]
        assert encoded.device.type == "cpu"
        assert bytes(encoded.tolist()).decode("utf-8") == expected
    following = omni._duplex_row_outputs(
        [
            {"duplex": {"data_plane": True, "payload": {}}},
            {"duplex": {"data_plane": True, "payload": {}}},
        ],
        completes_prefill=[True, True],
    )
    assert [value.numel() for value in following["meta"]["duplex_input_item_id_utf8"]] == [0, 0]


def test_cuda_turn_inherits_mrv2_talker_kstep(monkeypatch):
    from pathlib import Path

    from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config, merge_pipeline_deploy
    from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE
    from vllm_omni.platforms import current_omni_platform

    # merge_pipeline_deploy resolves the platform again; test the CUDA profile
    # consistently even when this CPU test runs on a ROCm host.
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    deploy = Path(__file__).resolve().parents[4] / "vllm_omni/deploy/minicpmo_4_5_turn.yaml"
    config = _apply_platform_overrides(load_deploy_config(deploy), platform="cuda")
    stages = merge_pipeline_deploy(MINICPMO_4_5_PIPELINE, config)
    assert config.session_mode == "turn"
    assert [s.yaml_engine_args["use_v2_model_runner"] for s in stages] == [True, True, True]
    assert [s.yaml_engine_args["async_chunk"] for s in stages] == [True, True, True]
    assert stages[0].yaml_engine_args["enable_prefix_caching"] is True
    assert stages[0].yaml_engine_args["speculative_config"] == {
        "method": "ngram",
        "num_speculative_tokens": 15,
        "prompt_lookup_min": 1,
        "prompt_lookup_max": 4,
    }
    talker = stages[1]
    assert talker.yaml_engine_args["attention_backend"] == "FLASH_ATTN"
    assert talker.yaml_engine_args["speculative_config"] == {
        "method": "ngram",
        "num_speculative_tokens": 24,
        "prompt_lookup_min": 1,
        "prompt_lookup_max": 1,
    }
    assert talker.yaml_engine_args["async_scheduling"] is False
    assert talker.yaml_extras["default_sampling_params"]["stop_token_ids"] == [1, 6561]
    assert talker.yaml_runtime["cuda_mps"] is True


def _model(
    mocker, *, session="turn", async_chunk=False, speculative_config=None, has_downstream_stages=True, live=False
):
    thinker = torch.nn.Module()
    thinker.make_empty_intermediate_tensors = lambda: None
    mocker.patch.object(omni, "init_vllm_registered_model", return_value=thinker)
    mocker.patch("vllm_omni.model_executor.models.minicpmo_4_5.config.patch_minicpmo_remote_config")
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(),
            multimodal_config=None,
            model_stage="llm",
            session_mode=session,
            async_chunk=async_chunk,
            has_downstream_stages=has_downstream_stages,
            supports_live_sessions=live,
        ),
        additional_config={},
        speculative_config=speculative_config,
    )
    if session is None:
        del config.model_config.session_mode
    return omni.MiniCPMO45OmniForConditionalGeneration(vllm_config=config)


@pytest.mark.parametrize("session", ["turn", "duplex", None])
def test_mrv2_thinker_output_cache_requires_explicit_turn_mode(mocker, session):
    model = _model(mocker, session=session)
    runner = OmniGPUModelRunner.__new__(OmniGPUModelRunner)
    runner._snapshot_prefix_cache_model_policy(model)
    assert model.supports_prefix_cache_outputs is (session == "turn")
    assert runner._omni_cache_policy.native_kv_cache_only is (session != "turn")


@pytest.mark.parametrize("drafts", [False, True], ids=["no_draft", "draft"])
def test_mrv2_thinker_with_a_draft_reuses_native_kv_instead_of_being_refused(mocker, drafts):
    from vllm_omni.core.prefix_cache.group_view import stage_prefix_cache_config
    from vllm_omni.core.prefix_cache.interface import OmniPrefixCacheUnmatchError

    speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=7) if drafts else None
    model = _model(mocker, speculative_config=speculative_config)
    runner = OmniGPUModelRunner.__new__(OmniGPUModelRunner)
    runner._snapshot_prefix_cache_model_policy(model)
    assert model.supports_prefix_cache_outputs is not drafts
    assert runner._omni_cache_policy.native_kv_cache_only is drafts

    def build(spec):
        return stage_prefix_cache_config(
            kv_cache_config=SimpleNamespace(num_blocks=4, kv_cache_groups=[]),
            cache_config=SimpleNamespace(enable_prefix_caching=True, block_size=16),
            kv_transfer_config=None,
            scheduler_config=SimpleNamespace(max_num_batched_tokens=64, max_num_seqs=2),
            model_config=SimpleNamespace(max_model_len=64),
            is_pooling_model=False,
            speculative_config=spec,
            model_cache_policy=runner._omni_cache_policy,
        )

    if drafts:
        # Native KV reuse alone: no stage-output cache to refuse the draft.
        assert build(speculative_config) is None
    else:
        with pytest.raises(OmniPrefixCacheUnmatchError, match="speculative decoding"):
            build(SimpleNamespace(method="dspark"))


def test_mrv2_thinker_keeps_native_multimodal_embeddings_and_raw_ids(mocker):
    model = _model(mocker)
    batch = SimpleNamespace(input_ids=torch.tensor([11, 22, 33]), num_tokens_after_padding=3)
    embeddings = torch.randn(3, 4)
    runner = SimpleNamespace(
        model=model,
        supports_mm_inputs=True,
        is_first_pp_rank=True,
        model_state=SimpleNamespace(dummy_inputs_embeds=lambda _: embeddings),
    )
    ids, embeds, _ = OmniGPUModelRunner._prepare_mm_inputs(runner, None, batch, dummy_run=True)
    assert ids is batch.input_ids
    assert embeds is embeddings
    hidden = torch.randn(3, 4)
    model.thinker.forward = mocker.Mock(return_value=hidden)
    result = model(ids, torch.tensor([5, 6, 7]), inputs_embeds=embeds)
    assert result is hidden
    torch.testing.assert_close(model.thinker.forward.call_args.kwargs["inputs_embeds"], embeddings)


@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.parametrize("shared_tokens", [4, 6, 8])
def test_turn_prefix_hit_restores_latent_ledger_before_talker(mocker, monkeypatch, async_chunk, shared_tokens):
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    from tests.core.test_prefix_cache_block_ledger import input_batch, sched_output
    from tests.worker.test_omni_ar_model_runner import _async_output
    from vllm_omni.core.prefix_cache.adapter import PrefixCacheSchedulerAdapter
    from vllm_omni.core.prefix_cache.group_view import BlockLedgerGroupView
    from vllm_omni.core.prefix_cache.interface import PrefixCacheConfig
    from vllm_omni.core.prefix_cache.manager import OmniPrefixCacheManager
    from vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni import _turn_hidden_rows
    from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner

    # Exercise the real cache manager and MRv2 save/rewrite path on CPU.
    # Only device streams and distributed rank discovery are replaced.
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    mocker.patch("vllm.distributed.parallel_state.get_pp_group", return_value=SimpleNamespace(is_last_rank=True))
    mocker.patch("vllm.distributed.parallel_state.get_tp_group", return_value=SimpleNamespace(is_first_rank=True))
    model = _model(mocker, async_chunk=async_chunk)
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    runner._snapshot_prefix_cache_model_policy(model)
    assert not runner._omni_cache_policy.native_kv_cache_only
    runner.is_pooling_model = False
    runner.vllm_config = SimpleNamespace(model_config=SimpleNamespace(engine_output_type="latent"))
    runner._prefix_cache_adapter = PrefixCacheSchedulerAdapter(track_requests=True)
    runner._prefix_cache_group_view = BlockLedgerGroupView(runner._prefix_cache_adapter, 4)
    cache = OmniPrefixCacheManager(PrefixCacheConfig(num_blocks=16, block_size=4), eager=True)
    cache.register_policy(runner._omni_cache_policy)
    runner.omni_prefix_cache = cache

    def payload(ids, positions):
        return torch.stack((ids, positions), dim=1).float()

    def save(rows, ids, positions, **scheduled):
        runner._prefix_cache_step_begin(sched_output(scheduled={r: n for r, _, n in rows}, **scheduled))
        batch = input_batch(rows)
        batch.input_ids = torch.tensor(ids)
        batch.positions = torch.tensor(positions)
        batch.num_tokens = len(ids)
        batch.num_tokens_after_padding = len(ids)
        batch.query_start_loc_np = np.concatenate(([0], np.cumsum(batch.num_scheduled_tokens)))
        output = model.make_omni_output_from_batch(
            payload(batch.input_ids, batch.positions),
            input_batch=batch,
            req_states=None,
            model_intermediate_buffer=None,
        )
        rewrite = runner._prefix_cache_save_outputs(batch, output.text_hidden_states, output.multimodal_outputs)
        return batch, output, rewrite

    try:
        # Cache two complete blocks, then finish their original request.
        _, _, rewrite = save([("seed", 0, 8)], range(10, 18), range(8), new=[("seed", 0, [0, 1])])
        assert rewrite is None
        runner._prefix_cache_step_begin(sched_output(finished=["seed"]))

        # Only complete matching blocks are reusable. With six shared tokens,
        # recompute positions 4/5 and replace the old seed's positions 6/7.
        # Never report six computed tokens: sub-block hits are unsupported.
        cached_tokens = shared_tokens // 4 * 4
        full_ids = torch.tensor([*range(10, 10 + shared_tokens), 90, 91])
        full_positions = torch.arange(shared_tokens + 2)
        tail_tokens = len(full_ids) - cached_tokens
        # Put a miss before the hit so cache restoration must use the batch row.
        ids = [100, 101, 102, *full_ids[cached_tokens:].tolist()]
        positions = [0, 1, 2, *full_positions[cached_tokens:].tolist()]
        # Allocate fresh blocks after the shared full blocks, as the scheduler
        # does when the rest of the seed's second block no longer matches.
        hit_blocks = [0, 1, 2] if cached_tokens == 8 else [0, 4, 5]
        batch, output, rewrite = save(
            [("miss", 0, 3), ("hit", cached_tokens, tail_tokens)],
            ids,
            positions,
            new=[("hit", cached_tokens, hit_blocks), ("miss", 0, [3])],
        )
        assert rewrite is not None
        assert rewrite.rows == ((1, "hit"),)
        finalize = runner._prefix_cache_output_finalizer(rewrite, None, mergeable=True)
        result = _async_output(
            req_ids=batch.req_ids,
            sampler_output=SamplerOutput(
                torch.tensor([[1], [2]]), None, None, torch.tensor([1, 1]), torch.tensor([0, 0])
            ),
            text_hidden=output.text_hidden_states,
            multimodal_outputs=output.multimodal_outputs,
            input_batch=batch,
            async_chunk=async_chunk,
            partition_async_payload=False,  # llm2tts uses the orchestrator bridge.
            finalize_output=finalize,
        ).get_output()
        miss, hit = result.pooler_output
        expected = payload(full_ids, full_positions)
        torch.testing.assert_close(hit["latent"], expected)
        torch.testing.assert_close(hit["latent_input_ids"].flatten(), full_ids)
        torch.testing.assert_close(hit["latent_positions"].flatten(), full_positions)
        torch.testing.assert_close(miss["latent"], payload(torch.tensor(ids[:3]), torch.tensor(positions[:3])))
        torch.testing.assert_close(miss["latent_input_ids"].flatten(), torch.tensor(ids[:3]))
        torch.testing.assert_close(miss["latent_positions"].flatten(), torch.tensor(positions[:3]))
        # A reply can start inside a reused block. Its Talker condition must
        # match a cold forward, including both cached rows and this step's tail.
        restored = _turn_hidden_rows(hit, hit["latent"], full_ids.tolist(), 2, len(full_ids), "hit")
        torch.testing.assert_close(restored, expected[2:])
    finally:
        cache.shutdown()


def test_row_ledger_uses_live_batch_after_replay(mocker):
    model = _model(mocker)
    # Chunked prefill (two tokens), decode (one token), and graph padding.
    batch = SimpleNamespace(
        req_ids=["a", "b"],
        input_ids=torch.tensor([11, 12, 41, 0]),
        positions=torch.tensor([6, 7, 20, 0]),
    )
    hidden = torch.randn(4, 8)
    for token in [41, 53]:
        batch.input_ids[2] = token
        batch.positions[2] += 1
        out = model.make_omni_output_from_batch(
            hidden,
            input_batch=batch,
            req_states=None,
            model_intermediate_buffer=[{}, {}],
        )
        assert out.text_hidden_states is hidden
        assert out.multimodal_outputs["latent"] is hidden
        torch.testing.assert_close(out.multimodal_outputs["latent_input_ids"], batch.input_ids[:, None])
        torch.testing.assert_close(out.multimodal_outputs["latent_positions"], batch.positions[:, None])


@pytest.mark.parametrize("pack_prompt_ids", [False, True])
def test_mrv2_thinker_duplex_output_and_prompt_rows(mocker, pack_prompt_ids):
    model = _model(mocker, session="duplex")
    model._colocated_npu_duplex = pack_prompt_ids
    runner = OmniGPUModelRunner.__new__(OmniGPUModelRunner)
    runner._snapshot_prefix_cache_model_policy(model)
    assert runner._omni_cache_policy.native_kv_cache_only
    assert model.has_preprocess is True
    # Row "a" completes its append prefill on this step; row "b" decodes.
    batch = SimpleNamespace(
        req_ids=["a", "b"],
        num_reqs=2,
        input_ids=torch.tensor([101, 102]),
        positions=torch.tensor([0, 1]),
        is_prefilling_np=np.array([True, False]),
        num_computed_prefill_tokens_np=np.array([2, 0]),
        num_scheduled_tokens=np.array([1, 1]),
        prefill_len_np=np.array([3, 5]),
    )
    hidden = torch.randn(2, 8)
    buffers = [
        {
            "duplex": {
                "duplex_prompt_token_ids": [1, 2, 3],
                "duplex_explicit_reply": True,
                "text_input": True,
                "data_plane": True,
                "payload": {"realtime_item_id": "current-commit"},
                "special_token_ids": {"tts_bos_token_id": 151703, "turn_start_token_id": 151644},
            }
        },
        {"duplex": {"data_plane": True, "payload": {"realtime_item_id": "next-commit"}}},
    ]
    out = model.make_omni_output_from_batch(
        hidden,
        input_batch=batch,
        req_states=None,
        model_intermediate_buffer=buffers,
    )
    assert out.text_hidden_states is hidden
    assert out.multimodal_outputs["latent"] is hidden
    prompt, missing_prompt = out.multimodal_outputs["duplex_prompt_token_ids"]
    assert isinstance(prompt, bytes if pack_prompt_ids else list)
    assert unpack_duplex_prompt_ids(prompt) == [1, 2, 3]
    assert missing_prompt is None
    assert out.multimodal_outputs["duplex_text_input"] == [True, False]
    assert out.multimodal_outputs["duplex_explicit_reply"] == [True, False]
    assert "tts_bos_token_id" in out.multimodal_outputs["meta"]
    assert out.multimodal_outputs["meta"]["tts_bos_token_id"][0].item() == 151703
    # Tokenizer constants fill rows that carry none (e.g. an append that built
    # no unit); a None entry would stick in that request's accumulated meta.
    assert out.multimodal_outputs["meta"]["tts_bos_token_id"][1].item() == 151703
    # Host-only metadata: a device tensor would cost a blocking H2D per row and key.
    assert out.multimodal_outputs["meta"]["tts_bos_token_id"][0].device.type == "cpu"
    item_key = "duplex_input_item_id_utf8"
    assert [bytes(row.tolist()) for row in out.multimodal_outputs["meta"][item_key]] == [b"current-commit", b""]

    batch.is_prefilling_np = np.array([False, True])
    batch.num_computed_prefill_tokens_np[1] = 4
    out = model.make_omni_output_from_batch(
        hidden, input_batch=batch, req_states=None, model_intermediate_buffer=buffers
    )
    assert [bytes(row.tolist()) for row in out.multimodal_outputs["meta"][item_key]] == [b"", b"next-commit"]

    # Pure decode steps leave the accumulated prompt/meta snapshot untouched.
    batch.is_prefilling_np = np.array([False, False])
    out = model.make_omni_output_from_batch(
        hidden,
        input_batch=batch,
        req_states=None,
        model_intermediate_buffer=buffers,
    )
    assert "duplex_prompt_token_ids" not in out.multimodal_outputs
    assert "meta" not in out.multimodal_outputs
    assert out.multimodal_outputs["latent"] is hidden


def test_mrv2_turn_thinker_retains_native_multimodal_path(mocker):
    assert _model(mocker, session="turn").has_preprocess is False


def test_mrv2_live_turn_thinker_runs_preprocess(mocker):
    model = _model(mocker, session="turn", live=True)
    assert model.has_preprocess is True
    # Live deployments also serve media chat: the encoder embeddings must stay.
    assert model.preprocess_keeps_mm_inputs is True


def test_live_preprocess_reuses_the_encoder_state_across_appends(mocker):
    from vllm_omni.model_executor.models.minicpmo_4_5.live.encoder import (
        LIVE_AUDIO_KEY,
        LIVE_ENCODER_KEY,
        LiveEncoderState,
    )

    model = _model(mocker, session="turn", live=True)
    seen = []

    def apply_live_audio(thinker, input_ids, input_embeds, info):
        seen.append(info[LIVE_ENCODER_KEY])
        return None

    mocker.patch.object(omni, "apply_live_audio", apply_live_audio)
    input_ids = torch.tensor([1, 2])
    input_embeds = torch.zeros(2, 4)
    for _ in range(2):
        # GPUModelRunner.add_requests rebuilds the request buffer from every
        # streaming update, so each append arrives with a fresh kwargs dict.
        kwargs = {"req_id": "live-r", LIVE_AUDIO_KEY: {"seq": 1, "placeholder_id": 9, "units": []}}
        model.preprocess(input_ids, input_embeds, **kwargs)

    assert len(seen) == 2
    assert isinstance(seen[0], LiveEncoderState)
    assert seen[0] is seen[1]

    model.on_requests_finished({"live-r"})
    assert model._live_encoder_states == {}


def test_mrv2_thinker_custom_sampler_and_lifecycle(mocker):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.sampling import (
        MiniCPMO45DuplexSampler,
    )
    from vllm_omni.worker.model_states.omni_model_state import OmniModelState

    model = _model(mocker, session="duplex")
    base_sampler = mocker.MagicMock()
    sampler, _ = model.create_custom_sampler(base_sampler)
    assert isinstance(sampler, MiniCPMO45DuplexSampler)
    assert model._mrv2_duplex_sampler is sampler

    state_mock = mocker.MagicMock(spec=OmniModelState)
    state_mock.model = model
    resolved = OmniModelState.custom_sampler(state_mock, base_sampler)
    assert resolved is not None
    assert isinstance(resolved[0], MiniCPMO45DuplexSampler)

    model.preprocess(
        torch.tensor([1]),
        torch.randn(1, 4),
        req_id="req-1",
        duplex={"data_plane": True, "session_id": "s1", "epoch": 0, "seq": 1},
    )
    assert "req-1" in model._mrv2_sampling_infos

    model.on_requests_finished({"req-1"})
    assert "req-1" not in model._mrv2_sampling_infos


def test_mrv2_cancel_before_first_prefill_completes_frees_session(mocker):
    """A request cancelled mid-prefill never reaches the sampler, so preprocessing owns its session."""
    model = _model(mocker, session="duplex")
    helper = SimpleNamespace(
        sessions={},
        take_staged_prefill=lambda *_: None,
        _decode_audio_payload=lambda _: None,
        frame_kwargs=mocker.MagicMock(side_effect=ValueError("stop after the session exists")),
    )
    model._minicpmo45_duplex_data_plane_helper = helper
    mocker.patch.object(
        model,
        "_minicpmo45_duplex_session_state",
        side_effect=lambda h, sid, _: h.sessions.setdefault(sid, object()),
    )
    model.preprocess(
        torch.tensor([1]),
        torch.randn(1, 4),
        req_id="req-1",
        duplex={"data_plane": True, "session_id": "s1", "epoch": 0, "seq": 1, "payload": {}},
    )
    assert "s1" in helper.sessions

    model.on_requests_finished({"req-1"})
    assert helper.sessions == {}


@pytest.mark.parametrize(("final", "explicit"), [(False, False), (True, False), (True, True)])
def test_mrv2_staged_duplex_prefill_preserves_explicit_reply(mocker, final, explicit):
    model = _model(mocker, session="duplex")
    embeds = torch.randn(1, 4)
    model._minicpmo45_duplex_data_plane_helper = SimpleNamespace(
        sessions={"s1": _MiniCPMO45Stage0SessionState(session_id="s1")},
        take_staged_prefill=lambda *_: {"success": True, "inputs_embeds": embeds, "input_token_ids": [1]},
        stage_padding_token_id=lambda: 0,
    )
    _, output, update = model.preprocess(
        torch.tensor([1]),
        embeds,
        req_id="req-1",
        duplex={
            "data_plane": True,
            "session_id": "s1",
            "seq": 1,
            "final": final,
            "payload": {"_native_explicit_reply": explicit} if explicit else {},
        },
    )
    torch.testing.assert_close(output, embeds)
    assert update["duplex"]["duplex_explicit_reply"] is explicit


def test_duplex_thinker_batches_prefill_appends(mocker):
    """MRv2 hands its prefill rows to the cross-session ``preprocess_batch``."""
    model = _model(mocker, session="duplex")
    batch = mocker.patch.object(model, "preprocess_batch")
    infos = [
        {"req_id": "a", "duplex": {"data_plane": True, "session_id": "s1"}},
        {"req_id": "b", "duplex": {"data_plane": True, "session_id": "s2"}},
        {"req_id": "c"},  # not a duplex row
        {},
    ]
    model.prepare_prefill_batch(req_infos=infos, device=torch.device("cpu"))
    kwargs = batch.call_args.kwargs
    assert kwargs["req_ids"] == ["a", "b"]
    assert kwargs["model_intermediate_buffer"] == {"a": infos[0], "b": infos[1]}
    batch.reset_mock()
    model.prepare_prefill_batch(req_infos=[{"req_id": "c"}], device=torch.device("cpu"))
    batch.assert_not_called()


@pytest.mark.parametrize("session,keeps", [("duplex", True), ("turn", False)])
def test_only_the_mrv2_duplex_thinker_keeps_native_multimodal_inputs(mocker, session, keeps):
    # Chat requests with media share the duplex Thinker; turn MRv2 has no preprocess.
    assert _model(mocker, session=session).preprocess_keeps_mm_inputs is keeps


def test_mrv2_batch_preprocess_hook_is_duplex_mrv2_only(mocker):
    assert not hasattr(_model(mocker, session="turn"), "prepare_prefill_batch")


def test_mrv2_thinker_returns_drafter_layers_with_hidden_states(mocker):
    from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3, supports_eagle3

    class _Decoder(torch.nn.Module, EagleModelMixin):
        start_layer = 0

    model = _model(mocker)
    # As the Thinker's Qwen3ForCausalLM: the mixin decoder sits at ``.model``.
    language_model = torch.nn.Module()
    language_model.model = _Decoder()
    model.thinker.get_language_model = lambda: language_model
    assert supports_eagle3(model)
    # Drafters share the Thinker decoder's embedding and lm_head.
    assert model.get_language_model() is language_model
    # The turn Thinker keeps the runner's samplers, so drafts get verified.
    assert model.create_custom_sampler(object()) is None

    hidden, aux = torch.randn(3, 4), [torch.randn(3, 4) for _ in range(3)]
    model.thinker.forward = mocker.Mock(return_value=hidden)
    assert model(torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2])) is hidden

    # The guard counts the layers the decoder stores, so a repeated id is one layer.
    model.set_aux_hidden_state_layers((17, 9, 1, 9))
    assert language_model.model.aux_hidden_state_layers == (1, 9, 17)
    model.thinker.forward = mocker.Mock(return_value=(hidden, aux))
    out_hidden, out_aux = model(torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]))
    assert out_hidden is hidden
    assert out_aux is aux
    # A Thinker tuple that isn't (hidden, one tensor per drafter layer) fails loudly.
    model.thinker.forward = mocker.Mock(return_value=(aux[0], hidden))
    with pytest.raises(RuntimeError, match="3 target layers"):
        model(torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]))
    # A decoder that keeps no layer list fails at load with its type in the message.
    mocker.patch.object(SupportsEagle3, "set_aux_hidden_state_layers")
    model.thinker.get_language_model = lambda: torch.nn.Module()
    with pytest.raises(RuntimeError, match="Module keeps no aux_hidden_state_layers"):
        model.set_aux_hidden_state_layers((1, 9, 17))


@pytest.mark.parametrize("stage", ["llm", "tts"])
def test_mrv2_native_drafter_output_survives_runner_load_and_capture(mocker, monkeypatch, stage):
    from vllm.model_executor.models.interfaces import EagleModelMixin
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
        MiniCPMO45OmniTTSForConditionalGeneration,
    )
    from vllm_omni.worker import staged_writes

    hidden = torch.randn(3, 4)

    class Decoder(torch.nn.Module, EagleModelMixin):
        start_layer = 0

        def forward(self, **kwargs):
            # Stand in for decoder attention/weights, retaining the native
            # Eagle collector and its (hidden, target layers) return protocol.
            self.aux: list[torch.Tensor] = []
            for index in range(4):
                self._maybe_add_hidden_state(self.aux, index, hidden + index, None)
            return (hidden, self.aux) if self.aux else hidden

    decoder = Decoder()
    model = _model(mocker)
    if stage == "llm":
        language_model = torch.nn.Module()
        language_model.model = decoder
        model.thinker.get_language_model = lambda: language_model
        model.thinker.forward = decoder.forward
    else:
        talker = object.__new__(MiniCPMO45OmniTTSForConditionalGeneration)
        torch.nn.Module.__init__(talker)
        talker._k_step_frames = 0
        talker._deferred_cleanup_ids = set()
        talker.vllm_config = model.vllm_config
        talker.tts_model = decoder
        model.model_stage = "tts"
        model.talker = talker

    ids, positions = torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2])
    assert model(ids, positions) is hidden
    model.set_aux_hidden_state_layers((3, 1, 3))
    out_hidden, out_aux = model(ids, positions)
    assert out_hidden is hidden and out_aux is decoder.aux
    assert len(out_aux) == 2
    torch.testing.assert_close(out_aux[0], hidden + 1)
    torch.testing.assert_close(out_aux[1], hidden + 3)

    runner = object.__new__(OmniGPUModelRunner)
    runner._staged_writes = staged_writes.StagedWrites()
    runner.model = model
    runner.use_aux_hidden_state_outputs = True
    runner.supports_mm_inputs = False
    runner.model_config = runner.vllm_config = SimpleNamespace()
    runner.model_state = SimpleNamespace(_is_mtp_graph_runner=lambda: False)
    runner.jit_warmup_registry = JitWarmupRegistry(SimpleNamespace())
    monkeypatch.setattr(GPUModelRunner, "load_model", lambda self: None)
    monkeypatch.setattr(runner, "_resolve_talker_kstep_frames", lambda: 0)
    monkeypatch.setattr(runner, "_publish_shared_backbone_if_configured", lambda: None)
    runner.load_model()
    assert not runner._model_has_structured_output
    assert not runner._exclude_full_graph

    captured = []

    def capture(parent, **kwargs):
        captured.append(parent.model(ids, positions))
        return 0

    monkeypatch.setattr(GPUModelRunner, "capture_model", capture)
    assert runner.capture_model() == 0
    assert captured[0][0] is hidden and captured[0][1] is decoder.aux
    assert runner.use_aux_hidden_state_outputs is True


def test_talker_stage_hands_drafter_hooks_to_the_talker(mocker):
    model = object.__new__(omni.MiniCPMO45OmniForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.model_stage = "tts"
    model.thinker = None
    model.talker = mocker.Mock()
    assert model.get_language_model() is model.talker.get_language_model.return_value
    model.set_aux_hidden_state_layers((2, 10, 17))
    model.talker.set_aux_hidden_state_layers.assert_called_once_with((2, 10, 17))


def test_mrv2_thinker_only_skips_latent_and_preserves_control_meta(mocker):
    """Single-stage Thinker-only omits llm2tts-only latent/prompt payloads while keeping control meta."""
    from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner, _async_copy_mm

    model = _model(mocker, session="duplex", has_downstream_stages=False)
    assert model.omni_pooler_payload_include_hidden is False

    batch = SimpleNamespace(
        req_ids=["a", "b"],
        num_reqs=2,
        input_ids=torch.tensor([101, 102]),
        positions=torch.tensor([0, 1]),
        is_prefilling_np=np.array([True, False]),
        num_computed_prefill_tokens_np=np.array([2, 0]),
        num_scheduled_tokens=np.array([1, 1]),
        prefill_len_np=np.array([3, 5]),
    )
    hidden = torch.randn(2, 8)
    buffers = [
        {
            "duplex": {
                "duplex_prompt_token_ids": [1, 2, 3],
                "special_token_ids": {
                    "listen_token_id": 151705,
                    "turn_eos_token_id": 151704,
                    "chunk_eos_token_id": 151718,
                    "chunk_tts_eos_token_id": 151721,
                },
            }
        },
        {},
    ]
    out = model.make_omni_output_from_batch(
        hidden,
        input_batch=batch,
        req_states=None,
        model_intermediate_buffer=buffers,
    )
    assert out.text_hidden_states is hidden
    for dropped_key in ("latent", "latent_input_ids", "latent_positions", "duplex_prompt_token_ids"):
        assert dropped_key not in out.multimodal_outputs
    assert set(out.multimodal_outputs.keys()) == {
        "duplex_text_input",
        "duplex_explicit_reply",
        "duplex_interruption",
        "meta",
    }
    assert out.multimodal_outputs["meta"]["listen_token_id"][0].item() == 151705
    assert out.multimodal_outputs["meta"]["turn_eos_token_id"][1].item() == 151704
    assert out.multimodal_outputs["meta"]["listen_token_id"][0].device.type == "cpu"

    snapshot = _async_copy_mm(out.multimodal_outputs)
    inter_stage, client_mm = OmniARModelRunner._build_async_chunk_outputs_from_mm(
        snapshot,
        query_start_loc_np=np.array([0, 1, 2]),
        num_scheduled_tokens=np.array([1, 1]),
        num_reqs=2,
        total_tokens=2,
        padded_total_tokens=2,
        req_ids=["a", "b"],
        engine_output_type="latent",
    )
    assert client_mm is None
    assert inter_stage is not None and len(inter_stage) == 2
    assert inter_stage[0]["meta.listen_token_id"].item() == 151705
    assert inter_stage[0]["meta.turn_eos_token_id"].item() == 151704
    assert "latent" not in inter_stage[0]

    batch.is_prefilling_np = np.array([False, False])
    decode_out = model.make_omni_output_from_batch(
        hidden,
        input_batch=batch,
        req_states=None,
        model_intermediate_buffer=buffers,
    )
    assert decode_out.text_hidden_states is hidden
    assert decode_out.multimodal_outputs == {}
    decode_snapshot = _async_copy_mm(decode_out.multimodal_outputs)
    assert decode_snapshot == {}
    decode_inter, decode_client = OmniARModelRunner._build_async_chunk_outputs_from_mm(
        decode_snapshot,
        query_start_loc_np=np.array([0, 1, 2]),
        num_scheduled_tokens=np.array([1, 1]),
        num_reqs=2,
        total_tokens=2,
        padded_total_tokens=2,
        req_ids=["a", "b"],
        engine_output_type="latent",
    )
    assert decode_inter is None and decode_client is None


@pytest.mark.parametrize(
    ("session", "live", "expected"),
    [
        ("duplex", False, True),
        ("turn", True, True),
        ("turn", False, False),
    ],
)
def test_mrv2_thinker_declares_identity_decode_preprocess(mocker, session, live, expected):
    model = _model(mocker, session=session, live=live)
    assert getattr(model, "mrv2_decode_preprocess_is_identity", False) is expected


@pytest.mark.parametrize("emit_latent", [False, True])
def test_duplex_incremental_prefill_skips_pad_embedding_materialization(emit_latent):
    """Steady-state incremental prefill must slice directly without allocating pad_len GPU rows."""
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import _MiniCPMO45WindowUnit

    suffix_embeds = torch.arange(13 * 4, dtype=torch.float32).reshape(13, 4)
    suffix_ids = list(range(200, 213))
    state = _MiniCPMO45Stage0SessionState(session_id="s-long", window_enabled=True)
    state.pending_window_unit = _MiniCPMO45WindowUnit(seq=2)
    helper = SimpleNamespace(
        sessions={"s-long": state},
        take_staged_prefill=lambda *_: {
            "success": True,
            "inputs_embeds": suffix_embeds,
            "input_token_ids": suffix_ids,
        },
        stage_padding_token_id=lambda: 99,
    )
    embed_calls = 0

    def _forbid_embed(ids):
        nonlocal embed_calls
        embed_calls += 1
        return ids.float().reshape(-1, 1).expand(-1, 4)

    model = SimpleNamespace(
        model_stage="llm",
        _emits_downstream_latent=emit_latent,
        _duplex_data_plane_helper=lambda: helper,
        _minicpmo45_duplex_session_state=lambda *args: state,
        _minicpmo45_duplex_prefill_kwargs=lambda *args: {"epoch": 0, "seq": 2},
        _commit_minicpmo45_duplex_pending_samples=lambda **kwargs: None,
        get_input_embeddings=_forbid_embed,
    )
    ids, embeds, updates = omni.MiniCPMO45OmniForConditionalGeneration.preprocess(
        model,
        torch.zeros(13, dtype=torch.long),
        torch.zeros(13, 4, dtype=torch.float32),
        _omni_prompt_len=6013,
        _omni_num_computed_tokens=6000,
        duplex={
            "session_id": "s-long",
            "data_plane": True,
            "payload": {},
            "open_input_start": 6000,
            "runtime_config": {},
        },
    )
    assert embed_calls == 0
    assert ids.tolist() == suffix_ids
    torch.testing.assert_close(embeds, suffix_embeds)
    assert state.replay_inputs[2][2] == suffix_ids
    assert state.replay_inputs[2][3].untyped_storage().nbytes() == suffix_embeds.untyped_storage().nbytes()
    if emit_latent:
        prompt_ids = updates["duplex"]["duplex_prompt_token_ids"]
        assert len(prompt_ids) == 6013
        assert prompt_ids[-13:] == suffix_ids
    else:
        assert "duplex_prompt_token_ids" not in updates["duplex"]


def test_duplex_oversized_suffix_aligns_scheduled_replay_and_handoff_ids():
    """Overflowing suffix rows must truncate scheduled IDs, replay slice, and handoff IDs identically."""
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import _MiniCPMO45WindowUnit

    suffix_embeds = torch.arange(4 * 4, dtype=torch.float32).reshape(4, 4)
    suffix_ids = [200, 201, 202, 203]
    state = _MiniCPMO45Stage0SessionState(session_id="s-overflow", window_enabled=True)
    state.pending_window_unit = _MiniCPMO45WindowUnit(seq=2)
    helper = SimpleNamespace(
        sessions={"s-overflow": state},
        take_staged_prefill=lambda *_: {
            "success": True,
            "inputs_embeds": suffix_embeds,
            "input_token_ids": suffix_ids,
        },
        stage_padding_token_id=lambda: 99,
    )
    model = SimpleNamespace(
        model_stage="llm",
        _emits_downstream_latent=True,
        _duplex_data_plane_helper=lambda: helper,
        _minicpmo45_duplex_session_state=lambda *args: state,
        _minicpmo45_duplex_prefill_kwargs=lambda *args: {"epoch": 0, "seq": 2},
        _commit_minicpmo45_duplex_pending_samples=lambda **kwargs: None,
        get_input_embeddings=lambda ids: ids.float().reshape(-1, 1).expand(-1, 4),
    )
    duplex = {
        "session_id": "s-overflow",
        "data_plane": True,
        "payload": {},
        "open_input_start": 1,
        "runtime_config": {},
    }

    ids0, embeds0, updates0 = omni.MiniCPMO45OmniForConditionalGeneration.preprocess(
        model,
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, 4, dtype=torch.float32),
        _omni_prompt_len=3,
        _omni_num_computed_tokens=0,
        duplex=duplex,
    )
    ids1, embeds1, updates1 = omni.MiniCPMO45OmniForConditionalGeneration.preprocess(
        model,
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, 4, dtype=torch.float32),
        _omni_prompt_len=3,
        _omni_num_computed_tokens=2,
        duplex=duplex,
    )

    scheduled_ids = ids0.tolist() + ids1.tolist()
    handoff_ids0 = updates0["duplex"]["duplex_prompt_token_ids"]
    handoff_ids1 = updates1["duplex"]["duplex_prompt_token_ids"]
    replay_start = state.replay_inputs[2][1]
    replay_ids = state.replay_inputs[2][2]
    replay_embeds = state.replay_inputs[2][3]

    assert scheduled_ids == [200, 201, 202]
    assert handoff_ids0 == scheduled_ids
    assert handoff_ids1 == scheduled_ids
    assert replay_start == 1
    assert replay_ids == scheduled_ids[replay_start:]
    assert state.pending_window_unit.token_ids == replay_ids
    torch.testing.assert_close(torch.cat((embeds0, embeds1), dim=0), suffix_embeds[:3])
    torch.testing.assert_close(replay_embeds, suffix_embeds[1:3])
