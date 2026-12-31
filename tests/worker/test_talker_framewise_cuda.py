# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import MethodType, SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import VOCAB_SIZE
from vllm_omni.worker.talker_cuda_graph import (
    CUDANarrowStep,
    FlashAttentionKVTransaction,
    _run_cuda_framewise_step,
)

pytestmark = pytest.mark.core_model


# Production replays frame by frame only on CUDA (``torch.version.hip is None``):
# the batched noise reproduces CUDA's exponential_ stream. ROCm captures the
# fused k-step with per-request generators (test_talker_cuda_graph.py).
@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("separate_metadata", [False, True])
@pytest.mark.parametrize(
    "frames,eos_frame",
    [(3, 0), (3, 1), (3, 2), (16, 0), (16, 7), (16, 15)],
)
def test_framewise_matches_full_graph_with_kv_eos_and_request_migration(frames, eos_frame, separate_metadata):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
        MiniCPMO45OmniTTSForConditionalGeneration as Model,
    )
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
        _flush_cuda_kstep_host_pending,
    )

    scores = torch.full((frames, 2, VOCAB_SIZE), -torch.inf, device="cuda")
    scores[:, :, 5] = -0.2
    scores[:, :, 7] = 0
    scores[:, :, 9] = 0.3
    scores[eos_frame, 0, :] = -torch.inf
    scores[eos_frame, 0, VOCAB_SIZE - 1] = 0

    def build():
        generators = {name: torch.Generator(device="cuda").manual_seed(seed) for name, seed in (("a", 123), ("b", 456))}
        model = SimpleNamespace(
            _request_audio_states={},
            _request_codec_history={},
            _codec_temperature=0.8,
            _codec_top_p=1.0,
            _codec_top_k=0,
            _codec_repetition_penalty=1.0,
            _codec_min_tokens=0,
            _codec_max_tokens=100,
            _codec_eos_id=VOCAB_SIZE - 1,
            _codec_seed=7,
            _codec_fused_prelude=True,
            _codec_fused_tail=True,
            audio_bos_token_id=VOCAB_SIZE - 2,
            _control_logits_dtype=torch.float32,
            head_code=[lambda hidden: hidden],
            emb_code=[lambda tokens: tokens[:, None].expand(-1, VOCAB_SIZE).float()],
            _request_generator=lambda request_id, device: generators[request_id],
            _merge_request_codec_params=lambda *args, **kwargs: None,
        )
        for name in ("prepare_cuda_kstep", "cuda_kstep_frame", "commit_cuda_kstep"):
            setattr(model, name, MethodType(getattr(Model, name), model))
        slots = torch.arange(frames, device="cuda")[None].expand(2, -1).clone()
        slots[1].add_(32)
        metadata = SimpleNamespace(
            slot_mapping=slots[:, 0].clone(),
            seq_lens=torch.ones(2, device="cuda", dtype=torch.int),
        )
        narrow = CUDANarrowStep(
            2,
            frames,
            torch.zeros((2, VOCAB_SIZE), device="cuda"),
            torch.zeros(2, device="cuda", dtype=torch.long),
            slots,
            torch.arange(frames, device="cuda")[None].expand(2, -1).clone(),
            torch.arange(1, frames + 1, device="cuda", dtype=torch.int)[None].expand(2, -1).clone(),
            {"layer": metadata},
            layer_steps={
                "layer": (
                    slots,
                    torch.arange(1, frames + 1, device="cuda", dtype=torch.int)[None].expand(2, -1).clone(),
                )
            },
        )
        cache = torch.zeros((2, 1, 32, 2), device="cuda")
        second_cache = torch.zeros_like(cache)
        if separate_metadata:
            second_slots = 63 - slots
            second_lengths = narrow.step_seq_lens + 5
            second_metadata = SimpleNamespace(
                slot_mapping=second_slots[:, 0].clone(),
                seq_lens=second_lengths[:, 0].clone(),
            )
        else:
            second_slots, second_lengths = narrow.layer_steps["layer"]
            second_metadata = metadata
        narrow.metadata["second"] = second_metadata
        narrow.layer_steps["second"] = second_slots, second_lengths
        transaction = FlashAttentionKVTransaction(
            {"layer": cache, "second": second_cache},
            {"layer": slots, "second": second_slots},
        )
        row_ids = torch.arange(2, device="cuda")

        def backbone(*, inputs_embeds, positions, **kwargs):
            update = inputs_embeds[:, :2] + positions[:, None] + metadata.seq_lens[:, None]
            cache.view(-1, 2).index_copy_(0, metadata.slot_mapping, update)
            second_update = inputs_embeds[:, :2] - positions[:, None] + second_metadata.seq_lens[:, None]
            second_cache.view(-1, 2).index_copy_(0, second_metadata.slot_mapping, second_update)
            return scores[positions, row_ids].clone()

        model.tts_model = backbone
        return model, narrow, transaction, generators, (cache, second_cache)

    full = build()
    framewise = build()
    for iteration in range(4):
        outcomes = []
        order = ("a", "b") if iteration < 2 else ("b", "a")
        for mode, (model, narrow, transaction, generators, cache) in enumerate((full, framewise)):
            model._request_audio_states.clear()
            model._request_codec_history.clear()
            narrow.inputs_embeds.fill_(iteration + 0.25)
            state = model.prepare_cuda_kstep(
                narrow.inputs_embeds,
                frames,
                model_intermediate_buffer=[{"request_id": name} for name in order],
                request_token_spans=[(0, 1), (1, 2)],
            )
            assert state is not None and model._cuda_kstep_rng_increment
            assert all(g is None for g in model._cuda_kstep_generators)

            def snapshot():
                return state.snapshot(), transaction.snapshot(first_frame_only=bool(mode)), narrow.inputs_embeds.clone()

            def restore(saved):
                state.restore(saved[0])
                transaction.restore(saved[1])
                narrow.inputs_embeds.copy_(saved[2])

            def forward_frames():
                hidden_frames, stops = [], []
                for frame in range(frames):
                    narrow.select(frame)
                    hidden = model.tts_model(inputs_embeds=narrow.inputs_embeds, positions=narrow.positions)
                    hidden_frames.append(hidden.clone())
                    feedback, stop = model.cuda_kstep_frame(hidden, frame)
                    narrow.inputs_embeds.copy_(feedback)
                    stops.append(stop)
                return torch.stack(hidden_frames, dim=1).reshape(-1, VOCAB_SIZE), torch.stack(stops, dim=1)

            key = state.storage_key()
            if mode:
                hidden, stops = _run_cuda_framewise_step(
                    narrow,
                    model=model,
                    owner=model,
                    workspace=state,
                    state_key=key,
                    snapshot=snapshot,
                    restore=restore,
                )
            else:
                hidden, stops = narrow.run_fused(forward_frames, state_key=key, snapshot=snapshot, restore=restore)
            model.commit_cuda_kstep(hidden)
            _flush_cuda_kstep_host_pending(model)
            outcomes.append(
                (
                    hidden.clone(),
                    stops.clone(),
                    torch.stack(cache).clone(),
                    state.snapshot(),
                    {name: g.get_state().clone() for name, g in generators.items()},
                )
            )
            assert narrow.captures == 1
            assert narrow.replays == (iteration + 1) * (frames if mode else 1)
            assert narrow.eager_calls == 0
            assert model._cuda_kstep_binding[0] is state
            assert state.emits[:, 0].sum().item() == eos_frame
            assert not state.emits[eos_frame:, 0].any()
            assert state.stops[eos_frame:, 0].all()
            assert state.emits[:, 1].all()

        for lhs, rhs in zip(outcomes[0][:3], outcomes[1][:3]):
            torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
        for left, right in zip(outcomes[0][3:], outcomes[1][3:]):
            assert left.keys() == right.keys()
            for name in left:
                torch.testing.assert_close(left[name], right[name], rtol=0, atol=0)
