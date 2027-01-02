# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for Ora's action decoder, state prompt and action denormalization."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext, LogitsProcRequestState

from vllm_omni.model_executor.models.ora import CAMERA_KEYS, OraActionDecoder, OraPolicyIO
from vllm_omni.model_executor.models.ora.action_logits import ACTION_TURN_ARG, OraActionLogitsProcessor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ACTION_OFFSET = 1000
ARGUMENTS = {
    "architecture": "h32_conv_fsq",
    "rotation_representation": "rot6d",
    "width": 16,
    "decoder_depth": 1,
    "heads": 2,
    "chunk_length": 5,
    "latent_positions": 5,
    "fsq_groups": 1,
    "fsq_levels": [8, 8, 8, 8],
    "factored_gripper": False,
    "tangent_rotation": False,
    "per_step_gripper": False,
    "clip_value": 4.0,
    "mu_law": 30.0,
}
DECODER_KWARGS = dict(
    width=16,
    decoder_depth=1,
    heads=2,
    chunk_length=5,
    latent_positions=5,
    fsq_levels=(8, 8, 8, 8),
    clip_value=4.0,
    mu_law=30.0,
)


def _write_checkpoint(path, arguments=ARGUMENTS):
    torch.manual_seed(0)
    decoder = OraActionDecoder(**DECODER_KWARGS)
    state = decoder.state_dict()
    state["encoder.input.weight"] = torch.zeros(16, 20)
    state["quantizer.in_proj.weight"] = torch.zeros(4, 16)
    torch.save({"arguments": arguments, "model": state}, path)
    return decoder, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def checkpoint_dir(tmp_path):
    _, digest = _write_checkpoint(tmp_path / "action_tokenizer.pt")
    gripper = np.zeros(20)
    gripper[[9, 19]] = 1
    offset = np.zeros(20)
    offset[[3, 7, 13, 17]] = 1
    (tmp_path / "action_config.json").write_text(
        json.dumps(
            {
                "action_protocol": "direct_action_v1",
                "action_norm_type": "quantile_regularize",
                "state_norm_type": "quantile",
                "state_tokenizer": {"num_bins": 256, "zero_pad_bin_indices": True},
                "token_layout": {"action_token_offset": ACTION_OFFSET, "action_token_count": 4096},
                "action_tokenizer": {
                    "checkpoint_path": "action_tokenizer.pt",
                    "checkpoint_sha256": digest,
                    "expected_n_tokens": 5,
                },
            }
        )
    )
    (tmp_path / "norm_stats.json").write_text(
        json.dumps(
            {
                "embodiment": {
                    "state": {"q01": [-1.0] * 20, "q99": [3.0] * 20},
                    "action": {
                        "q01": [-0.5] * 20,
                        "q99": [2.0] * 20,
                        "offset": offset.tolist(),
                        "gripper_mask": gripper.tolist(),
                    },
                }
            }
        )
    )
    return tmp_path


def test_decoder_loads_only_decoder_weights_and_checks_digest(tmp_path):
    path = tmp_path / "codec.pt"
    reference, digest = _write_checkpoint(path)
    decoder = OraActionDecoder.from_checkpoint(path, digest)
    ids = torch.tensor([[0, 1, 511, 4095, 2048]])
    assert torch.equal(decoder(ids), reference.eval().requires_grad_(False)(ids))
    with pytest.raises(ValueError, match="SHA-256"):
        OraActionDecoder.from_checkpoint(path, "0" * 64)


def test_decoder_rejects_unsupported_layout(tmp_path):
    path = tmp_path / "codec.pt"
    _, digest = _write_checkpoint(path, {**ARGUMENTS, "factored_gripper": True})
    with pytest.raises(ValueError, match="unsupported"):
        OraActionDecoder.from_checkpoint(path, digest)


def test_decoder_bounds_motion_and_gripper():
    torch.manual_seed(0)
    decoder = OraActionDecoder(**DECODER_KWARGS).eval()
    with torch.no_grad():
        decoder.decoder.output.weight.mul_(100)
        actions = decoder(torch.randint(0, 4096, (4, 5))).reshape(4, 5, 2, 10)
    assert actions.shape == (4, 5, 2, 10)
    assert actions[..., :9].abs().max() <= 4.0
    assert ((actions[..., 9] >= 0) & (actions[..., 9] <= 1)).all()
    with pytest.raises(ValueError, match="action token ids"):
        decoder(torch.tensor([[0, 0, 0, 0, 4096]]))


def test_decoder_rejects_malformed_token_ids():
    decoder = OraActionDecoder(**DECODER_KWARGS).eval()
    with pytest.raises(ValueError, match="shape"):
        decoder(torch.tensor([[7], [9]]))
    with pytest.raises(ValueError, match="integers"):
        decoder(torch.tensor([[0.0, 1.5, 2.0, 3.0, 4.0]]))


def test_state_text_bins_quantile_range(checkpoint_dir):
    io = OraPolicyIO(checkpoint_dir)
    state = np.full(20, 1.0, dtype=np.float32)
    state[:3] = -1.0, 3.0, 1.2
    bins = io.state_text(state).removeprefix("State: ").removesuffix(";").split(" ")
    assert len(bins) == 20 and all(len(b) == 3 for b in bins)
    assert bins[:3] == ["000", "255", "140"]


def test_state_text_rejects_partial_or_non_finite_state(checkpoint_dir):
    io = OraPolicyIO(checkpoint_dir)
    with pytest.raises(ValueError, match="shape"):
        io.state_text(np.array([1.0], dtype=np.float32))
    state = np.ones(20, dtype=np.float32)
    state[4] = np.nan
    with pytest.raises(ValueError, match="finite"):
        io.state_text(state)


def test_prompt_lists_cameras_state_then_instruction(checkpoint_dir):
    io = OraPolicyIO(checkpoint_dir)
    (message,) = io.build_messages(np.zeros(20, dtype=np.float32), "Uncap the pen.")
    content = message["content"]
    positions = [content.index(f"{key}: <|vision_start|><|image_pad|><|vision_end|>") for key in CAMERA_KEYS]
    assert positions == sorted(positions) and positions[0] == 0
    assert content.index("State: ") > positions[-1]
    assert content.endswith(";Uncap the pen.")


def test_build_prompt_opens_an_action_turn(checkpoint_dir):
    io = OraPolicyIO(checkpoint_dir)
    calls = []

    def apply_chat_template(messages, **kwargs):
        calls.append((messages, kwargs))
        return "rendered"

    tokenizer = SimpleNamespace(apply_chat_template=apply_chat_template)
    state = np.zeros(20, dtype=np.float32)
    images = ["base", "left", "right"]
    prompt = io.build_prompt(tokenizer, images, state, "Uncap the pen.")
    assert prompt == {"prompt": "rendered", "multi_modal_data": {"image": images}}
    ((messages, kwargs),) = calls
    assert messages == io.build_messages(state, "Uncap the pen.")
    assert kwargs == {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": True,
        "is_action_generation": True,
    }
    for wrong in (images[:2], [*images, "extra"]):
        with pytest.raises(ValueError, match="3 images"):
            io.build_prompt(tokenizer, wrong, state, "Uncap the pen.")


def test_action_logits_processor_masks_only_opted_in_rows(checkpoint_dir):
    vocab = ACTION_OFFSET + 4096 + 8
    req_states = LogitsProcRequestState(
        device=torch.device("cpu"),
        max_num_reqs=4,
        vocab_size=vocab,
        all_token_ids=None,
        prompt_len=None,
        prefill_len=None,
        total_len=None,
    )
    processor = OraActionLogitsProcessor(
        SimpleNamespace(model_config=SimpleNamespace(model=str(checkpoint_dir), revision=None)), req_states
    )
    assert processor.add_request(1, SamplingParams(max_tokens=5, extra_args={ACTION_TURN_ARG: True}))
    assert not processor.add_request(3, SamplingParams())
    with pytest.raises(ValueError, match="max_tokens=5"):
        processor.add_request(2, SamplingParams(max_tokens=16, extra_args={ACTION_TURN_ARG: True}))
    processor.apply_staged_writes()
    logits = torch.randn(2, vocab)
    original = logits.clone()
    slots = torch.tensor([1, 3], dtype=torch.int32)
    ctx = LogitsContext(
        expanded_idx_mapping=slots,
        idx_mapping=slots,
        idx_mapping_np=slots.numpy(),
        expanded_local_pos=torch.zeros(2, dtype=torch.int32),
        input_ids=torch.zeros(2, dtype=torch.int32),
        pos=torch.zeros(2, dtype=torch.int32),
        seq_lens_upper_bound_np=np.ones(2, dtype=np.int32),
    )
    out = processor.apply(logits, ctx)
    assert torch.isinf(out[0, :ACTION_OFFSET]).all() and torch.isinf(out[0, ACTION_OFFSET + 4096 :]).all()
    assert torch.equal(out[0, ACTION_OFFSET : ACTION_OFFSET + 4096], original[0, ACTION_OFFSET : ACTION_OFFSET + 4096])
    assert torch.equal(out[1], original[1])


def test_action_turn_requires_five_tokens():
    OraActionLogitsProcessor.validate_params(SamplingParams(max_tokens=5, extra_args={ACTION_TURN_ARG: True}))
    OraActionLogitsProcessor.validate_params(SamplingParams(max_tokens=16))
    with pytest.raises(ValueError, match="max_tokens=5"):
        OraActionLogitsProcessor.validate_params(SamplingParams(max_tokens=16, extra_args={ACTION_TURN_ARG: True}))


def test_decode_actions_denormalizes_motion_and_keeps_gripper(checkpoint_dir):
    io = OraPolicyIO(checkpoint_dir)
    ids = [ACTION_OFFSET + i for i in (0, 7, 63, 511, 4095)]
    normalized = io.decoder(torch.tensor([ids]) - ACTION_OFFSET)[0].detach().numpy()
    actions = io.decode_actions(ids)
    assert actions.shape == (5, 20)
    np.testing.assert_array_equal(actions[:, [9, 19]], normalized[:, [9, 19]])
    np.testing.assert_allclose(actions[:, 0], normalized[:, 0] * 2.0)
    np.testing.assert_allclose(actions[:, 3], normalized[:, 3] * 1.5 + 1.0)
    with pytest.raises(ValueError, match="5 action tokens"):
        io.decode_actions(ids[:4])
