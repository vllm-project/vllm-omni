# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FastPAN2 contract parsing, PDD sampler arithmetic and VSA2 layout, without the private checkpoint."""

import json
import math

import pytest
import torch

from vllm_omni.diffusion.attention.ops.vsa2 import VSA2_BLOCK_ROWS, vsa2_geometry, vsa2_topk
from vllm_omni.diffusion.data import AttentionConfig
from vllm_omni.diffusion.models.minimax_h3.pdd import PDD_INDICES, MiniMaxH3PDDOutput, pdd_partition
from vllm_omni.diffusion.models.pan2.fastpan2 import (
    FASTPAN2_STEPS,
    load_fastpan2_contract,
    parse_fastpan2_contract,
)
from vllm_omni.diffusion.models.pan2.pipeline_pan2 import _check_pan2_request, _select_fastpan2_attention
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_extras.registry import get_video_generation_defaults

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

RELEASED_CONTRACT = {
    "attention_backend": "VIDEO_SPARSE_ATTN_H3",
    "conditioning": "first_latent_frame",
    "grid_max_t": 0.999,
    "guidance_scale": 1.0,
    "model_type": "pan2",
    "num_inference_steps": 8,
    "pdd_step_indices": [0, 4, 8, 12, 16, 20, 24, 28, 32],
    "pdd_steps": 32,
    "precision_decoding": "float32",
    "schema": "pan2-pdd-inference-contract-v1",
    "transformer_component": "transformer",
    "transformer_forwards": 8,
    "video_scheduler_shift": 9.0,
    "vsa_compress_text_keys": True,
    "vsa_sparsity": 0.9,
    "vsa_tile_policy": ["first", "last", "last"],
    "vsa_tile_size": 128,
    "vsa_variant": "vsa2",
}


def _parse(contract, pdd_steps=32, shift=9.0):
    """Parse a contract against the given checkpoint configs."""
    return parse_fastpan2_contract(contract, transformer_pdd_steps=pdd_steps, scheduler_shift=shift, source="test")


def test_released_contract_parses():
    """The published FastPAN2 contract yields its shift, sparsity and time tile policy."""
    contract = _parse(RELEASED_CONTRACT)
    assert (contract.shift, contract.sparsity, contract.first_time_tile) == (9.0, 0.9, True)


@pytest.mark.parametrize(
    "update,match",
    [
        ({"vsa_variant": "vsa"}, "vsa_variant"),
        ({"vsa_dense_layers": [0]}, "vsa_dense_layers"),
        ({"vsa_tile_policy": ["center", "last", "last"]}, "vsa_tile_policy"),
        ({"vsa_tile_policy": ["first", "first", "last"]}, "vsa_tile_policy"),
        ({"vsa_tile_size": 64}, "vsa_tile_size"),
        ({"vsa_compress_text_keys": False}, "vsa_compress_text_keys"),
        ({"guidance_scale": 2.5}, "guidance_scale"),
        ({"pdd_step_indices": [0, 8, 16, 24, 32]}, "pdd_step_indices"),
        ({"attention_backend": "FLASH_ATTN"}, "attention_backend"),
        ({"vsa_sparsity": 1.0}, "vsa_sparsity"),
        ({"extra_field": 1}, "unknown"),
        ({"schema": "other"}, "schema"),
    ],
)
def test_contract_refuses_values_vllm_omni_does_not_run(update, match):
    """Values outside the implemented contract are refused, not ignored."""
    with pytest.raises(ValueError, match=match):
        _parse({**RELEASED_CONTRACT, **update})


def test_contract_refuses_missing_field_and_disagreeing_checkpoint_files():
    """Missing fields and disagreeing transformer or scheduler configs are refused."""
    with pytest.raises(ValueError, match="missing"):
        _parse({k: v for k, v in RELEASED_CONTRACT.items() if k != "vsa_sparsity"})
    with pytest.raises(ValueError, match="transformer/config.json"):
        _parse(RELEASED_CONTRACT, pdd_steps=None)
    with pytest.raises(ValueError, match="scheduler"):
        _parse(RELEASED_CONTRACT, shift=5.0)


def _write_checkpoint(root, *, contract=None, pdd_steps=None):
    """Write the config files a contract is checked against."""
    (root / "transformer").mkdir()
    (root / "scheduler").mkdir()
    transformer = {"_class_name": "PAN2Transformer3DModel"}
    if pdd_steps is not None:
        transformer["pdd_steps"] = pdd_steps
    (root / "transformer" / "config.json").write_text(json.dumps(transformer))
    (root / "scheduler" / "scheduler_config.json").write_text(json.dumps({"shift": 9.0}))
    if contract is not None:
        (root / "fastvideo_inference.json").write_text(json.dumps(contract))


def test_teacher_checkpoint_has_no_contract(tmp_path):
    """A PAN 2 teacher checkpoint keeps the teacher path."""
    _write_checkpoint(tmp_path)
    assert load_fastpan2_contract(str(tmp_path), None) is None


def test_student_checkpoint_loads_its_contract(tmp_path):
    """A checkpoint with fastvideo_inference.json switches to the student path."""
    _write_checkpoint(tmp_path, contract=RELEASED_CONTRACT, pdd_steps=32)
    assert load_fastpan2_contract(str(tmp_path), None).first_time_tile


def test_widened_head_without_contract_is_refused(tmp_path):
    """A widened PDD head without its sampling contract is refused."""
    _write_checkpoint(tmp_path, pdd_steps=32)
    with pytest.raises(ValueError, match="trained partition"):
        load_fastpan2_contract(str(tmp_path), None)


def _fastvideo_plan(shift, num_steps=8):
    """FastVideo's ``pdd_student_step_indices``, ``build_pdd_sampling_plan`` and ``pan2_pdd_transformer_timestep``."""
    grid = torch.linspace(0.999, 0.0, 33, dtype=torch.float64).clamp(max=0.999)
    indices = torch.arange(num_steps + 1) * 32 // num_steps

    def sigma(base):
        """The shifted noise level of base-clock time ``base``."""
        return shift * base * 0.999 / (base * (shift - 1.0) + 0.999)

    start, end = grid[:-1], grid[1:]
    weights = shift * 0.999**2 * (end - start) / ((0.999 + (shift - 1.0) * start) * (0.999 + (shift - 1.0) * end))
    node_sigmas = sigma(grid[indices])
    timesteps, increments = [], []
    for step in range(num_steps):
        unit = (grid[indices[step] : indices[step] + 1] * 1000 / 1000).clamp(0.0, 0.999)
        timesteps.append((sigma(unit) * 1000).to(torch.float32))
        increments.append(weights[indices[step] : indices[step + 1]].sum().to(torch.float32))
    return node_sigmas[:1].to(torch.float32), torch.cat(timesteps), torch.stack(increments), weights, indices


@pytest.mark.parametrize("num_steps", [None, 1, 3, 4, 8, 16, 32])
def test_sampler_arithmetic_matches_fastvideo_bit_for_bit(num_steps):
    """Partition, initial sigma, timesteps and block increments equal FastVideo's fp32 values exactly."""
    contract = _parse(RELEASED_CONTRACT)
    steps = FASTPAN2_STEPS if num_steps is None else num_steps
    initial, timesteps, increments, _, indices = _fastvideo_plan(9.0, steps)
    partition = contract.partition(num_steps)
    assert partition == tuple(indices.tolist())
    assert contract.initial_sigma == initial.item()
    assert [contract.timestep(partition, step) for step in range(steps)] == timesteps.tolist()
    assert [contract.increment(partition, step) for step in range(steps)] == increments.tolist()


def test_eight_steps_are_the_trained_partition():
    """Eight requested steps reproduce the checkpoint's trained partition, so they keep the cached head weights."""
    assert pdd_partition(8) == PDD_INDICES
    with pytest.raises(ValueError, match="1 to 32"):
        pdd_partition(33)


@pytest.mark.parametrize("num_steps,step", [(16, 5), (5, 2), (32, 31)])
def test_bf16_pdd_head_fuses_other_partitions_like_fastvideo(num_steps, step):
    """A non-trained partition fuses its block of heads like FastVideo's PDDReplicatedLinear."""
    torch.manual_seed(step)
    head = MiniMaxH3PDDOutput(16, 6, shift=9.0, params_dtype=torch.bfloat16)
    with torch.no_grad():
        head.weight.normal_()
        head.bias.normal_()
    _, _, _, weights, indices = _fastvideo_plan(9.0, num_steps)
    start, end = int(indices[step]), int(indices[step + 1])
    normalized = (weights[start:end] / weights[start:end].sum()).to(torch.float32)
    fused_weight = torch.einsum("n,n...->...", normalized, head.weight.unflatten(0, (32, 6))[start:end].float())
    fused_bias = torch.einsum("n,n...->...", normalized, head.bias.unflatten(0, (32, 6))[start:end].float())
    x = torch.randn(3, 16, dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(x, fused_weight.bfloat16(), fused_bias.bfloat16())
    torch.testing.assert_close(head(x, step, tuple(indices.tolist())), expected, rtol=0, atol=0)


@pytest.mark.parametrize("step", range(8))
def test_bf16_pdd_head_fuses_like_fastvideo(step):
    """The bf16 head fuses its block like FastVideo's PDDReplicatedLinear with fp32 decoding."""
    torch.manual_seed(step)
    head = MiniMaxH3PDDOutput(16, 6, shift=9.0, params_dtype=torch.bfloat16)
    with torch.no_grad():
        head.weight.normal_()
        head.bias.normal_()
    weights = _fastvideo_plan(9.0)[3]
    start, end = 4 * step, 4 * step + 4
    normalized = (weights[start:end] / weights[start:end].sum()).to(torch.float32)
    fused_weight = torch.einsum("n,n...->...", normalized, head.weight.unflatten(0, (32, 6))[start:end].float())
    fused_bias = torch.einsum("n,n...->...", normalized, head.bias.unflatten(0, (32, 6))[start:end].float())
    x = torch.randn(3, 16, dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(x, fused_weight.bfloat16(), fused_bias.bfloat16())
    torch.testing.assert_close(head(x, step), expected, rtol=0, atol=0)


def test_student_requests_must_keep_the_distilled_sampler():
    """Requests may run 1 to 32 forwards but may not change the guidance, negative prompt or shift of the student."""
    contract = _parse(RELEASED_CONTRACT)
    _check_pan2_request(OmniDiffusionSamplingParams(), {"prompt": "x"}, 32, contract)
    for steps in (1, 4, 16, 32):
        _check_pan2_request(OmniDiffusionSamplingParams(num_inference_steps=steps), {"prompt": "x"}, 32, contract)
    for params, prompt, match in (
        (OmniDiffusionSamplingParams(num_inference_steps=50), {"prompt": "x"}, "1 to 32"),
        (OmniDiffusionSamplingParams(num_inference_steps=0), {"prompt": "x"}, "1 to 32"),
        (OmniDiffusionSamplingParams(guidance_scale=2.5, guidance_scale_provided=True), {"prompt": "x"}, "guidance"),
        (OmniDiffusionSamplingParams(), {"prompt": "x", "negative_prompt": "y"}, "negative prompt"),
        (OmniDiffusionSamplingParams(extra_args={"flow_shift": 5.0}), {"prompt": "x"}, "flow shift"),
    ):
        with pytest.raises(OmniClientError, match=match):
            _check_pan2_request(params, prompt, 32, contract)


def _expected_tiles(grid, first_time_tile):
    """FastVideo's VSA2 layout: frames enumerated last to first under the ``first`` policy, tiles padded at the end."""
    num_t, num_h, num_w = grid
    t = torch.arange(num_t)
    if first_time_tile:
        t = num_t - 1 - t
    t, h, w = torch.meshgrid(t, torch.arange(num_h), torch.arange(num_w), indexing="ij")
    tiles_h, tiles_w = math.ceil(num_h / 4), math.ceil(num_w / 8)
    tile = ((t // 4) * tiles_h + h // 4) * tiles_w + w // 8
    window = ((t % 4) // 2 * 2 + (h % 4) // 2) * 4 + (w % 8) // 2
    return tile.reshape(-1), window.reshape(-1)


@pytest.mark.parametrize("first_time_tile", [True, False])
@pytest.mark.parametrize("grid,text_len", [((5, 22, 39), 300), ((31, 22, 39), 1100), ((4, 4, 8), 128)])
def test_vsa2_geometry_matches_fastvideo_layout(grid, text_len, first_time_tile):
    """Tiles, router windows and block sizes follow FastVideo's VSA2 layout."""
    geometry = vsa2_geometry(text_len, grid, first_time_tile, torch.device("cpu"))
    tile, window = _expected_tiles(grid, first_time_tile)
    prefix_blocks = math.ceil(text_len / VSA2_BLOCK_ROWS)
    assert geometry.prefix_blocks == prefix_blocks
    assert torch.equal(geometry.video_rows // VSA2_BLOCK_ROWS - prefix_blocks, tile)
    assert torch.equal(geometry.video_windows, tile * 16 + window)
    rows = torch.cat([geometry.prefix_rows, geometry.video_rows])
    assert rows.unique().numel() == text_len + math.prod(grid)
    filled = torch.zeros(geometry.blocks, VSA2_BLOCK_ROWS, dtype=torch.bool)
    filled.view(-1)[rows] = True
    assert torch.equal(filled.sum(1).to(torch.int32), geometry.block_sizes)
    assert torch.equal(filled, torch.arange(VSA2_BLOCK_ROWS)[None] < geometry.block_sizes[:, None].long())


def test_first_time_tile_isolates_the_first_latent_frame():
    """With 4k+1 latent frames the first frame gets a time tile of its own."""
    geometry = vsa2_geometry(10, (5, 4, 8), True, torch.device("cpu"))
    assert geometry.block_sizes.tolist() == [10, 128, 32]
    assert torch.equal(geometry.video_rows[:32] // VSA2_BLOCK_ROWS, torch.full((32,), 2))


def test_topk_matches_fastvideo_compute_topk():
    """The kept tiles per query tile follow FastVideo's compute_topk."""
    assert vsa2_topk(0.9, 240) == 24
    assert vsa2_topk(0.9, 5) == 1
    assert vsa2_topk(0.0, 7) == 7


def test_serving_defaults_follow_the_checkpoint(tmp_path):
    """A FastPAN2 checkpoint gets 8 unguided steps as serving and example defaults; PAN 2 keeps 50 at CFG 2.5."""
    teacher, student = tmp_path / "teacher", tmp_path / "student"
    teacher.mkdir()
    student.mkdir()
    _write_checkpoint(teacher)
    _write_checkpoint(student, contract=RELEASED_CONTRACT, pdd_steps=32)
    for model, steps, guidance in ((None, 50, 2.5), (str(teacher), 50, 2.5), (str(student), 8, 1.0)):
        defaults = get_video_generation_defaults("PAN2ModularPipeline", None, model=model)
        assert (defaults.num_inference_steps, defaults.guidance_scale) == (steps, guidance)


@pytest.mark.parametrize(
    "configured,expected",
    [
        ({}, "FASTVIDEO_VSA"),
        ({"default": {"backend": "FLASH_ATTN"}}, None),
        ({"per_role": {"self": {"backend": "TORCH_SDPA"}}}, None),
    ],
)
def test_student_selects_vsa2_unless_the_server_chose(configured, expected):
    """The joint attention gets FASTVIDEO_VSA only when no backend was configured for it."""

    class Config:
        """The attribute of OmniDiffusionConfig the selection reads."""

        diffusion_attention_config = AttentionConfig(**configured)

    config = Config()
    _select_fastpan2_attention(config)
    selected = config.diffusion_attention_config.per_role.get("pan2.joint")
    assert (selected.backend if selected is not None else None) == expected
