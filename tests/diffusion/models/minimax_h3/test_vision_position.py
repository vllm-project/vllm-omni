# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU bytewise gates for global and rank-local position interpolation."""

import ast
import importlib.util
import sys
from bisect import bisect_left
from pathlib import Path

import pytest
import torch


def load_module():
    path = Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/minimax_h3/vision_parallel.py"
    spec = importlib.util.spec_from_file_location("vision_position_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def assert_bytes(left, right):
    assert left.shape == right.shape and left.dtype == right.dtype
    assert left.stride() == right.stride()
    assert torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))


pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def reference_interpolate(self, grid_thw: torch.Tensor) -> torch.Tensor:
    grid_thw_list = grid_thw.tolist()
    grid_ts = [row[0] for row in grid_thw_list]
    grid_hs = [row[1] for row in grid_thw_list]
    grid_ws = [row[2] for row in grid_thw_list]
    device = self.pos_embed.weight.device
    idx_list: list[list[int]] = [[] for _ in range(4)]
    weight_list: list[list[float]] = [[] for _ in range(4)]
    for _, h, w in grid_thw_list:
        h_idxs = torch.linspace(0, self.num_grid_per_side - 1, h)
        w_idxs = torch.linspace(0, self.num_grid_per_side - 1, w)
        h_idxs_floor = h_idxs.int()
        w_idxs_floor = w_idxs.int()
        h_idxs_ceil = (h_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)
        w_idxs_ceil = (w_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)
        dh = h_idxs - h_idxs_floor
        dw = w_idxs - w_idxs_floor
        base_h = h_idxs_floor * self.num_grid_per_side
        base_h_ceil = h_idxs_ceil * self.num_grid_per_side
        indices = [
            (base_h[None].T + w_idxs_floor[None]).flatten(),
            (base_h[None].T + w_idxs_ceil[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
        ]
        weights = [
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]
        for i in range(4):
            idx_list[i].extend(indices[i].tolist())
            weight_list[i].extend(weights[i].tolist())
    idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=device)
    weight_tensor = torch.tensor(weight_list, dtype=self.pos_embed.weight.dtype, device=device)
    pos_embeds = self.pos_embed(idx_tensor).to(device) * weight_tensor[:, :, None]
    patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]
    patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws)])
    patch_pos_embeds_permute = []
    merge_size = self.spatial_merge_size
    for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws):
        pos_embed = pos_embed.repeat(t, 1)
        pos_embed = (
            pos_embed.view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
            .permute(0, 1, 3, 2, 4, 5)
            .flatten(0, 4)
        )
        patch_pos_embeds_permute.append(pos_embed)
    return torch.cat(patch_pos_embeds_permute)


def current_method():
    path = Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/minimax_h3/encoder.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    method = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "fast_pos_embed_interpolate"
    )
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[method.name]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "merge,grid",
    [(1, [[2, 3, 5], [1, 2, 7]]), (2, [[2, 6, 10], [1, 4, 2]]), (4, [[1, 8, 12], [3, 4, 4]]), (2, [[1, 2, 2]])],
)
def test_local_interpolation_matches_frozen_reference(mocker, dtype, merge, grid):
    model = mocker.Mock(
        pos_embed=torch.nn.Embedding(49, 19, dtype=dtype), num_grid_per_side=7, spatial_merge_size=merge
    )
    with torch.no_grad():
        values = torch.arange(49 * 19).reshape(49, 19)
        model.pos_embed.weight.copy_(((values % 31 - 15) * 0.125).to(dtype))
        model.pos_embed.weight[0, 0] = -0.0
    grid = torch.tensor(grid)
    reference = reference_interpolate(model, grid)
    method = current_method()
    assert_bytes(method(model, grid), reference)
    plan = load_module().build_vision_plan(
        tuple(h * w for t, h, w in grid.tolist() for _ in range(t)), 8, merge_size=merge
    )
    selections = list(plan.rank_token_indices) + [(reference.shape[0] - 1, 0, 0, reference.shape[0] // 2)]
    for ids in selections:
        seen = []
        hook = model.pos_embed.register_forward_pre_hook(lambda module, args: seen.append(tuple(args[0].shape)))
        try:
            result = method(model, grid, token_indices=ids)
        finally:
            hook.remove()
        assert_bytes(result, reference.index_select(0, torch.tensor(ids, dtype=torch.long)))
        assert seen == [(4, len(ids))]
        assert torch.isfinite(result).all()


@pytest.mark.parametrize("ids", [(-1,), (4,)])
def test_invalid_local_token_ids(mocker, ids):
    model = mocker.Mock(pos_embed=torch.nn.Embedding(49, 3), num_grid_per_side=7, spatial_merge_size=2)
    with pytest.raises(ValueError, match="token"):
        current_method()(model, torch.tensor([[1, 2, 2]]), token_indices=ids)


def test_large_bf16_representative_grid(mocker):
    # Representative factorization of the historical segment lengths, not a
    # claim that these h/w values are the original frozen six-image geometry.
    grid = torch.tensor([[1, 136, 60], [1, 136, 60], [1, 44, 20], [1, 30, 22], [1, 30, 22], [1, 66, 116]])
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = mocker.Mock(
            pos_embed=torch.nn.Embedding(48**2, 1152, dtype=torch.bfloat16), num_grid_per_side=48, spatial_merge_size=2
        )
        generator = torch.Generator().manual_seed(9398)
        with torch.no_grad():
            model.pos_embed.weight.copy_(torch.randn(model.pos_embed.weight.shape, generator=generator))
            reference = reference_interpolate(model, grid)
            plan = load_module().build_vision_plan((8160, 8160, 880, 660, 660, 7656), 8)
            for ids in plan.rank_token_indices:
                result = current_method()(model, grid, token_indices=ids)
                assert_bytes(result, reference[list(ids)])
    finally:
        torch.set_num_threads(threads)


def extracted_module(*nodes: ast.stmt) -> ast.Module:
    """Wrap extracted statements, keeping annotations lazy as in their own module."""
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    return ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))


def sp_namespace(mocker, rank, size):
    path = Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/minimax_h3/vision_sp.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    method = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "forward_vision_sp")
    parallel = load_module()
    exact_path = path.with_name("vision_exact.py")
    exact_spec = importlib.util.spec_from_file_location("vision_exact_position_test", exact_path)
    assert exact_spec is not None and exact_spec.loader is not None
    exact = importlib.util.module_from_spec(exact_spec)
    exact_spec.loader.exec_module(exact)
    namespace = {
        "torch": torch,
        "dist": mocker.Mock(get_world_size=mocker.Mock(return_value=size)),
        "build_vision_plan": parallel.build_vision_plan,
        "VisionAllToAll": lambda *args, **kwargs: mocker.Mock(rank=rank),
        "gather_vision_outputs": lambda result, *args, **kwargs: result,
        "positions": exact.positions,
    }
    exec(compile(extracted_module(method), str(path), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("last_rank", [False, True])
def test_vision_sp_position_dispatches_only_local_tokens(mocker, size, last_rank):
    rank = size - 1 if last_rank else 0
    namespace = sp_namespace(mocker, rank, size)
    model = mocker.Mock(
        pos_embed=torch.nn.Embedding(49, 4),
        num_grid_per_side=7,
        spatial_merge_size=2,
        config=mocker.Mock(num_heads=16),
        patch_embed=lambda pixels: pixels,
        rot_pos_emb=mocker.Mock(side_effect=lambda grid, token_indices: torch.zeros(len(token_indices), 2)),
        blocks=[],
        deepstack_visual_indexes=[],
        merger=lambda hidden, sequence_parallel=None: hidden,
    )
    calls = []

    def interpolate(grid, **kwargs):
        calls.append(kwargs)
        return current_method()(model, grid, **kwargs)

    model.fast_pos_embed_interpolate = interpolate
    patch_shapes = []

    def patch_embed(value):
        patch_shapes.append(tuple(value.shape))
        return value

    model.patch_embed = patch_embed
    pixels, grid = torch.zeros(24, 4), torch.tensor([[2, 2, 6]])
    group = object()
    result, deep = namespace["forward_vision_sp"](model, pixels, grid, group=group)
    namespace["dist"].get_world_size.assert_called_once_with(group)
    ids = namespace["build_vision_plan"]((12, 12), size).rank_token_indices[rank]
    assert patch_shapes == [(len(ids), 4)]
    model.rot_pos_emb.assert_called_once_with(grid, token_indices=ids)
    assert_bytes(result, reference_interpolate(model, grid)[list(ids)])
    assert deep == []
    assert calls == [{"token_indices": ids}]


@pytest.mark.parametrize("size", [2, 4, 8])
def test_local_rotary_frequencies_match_full_table(size):
    path = Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/minimax_h3/encoder.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    vision = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3Qwen3VLVisionModel"
    )
    rotary = next(node for node in vision.body if isinstance(node, ast.FunctionDef) and node.name == "rot_pos_emb")
    namespace = {"torch": torch, "bisect_left": bisect_left}
    exec(compile(extracted_module(rotary), str(path), "exec"), namespace)

    class Model:
        spatial_merge_size = 2
        rot_pos_emb = namespace["rot_pos_emb"]

        @staticmethod
        def rotary_pos_emb(size):
            return torch.arange(size * 3, dtype=torch.float32).view(size, 3)

    grid = torch.tensor([[1, 2, 2], [2, 2, 6]])
    model = Model()
    full = model.rot_pos_emb(grid)
    plan = load_module().build_vision_plan((4, 12, 12), size)
    for ids in plan.rank_token_indices:
        local = model.rot_pos_emb(grid, token_indices=ids)
        expected = full[list(ids)].contiguous()
        assert_bytes(local.contiguous(), expected)
