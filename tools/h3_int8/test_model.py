# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replay actual patched H3 forward/packed-attention methods with CPU fixtures."""

import ast
import itertools
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).parent
mocks = {}
for pkg in ("vllm_omni", "vllm_omni.diffusion", "vllm_omni.diffusion.attention"):
    mod = ModuleType(pkg)
    mod.__path__ = [str(ROOT.parents[1].joinpath(*pkg.split(".")))]
    mocks[pkg] = mod

PREFIX = "vllm_omni.diffusion"
mocks[PREFIX + ".forward_context"] = SimpleNamespace(
    is_forward_context_available=lambda: False, get_forward_context=lambda: None
)
mocks[PREFIX + ".attention.parallel.ulysses"] = SimpleNamespace(
    UlyssesParallelAttention=object, get_ulysses_mode=lambda **kw: "strict", _UlyssesCtx=SimpleNamespace
)
with patch.dict(sys.modules, mocks):
    from vllm_omni.diffusion.attention.backends import route10 as route
    from vllm_omni.diffusion.attention.backends.quant_abi import ContractError

    mocks.update({key: value for key, value in sys.modules.items() if key.startswith(PREFIX + ".attention.backends")})


def isolated(fn):
    return patch.dict(sys.modules, mocks)(fn)


calls = []


def normalize(q, k, *args):
    calls.append("normalized")
    return q + 1, k + 2


def split_norm(raw, wq, wk, table, eps, **kwargs):
    q, k, v = raw.unflatten(-1, (3, 56, 128)).unbind(1)
    q, k = normalize(q, k, wq, wk, table, eps)
    return q, k, v, None, None


def methods():
    path = ROOT.parents[1] / "vllm_omni/diffusion/models/minimax_h3/minimax_h3_blocks.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    model = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MiniMaxH3Attention")
    fields = {
        "_project_raw",
        "_split_projection",
        "_normalize_projection",
        "_project_qkv",
        "_run_packed_attention",
        "forward",
    }
    methods = [n for n in model.body if isinstance(n, ast.FunctionDef) and n.name in fields]
    assert len(methods) == len(fields)
    for method in methods:
        method.decorator_list = []
    model.body = methods
    model.bases = []
    scope = dict(
        torch=torch,
        os=os,
        StrategyAttention=type("StrategyAttention", (), {}),
        current_omni_platform=SimpleNamespace(is_npu=lambda: False),
        __package__=PREFIX + ".models.minimax_h3",
        fused_qk_norm_rope=normalize,
        fused_qkv_split_norm_rope=split_norm,
        _ring_sequence_parallel_is_active=lambda a: False,
        MINIMAX_H3_LASER_INPUT_SCALE=256.0,
        AttentionMetadata=lambda **kw: SimpleNamespace(**kw, full_attn_spans=None),
        PackedPaddingMetadata=SimpleNamespace,
    )
    tree.body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), model]
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), scope)
    return scope["MiniMaxH3Attention"]


class Impl:
    name = "RAINFUSION_ATTN"
    supports_prefix_kv_slicing = True
    supports_packed_mask_free = staticmethod(lambda: False)
    get_name = classmethod(lambda cls: cls.name)
    sparse = False

    def _resolve_plan(self, meta):
        calls.append("plan")
        return object() if self.sparse else None

    def __call__(self, q, k, v, metadata):
        calls.append("old_path")
        assert q.ndim == k.ndim == v.ndim == 4 and (q == 1).all() and (k == 2).all()
        return q

    def effective_attention(self):
        return self, Impl, None

    def _get_active_parallel_strategy(self):
        return SimpleNamespace(enabled=True, name="ulysses", _ulysses_pg=None)

    def _assert_metadata_compatible(self, *a, **kw):
        pass

    use_ring = False
    is_paged_kv_active = staticmethod(lambda: False)
    _effective_kv_cache_dtype = staticmethod(lambda: None)


def project(x):
    calls.append("projection")
    return torch.zeros((len(x), 56 * 384), dtype=torch.bfloat16), None


def dense_standin(module, meta, x, table, total, *, step_routes=None):
    impl, why = route._route(module.attention, meta)
    if why == "sparse":
        return None
    assert impl is module.attention.dense_fallback and meta.extra["dense07_mode"] in ("both", "qk8_all", "pv8")
    assert total == 105536 and meta.extra["max_seqlen_q"] == 105527
    calls.append("dense")
    return torch.ones((len(x), 56, 128), dtype=torch.bfloat16)


@isolated
def test_projection_config():
    """Exercise the real constructor with both BF16 and globally quantized configs."""
    import types

    path = ROOT.parents[1] / "vllm_omni/diffusion/models/minimax_h3/minimax_h3_blocks.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    model = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3Attention")
    init = next(node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    end = next(
        i
        for i, node in enumerate(init.body)
        if isinstance(node, ast.Assign)
        and any(isinstance(z, ast.Attribute) and z.attr == "out_proj" for z in node.targets)
    )
    init.body = init.body[: end + 2]
    model.body = [init]
    model.bases = []
    model.decorator_list = []
    tree.body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), model]

    class Int8:
        pass

    def linear(*args, quant_config, **kw):
        return SimpleNamespace(
            config=quant_config,
            quant_method=Int8() if quant_config is not None else object(),
            num_heads=56,
            num_kv_heads=56,
        )

    scope = dict(
        __package__=PREFIX + ".models.minimax_h3",
        current_omni_platform=SimpleNamespace(is_npu=lambda: True),
        QKVParallelLinear=linear,
        RowParallelLinear=linear,
        _BF16_DTYPE=torch.bfloat16,
        _norm=lambda *a, **kw: None,
        RotaryEmbedding=lambda **kw: None,
    )
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), scope)
    arch = SimpleNamespace(
        num_layers=50,
        num_attention_heads=56,
        attention_head_dim=128,
        hidden_size=5376,
        rope_inv_freq_len=16,
        qk_norm_eps=1e-5,
    )
    config_module = types.ModuleType("vllm_omni.quantization.int8_config")
    config_module.DiffusionInt8Config = Int8
    with patch.dict(sys.modules, {config_module.__name__: config_module}):
        for config, flag in itertools.product((None, Int8()), (None, "0", "1")):
            env = {} if flag is None else {"ATTN_QUANT_PROJECTION": flag}
            with patch.dict(os.environ, env, clear=True):
                attention = scope["MiniMaxH3Attention"]
                operation = SimpleNamespace(component="transformer", role="minimax_h3.dit", layer=0)
                block = attention(arch, config, prefix="blocks.0.attn", operation=operation)
                assert block.out_proj.config is config
                if flag is None:
                    assert block.qkv_proj.config is config
                else:
                    assert isinstance(block.qkv_proj.config, Int8) == (flag == "1")

        class ImageAttention(attention):
            pass

        with patch.dict(os.environ, {"ATTN_QUANT_PROJECTION": "1"}, clear=True):
            for impl, component in ((ImageAttention, "transformer"), (attention, "transformers_ref")):
                operation.component = component
                other = impl(arch, None, prefix="blocks.0.attn", operation=operation)
                assert other.qkv_proj.config is None and other.out_proj.config is None
                assert not hasattr(other, "dense07_layer")
    print("PASS image and reference attention inherit the model config")
    print("PASS projection only changes QKV, output follows model config")


@isolated
def test_model():
    module = methods()()
    module.dense07_layer = 0
    module.enrc_partitions = 1
    module._run_packed_attention_eager = module._run_packed_attention

    module.num_heads = module.num_kv_heads = 56
    module.head_dim = 128
    module.vdn = module.to_gate_compress = module.vsa_sparsity = None
    module.vsa_tile_size = 128
    module.vsa_ref_policy = "none"
    module.vsa_ref_keep_rate = 1.0
    module.qkv_proj = project
    module.out_proj = lambda tensor: (tensor, None)
    module.q_norm = module.k_norm = SimpleNamespace(weight=torch.ones(128), variance_epsilon=1e-5)
    module.attention = Impl()
    module.attention.dense_fallback = object()
    table = torch.zeros((2, 96), dtype=torch.bfloat16)
    cu = torch.tensor((0, 105527, 105536))
    for projection, qk, pv, sparse in itertools.product((0, 1), repeat=4):
        switches = dict(ATTN_QUANT_PROJECTION=str(projection), ATTN_QUANT_QK=str(qk), ATTN_QUANT_PV=str(pv))
        expected = ["projection"]
        if qk or pv:
            expected.append("plan")
        expected.extend(["dense"] if (qk or pv) and not sparse else ["normalized", "old_path"])
        calls.clear()
        module.attention.sparse = sparse
        with patch.dict(os.environ, switches, clear=True), patch.object(route, "try_dense", dense_standin):
            y = module.forward(
                torch.zeros((2, 128)), rope_table=table, cu_seqlens=cu, max_seqlen=105527, packed_total=105536
            )
            assert y.shape == (2, 56 * 128) and torch.all(y == 1)
            assert calls == expected, (switches, sparse, calls)
    module.attention.sparse = False

    def exchanged(layer, x):
        calls.append("exchange")
        z = torch.zeros((len(x), 56, 128))
        return z + 1, z + 2, z, "group"

    def restore(y, group):
        assert group == "group"
        calls.append("restore")
        return y

    exchange = SimpleNamespace(project=exchanged, restore=restore)
    module.attention._run_local_attention = module.attention
    calls.clear()
    with patch.dict(os.environ, switches, clear=True), patch.object(route, "try_dense", side_effect=AssertionError):
        y = module.forward(
            torch.zeros((2, 128)),
            rope_table=table,
            cu_seqlens=cu,
            max_seqlen=105527,
            packed_total=105536,
            input_exchange=exchange,
        )
    assert calls == ["exchange", "old_path", "restore"] and torch.all(y == 1)
    print("PASS existing input exchange and local attention")
    print("PASS 8 switch combinations, dense and sparse")
    from vllm_omni.diffusion.attention.backends.dense07 import dense_mode

    for qk, pv, target in (("0", "0", "bf16"), ("1", "0", "qk8_all"), ("0", "1", "pv8"), ("1", "1", "both")):
        with patch.dict(os.environ, {"ATTN_QUANT_QK": qk, "ATTN_QUANT_PV": pv}, clear=True):
            assert dense_mode() == target
            assert route.requested(module) == (qk == "1" or pv == "1")
    for legacy in ("0", "1"):
        env = dict(ATTN_QUANT_ULYSSES=legacy, ATTN_QUANT_ULYSSES_DIRECT=legacy, H3_DENSE07="both")
        with patch.dict(os.environ, env, clear=True):
            assert dense_mode() == "bf16" and not route.requested(module)
            os.environ["ATTN_QUANT_QK"] = "1"
            assert dense_mode() == "qk8_all" and route.requested(module)
    print("PASS obsolete switches cannot change routing")
    with patch.dict(os.environ, {"ATTN_QUANT_QK": "2"}, clear=True):
        try:
            dense_mode()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid flag accepted")
    with patch.dict(os.environ, {"H3_ABI_STRICT": "1"}, clear=True):
        try:
            route._defer({}, "test_decline", strict=True)
        except ContractError:
            print("PASS strict refusal")
        else:
            raise AssertionError("strict refusal")


@isolated
def test_route():
    """Execute the actual preflight, consumption and reverse boundary with a fixture group."""

    class MockPg:
        name = "ulysses"
        enabled = True
        _ulysses_pg = "local"
        _scatter_idx = 2
        _gather_idx = 1
        _use_sync = False

        def post_attention(self, y, ctx):
            assert ctx.name == "ulysses" and y.shape == (1, 1024, 7, 128)
            calls.append("reverse")
            return torch.zeros((1, 128, 56, 128), dtype=torch.bfloat16).as_subclass(NPUProjection)

    strategy = MockPg()

    class FakeDense:
        causal = False
        softmax_scale = 128**-0.5

        def _resolve_packed_seq_npu(self, q, k, info):
            assert q.shape == k.shape == (1, 1024, 7, 128)
            return [1015, 1024], [1015, 1024]

    class NPUInfo:
        type = "npu"

    impl = Impl()
    impl.dense_fallback = FakeDense()
    impl._get_active_parallel_strategy = lambda: strategy
    module = SimpleNamespace(attention=impl, num_heads=56, num_kv_heads=56, head_dim=128)
    extra = dict(
        max_seqlen_q=1015,
        max_seqlen_k=1015,
        dense07_layer=3,
        dense07_mode="both",
        dense07_step=35,
        laser_input_scale=256,
        npu_attn_varlen=True,
    )
    md = SimpleNamespace(extra=extra, attn_mask=None, full_attn_spans=None)
    x = torch.empty((128, 21504), dtype=torch.bfloat16)
    table = torch.zeros((128, 96), dtype=torch.bfloat16)
    w = torch.empty(128, dtype=x.dtype)
    ctx = sys.modules[PREFIX + ".attention.parallel.ulysses"]
    from contextlib import ExitStack

    device = NPUInfo()

    class NPUProjection(torch.Tensor):
        @property
        def device(self):
            return device

    x, table, w = [p.as_subclass(NPUProjection) for p in (x, table, w)]
    module.q_norm = module.k_norm = SimpleNamespace(weight=w, variance_epsilon=1e-5)
    items = [
        SimpleNamespace(
            data=torch.empty((1, 1015, 7, 128), dtype=torch.int8),
            scale=torch.ones(7) if i == 2 else torch.ones(1, 7, 8),
            dtype=torch.int8,
        )
        for i in range(3)
    ]
    with ExitStack() as changes:
        changes.enter_context(patch.object(ctx, "UlyssesParallelAttention", MockPg))
        changes.enter_context(patch.object(route.dist, "get_world_size", lambda g: 8))
        changes.enter_context(patch.object(route.dist, "get_rank", lambda g: 0))
        changes.enter_context(patch.object(route, "agree", lambda *a: calls.append("agree")))
        changes.enter_context(
            patch.dict(
                sys.modules, {"mindiesd": SimpleNamespace(laser_ulysses=SimpleNamespace(encode_shards=object()))}
            )
        )
        changes.enter_context(patch.object(route, "transport", lambda *a, **kw: items))
        changes.enter_context(
            patch.object(route, "attend", lambda *a: torch.zeros((1, 1024, 7, 128), dtype=torch.bfloat16))
        )
        changes.enter_context(patch.object(route.torch.ops.mindiesd, "laser_vpack", object(), create=True))
        changes.enter_context(patch.object(route.torch.ops.mindiesd, "laser_pv_fuse", object(), create=True))
        changes.enter_context(
            patch.dict(os.environ, {"MINDIE_SD_FA_TYPE": "ascend_laser_attention", "H3_ABI_STRICT": "1"})
        )
        y = route.try_dense(module, md, x, table, 1024)
        assert y.shape == (128, 56, 128)
        impl.sparse = True
        assert route.try_dense(module, md, x, table, 1024) is None
        impl.sparse = False
        layers = []
        for i in range(50):
            attn = Impl()
            attn.sparse = i % 2 == 1
            attn._get_active_parallel_strategy = lambda: strategy
            attn.dense_fallback = FakeDense()
            layers.append(
                SimpleNamespace(
                    **dict(
                        vars(module),
                        attention=attn,
                        dense07_layer=i,
                        vdn=None,
                        to_gate_compress=None,
                        enrc_partitions=1,
                    )
                )
            )
        layers[5].attention.effective_attention = lambda: (None, None, None)
        plan = route.StepRoutes(layers)
        with (
            patch.object(route, "agree_step") as vote,
            patch.object(route, "agree") as dynamic,
            patch.object(route, "_packed_views", wraps=route._packed_views) as views,
        ):
            for i in (0, 1, 2, 49, 5):
                extra["dense07_layer"] = i
                if not plan.sparse(layers[i]):
                    plan.check(layers[i], md, x, table, 1024, "local", "backend" if i == 5 else None)
            vote.assert_called_once()
            views.assert_called_once()
            dynamic.assert_called_once()
            assert plan.sparse(layers[49]) and not plan.sparse(layers[0])
            assert vote.call_args.args[-1][5] == "dynamic"
            extra["dense07_step"] += 1
            try:
                plan.check(layers[5], md, x, table, 1024, "local", "backend")
            except ContractError as exc:
                assert str(exc) == "ulysses_step_changed"
            else:
                raise AssertionError("stale plan reused")
        print("PASS one vote for mixed routes, dynamic guard and fresh-step requirement")
        for front, back in ((2, 1), (1, 0), (3, 2)):
            edge = (*range(front), *range(50 - back, 50))
            middle = tuple(range(front, 50 - back))
            for hit in (True, False):
                plan = route.StepRoutes(layers, cache_edges=(front, back))
                with (
                    patch.object(route, "agree_step") as vote,
                    patch.object(route, "agree") as dynamic,
                    patch.object(plan, "_resolve", wraps=plan._resolve) as resolve,
                ):
                    order = edge if hit else range(50)
                    for i in order:
                        extra["dense07_layer"] = i
                        if not plan.sparse(layers[i]):
                            why = "backend" if i == 5 else "sparse" if i % 2 else None
                            plan.check(layers[i], md, x, table, 1024, "local", why)
                        assert plan.sparse(layers[i]) == (i % 2 == 1 and i != 5)
                    assert vote.call_count == (1 if hit else 2)
                    assert dynamic.call_count == (0 if hit else 1)
                    assert [c.args[0].dense07_layer for c in resolve.call_args_list] == list(
                        edge if hit else edge + middle
                    )
                    for i in middle:
                        assert vote.call_args_list[0].args[-1][i] == "deferred"
                    if not hit:
                        assert "deferred" not in plan.routes
        print("PASS Cache-DiT edge-only hits and lazy misses including no tail and dynamic fallback")
        extra["dense07_layer"] = 3
        extra["dense07_block"] = "vdn"
        try:
            route.try_dense(module, md, x, table, 1024)
        except ContractError as e:
            assert str(e) == "vdn"
        else:
            raise AssertionError
        print("PASS route selection, plan skip, laser entry, post_attention and strict rejection")


if __name__ == "__main__":
    test_projection_config()
    test_model()
    test_route()
