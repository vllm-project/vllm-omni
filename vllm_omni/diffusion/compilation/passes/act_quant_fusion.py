# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fuse an activation into the quantizer of the next quantized linear.

Rewrites::

    h = act(x)                       # e.g. silu(x[..., :F]) * x[..., F:]
    q, scale = quant_op(h.reshape(-1, F))

into::

    q, scale = fused_op(x.reshape(-1, 2F))

The pattern is device-agnostic. ``quant_op`` and ``fused_op`` come from the
platform's :class:`FusedOpSpec`, which guarantees both return the same outputs,
so the downstream GEMM is unchanged.
"""

from __future__ import annotations

import contextlib
import operator
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from typing import Any

import torch
import torch._inductor.pattern_matcher as pm
from torch import fx
from torch._inductor.pattern_matcher import Match
from torch.fx.experimental.symbolic_shapes import statically_known_true
from vllm.compilation.passes.inductor_pass import enable_fake_mode
from vllm.compilation.passes.vllm_inductor_pass import (
    VllmFusionPatternMatcherPass,
    VllmInductorPass,
    VllmPatternReplacement,
)
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.logger import init_logger

from vllm_omni.diffusion.compilation.fusion_registry import ACT_SILU_AND_MUL, FusedOpSpec, FusionKey

logger = init_logger(__name__)

PASS_NAME = "act_quant"


class OmniFusionPatternMatcherPass(VllmFusionPatternMatcherPass):
    """``VllmFusionPatternMatcherPass`` that forwards a pattern's ``extra_check``.

    vLLM's ``register()`` does not pass validation callbacks to Inductor; this
    adapter does, so a match is rewritten only when ``pr.extra_check(match)``
    returns True.
    """

    @enable_fake_mode
    def register(self, pr: VllmPatternReplacement) -> None:
        pm.register_replacement(
            pr.pattern,
            pr.replacement,
            pr.get_inputs(),
            self._trace_fn,
            self.pm_pass,
            extra_check=getattr(pr, "extra_check", pm._return_true),
        )
        self._pattern_replacements.append(pr)


def _known(expr: Any) -> bool:
    return bool(statically_known_true(expr))


def _val(node: Any) -> Any:
    return node.meta.get("val") if isinstance(node, fx.Node) else node


def _is_slice(node: Any) -> bool:
    return isinstance(node, fx.Node) and node.target == torch.ops.aten.slice.Tensor


def _slice_bounds(node: fx.Node) -> tuple[Any, Any, Any]:
    args = list(node.args) + [None] * (4 - len(node.args))
    dim = node.kwargs.get("dim", args[1] if args[1] is not None else 0)
    start = node.kwargs.get("start", args[2])
    end = node.kwargs.get("end", args[3])
    return _val(dim), _val(start), _val(end)


def _is_last_dim(dim: Any, rank: int) -> bool:
    return dim is not None and (dim == -1 or dim == rank - 1)


def _native_silu_mul_halves_ok(match: Match, h: fx.Node, x: fx.Node, half: Any) -> bool:
    """Check that a native ``silu(x[..., :F]) * x[..., F:]`` match slices the exact halves.

    Inductor's pattern matcher ignores integer arguments, so the traced pattern
    also matches other splits (or the gate/up order swapped).
    """
    rank = _val(x).dim()
    slices = [n for n in match.nodes if _is_slice(n) and n.args[0] is x]
    up = [n for n in slices if n in h.args]
    gate = [n for n in slices if n not in h.args]
    if len(up) != 1 or len(gate) != 1:
        return False
    g_dim, g_start, g_end = _slice_bounds(gate[0])
    u_dim, u_start, u_end = _slice_bounds(up[0])
    if not (_is_last_dim(g_dim, rank) and _is_last_dim(u_dim, rank)):
        return False
    gate_ok = g_start in (None, 0) and g_end is not None and _known(g_end == half)
    up_ok = (
        u_start is not None
        and _known(u_start == half)
        and (u_end is None or u_end == sys.maxsize or _known(u_end >= 2 * half))
    )
    return gate_ok and up_ok


class SiluMulQuantPattern(VllmPatternReplacement):
    """``quant_op([reshape](silu_and_mul(x)))`` -> ``fused_op([reshape](x))``."""

    def __init__(self, key: FusionKey, spec: FusedOpSpec, *, custom_op: bool, flatten: bool) -> None:
        from vllm.compilation.passes.fusion.matcher_utils import MatcherSiluAndMul

        self.key = key
        self.spec = spec
        self.custom_op = custom_op
        self.flatten = flatten
        self.act = MatcherSiluAndMul(enabled=custom_op)
        self.name = f"{key}[{'custom' if custom_op else 'native'}{',flatten' if flatten else ''}]"
        self.accepted = 0

    @property
    def pattern(self) -> Callable[..., Any]:
        act, quant_op, extra, flatten = self.act, self.spec.quant_op, self.spec.quant_extra_args, self.flatten

        def pattern(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = act(x)
            if flatten:
                h = h.reshape(-1, h.shape[-1])
            q, scale = quant_op(h, *extra)
            return q, scale

        return pattern

    @property
    def replacement(self) -> Callable[..., Any]:
        fused_op, bind, flatten = self.spec.fused_op, self.spec.bind_fused_args, self.flatten

        def replacement(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if flatten:
                x = x.reshape(-1, x.shape[-1])
            q, scale = fused_op(*bind(x))
            return q, scale

        return replacement

    def get_inputs(self) -> list[torch.Tensor]:
        width = 4 * self.spec.group_size
        dtype = self.spec.supported_input_dtypes[0]
        shape = (2, 8, width) if self.flatten else (8, width)
        return [self.empty(*shape, dtype=dtype)]

    def extra_check(self, match: Match) -> bool:
        ok = self._check(match)
        if ok:
            self.accepted += 1
        return ok

    def _check(self, match: Match) -> bool:
        x = match.kwargs.get("x")
        quant_nodes = [n for n in match.nodes if n.target == self.spec.quant_op]
        if not isinstance(x, fx.Node) or len(quant_nodes) != 1:
            return False
        quant = quant_nodes[0]
        # Non-default quantizer arguments (e.g. an explicit output dtype) may change the contract.
        if any(a is not None for a in quant.args[1:]) or any(v is not None for v in quant.kwargs.values()):
            return False
        x_val, q_in, q_in_val = _val(x), quant.args[0], _val(quant.args[0])
        if not isinstance(x_val, torch.Tensor) or not isinstance(q_in_val, torch.Tensor):
            return False
        if x_val.dtype not in self.spec.supported_input_dtypes or x_val.dim() < 2 or q_in_val.dim() != 2:
            return False
        if not self.flatten and x_val.dim() != 2:
            return False

        half = q_in_val.shape[-1]
        if not _known(x_val.shape[-1] == 2 * half) or not _known(half % self.spec.group_size == 0):
            return False
        # The quantizer input must keep rows intact: [..., F] -> [M, F].
        h = q_in.args[0] if self.flatten else q_in
        h_val = _val(h)
        if not isinstance(h, fx.Node) or not isinstance(h_val, torch.Tensor):
            return False
        if not _known(h_val.shape[-1] == half):
            return False
        if not self.custom_op and not _native_silu_mul_halves_ok(match, h, x, half):
            return False
        return self.spec.validate_match is None or bool(self.spec.validate_match(x_val))


_ACT_PATTERNS: dict[str, type[SiluMulQuantPattern]] = {ACT_SILU_AND_MUL: SiluMulQuantPattern}


def _custom_op_forms() -> tuple[bool, ...]:
    # The custom-op form exists only when vLLM's ``_C.silu_and_mul`` is built.
    return (True, False) if hasattr(torch.ops._C, "silu_and_mul") else (False,)


class ActQuantFusionPass(OmniFusionPatternMatcherPass):
    """Fuses an activation into the platform's activation quantizer."""

    def __init__(self, config: VllmConfig, fused_ops: dict[FusionKey, FusedOpSpec]) -> None:
        super().__init__(config, "omni_act_quant_fusion_pass")
        self.fused_ops = {key: spec for key, spec in fused_ops.items() if key.act in _ACT_PATTERNS}
        self.patterns: list[SiluMulQuantPattern] = []
        # vLLM's matchers read the model dtype/device from the current config.
        with set_current_vllm_config(config):
            for key, spec in self.fused_ops.items():
                for custom_op in _custom_op_forms():
                    for flatten in (False, True):
                        pattern = _ACT_PATTERNS[key.act](key, spec, custom_op=custom_op, flatten=flatten)
                        self.register(pattern)
                        self.patterns.append(pattern)
        self.dump_patterns(config, self.pm_pass)

    @property
    def has_patterns(self) -> bool:
        return bool(self.patterns)

    def uuid(self) -> str:
        return VllmInductorPass.hash_dict(
            {
                "pass": super().uuid(),
                "fused_ops": sorted(f"{key}:{spec.identity()}" for key, spec in self.fused_ops.items()),
            }
        )

    @contextlib.contextmanager
    def _allow_quant_output_anchors(self) -> Iterator[None]:
        """Let the pattern matcher anchor on the quantizer's outputs.

        ``PatternMatcherPass.apply`` skips nodes whose tensors Inductor cannot
        codegen, which includes every ``getitem`` of an MX quantizer (its scales
        are ``float8_e8m0fnu``). The replacement is an opaque custom op, so no
        Triton code is generated for these nodes; other nodes keep the check.
        """
        original = getattr(pm, "fallback_node_due_to_unsupported_type", None)
        if original is None:
            yield
            return
        quant_ops = {spec.quant_op for spec in self.fused_ops.values()}

        def fallback(node: fx.Node, *args: Any, **kwargs: Any) -> bool:
            if node.target is operator.getitem and getattr(node.args[0], "target", None) in quant_ops:
                return False
            return original(node, *args, **kwargs)

        pm.fallback_node_due_to_unsupported_type = fallback
        try:
            yield
        finally:
            pm.fallback_node_due_to_unsupported_type = original

    @VllmInductorPass.time_and_log
    def __call__(self, graph: fx.Graph) -> None:
        before = Counter({p.name: p.accepted for p in self.patterns})
        with self._allow_quant_output_anchors():
            self.matched_count = self.pm_pass.apply(graph)
        type(self).match_table[self.pass_name] += self.matched_count
        rewrites = {p.name: p.accepted - before[p.name] for p in self.patterns if p.accepted > before[p.name]}
        logger.debug("%s rewrote %d match(es): %s", self.pass_name, self.matched_count, rewrites)


def count_ops(graph: fx.Graph, op: Any) -> int:
    """Number of call nodes targeting ``op`` (helper for tests and debugging)."""
    return sum(1 for n in graph.nodes if n.op == "call_function" and n.target is op)
