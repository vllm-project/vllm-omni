# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MindIE-SD execution for diffusion routed experts on Ascend."""

import inspect
from dataclasses import dataclass
from typing import cast

import torch
from torch import nn
from vllm.config import get_current_vllm_config
from vllm.distributed import get_ep_group, get_tp_group
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

from vllm_omni.diffusion.layers.fused_moe import LocalExpertWeights


def _normalize_activation(activation: str | MoEActivation) -> MoEActivation:
    return activation if isinstance(activation, MoEActivation) else MoEActivation.from_str(activation)


@dataclass(frozen=True)
class MindIESDMoELayout:
    """Per-sample rows after sequence partitioning, including right padding."""

    prefix_tokens: int
    valid_tokens: int
    padded_tokens: int


class MindIESDExpertMethod(QuantizeMethodBase):
    """Materialize checkpoint shards in the dtype and layout expected by MindIE-SD."""

    def __init__(self, mode, prefix, *, offline=False):
        self.mode = mode
        self.offline = offline

        self.kernel_config = None
        if self.mode:
            from mindiesd.quantization.config import QuantConfig
            from mindiesd.quantization.mode import QuantAlgorithm
            from mindiesd.utils.get_platform import get_npu_device

            device = get_npu_device().name
            supported = ("A5",) if self.mode == "mxfp8" else ("A2", "A3")
            if device not in supported:
                raise ValueError(f"{prefix}: MindIE-SD {self.mode} requires {supported}, got {device}")
            algorithm = QuantAlgorithm.W8A8_MXFP8 if self.mode == "mxfp8" else QuantAlgorithm.W8A8_DYNAMIC
            self.kernel_config = QuantConfig(quant_algo=algorithm)

    def create_weights(self, layer, hidden, width, dtype):
        for name, k, n in (("w13", hidden, 2 * width), ("w2", width, hidden)):
            weight_dtype = dtype
            scale = None
            if self.mode == "mxfp8":
                if k % 64:
                    raise ValueError(f"MindIE-SD MXFP8 requires input shards divisible by 64, got {k}")
                weight_dtype = torch.float8_e4m3fn
                scale = torch.empty(layer.local_experts, k // 64, n, 2, dtype=torch.uint8)
            elif self.mode == "int8":
                weight_dtype = torch.int8
                scale = torch.empty(layer.local_experts, n, dtype=torch.float32 if name == "w13" else dtype)

            data = torch.empty(layer.local_experts, k, n, dtype=weight_dtype)
            weight = nn.Parameter(data.transpose(1, 2), requires_grad=False)
            weight.weight_loader = layer.weight_loader
            layer.register_parameter(name + "_weight", weight)
            if self.offline:
                scale = nn.Parameter(scale, requires_grad=False)
                scale.weight_loader = layer.weight_loader
                layer.register_parameter(name + "_weight_scale", scale)
            else:
                layer.register_buffer(name + "_weight_scale", scale)

    def process_weights_after_loading(self, layer):
        if self.offline and len(layer.loaded_offline_shards) != 6 * layer.local_experts:
            raise ValueError(
                "Incomplete offline MindIE-SD MoE checkpoint: each expert needs W1/W2/W3 weights and scales"
            )
        if self.mode == "int8" and not layer.packed_nz:
            import torch_npu

            packed = [
                torch_npu.npu_format_cast(w.transpose(1, 2).contiguous(), 29)
                for w in (layer.w13_weight, layer.w2_weight)
            ]
            layer.w13_weight.data, layer.w2_weight.data = packed
            layer.packed_nz = True

    def apply(self, layer, hidden_states, router_logits, **kwargs):
        if self.mode == "int8" and not layer.packed_nz:
            raise RuntimeError("MindIE-SD INT8 expert weights must be packed to NZ after loading and before forward")

        from mindiesd import fused_moe

        if isinstance(layer, LocalExpertWeights):
            w1, w2 = layer.up.weight, layer.down.weight
            mxfp8 = self.mode == "mxfp8"
            expected = torch.float8_e4m3fn if mxfp8 else torch.bfloat16
            if w1.dtype != expected or w2.dtype != expected:
                raise ValueError(f"Unsupported expert precision pair: {w1.dtype}, {w2.dtype}")
            s1 = getattr(layer.up, "scale", None) if mxfp8 else None
            s2 = getattr(layer.down, "scale", None) if mxfp8 else None
            if mxfp8 and (s1 is None or s2 is None):
                raise ValueError("Local MXFP8 weights require both expert scales")
        else:
            w1, w2 = layer.w13_weight, layer.w2_weight
            if not layer.packed_nz:
                w1, w2 = w1.transpose(1, 2), w2.transpose(1, 2)
            s1, s2 = layer.w13_weight_scale, layer.w2_weight_scale
        return fused_moe(
            hidden_states=hidden_states,
            router_logits=router_logits,
            w13_weight=w1,
            w2_weight=w2,
            w13_weight_scale=s1,
            w2_weight_scale=s2,
            quant_config=self.kernel_config,
            **kwargs,
        )


class MindIESDRoutedExperts(nn.Module):
    """Own local expert parameters at the paths used by diffusion checkpoint loaders."""

    def __init__(self, num_experts, hidden, intermediate, tp_group, ep_group, method, dtype):
        super().__init__()
        self.tp_size = tp_group.world_size if tp_group else 1
        self.tp_rank = tp_group.rank_in_group if tp_group else 0
        ep_size = ep_group.world_size if ep_group else 1
        if num_experts % ep_size or intermediate % self.tp_size:
            raise ValueError("MindIE-SD requires evenly partitioned experts and intermediate channels")
        self.local_experts = num_experts // ep_size
        self.first_expert = ep_group.rank_in_group * self.local_experts if ep_group else 0
        self.width = intermediate // self.tp_size
        self.hidden = hidden
        self.packed_nz = False
        self.loaded_offline_shards = set()
        self.quant_method = method
        method.create_weights(self, hidden, self.width, dtype)

    @torch.no_grad()
    def weight_loader(self, param, loaded_weight, weight_name, *, shard_id, expert_id, return_success=False):
        expert = expert_id - self.first_expert
        if not 0 <= expert < self.local_experts:
            return False if return_success else None
        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"Unknown expert projection {shard_id}")
        down = shard_id == "w2"
        weight = self.w2_weight if down else self.w13_weight
        scale = self.w2_weight_scale if down else self.w13_weight_scale
        n, k = (self.hidden, self.width) if down else (self.width, self.hidden)
        offset = self.width if shard_id == "w3" else 0
        method = self.quant_method
        if param is scale:
            if method.mode == "mxfp8":
                expected = (n, k * self.tp_size // 32) if down else (n * self.tp_size, k // 32)
                if loaded_weight.shape != expected or loaded_weight.dtype not in (torch.uint8, torch.float8_e8m0fnu):
                    raise ValueError(f"{weight_name}: expected E8M0 scales of shape {expected}")
                shard = loaded_weight.view(torch.uint8).chunk(self.tp_size, dim=1 if down else 0)[self.tp_rank]
                scale[expert, :, offset : offset + n].copy_(shard.reshape(n, -1, 2).transpose(0, 1))
            else:
                count = n if down else n * self.tp_size
                if loaded_weight.shape not in ((count,), (count, 1)) or not loaded_weight.is_floating_point():
                    raise ValueError(f"{weight_name}: expected {count} channel scales")
                shard = loaded_weight.reshape(-1)
                if not down:
                    shard = shard.narrow(0, self.tp_rank * n, n)
                scale[expert, offset : offset + n].copy_(shard)
        elif param is weight:
            expected = (n, k * self.tp_size) if down else (n * self.tp_size, k)
            if loaded_weight.shape != expected:
                raise ValueError(f"{weight_name}: expected expert matrix {expected}, got {loaded_weight.shape}")
            shard = loaded_weight.chunk(self.tp_size, dim=1 if down else 0)[self.tp_rank]
            if method.offline:
                if shard.dtype != weight.dtype:
                    raise ValueError(f"{weight_name}: expected serialized {weight.dtype}, got {shard.dtype}")
            elif shard.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise ValueError(f"{weight_name}: expected floating-point expert checkpoint, got {shard.dtype}")
            if self.packed_nz:
                import torch_npu

                for w in (self.w13_weight, self.w2_weight):
                    w.data = torch_npu.npu_format_cast(w.data, 2).transpose(1, 2)
                self.packed_nz = False
            if method.mode and not method.offline:
                from .expert_weight_quantization import quantize_expert_weight

                shard, scales = quantize_expert_weight(shard.to(weight.device).contiguous(), method.mode)
                if method.mode == "mxfp8":
                    scale[expert, :, offset : offset + n].copy_(scales.reshape(n, -1, 2).transpose(0, 1))
                else:
                    scale[expert, offset : offset + n].copy_(scales.flatten())
            weight[expert, offset : offset + n].copy_(shard)
        else:
            raise ValueError(f"{weight_name}: projection {shard_id} does not match its destination")
        if method.offline:
            self.loaded_offline_shards.add((expert, shard_id, param is scale))
        return True if return_success else None


def _validate_local_shards(
    weights: LocalExpertWeights, num_experts: int, hidden_size: int, intermediate_size: int
) -> None:
    if weights.group is None:
        raise ValueError("Local expert weights require a process group")
    size = torch.distributed.get_world_size(weights.group)
    ep = weights.expert_parallel
    if size < 1 or (num_experts if ep else intermediate_size) % size:
        raise ValueError("Local expert weights require evenly partitioned experts or intermediate channels")
    experts = num_experts // size if ep else num_experts
    width = intermediate_size if ep else intermediate_size // size
    up, down = weights.up.weight.shape, weights.down.weight.shape
    if up != (experts, hidden_size, width) or down != (experts, width, hidden_size):
        raise ValueError(
            f"Expected local FC1/FC2 shapes {(experts, hidden_size, width)} and {(experts, width, hidden_size)}, "
            f"got {tuple(up)} and {tuple(down)}"
        )


class MindIESDFusedMoE(nn.Module):
    """Route local diffusion tokens over framework-owned TP and EP groups."""

    make_token_layout = MindIESDMoELayout
    local_weights: LocalExpertWeights | None = None

    @staticmethod
    def validate_local_weights(activation: str | MoEActivation) -> None:
        if _normalize_activation(activation) != MoEActivation.GELU_NO_MUL:
            raise ValueError("Local FC1/FC2 weights require activation='gelu_no_mul'")
        try:
            from mindiesd import fused_moe
        except ImportError as exc:
            raise ImportError("Install MindIE-SD with non-gated GELU support (!1108 or newer)") from exc

        if "activation" not in inspect.signature(fused_moe).parameters:
            raise RuntimeError("Install MindIE-SD with non-gated GELU support (!1108 or newer)")

    def __init__(
        self,
        *,
        prefix,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        quant_config=None,
        shared_experts=None,
        params_dtype=None,
        renormalize=True,
        custom_routing_function=None,
        routed_scaling_factor=1.0,
        enable_eplb=False,
        num_redundant_experts=0,
        tp_size=None,
        dp_size=None,
        pcp_size=None,
        reduce_results=True,
        activation: str | MoEActivation = "silu",
        local_weights: LocalExpertWeights | None = None,
    ):
        super().__init__()
        self.local_weights = local_weights
        self.num_experts = num_experts
        self.top_k = top_k
        if local_weights is not None:
            self.validate_local_weights(activation)
            if quant_config is not None or enable_eplb or num_redundant_experts or routed_scaling_factor != 1.0:
                raise ValueError("Pre-routed local experts own their quantization, placement and scoring")
            if reduce_results or shared_experts is not None or custom_routing_function is not None:
                raise ValueError("Pre-routed local experts require external routing and output reduction")
            if renormalize is not False:
                raise ValueError("Pre-routed local experts require renormalize=False")
            if any(size is not None for size in (tp_size, dp_size, pcp_size)):
                raise ValueError("Local expert weights do not accept tp_size, dp_size or pcp_size overrides")
            if local_weights.quant_mode not in (None, "mxfp8"):
                raise ValueError(f"Unsupported local expert quantization: {local_weights.quant_mode!r}")
            _validate_local_shards(local_weights, num_experts, hidden_size, intermediate_size)
            self.local_method = MindIESDExpertMethod(local_weights.quant_mode, prefix)
            return
        if _normalize_activation(activation) != MoEActivation.SILU:
            raise ValueError(f"MindIE-SD MoE requires activation='silu' without local_weights, got {activation!r}")
        parallel = get_current_vllm_config().parallel_config
        if enable_eplb or parallel.enable_eplb or num_redundant_experts:
            raise ValueError("MindIE-SD diffusion MoE requires fixed expert placement; select vllm_ascend for EPLB")
        group = get_tp_group() if tp_size != 1 else None
        self.tp = group if group and group.world_size > 1 else None
        use_ep = parallel.enable_expert_parallel and (tp_size, dp_size, pcp_size) != (1, 1, 1)
        group = get_ep_group() if use_ep else None
        self.ep = group if group and group.world_size > 1 else None
        if self.ep and parallel.expert_placement_strategy != "linear":
            raise ValueError("MindIE-SD diffusion MoE requires linear expert placement")
        self.inputs_sharded = bool(self.ep and self.ep.world_size > (self.tp.world_size if self.tp else 1))
        self.independent_inputs = False
        if self.inputs_sharded:
            from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

            self.sp = get_sp_group()
            self.independent_inputs = self.ep.world_size > self.sp.world_size * (self.tp.world_size if self.tp else 1)
        self.shared_experts = shared_experts
        self.renormalize = renormalize
        self.route = custom_routing_function
        self.routed_scaling_factor = routed_scaling_factor
        method = None
        if quant_config is not None:
            from vllm_omni.platforms.npu.platform import get_modelslim_layer_quant_type

            if get_modelslim_layer_quant_type(quant_config, prefix) == "W8A8_MXFP8":
                method = self.create_expert_quant_method("mxfp8", prefix, offline=True)
            else:
                method = quant_config.get_quant_method(self, prefix)
        if method is None:
            method = MindIESDExpertMethod(None, prefix)
        elif not isinstance(method, MindIESDExpertMethod):
            raise ValueError(f"{prefix}: unsupported MindIE-SD expert method {type(method).__name__}")
        self.routed_experts = MindIESDRoutedExperts(
            num_experts,
            hidden_size,
            intermediate_size,
            self.tp if not self.ep else None,
            self.ep,
            method,
            params_dtype or torch.get_default_dtype(),
        )

    @staticmethod
    def create_expert_quant_method(mode: str, prefix: str, *, offline: bool) -> MindIESDExpertMethod:
        return MindIESDExpertMethod(mode, prefix, offline=offline)

    def forward_routed(self, hidden_states: torch.Tensor, scores: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Execute caller-owned local shards using the caller's per-token top-k choices."""
        local = self.local_weights
        if local is None:
            raise ValueError("Pre-routed execution requires local expert weights")
        if scores.shape != (hidden_states.shape[0], self.top_k) or indices.shape != scores.shape:
            raise ValueError("Expected one top-k score and index vector per token")
        return self.local_method.apply(
            local,
            hidden_states=hidden_states,
            router_logits=scores[:, :1].expand(-1, self.num_experts),
            num_experts=self.num_experts,
            top_k=self.top_k,
            custom_routing_function=lambda **_: (scores, indices),
            tp_group=None if local.expert_parallel else local.group,
            ep_group=local.group if local.expert_parallel else None,
            inputs_sharded=False,
            dispatcher_type="static",
            reduce_routed_out=False,
            activation="gelu",
            use_fused_op=False,
        )

    def forward(
        self, hidden_states: torch.Tensor, router_logits: torch.Tensor, *, layout: MindIESDMoELayout | None = None
    ) -> torch.Tensor:
        if self.local_weights is not None:
            raise ValueError("Use forward_routed with precomputed top-k scores and indices")
        if self.independent_inputs:
            if layout is None:
                return self._forward_independent_rows(hidden_states, router_logits)
            return self._forward_independent_sp(hidden_states, router_logits, layout)

        if layout is None or (not self.inputs_sharded and layout.valid_tokens == layout.padded_tokens):
            return self._forward_rows(hidden_states, router_logits, self.inputs_sharded)

        hidden = hidden_states.unflatten(0, (-1, layout.padded_tokens))
        logits = router_logits.unflatten(0, (-1, layout.padded_tokens))
        out = torch.zeros_like(hidden)
        end = layout.padded_tokens if self.inputs_sharded else layout.valid_tokens
        ranges = (
            ((0, layout.prefix_tokens, False), (layout.prefix_tokens, end, True))
            if self.inputs_sharded
            else ((0, end, False),)
        )
        for start, stop, sharded in ranges:
            if stop > start:
                rows = hidden[:, start:stop].flatten(0, 1).contiguous()
                scores = logits[:, start:stop].flatten(0, 1).contiguous()
                out[:, start:stop] = self._forward_rows(rows, scores, sharded).view_as(hidden[:, start:stop])
        return out.flatten(0, 1)

    def _forward_independent_rows(self, hidden_states, router_logits):
        rows = hidden_states.shape[0]
        maximum = torch.tensor(rows, dtype=torch.int64, device="cpu")
        torch.distributed.all_reduce(maximum, op=torch.distributed.ReduceOp.MAX, group=self.ep.cpu_group)
        pad = maximum.item() - rows
        hidden_states = nn.functional.pad(hidden_states, (0, 0, 0, pad))
        router_logits = nn.functional.pad(router_logits, (0, 0, 0, pad))
        return self._forward_rows(hidden_states, router_logits, True)[:rows]

    def _forward_independent_sp(self, hidden_states, router_logits, layout):
        """Shard each replicated prefix within its SP group before dispatching independent EP inputs."""
        prefix = layout.prefix_tokens
        width = (prefix + self.sp.world_size - 1) // self.sp.world_size
        start = self.sp.rank_in_group * width
        stop = min(start + width, prefix)
        local_prefix = max(0, stop - start)

        def pack(tensor):
            batch = tensor.unflatten(0, (-1, layout.padded_tokens))
            return torch.cat((batch[:, start:stop], batch[:, prefix : layout.valid_tokens]), dim=1).flatten(0, 1)

        hidden = hidden_states.unflatten(0, (-1, layout.padded_tokens))
        rows = self._forward_independent_rows(pack(hidden_states), pack(router_logits))
        rows = rows.unflatten(0, (hidden.shape[0], -1))
        out = torch.zeros_like(hidden)
        if prefix:
            shard = nn.functional.pad(rows[:, :local_prefix], (0, 0, 0, width - local_prefix))
            gathered = cast(torch.Tensor, self.sp.all_gather(shard, dim=1))
            out[:, :prefix] = gathered[:, :prefix]
        out[:, prefix : layout.valid_tokens] = rows[:, local_prefix:]
        return out.flatten(0, 1)

    def _forward_rows(self, hidden_states, router_logits, inputs_sharded):
        experts = self.routed_experts
        routed = experts.quant_method.apply(
            experts,
            hidden_states,
            router_logits,
            num_experts=self.num_experts,
            top_k=self.top_k,
            tp_group=self.tp.device_group if self.tp and not self.ep else None,
            ep_group=self.ep.device_group if self.ep else None,
            inputs_sharded=inputs_sharded,
            reduce_routed_out=self.ep is not None,
            renormalize=self.renormalize,
            custom_routing_function=self.route,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        if self.shared_experts is not None:
            shared = self.shared_experts(hidden_states)
            if self.ep and self.tp:
                shared = self.tp.all_reduce(shared)
            routed = routed + shared
        if self.tp and not self.ep:
            routed = self.tp.all_reduce(routed)
        return routed
