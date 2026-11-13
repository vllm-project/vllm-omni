#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DiffusionHif8Config — A5 原生 HiF8 W8A8 linear 量化方法（vllm-omni diffusion 侧）。

镜像 vllm_omni/quantization/int8_config.py 的 DiffusionInt8Config /
QuantizeMethodBase 框架（而非自定义 nn.Module 方案），独立文件不污染 int8 路径。

位点映射（训练期伪量化 → A5 部署真量化）：
  W  trunk 权重（qkv/out/fc1/fc2 ×50 层 = 200 条）  -> 加载期在线转 HiF8（uint8 载体 + scale）
  A  qkv_proj 入口激活                              -> per-token 动态量化（native matmul x1）
  E  fc1 入口激活                                   -> per-token 动态量化
  F  SwiGLU 后 -> fc2 入口激活                      -> per-token 动态量化
  C  O 投影出口                                     -> 不量化（native matmul 直接吐 bf16，略优于训练口径）

位点裁剪：只挂 qkv_proj/out_proj/fc1/fc2（对齐训练 200 trunk linears）；
adaln/patch/time_embedder/final_layer 不量化（is_layer_skipped 白名单）。

关键 API（A5 / CANN 9.2.0 实测）：
  torch_npu.hifloat8（dtype code 290）
  torch_npu.npu_quantize(x, scale, None, HIF8)
  torch_npu.npu_quant_matmul(a_q, b_q, scale, pertoken_scale=..., x1_dtype=HIF8,
                             x2_dtype=HIF8, output_dtype=torch.bfloat16)
    scale          = 权重 scale（amax/15，per-tensor 时 shape [1]）
    pertoken_scale = 激活 scale（per-token 时 shape [M] 1 维，A5 实测 [M,1] 会报错）

HiF8 编码路径（A5 报告 §3.6.1）：
  amax -> scale = amax/15 -> cast_to_fp8(x, DType.hifloat8) -> .view(torch.uint8) + 存 scale
  往返误差 ~2.3%。
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import torch

# ---------------------------------------------------------------------------
# vllm-omni 框架导入（镜像 int8_config.py）
# ---------------------------------------------------------------------------
try:
    from vllm.model_executor.layers.linear import (
        LinearBase, LinearMethodBase, UnquantizedLinearMethod)
    from vllm.model_executor.layers.quantization import QuantizationMethods
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig, QuantizeMethodBase)
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        is_layer_skipped)
    from vllm.model_executor.parameter import (
        ChannelQuantScaleParameter, ModelWeightParameter)
    from vllm.model_executor.utils import replace_parameter
    from vllm_omni.platforms import current_omni_platform
    HAS_VLLM = True
except Exception:  # pragma: no cover - CPU dry-run path（本机无 vllm）
    HAS_VLLM = False

    # CPU dry-run 回退基类：仅用于接线验证，不参与真实推理。
    class QuantizationConfig:
        """回退基类（无 vllm 时）。真实推理在 A5 容器内加载 vllm 版本。"""

        @classmethod
        def get_name(cls):
            raise NotImplementedError

        @classmethod
        def get_supported_act_dtypes(cls):
            raise NotImplementedError

        @classmethod
        def get_min_capability(cls):
            raise NotImplementedError

        @classmethod
        def get_config_filenames(cls):
            raise NotImplementedError

        @classmethod
        def from_config(cls, config):
            raise NotImplementedError

        def get_quant_method(self, layer, prefix):
            raise NotImplementedError

    class QuantizeMethodBase:
        """回退基类（无 vllm 时）。"""

    class UnquantizedLinearMethod(QuantizeMethodBase):
        """回退：不量化 linear 方法（无 vllm 时）。"""

    class LinearBase:
        """回退基类（无 vllm 时）。"""

# torch_npu 导入（CPU dry-run 时不可用）
try:
    import torch_npu
    from torch_npu._C import _cd as _cd
    HAS_NPU = True
except Exception:  # pragma: no cover - CPU dry-run path
    torch_npu = None
    _cd = None
    HAS_NPU = False

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
# wide-layer fallback：A5 npu_quant_matmul 的 N 上限（910B3 为 65535，A5 未知）
NPU_QUANT_MATMUL_MAX_OUT_FEATURES = int(
    os.environ.get("HIF8_MAX_N", "65535"))

HIF8_ANCHOR = 15.0  # 3-bit 顶格网格点 15（对齐训练 P_HIF8_SCALE）
HIF8_DTYPE = getattr(torch_npu, "hifloat8", 290) if HAS_NPU else 290

# 只量化的 trunk linear 层（对齐训练 200 条）
HIF8_LINEAR_NAMES = ("qkv_proj", "out_proj", "fc1", "fc2")
# 明确不量化的层（白名单）
HIF8_SKIP_NAMES = (
    "adaln", "patch_embed", "time_embedder", "final_layer",
    "pos_embed", "proj_in", "proj_out", "conv_in", "conv_out",
)


def is_layer_skipped_hif8(prefix: str) -> bool:
    """白名单：只量化 DiT trunk（transformer.blocks）的 4 类 linear。

    - 只匹配 prefix 含 `transformer.blocks.N` 的层（避开 text encoder /
      audio/video VAE / 其它组件）
    - 层名须在 HIF8_LINEAR_NAMES（qkv/out/fc1/fc2）
    - 白名单层（adaln/patch/final 等）不量化
    """
    # H3 DiT 的真实前缀是 `blocks.N.attn.qkv_proj`（MiniMaxH3DiTModel 硬编码
    # prefix=f"blocks.{i}"），而非 transformer.blocks.*。两种都放行。
    is_dit_trunk = ("transformer.blocks." in prefix) or \
        prefix.startswith("blocks.")
    if not is_dit_trunk:
        return True  # 非 DiT trunk 一律不量化
    last = prefix.split(".")[-1]
    if last not in HIF8_LINEAR_NAMES:
        return True
    return any(skip in prefix for skip in HIF8_SKIP_NAMES)


def _hif8_scale(x: torch.Tensor, anchor: float = HIF8_ANCHOR) -> torch.Tensor:
    """per-tensor 权重 scale = amax / anchor。"""
    # CPU 上 bfloat16 不支持 amax，先转 float32（NPU 上 bf16 原生支持）
    xf = x.float() if x.device.type == "cpu" else x
    amax = xf.abs().amax()
    # 防 0 / 非有限
    amax = torch.where(torch.isfinite(amax) & (amax > 0), amax,
                       torch.ones_like(amax))
    return (amax / anchor).float()


def _hif8_cache_dir() -> Optional[str]:
    """离线量化缓存目录（HIF8_WEIGHT_CACHE 设置时启用）。"""
    return os.environ.get("HIF8_WEIGHT_CACHE") or None


def _hif8_cache_id() -> str:
    """缓存主体 id：优先 distributed rank，其次 RANK 环境变量，最后 NPU 设备号。"""
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return "rank%d" % dist.get_rank()
    except Exception:
        pass
    for v in ("RANK", "VLLM_RANK"):
        if os.environ.get(v) is not None:
            return "rank%s" % os.environ[v]
    try:
        import torch_npu
        return "dev%d" % torch_npu.npu.current_device()
    except Exception:
        return "dev0"


def _hif8_cache_path(prefix: str) -> Optional[str]:
    d = _hif8_cache_dir()
    if not d or not prefix:
        return None
    return os.path.join(d, "%s_%s.pt" % (_hif8_cache_id(),
                                         prefix.replace("/", "_")))


def _hif8_encode(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """bf16 [N,K] 权重 -> HiF8 载体（uint8），输出布局 [K,N]。

    - 必须先除 scale 再量化（对齐已验证 E1：npu_quantize(x/s) 而非裸 cast，
      否则 matmul 再过一遍 scale 会双重缩放 -> 数值崩坏，见 E4 0.81）
    - 权重在 vllm 中布局为 [N,K]（output, input），matmul 的 x2 需 [K,N]，
      因此这里转置 + contiguous。
    """
    if not HAS_NPU:
        raise RuntimeError("hif8 encode requires NPU (torch_npu)")
    # scale 必须是 1 维（A5 npu_quantize 要求 scales 1 维，0 维标量会报 EZ1001）
    if scale.dim() == 0:
        scale = scale.reshape(1)
    x_kn = x.t().contiguous()
    h = torch_npu.npu_quantize(x_kn, scale, None, HIF8_DTYPE)
    return h.view(torch.uint8)


# ---------------------------------------------------------------------------
# Linear 方法（镜像 NPUInt8OnlineLinearMethod，但用 HiF8 编码）
# ---------------------------------------------------------------------------
class Hif8OnlineLinearMethod(QuantizeMethodBase):
    """A5 原生 HiF8 W8A8 linear：权重加载期转 HiF8，激活 per-token 动态量化。

    镜像 int8_config.py 的 NPUInt8OnlineLinearMethod（LazyWeightMixin +
    LinearMethodBase），但权重编码走 HiF8（cast_to_fp8 -> uint8 载体 + scale）。
    """

    def __init__(self, quant_config: "DiffusionHif8Config"):
        self.quant_config = quant_config
        self.anchor = getattr(quant_config, "anchor", HIF8_ANCHOR)
        self._already_called_process_weights_after_loading = False
        self._prefix = None  # 由 get_quant_method/get_method 注入（离线缓存键）

    # -- 权重创建 ----------------------------------------------------------
    def create_weights(self, layer: LinearBase, *args, **kwargs):
        """创建权重参数：bf16 权重（挂 weight_loader）+ scale。

        先做 wide-layer fallback 检查（N > NPU_QUANT_MATMUL_MAX_OUT_FEATURES
        时回退 bf16，不创建量化参数）。
        """
        if self._fell_back_to_unquantized(layer, *args, **kwargs):
            return
        self._create_quant_weights(layer, *args, **kwargs)

    def _fell_back_to_unquantized(self, layer: LinearBase, *args,
                                  **kwargs) -> bool:
        """wide-layer fallback：N 超限时回退 bf16（不量化）。"""
        output_size = kwargs.get("output_size")
        if output_size is None and len(args) >= 2:
            output_size = args[1]
        if output_size is None:
            output_size = getattr(layer, "output_size", None)
        if output_size is not None and \
                output_size > NPU_QUANT_MATMUL_MAX_OUT_FEATURES:
            # 回退：创建普通 bf16 权重（由 UnquantizedLinearMethod 语义接管）
            weight = torch.nn.Parameter(
                torch.empty(output_size, getattr(layer, "input_size", 0),
                            dtype=torch.bfloat16),
                requires_grad=False,
            )
            layer.register_parameter("weight", weight)
            return True
        return False

    def _create_quant_weights(self, layer: LinearBase, *args, **kwargs):
        """创建权重参数：仅 bf16 权重（挂 weight_loader + scale）。

        镜像 vllm-omni int8_config 的 create_weight_parameter：用
        ModelWeightParameter（带 output_dim/input_dim/tp 属性），shape 用
        vllm 传入的**分区尺寸**（input_size_per_partition /
        output_partition_sizes），使 vllm 的 MergedColumnParallelLinear /
        QKVParallelLinear loader 能正确 TP 切分 gate/up、q/k/v。

        hif8 载体（uint8）延迟到 process_weights_after_loading 再分配，
        避免加载期 bf16+uint8 双份并存（61.7GB+30.8GB 会 OOM）。
        """
        input_size_pp = kwargs.get("input_size_per_partition")
        output_partition_sizes = kwargs.get("output_partition_sizes")
        weight_loader = kwargs.get("weight_loader")
        # 兼容旧式调用（QKVParallelLinear 传 input_size/output_size）
        if input_size_pp is None:
            input_size_pp = kwargs.get("input_size", getattr(layer, "input_size", 0))
        if output_partition_sizes is None:
            output_partition_sizes = [kwargs.get("output_size", getattr(layer, "output_size", 0))]
        output_size_pp = sum(output_partition_sizes)
        params_dtype = kwargs.get("params_dtype", torch.bfloat16)

        if HAS_VLLM:
            weight = ModelWeightParameter(
                data=torch.empty(output_size_pp, input_size_pp,
                                 dtype=params_dtype),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            weight.requires_grad_(False)
        else:
            weight = torch.nn.Parameter(
                torch.empty(output_size_pp, input_size_pp, dtype=params_dtype),
                requires_grad=False,
            )
            if weight_loader is not None:
                weight.weight_loader = weight_loader
        layer.register_parameter("weight", weight)
        weight_scale = torch.nn.Parameter(
            torch.ones(1, dtype=torch.float32), requires_grad=False,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: LinearBase) -> None:
        """加载期在线 bf16 -> HiF8（uint8 载体 + scale），随后释放 bf16。

        此时才分配 hif8 载体（延迟分配），峰值内存 = bf16 全量 + 单层 uint8。
        """
        if self._already_called_process_weights_after_loading:
            return
        self._already_called_process_weights_after_loading = True

        w = layer.weight.data
        if w.dtype != torch.bfloat16:
            w = w.to(torch.bfloat16)
        scale = _hif8_scale(w, self.anchor)
        if HAS_NPU:
            # 优先读离线量化缓存（HIF8_WEIGHT_CACHE），命中则跳过在线量化
            hif8 = None
            cpath = _hif8_cache_path(self._prefix)
            if cpath and os.path.exists(cpath):
                try:
                    entry = torch.load(cpath, map_location="cpu")
                    _sc = float(entry["amax_scale"])
                    if (tuple(entry["shape"]) == tuple(w.shape)
                            and abs(_sc - float(scale)) <= 1e-6 * max(1.0, float(scale))
                            and float(entry.get("anchor", 0)) == float(self.anchor)):
                        hif8 = entry["hif8"].to(w.device)
                        print("[hif8_cache] HIT %s" % self._prefix, flush=True)
                    else:
                        print("[hif8_cache] STALE %s (shape/scale/anchor mismatch)"
                              % self._prefix, flush=True)
                except Exception as e:  # pragma: no cover
                    print("[hif8_cache] load failed %s: %r" % (self._prefix, e),
                          flush=True)
            if hif8 is None:
                hif8 = _hif8_encode(w, scale)
                if cpath:
                    try:
                        os.makedirs(os.path.dirname(cpath), exist_ok=True)
                        torch.save(
                            {"hif8": hif8.cpu(), "amax_scale": scale.cpu(),
                             "shape": tuple(w.shape),
                             "anchor": float(self.anchor)},
                            cpath + ".tmp")
                        os.replace(cpath + ".tmp", cpath)
                        print("[hif8_cache] SAVE %s -> %s" % (self._prefix, cpath),
                              flush=True)
                    except Exception as e:  # pragma: no cover
                        print("[hif8_cache] save failed %s: %r" % (self._prefix, e),
                              flush=True)
            layer.register_parameter(
                "hif8_weight",
                torch.nn.Parameter(hif8, requires_grad=False),
            )
            layer.weight_scale.data.copy_(scale)
            # 释放 bf16 权重以省显存（HiF8 权重 62 -> 43GiB，÷1.44）
            if getattr(self.quant_config, "drop_bf16_weight", True):
                # 用空参数顶替，避免外部代码访问 layer.weight 时触发
                # __setattr__ 校验；apply 只读 hif8_weight。
                layer.register_parameter(
                    "weight",
                    torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16),
                                       requires_grad=False),
                )
        else:
            # CPU dry-run：保留 bf16 权重，hif8 载体留空（仅接线验证）
            layer.weight_scale.data.copy_(scale)

    # -- 前向 --------------------------------------------------------------
    def apply(self, layer: LinearBase, x: torch.Tensor,
              bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        """激活 per-token 动态量化 -> npu_quant_matmul（x1/x2 均 hif8）。"""
        if not HAS_NPU:
            # CPU dry-run：回退 bf16 matmul（仅用于接线验证）
            w = getattr(layer, "weight", None)
            if w is None:
                w = layer.hif8_weight.float() * layer.weight_scale
            out = torch.nn.functional.linear(x.float(), w.float(), bias)
            return out

        ori_shape = x.shape
        ori_dtype = x.dtype
        x = x.reshape(-1, ori_shape[-1])

        # 激活 per-token scale = amax/15，必须 1 维 [M]（A5 pertoken_scale 要求
        # shape (m,)，[M,1] 会报 EZ1001 / aclnnQuantMatmulV5 失败）
        a_scale = (x.abs().amax(dim=-1) / self.anchor).float()
        a_scale = torch.where(torch.isfinite(a_scale) & (a_scale > 0), a_scale,
                              torch.ones_like(a_scale))
        # per-row 量化：1 维 scale + axis=0（[M,1] 不支持）
        a_q = torch_npu.npu_quantize(x, a_scale, None, HIF8_DTYPE, axis=0)

        # 权重 scale（per-tensor [1]）
        w_scale = layer.weight_scale.float()

        out = torch_npu.npu_quant_matmul(
            a_q, layer.hif8_weight, w_scale,
            pertoken_scale=a_scale,
            x1_dtype=HIF8_DTYPE, x2_dtype=HIF8_DTYPE,
            output_dtype=torch.bfloat16,
        )
        if bias is not None:
            out = out + bias
        out = out.reshape(*ori_shape[:-1], -1)
        return out


# ---------------------------------------------------------------------------
# Config（镜像 DiffusionInt8Config(QuantizationConfig)）
# ---------------------------------------------------------------------------
class DiffusionHif8Config(QuantizationConfig):
    """H3 DiT 的 HiF8 量化配置（双层注入：顶层 symlink + FL2VA 内层 config）。

    quantization_config: {"transformer": {"method": "hif8"}}
    """

    def __init__(self, quantization_config: Optional[Dict] = None,
                 anchor: float = HIF8_ANCHOR,
                 drop_bf16_weight: bool = True):
        self.quantization_config = quantization_config or {
            "transformer": {"method": "hif8"},
        }
        self.anchor = anchor
        self.drop_bf16_weight = drop_bf16_weight

    # -- QuantizationConfig 抽象方法（镜像 DiffusionInt8Config） ------------
    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "hif8"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict) -> "DiffusionHif8Config":
        return cls(
            quantization_config=config.get("quantization_config"),
            anchor=config.get("anchor", HIF8_ANCHOR),
            drop_bf16_weight=config.get("drop_bf16_weight", True),
        )

    def get_quant_method(self, layer: torch.nn.Module,
                         prefix: str) -> Optional[QuantizeMethodBase]:
        """按层前缀返回量化方法；白名单层返回 UnquantizedLinearMethod。"""
        if is_layer_skipped_hif8(prefix):
            return UnquantizedLinearMethod()
        method = Hif8OnlineLinearMethod(self)
        method._prefix = prefix
        return method

    # -- 兼容旧接口（序列化 / 反序列化，供 config 注入链使用） --------------
    def get_method(self, prefix: str) -> Optional[Hif8OnlineLinearMethod]:
        """按层前缀返回量化方法；白名单层返回 None（不量化）。"""
        if is_layer_skipped_hif8(prefix):
            return None
        method = Hif8OnlineLinearMethod(self)
        method._prefix = prefix
        return method

    def to_dict(self) -> Dict:
        return {
            "quantization_config": self.quantization_config,
            "anchor": self.anchor,
            "drop_bf16_weight": self.drop_bf16_weight,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "DiffusionHif8Config":
        return cls(
            quantization_config=d.get("quantization_config"),
            anchor=d.get("anchor", HIF8_ANCHOR),
            drop_bf16_weight=d.get("drop_bf16_weight", True),
        )


# ---------------------------------------------------------------------------
# 自检（CPU dry-run，零占卡）
# ---------------------------------------------------------------------------
def _selftest():
    """接线级自检：config 注入链 + 白名单 + 方法创建（不跑 NPU）。"""
    cfg = DiffusionHif8Config()
    print("config:", cfg.to_dict())
    print("get_name:", cfg.get_name())
    print("supported_act_dtypes:", cfg.get_supported_act_dtypes())
    print("min_capability:", cfg.get_min_capability())
    print("config_filenames:", cfg.get_config_filenames())

    # 白名单检查（transformer.blocks.* 与真实前缀 blocks.* 都放行）
    assert is_layer_skipped_hif8("transformer.blocks.0.adaln") is True
    assert is_layer_skipped_hif8("transformer.blocks.0.attn.qkv_proj") is False
    assert is_layer_skipped_hif8("blocks.0.attn.qkv_proj") is False
    assert is_layer_skipped_hif8("blocks.0.mlp.fc1") is False
    assert is_layer_skipped_hif8("blocks.0.mlp.fc2") is False
    assert is_layer_skipped_hif8("blocks.0.attn.out_proj") is False
    assert is_layer_skipped_hif8("blocks.0.adaln") is True
    assert is_layer_skipped_hif8("transformer.final_layer") is True
    print("whitelist OK")

    # 方法创建（get_quant_method 镜像 DiffusionInt8Config）
    m = cfg.get_quant_method(None, "transformer.blocks.0.attn.qkv_proj")
    assert isinstance(m, Hif8OnlineLinearMethod)
    m2 = cfg.get_quant_method(None, "transformer.blocks.0.adaln")
    assert isinstance(m2, UnquantizedLinearMethod)
    print("method dispatch OK")

    # CPU 回退 apply（接线验证）
    layer = torch.nn.Linear(8, 16, bias=True)
    m.create_weights(layer, 8, 16)
    m.process_weights_after_loading(layer)
    x = torch.randn(4, 8)
    out = m.apply(layer, x)
    print("cpu fallback apply OK, out shape:", tuple(out.shape))

    # wide-layer fallback 检查
    wide = Hif8OnlineLinearMethod(cfg)
    fell = wide._fell_back_to_unquantized(
        layer, 8, NPU_QUANT_MATMUL_MAX_OUT_FEATURES + 1)
    assert fell is True
    print("wide-layer fallback OK")
    print("SELFTEST PASS")


if __name__ == "__main__":
    _selftest()
