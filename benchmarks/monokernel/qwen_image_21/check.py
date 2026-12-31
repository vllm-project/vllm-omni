# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check CATLASS decode or joint prefill against native PyTorch operators."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.bf16.binding import DecodePlan
from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.bf16.prefill import PrefillPlan
from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.plans.catlass import default_library
from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.weights import BlockWeights
from vllm_omni.platforms.npu.monokernel.runtime import device_config


def load_weights(root: Path, layer: int) -> BlockWeights:
    from safetensors import safe_open

    index = json.loads((root / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]

    def read(name):
        key = f"transformer_blocks.{layer}.{name}.weight"
        with safe_open(root / index[key], framework="pt") as checkpoint:
            return checkpoint.get_tensor(key).to(device="npu", dtype=torch.bfloat16)

    return BlockWeights(
        torch.cat([read("attn.to_" + k) for k in "qkv"]),
        read("attn.to_out.0"),
        read("img_mlp.gate_layer"),
        read("img_mlp.proj"),
        read("img_mlp.out"),
        read("attn.norm_q"),
        read("attn.norm_k"),
    )


def joint_rope(height: int, width: int, prefix: int) -> torch.Tensor:
    from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import QwenImage21Rope

    h, w = height // 16, width // 16
    rope = QwenImage21Rope(theta=10000, axes_dim=[16, 56, 56])
    cpu = torch.device("cpu")
    image_mask = torch.arange(prefix + h * w, device=cpu) >= prefix
    return rope([(1, h, w)], image_mask, cpu)


def target_rope(height: int, width: int, prefix: int, *, device: str = "npu") -> torch.Tensor:
    """Use the model's target rows for one image preceded by text."""
    return joint_rope(height, width, prefix)[prefix:].to(device)


def reference(x, weights, modulation, freqs, prefix_k=None, prefix_v=None, *, attention=None):
    import torch_npu

    def rotate(t, weight):
        t = F.rms_norm(t.float(), (128,), eps=1e-6).bfloat16() * weight
        c, s = freqs.real[:, None], freqs.imag[:, None]
        a, b = t.float().unflatten(-1, (64, 2)).unbind(-1)
        return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2).bfloat16()

    s1, g1, s2, g2 = modulation
    z = F.layer_norm(x, (4096,), eps=1e-6) * s1
    q, k, v = F.linear(z, weights.qkv).unflatten(-1, (3, 32, 128)).unbind(2)
    q = rotate(q, weights.norm_q)
    k = rotate(k, weights.norm_k)
    if attention is None:
        k = torch.cat((prefix_k, k), 1)
        v = torch.cat((prefix_v, v), 1)
        attn = torch_npu.npu_fusion_attention(
            q.contiguous(), k, v, head_num=32, input_layout="BSND", scale=128**-0.5, keep_prob=1.0, inner_precise=0
        )[0]
    else:
        attn = attention(q, k, v)
    x = x + F.linear(attn.flatten(2), weights.out) * g1
    z = F.layer_norm(x, (4096,), eps=1e-6) * s2
    act = F.silu(F.linear(z, weights.gate)) * F.linear(z, weights.up)
    return x + F.linear(act, weights.down) * g2


def check_close(actual, expected):
    a, b = actual.cpu().double(), expected.cpu().double()
    rel = (a - b).norm() / b.norm()
    cos = F.cosine_similarity(a.flatten(), b.flatten(), dim=0)
    print(f"relative_l2={rel:.6g} cosine={cos:.7g} max_abs={(a - b).abs().max():.6g}", flush=True)
    if not a.isfinite().all() or not b.isfinite().all():
        raise FloatingPointError("non-finite block output")
    if not rel < 0.01:
        raise AssertionError("relative L2 error exceeds 1%")


def check_prefill(library, weights, packed, rand, prefix):
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.models.qwen_image_21.npu_attention import _npu_fusion_attention

    side = 1024 if prefix in (28, 4128) else 256
    freqs = joint_rope(side, side, prefix).to("npu")
    length = freqs.shape[0]
    print(f"prefill joint={length} prefix={prefix}", flush=True)
    plan = PrefillPlan(library, freqs, prefix)
    x = rand(1, length, 4096)
    mod = tuple(1 + rand(2, 1, 4096) if i % 2 == 0 else rand(2, 1, 4096).tanh() for i in range(4))
    # Text is causal. All target queries can see the full sequence.
    rows = torch.arange(length)
    keep = (rows[:, None] >= rows) | (rows[:, None] >= prefix)
    md = AttentionMetadata(attn_mask=keep[None, None].to(x.device))
    expanded = tuple(torch.where((rows < prefix).to(x.device)[:, None], v[1:], v[:1]) for v in mod)
    expected_kv = {}

    def attend(q, k, v, metadata):
        return _npu_fusion_attention(q, k, v, metadata, 128**-0.5, 0)

    def capture(q, k, v):
        expected_kv.update(key=k[:, :prefix].clone(), value=v[:, :prefix].clone())
        return attend(q, k, v, md)

    expected = reference(x, weights, expanded, freqs, attention=capture)
    block = SimpleNamespace(attn=SimpleNamespace(attn=attend))
    single = [{}, {}]
    first = plan(x, [block], [packed], mod, single[:1], "cond", md)
    check_close(first, expected)
    if prefix:
        for name, tensor in expected_kv.items():
            print(f"cache {name}", end=" ")
            check_close(single[0]["cond"][name], tensor)

    # Compare a bridge with two separate blocks, including both layers' caches.
    second = plan(first, [block], [packed], mod, single[1:], "cond", md)
    plan.workspace.fill_(0xFF)
    joint = [{}, {}]
    actual = plan(x, [block] * 2, [packed] * 2, mod, joint, "cond", md)
    torch.testing.assert_close(actual, second, rtol=0, atol=0)
    plan.qkv.zero_()
    for a, b in zip(joint, single, strict=True):
        for name in ("key", "value"):
            torch.testing.assert_close(a["cond"][name], b["cond"][name], rtol=0, atol=0)

    # Exercise the actual decode binding, including torch-npu's KV format check.
    decode = DecodePlan(library, freqs[prefix:], prefix)
    kv = joint[0]["cond"]
    target = x[:, prefix:].contiguous()
    sampled = tuple(v[:1] for v in mod)
    decoded = decode(target, packed, sampled, kv["key"], kv["value"])
    print("decode", end=" ")
    check_close(decoded, reference(target, weights, sampled, freqs[prefix:], kv["key"], kv["value"]))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--transformer", type=Path)
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--prefill", action="store_true", help="Check joint prefill, bridge and prefix KV reuse")
    args = parser.parse_args()
    if args.library is None:
        arch, _ = device_config(torch.npu.current_device())
        args.library = default_library(arch)
    torch.manual_seed(42)
    print(
        "Testing",
        __file__,
        args.library.resolve(),
        torch.npu.get_device_name(0),
        flush=True,
    )

    def rand(*shape):
        return torch.randn(shape, device="npu", dtype=torch.bfloat16)

    if args.synthetic:
        shapes = ((12288, 4096), (4096, 4096), (12288, 4096), (12288, 4096), (4096, 12288))
        weights = BlockWeights(
            *(rand(n, k) * k**-0.5 for n, k in shapes),
            *(torch.ones(128, device="npu", dtype=torch.bfloat16) for _ in range(2)),
        )
    else:
        weights = load_weights(args.transformer, args.layer)
    prepared = weights.pack()
    if args.prefill:
        # Exercise both sides of a 384-row group and a 4608-row projection window.
        for prefix in (0, 28, 383, 384, 385, 4128, 4607, 4608, 4609):
            check_prefill(args.library, weights, prepared, rand, prefix)
        return

    cases = [
        (256, 256, 0),
        (256, 256, 32),
        (512, 512, 0),
        (512, 512, 1),
        (544, 544, 113),
        (768, 768, 28),
        (768, 1024, 57),
        (1024, 768, 57),
        (1024, 1024, 256),
        (1024, 1152, 28),
        (1024, 1168, 28),
        (1024, 1536, 91),
        (1536, 1536, 4128),
        (2048, 2048, 28),
    ]
    for height, width, prefix in cases:
        m = (height // 16) * (width // 16)
        print(f"{height}x{width} M={m} P={prefix}", flush=True)
        freqs = target_rope(height, width, prefix)
        plan = DecodePlan(args.library, freqs, prefix)
        print(f"workspace_mib={plan.workspace.nbytes / 2**20:.2f}", flush=True)
        x = rand(1, m, 4096)
        k, v = (rand(1, prefix, 32, 128) for _ in range(2))
        mod = tuple(1 + rand(1, 1, 4096) if i % 2 == 0 else rand(1, 1, 4096).tanh() for i in range(4))
        expected = reference(x, weights, mod, freqs, k, v)
        torch.npu.synchronize()
        actual = plan(x, prepared, mod, k, v)
        torch.npu.synchronize()
        check_close(actual, expected)
        # A partial KV group must never depend on a previous launch's scratch.
        plan.workspace.fill_(0xFF)
        replay = plan(x, prepared, mod, k, v)
        torch.testing.assert_close(actual, replay, atol=0, rtol=0)


if __name__ == "__main__":
    main()
