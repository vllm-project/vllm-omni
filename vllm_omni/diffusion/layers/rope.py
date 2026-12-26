# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import ctypes
import hashlib
import hmac
import json
import os
import threading
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

import torch
from einops import rearrange, repeat
from vllm.logger import init_logger

from vllm_omni.diffusion.layers.custom_op import CustomOp
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

_NYTRO_ROTARY_LOCK = threading.Lock()
_NYTRO_ROTARY_KERNELS: dict[tuple[str, str], object] = {}
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _is_sha256_hex(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX_DIGITS for ch in value)
    )


def _resolve_nytro_artifact(base_dir: Path, filename: object) -> Path:
    if (
        not isinstance(filename, str)
        or not filename
        or filename in (".", "..")
        or "/" in filename
        or "\\" in filename
        or Path(filename).is_absolute()
        or Path(filename).name != filename
    ):
        raise ValueError(f"Invalid Nytro artifact filename: {filename!r}")
    candidate = base_dir / filename
    if candidate.is_symlink():
        raise ValueError(f"Nytro artifact must not be a symlink: {filename!r}")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(base_dir) or not resolved.is_file():
        raise ValueError(f"Nytro artifact escapes kernel directory: {filename!r}")
    return resolved


def _load_nytro_rotary(name: str = "rotary"):
    """Optionally load a SHA-256-verified Nytro C11 rotary kernel."""
    raw_dir = os.environ.get("VLLM_OMNI_NYTRO_ROTARY_DIR", "").strip()
    if not raw_dir:
        return None
    d = Path(raw_dir).resolve()
    key = (str(d), name)
    with _NYTRO_ROTARY_LOCK:
        if key in _NYTRO_ROTARY_KERNELS:
            return _NYTRO_ROTARY_KERNELS[key]
        fn = None
        try:
            manifest_path = _resolve_nytro_artifact(d, f"{name}.native-manifest.json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("Nytro manifest must be a JSON object")
            if manifest.get("schema") != "nytro.native_lib.v1":
                raise ValueError(f"Unsupported Nytro manifest schema: {manifest.get('schema')!r}")
            if manifest.get("module") != name:
                raise ValueError(
                    f"Nytro manifest module mismatch: expected {name!r}, got {manifest.get('module')!r}"
                )
            shared_lib_name = manifest.get("shared_lib")
            resolved_paths: dict[str, Path] = {}
            for field, filename in (
                ("pyvir", f"{name}.pyvir"),
                ("pyrcert", f"{name}.pyrcert"),
                ("shared_lib", shared_lib_name),
            ):
                expected_digest = manifest.get(f"{field}_sha256")
                if not _is_sha256_hex(expected_digest):
                    raise ValueError(f"Invalid SHA-256 digest for {field}")
                artifact_path = _resolve_nytro_artifact(d, filename)
                actual_digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
                if not hmac.compare_digest(actual_digest.lower(), expected_digest.lower()):
                    raise ValueError(f"SHA-256 mismatch for {filename}")
                resolved_paths[field] = artifact_path
            lib = ctypes.CDLL(str(resolved_paths["shared_lib"]))
            fn = getattr(lib, f"{name}_{name}_rt")
            fn.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int64),
            ]
            fn.restype = ctypes.c_int
        except Exception as exc:
            logger.warning("Failed to load Nytro rotary kernel %r from %s: %s", name, d, exc)
            fn = None
        _NYTRO_ROTARY_KERNELS[key] = fn
        return fn


def rotate_half(x, interleaved=False):
    if not interleaved:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    else:
        x1, x2 = x[..., ::2], x[..., 1::2]
        return rearrange(torch.stack((-x2, x1), dim=-1), "... d two -> ... (d two)", two=2)


def apply_rotary_emb_torch(x, cos, sin, interleaved=False):
    """
    x: (batch_size, seqlen, nheads, headdim)
    cos, sin: (seqlen, rotary_dim / 2) or (batch_size, seqlen, rotary_dim / 2)
    """
    ro_dim = cos.shape[-1] * 2
    assert ro_dim <= x.shape[-1]
    if (
        x.device.type == "cpu"
        and cos.device.type == "cpu"
        and sin.device.type == "cpu"
        and x.dtype == torch.float32
        and cos.dtype == torch.float32
        and sin.dtype == torch.float32
        and not x.requires_grad
        and not cos.requires_grad
        and not sin.requires_grad
        and x.dim() == 4
        and cos.dim() == 2
        and sin.dim() == 2
        and cos.shape == sin.shape
        and cos.shape[0] == x.shape[1]
        and ro_dim == x.shape[-1]
        and x.is_contiguous()
        and cos.is_contiguous()
        and sin.is_contiguous()
    ):
        if x.shape == (1, 128, 8, 64) and cos.shape == (128, 32) and sin.shape == (128, 32):
            kernel_name = "rotary_interleaved" if interleaved else "rotary"
            nytro_fn = _load_nytro_rotary(kernel_name)
            if nytro_fn is not None:
                out = torch.empty_like(x)
                ret = ctypes.c_int64()
                rc = nytro_fn(
                    x.data_ptr(), x.numel(),
                    cos.data_ptr(), cos.numel(),
                    sin.data_ptr(), sin.numel(),
                    out.data_ptr(), out.numel(),
                    ctypes.byref(ret),
                )
                if rc == 0 and ret.value == out.numel():
                    return out
        # Broadcast cos/sin across heads without materializing repeated tables.
        c = cos.unsqueeze(-2)
        s = sin.unsqueeze(-2)
        if not interleaved:
            x1, x2 = x.chunk(2, dim=-1)
            return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).flatten(-2)
    cos = repeat(cos, "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)")
    sin = repeat(sin, "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)")
    return torch.cat(
        [
            x[..., :ro_dim] * cos + rotate_half(x[..., :ro_dim], interleaved) * sin,
            x[..., ro_dim:],
        ],
        dim=-1,
    )


def apply_rotary_emb_torch_npu(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = False,
    half_head_dim: bool = True,  # if true, size of sin and cos is (B, S, D/2), otherwise (B, S, D)
) -> torch.Tensor:
    import torch_npu

    x, squeezed = _ensure_batch_dim(x)

    # Normalize cos/sin to a 4-D (B', S, 1, W) table whose leading axes
    # broadcast against x's BSND form (the kernel accepts each axis as 1 or
    # equal to the same axis of x). Batch must never merge into the sequence
    # axis: a (B, S, D/2) table with B > 1 carries per-batch angles
    # (HunyuanImage3's CFG batch arrives this way), and flattening it would
    # turn B*S into the sequence axis, which the kernel rejects with 561103.
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(2)
        sin = sin.unsqueeze(0).unsqueeze(2)
    elif cos.dim() == 3:
        if cos.shape[0] not in (1, x.shape[0]):
            raise ValueError(
                f"cos/sin leading axis {cos.shape[0]} must be 1 or x's batch size "
                f"{x.shape[0]} so the table broadcasts against BSND activations"
            )
        cos = cos.unsqueeze(2)
        sin = sin.unsqueeze(2)
    elif cos.dim() != 4:
        raise ValueError(f"cos/sin must be 2-D, 3-D or 4-D, got {cos.dim()}-D")

    if interleaved:
        if half_head_dim:
            cos = cos.unsqueeze(-1).expand(*cos.shape, 2).flatten(-2)
            sin = sin.unsqueeze(-1).expand(*sin.shape, 2).flatten(-2)
        out = torch_npu.npu_rotary_mul(x, cos, sin, "interleave")
    else:
        if half_head_dim:
            cos = torch.cat((cos, cos), dim=-1)
            sin = torch.cat((sin, sin), dim=-1)
        out = torch_npu.npu_rotary_mul(x, cos, sin)
    return _restore_batch_dim(out, squeezed)


def _ensure_batch_dim(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    # Upstream fused rotary kernels expect ``x`` shaped as
    # ``[batch_size, seq_len, nheads, headdim]``. Some omni diffusion call
    # sites pass ``[seq_len, nheads, headdim]`` instead, so normalize to 4D
    # here before entering the fused path.
    if x.dim() == 3:
        return x.unsqueeze(0), True
    return x, False


def _restore_batch_dim(x: torch.Tensor, squeezed: bool) -> torch.Tensor:
    if squeezed:
        return x.squeeze(0)
    return x


class RotaryEmbedding(CustomOp):
    """
    rotary positional embedding.
    interleaved: if True, rotate pairs of even and odd dimensions (GPT-J style) instead
           of 1st half and 2nd half (GPT-NeoX style).
    """

    def __init__(self, is_neox_style: bool = False, half_head_dim: bool = True) -> None:
        super().__init__()
        self.is_neox_style = is_neox_style
        self.interleaved = not is_neox_style
        self.half_head_dim = half_head_dim
        self.apply_rotary_emb_flash_attn = None
        self.apply_rotary_emb_vllm_flash_attn = None
        # ``find_spec("flash_attn")`` is True as long as *any* package publishes
        # the ``flash_attn`` namespace — including ``flash-attn-4``, which ships
        # only ``flash_attn.cute`` and no ``flash_attn.ops``. Guard the import
        # so a partial namespace doesn't crash the RoPE init; the CUDA forward
        # path uses ``vllm.vllm_flash_attn.layers.rotary`` anyway.
        if find_spec("flash_attn") is not None:
            try:
                from flash_attn.ops.triton.rotary import apply_rotary

                self.apply_rotary_emb_flash_attn = apply_rotary
            except ImportError:
                pass
        # CUDA wheels vendor this kernel under vllm_flash_attn, while source
        # and CPU-only installations may not contain the generated package.
        # Resolve it lazily and retain the native implementation as a portable
        # fallback for those environments.
        if current_omni_platform.is_cuda():
            try:
                self.apply_rotary_emb_vllm_flash_attn = import_module(
                    "vllm.vllm_flash_attn.layers.rotary"
                ).apply_rotary_emb
            except ImportError:
                pass

    def _prepare_half_head_dim_cos_sin(
        self,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize shared cos/sin to the half-dim layout used by CUDA/native kernels."""
        if cos.dim() == 3:
            # All batch elements share the same rotary position encoding.
            cos = cos[0]
            sin = sin[0]
        if not self.half_head_dim:
            cos = cos[..., ::2] if self.interleaved else cos[..., : cos.shape[-1] // 2]
            sin = sin[..., ::2] if self.interleaved else sin[..., : sin.shape[-1] // 2]
        return cos, sin

    def forward_cuda(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        cos, sin = self._prepare_half_head_dim_cos_sin(cos, sin)

        if self.apply_rotary_emb_vllm_flash_attn is None:
            return apply_rotary_emb_torch(
                x,
                cos,
                sin,
                interleaved=self.interleaved,
            )

        x, squeezed = _ensure_batch_dim(x)
        output = self.apply_rotary_emb_vllm_flash_attn(
            x,
            cos,
            sin,
            interleaved=self.interleaved,
        )
        return _restore_batch_dim(output, squeezed)

    def forward_hip(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        if self.apply_rotary_emb_flash_attn is None:
            return self.forward_cuda(x, cos, sin)

        cos, sin = self._prepare_half_head_dim_cos_sin(cos, sin)

        x, squeezed = _ensure_batch_dim(x)
        output = self.apply_rotary_emb_flash_attn(
            x,
            cos,
            sin,
            interleaved=self.interleaved,
        )
        return _restore_batch_dim(output, squeezed)

    def forward_npu(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        return apply_rotary_emb_torch_npu(x, cos, sin, self.interleaved, self.half_head_dim)

    def forward_musa(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # Keep the full-dimension NeoX form inline for MUSA compilation.
        # Other layouts use the shared native implementation.
        if self.half_head_dim or self.interleaved:
            return self.forward_native(x, cos, sin)
        if cos.dim() == 3:
            cos, sin = cos[0], sin[0]
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
        x1, x2 = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-x2, x1), dim=-1) * sin

    def forward_native(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # All batch elements share the same rotary position encoding.
        # Strip the batch dim so the underlying op broadcasts over the batch,
        # consistent with forward_cuda / forward_hip / apply_rotary_emb_torch_npu.
        cos, sin = self._prepare_half_head_dim_cos_sin(cos, sin)
        return apply_rotary_emb_torch(
            x,
            cos,
            sin,
            interleaved=self.interleaved,
        )


class RotaryEmbeddingWan(RotaryEmbedding):
    """
    rotary positional embedding for Wan.
    interleaved: if True, rotate pairs of even and odd dimensions (GPT-J style) instead
           of 1st half and 2nd half (GPT-NeoX style).
    """

    def __init__(self, is_neox_style: bool = False, half_head_dim: bool = False) -> None:
        super().__init__(is_neox_style=is_neox_style)
        self.half_head_dim = half_head_dim

    def forward_cuda(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        if self.apply_rotary_emb_vllm_flash_attn is None:
            return self.forward_native(x, cos, sin)

        if cos.dim() > 2:
            cos = cos.reshape(-1, cos.shape[-1])
            sin = sin.reshape(-1, sin.shape[-1])

        return self.apply_rotary_emb_vllm_flash_attn(
            x,
            cos,
            sin,
            interleaved=self.interleaved,
        )

    def forward_hip(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        if self.apply_rotary_emb_flash_attn is None:
            return self.forward_native(x, cos, sin)

        if cos.dim() > 2:
            cos = cos.reshape(-1, cos.shape[-1])
            sin = sin.reshape(-1, sin.shape[-1])

        return self.apply_rotary_emb_flash_attn(
            x,
            cos,
            sin,
            interleaved=self.interleaved,
        )

    def forward_native(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # SP-sharded call sites pass (local_tokens, rope_dim); expand to
        # (1, S, 1, D/2) so it broadcasts over batch and heads like the CUDA
        # kernel-facing layouts do.
        if cos.dim() == 2:
            cos = cos.unsqueeze(0).unsqueeze(2)
            sin = sin.unsqueeze(0).unsqueeze(2)
        x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
        rotated = torch.stack(
            (
                x1 * cos - x2 * sin,
                x1 * sin + x2 * cos,
            ),
            dim=-1,
        )
        return rotated.flatten(-2, -1).to(x.dtype)


def apply_rope_to_qk(
    rope: RotaryEmbedding,
    query: torch.Tensor,
    key: torch.Tensor,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary positional embeddings to query and key tensors.

    Args:
        rope: RotaryEmbedding instance for applying position embeddings
        query: Query tensor [B, S, H, D]
        key: Key tensor [B, S, H, D]
        image_rotary_emb: Tuple of (cos, sin) tensors or None

    Returns:
        Tuple of (query, key) with RoPE applied if rotary embeddings provided
    """
    if image_rotary_emb is not None:
        cos, sin = image_rotary_emb
        cos = cos.to(query.dtype)
        sin = sin.to(query.dtype)
        query = rope(query, cos, sin)
        key = rope(key, cos, sin)
    return query, key


class RotaryEmbeddingS2VGrid(torch.nn.Module):
    """Grid-based RoPE for S2V motioner/init attention.

    Applies complex-valued rotary embeddings using 3D grid sampling
    (frame, height, width). Used by SimpleSelfAttention, SwinSelfAttention,
    CausalSelfAttention in motioner blocks.
    """

    @staticmethod
    @torch.amp.autocast(current_omni_platform.device_type, enabled=False)
    def precompute(
        seq_len: int, num_heads: int, head_dim: int, grid_sizes, freqs: torch.Tensor, device: torch.device, start=None
    ) -> torch.Tensor:
        """Precompute position frequency tensor from grid specification.

        Returns a complex tensor that can be reused across layers via apply_precomputed().
        """
        c = head_dim // 2

        trainable_freqs = None
        if isinstance(freqs, list):
            trainable_freqs = freqs[1]
            freqs = freqs[0]
        freqs = freqs.to(device)
        freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

        if not isinstance(grid_sizes, list):
            grid_sizes = [grid_sizes]

        batch_size = grid_sizes[0][0].shape[0] if isinstance(grid_sizes[0], list) else grid_sizes[0].shape[0]
        precomputed = torch.empty((batch_size, seq_len, 1, c), device=device, dtype=torch.complex64)
        seq_bucket = [0]

        for g in grid_sizes:
            if not isinstance(g, list):
                g = [torch.zeros_like(g), g]
            g_batch_size = g[0].shape[0]
            for i in range(g_batch_size):
                if start is None:
                    f_o, h_o, w_o = g[0][i]
                else:
                    f_o, h_o, w_o = start[i]

                f, h, w = g[1][i]
                t_f, t_h, t_w = g[2][i]
                seq_f, seq_h, seq_w = f - f_o, h - h_o, w - w_o
                seg_len = int(seq_f * seq_h * seq_w)
                if seg_len > 0:
                    if t_f > 0:
                        seq_f_int = int(seq_f)
                        seq_h_int = int(seq_h)
                        seq_w_int = int(seq_w)

                        if f_o >= 0:
                            f_sam = torch.linspace(int(f_o), int(t_f + f_o) - 1, seq_f_int, device=device).long()
                        else:
                            f_sam = torch.linspace(int(-f_o), int(-t_f - f_o) + 1, seq_f_int, device=device).long()
                        h_sam = torch.linspace(int(h_o), int(t_h + h_o) - 1, seq_h_int, device=device).long()
                        w_sam = torch.linspace(int(w_o), int(t_w + w_o) - 1, seq_w_int, device=device).long()

                        freqs_0 = torch.index_select(freqs[0] if f_o >= 0 else freqs[0].conj(), 0, f_sam)
                        freqs_0 = freqs_0.view(seq_f_int, 1, 1, -1)

                        freqs_i = torch.cat(
                            [
                                freqs_0.expand(seq_f_int, seq_h_int, seq_w_int, -1),
                                torch.index_select(freqs[1], 0, h_sam)
                                .view(1, seq_h_int, 1, -1)
                                .expand(seq_f_int, seq_h_int, seq_w_int, -1),
                                torch.index_select(freqs[2], 0, w_sam)
                                .view(1, 1, seq_w_int, -1)
                                .expand(seq_f_int, seq_h_int, seq_w_int, -1),
                            ],
                            dim=-1,
                        ).reshape(seg_len, 1, -1)
                    elif t_f < 0:
                        freqs_i = trainable_freqs.unsqueeze(1)
                    precomputed[i, seq_bucket[-1] : seq_bucket[-1] + seg_len] = freqs_i
            seq_bucket.append(seq_bucket[-1] + seg_len)
        return precomputed

    @staticmethod
    @torch.amp.autocast(current_omni_platform.device_type, enabled=False)
    def apply_precomputed(x: torch.Tensor, precomputed_freqs: torch.Tensor) -> torch.Tensor:
        """Apply precomputed position frequencies to input tensor."""
        n = x.size(2)
        input_dtype = x.dtype
        seq_len = x.size(1)
        precomputed_freqs = precomputed_freqs[:, :seq_len]
        x_c = torch.view_as_complex(x.to(torch.float64).reshape(x.size(0), seq_len, n, -1, 2))
        x_c = torch.view_as_real(x_c * precomputed_freqs).flatten(3)
        return x_c.reshape(x.size(0), seq_len, n, -1).to(input_dtype)

    @staticmethod
    @torch.amp.autocast(current_omni_platform.device_type, enabled=False)
    def forward(x: torch.Tensor, grid_sizes, freqs: torch.Tensor, start=None) -> torch.Tensor:
        n, d = x.size(2), x.size(3)
        precomputed = RotaryEmbeddingS2VGrid.precompute(x.size(1), n, d, grid_sizes, freqs, x.device, start=start)
        return RotaryEmbeddingS2VGrid.apply_precomputed(x, precomputed)
