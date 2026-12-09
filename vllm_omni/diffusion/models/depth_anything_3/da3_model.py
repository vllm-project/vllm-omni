# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Depth Anything 3: a multi-view DINOv2 encoder, a DPT depth head and a camera decoder.

Ported from the reference implementation
(https://github.com/ByteDance-Seed/Depth-Anything-3, Apache-2.0) and kept
numerically equivalent to it. Module and parameter names match the released
``da3-{small,base,large,giant}`` checkpoints so their weights map by name.
Attention runs through ``F.scaled_dot_product_attention``, as in the reference.

Only the any-view depth and camera path is built. The checkpoints also hold a
camera encoder (pose-conditioned input), the auxiliary ray branch of the DPT
head and, for the giant model, a Gaussian-splat head; none of them is
instantiated here.

Primary classes: ``DepthAnything3Config`` (one released model),
``DinoVisionTransformer`` (the encoder), ``DualDPT`` (the depth head),
``CameraDec`` (the camera decoder) and ``DepthAnything3Net`` (the network).
Key functions: ``select_reference_view`` and ``pose_encoding_to_cameras``.

Constants:
    PATCH_SIZE: Side of a DINOv2 patch in pixels.
    IMAGE_SIZE: The size the DINOv2 position embeddings were trained at.
    REFERENCE_SELECTION_MIN_VIEWS: The reference picks a reference view only
        from this many views on; below it the first view is the reference.
    HEAD_CHUNK_SIZE: Views the DPT head decodes together, as in the reference.
    HEAD_CHUNK_PIXELS: Pixel budget of one head chunk, ``HEAD_CHUNK_SIZE`` views
        at the reference's default 504-pixel resolution. Larger inputs are
        decoded fewer views at a time, so the head's memory does not grow with
        the resolution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

PATCH_SIZE = 14
IMAGE_SIZE = 518
REFERENCE_SELECTION_MIN_VIEWS = 3
HEAD_CHUNK_SIZE = 8
HEAD_CHUNK_PIXELS = HEAD_CHUNK_SIZE * 504 * 504


@dataclass(frozen=True)
class DepthAnything3Config:
    """One released any-view model.

    Attributes:
        variant: The model's name in its Hub ``config.json``: ``da3-small``,
            ``da3-base``, ``da3-large`` or ``da3-giant``. Any other name makes
            the properties raise ``KeyError``.
    """

    variant: str

    @property
    def embed_dim(self) -> int:
        """Token width of the encoder."""
        return {"da3-small": 384, "da3-base": 768, "da3-large": 1024, "da3-giant": 1536}[self.variant]

    @property
    def depth(self) -> int:
        """Number of encoder blocks."""
        return {"da3-small": 12, "da3-base": 12, "da3-large": 24, "da3-giant": 40}[self.variant]

    @property
    def num_heads(self) -> int:
        """Attention heads per encoder block."""
        return {"da3-small": 6, "da3-base": 12, "da3-large": 16, "da3-giant": 24}[self.variant]

    @property
    def out_layers(self) -> tuple[int, ...]:
        """Indices of the four encoder blocks whose tokens feed the heads."""
        return {
            "da3-small": (5, 7, 9, 11),
            "da3-base": (5, 7, 9, 11),
            "da3-large": (11, 15, 19, 23),
            "da3-giant": (19, 27, 33, 39),
        }[self.variant]

    @property
    def alt_start(self) -> int:
        """First block of the multi-view part: alternating attention, QK-norm, RoPE and the camera token."""
        return {"da3-small": 4, "da3-base": 4, "da3-large": 8, "da3-giant": 13}[self.variant]

    @property
    def swiglu(self) -> bool:
        """Whether the blocks use a SwiGLU feed-forward instead of an MLP."""
        return self.variant == "da3-giant"

    @property
    def features(self) -> int:
        """Channel width of the DPT fusion blocks."""
        return {"da3-small": 64, "da3-base": 128, "da3-large": 256, "da3-giant": 256}[self.variant]

    @property
    def out_channels(self) -> tuple[int, int, int, int]:
        """Channel widths of the four DPT pyramid levels, finest first."""
        return {
            "da3-small": (48, 96, 192, 384),
            "da3-base": (96, 192, 384, 768),
            "da3-large": (256, 512, 1024, 1024),
            "da3-giant": (256, 512, 1024, 1024),
        }[self.variant]


class RotaryPositionEmbedding2D(nn.Module):
    """2D RoPE: half of the channels rotate with the row position, half with the column position.

    Within each half, channel ``i`` and channel ``i + D/4`` form a pair that is
    rotated by ``position / frequency ** (4 * i / D)``. The module has no
    weights; it caches its cosine and sine tables per size, device and dtype.

    Args:
        frequency: Base of the geometric progression of rotation periods.
    """

    def __init__(self, frequency: float = 100.0):
        """Store the frequency base and start with an empty table cache."""
        super().__init__()
        self.frequency = frequency
        self._tables: dict[tuple[int, int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _cos_sin(
        self, dim: int, length: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cosine and sine tables [length, dim] for positions ``0 .. length - 1``.

        The angles are cast to ``dtype`` before the trigonometry, as the
        reference does, so the tables match it bit for bit under autocast.
        """
        key = (dim, length, device, dtype)
        if key not in self._tables:
            exponents = torch.arange(0, dim, 2, device=device).float() / dim
            inv_freq = 1.0 / (self.frequency**exponents)
            positions = torch.arange(length, device=device, dtype=inv_freq.dtype)
            angles = torch.einsum("i,j->ij", positions, inv_freq).to(dtype)
            angles = torch.cat((angles, angles), dim=-1)
            self._tables[key] = (angles.cos().to(dtype), angles.sin().to(dtype))
        return self._tables[key]

    @staticmethod
    def _rotate(x: torch.Tensor, positions: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Rotate the channel pairs of ``x`` [B, heads, N, D/2] by the angles of ``positions`` [1 or B, N]."""
        half = x.shape[-1] // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * F.embedding(positions, cos)[:, None] + rotated * F.embedding(positions, sin)[:, None]

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor, length: int) -> torch.Tensor:
        """Rotate queries or keys by their 2D positions.

        Args:
            tokens: [B, heads, N, D] with D divisible by 4.
            positions: Integer [1 or B, N, 2] (row, column) positions.
            length: An exclusive upper bound of the positions.

        Returns:
            The rotated tokens, same shape and dtype.
        """
        cos, sin = self._cos_sin(tokens.shape[-1] // 2, length, tokens.device, tokens.dtype)
        rows, cols = tokens.chunk(2, dim=-1)
        return torch.cat(
            (self._rotate(rows, positions[..., 0], cos, sin), self._rotate(cols, positions[..., 1], cos, sin)), dim=-1
        )


class PatchEmbed(nn.Module):
    """Non-overlapping 14-pixel patches projected to tokens.

    Args:
        embed_dim: Token width.
    """

    def __init__(self, embed_dim: int):
        """Build the patch projection."""
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=PATCH_SIZE, stride=PATCH_SIZE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 3, H, W] images (H, W multiples of 14) -> [B, H/14 * W/14, C] tokens in row-major order."""
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    """Multi-head self-attention, optionally with QK-norm and 2D RoPE.

    Args:
        dim: Token width.
        num_heads: Number of heads; must divide ``dim``.
        qk_norm: Normalize queries and keys per head with a LayerNorm, as the
            multi-view blocks do.
    """

    def __init__(self, dim: int, num_heads: int, qk_norm: bool):
        """Build the projections and, with ``qk_norm``, the two head-wise norms."""
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.q_norm = nn.LayerNorm(dim // num_heads) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(dim // num_heads) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def forward(
        self, x: torch.Tensor, rope: RotaryPositionEmbedding2D | None, positions: torch.Tensor, length: int
    ) -> torch.Tensor:
        """Attend over the tokens of ``x`` [B, N, C].

        Args:
            x: Tokens that attend to each other.
            rope: Rotates queries and keys by ``positions``; ``None`` for no RoPE.
            positions: [1 or B, N, 2] token positions, used only with ``rope``.
            length: An exclusive upper bound of ``positions``.

        Returns:
            [B, N, C] attention output.
        """
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, dim // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(qkv[0]), self.k_norm(qkv[1])
        if rope is not None:
            q, k = rope(q, positions, length), rope(k, positions, length)
        x = F.scaled_dot_product_attention(q, k, qkv[2])
        return self.proj(x.transpose(1, 2).reshape(batch, tokens, dim))


class Mlp(nn.Module):
    """The DINOv2 feed-forward: linear, GELU, linear.

    Args:
        dim: Token width.
        hidden: Hidden width.
    """

    def __init__(self, dim: int, hidden: int):
        """Build the two linear layers."""
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[..., C] -> [..., C]."""
        return self.fc2(self.act(self.fc1(x)))


class SwiGLUFFN(nn.Module):
    """The giant model's feed-forward: a gated SiLU unit.

    Args:
        dim: Token width.
        hidden: The MLP's hidden width; the SwiGLU uses two thirds of it,
            rounded up to a multiple of 8.
    """

    def __init__(self, dim: int, hidden: int):
        """Build the fused gate/value projection and the output projection."""
        super().__init__()
        hidden = (int(hidden * 2 / 3) + 7) // 8 * 8
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[..., C] -> [..., C]."""
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class LayerScale(nn.Module):
    """A learned per-channel scale of a residual branch.

    Args:
        dim: Token width.
    """

    def __init__(self, dim: int):
        """Start from a scale of one; checkpoints overwrite it."""
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[..., C] -> [..., C], scaled channel-wise."""
        return x * self.gamma


class Block(nn.Module):
    """A pre-norm transformer block with layer scale on both residual branches.

    Args:
        dim: Token width.
        num_heads: Attention heads.
        qk_norm: Use QK-norm in the attention (multi-view blocks).
        swiglu: Use the SwiGLU feed-forward (giant model) instead of the MLP.
    """

    def __init__(self, dim: int, num_heads: int, qk_norm: bool, swiglu: bool):
        """Build the attention and feed-forward branches."""
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads, qk_norm)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = SwiGLUFFN(dim, 4 * dim) if swiglu else Mlp(dim, 4 * dim)
        self.ls2 = LayerScale(dim)

    def forward(
        self, x: torch.Tensor, rope: RotaryPositionEmbedding2D | None, positions: torch.Tensor, length: int
    ) -> torch.Tensor:
        """[B, N, C] -> [B, N, C]; ``rope``, ``positions`` and ``length`` are passed to the attention."""
        x = x + self.ls1(self.attn(self.norm1(x), rope, positions, length))
        return x + self.ls2(self.mlp(self.norm2(x)))


def select_reference_view(x: torch.Tensor) -> torch.Tensor:
    """Pick the reference view with the reference's ``saddle_balanced`` rule.

    The chosen view is the one whose class token is closest to the middle of
    the views' range in three statistics: mean similarity to the other views,
    norm and variance. The statistics of the views are often nearly tied, so
    the choice is sensitive to rounding.

    Args:
        x: [B, S, N, C] tokens with the class token first.

    Returns:
        [B] indices of the chosen views.
    """
    views = x.shape[1]
    cls_token = x[:, :, 0]
    normalized = cls_token / cls_token.norm(dim=-1, keepdim=True)
    similarity = torch.matmul(normalized, normalized.transpose(1, 2))
    similarity = similarity - torch.eye(views, device=similarity.device).unsqueeze(0)
    balance = (
        _distance_from_mid_range(similarity.sum(dim=-1) / (views - 1))
        + _distance_from_mid_range(cls_token.norm(dim=-1))
        + _distance_from_mid_range(normalized.var(dim=-1))
    )
    return balance.argmin(dim=1)


def _distance_from_mid_range(metric: torch.Tensor) -> torch.Tensor:
    """[B, S] per-view values -> their distance from the middle of each batch item's min-max range."""
    low = metric.min(dim=1, keepdim=True).values
    high = metric.max(dim=1, keepdim=True).values
    return ((metric - low) / (high - low + 1e-8) - 0.5).abs()


def reference_first_order(reference: torch.Tensor, views: int) -> torch.Tensor:
    """The view order that puts each batch item's reference view first and keeps the others in order.

    Args:
        reference: [B] reference view indices.
        views: Number of views S.

    Returns:
        [B, S] gather indices; ``torch.argsort`` of them restores the input order.
    """
    positions = torch.arange(views, device=reference.device).expand(len(reference), -1)
    order = torch.where((positions > 0) & (positions <= reference[:, None]), positions - 1, positions)
    order[:, 0] = reference
    return order


def reorder_views(x: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Gather the views of ``x`` [B, S, ...] in the per-batch ``order`` [B, S]."""
    return x[torch.arange(len(x), device=x.device)[:, None], order]


class DinoVisionTransformer(nn.Module):
    """DINOv2 with Depth Anything 3's multi-view part.

    The first ``alt_start`` blocks see every view on its own. From there on,
    odd blocks attend over the tokens of all views and even blocks over one
    view, with QK-norm and 2D RoPE; the class token is replaced by a learned
    camera token (one for the reference view, one for the others).

    Args:
        config: The model to build.
    """

    def __init__(self, config: DepthAnything3Config):
        """Build the embeddings, the blocks and the output norm."""
        super().__init__()
        dim = config.embed_dim
        self.embed_dim = dim
        self.alt_start = config.alt_start
        self.out_layers = config.out_layers
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.camera_token = nn.Parameter(torch.zeros(1, 2, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, (IMAGE_SIZE // PATCH_SIZE) ** 2 + 1, dim))
        self.rope = RotaryPositionEmbedding2D()
        self.blocks = nn.ModuleList(
            Block(dim, config.num_heads, qk_norm=index >= config.alt_start, swiglu=config.swiglu)
            for index in range(config.depth)
        )
        self.norm = nn.LayerNorm(dim)

    def interpolate_pos_encoding(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """The position embedding resampled bicubically to the patch grid of a ``height`` x ``width`` image.

        Like the reference, the resampling scale is taken from a target grid
        enlarged by 0.1 patches, DINOv2's guard against a floating-point miss
        of the output size.

        Args:
            x: [B, 1 + N, C] tokens; only their count, width and dtype are used.
            height: Image height in pixels.
            width: Image width in pixels.

        Returns:
            [1, 1 + N, C] embeddings of the class token and the N patches.
        """
        num_patches = x.shape[1] - 1
        trained = self.pos_embed.shape[1] - 1
        if num_patches == trained and height == width:
            return self.pos_embed
        pos_embed = self.pos_embed.float()
        class_pos, patch_pos = pos_embed[:, 0], pos_embed[:, 1:]
        side = int(math.sqrt(trained))
        rows, cols = height // PATCH_SIZE + 0.1, width // PATCH_SIZE + 0.1
        patch_pos = F.interpolate(
            patch_pos.reshape(1, side, side, -1).permute(0, 3, 1, 2),
            scale_factor=(rows / side, cols / side),
            mode="bicubic",
            antialias=False,
        )
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, x.shape[-1])
        return torch.cat((class_pos.unsqueeze(0), patch_pos), dim=1).to(x.dtype)

    @staticmethod
    def rope_positions(rows: int, cols: int, views: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """RoPE positions of one view's tokens and of all views' tokens.

        The class or camera token sits at (0, 0). Inside a view, patches carry
        their 1-based (row, column). Across views every patch carries the same
        position (1, 1): there RoPE only tells patches from camera tokens, and
        spatial layout is encoded by the per-view blocks alone.

        Returns:
            ``(view_positions [1, 1 + rows * cols, 2], joint_positions [1, views * (1 + rows * cols), 2])``.
        """
        grid = torch.cartesian_prod(torch.arange(rows, device=device), torch.arange(cols, device=device)) + 1
        view_positions = torch.cat((grid.new_zeros(1, 2), grid))[None]
        joint_positions = torch.cat((grid.new_zeros(1, 2), torch.ones_like(grid))).repeat(views, 1)[None]
        return view_positions, joint_positions

    def forward(self, x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Encode the views jointly.

        From ``REFERENCE_SELECTION_MIN_VIEWS`` views on, the views are
        reordered before block ``alt_start - 1`` so that the selected
        reference view comes first, and every output is put back in the input
        order. At block ``alt_start`` the class tokens are overwritten in place
        with the camera tokens, the reference view's token for view 0.

        Args:
            x: [B, S, 3, H, W] normalized views, H and W multiples of 14.

        Returns:
            For each of the four output layers ``(patch tokens [B, S, N, 2C],
            camera token [B, S, 2C])``. Each concatenates the last per-view
            block's tokens with the current block's; only the second half of
            the patch tokens is normalized.
        """
        batch, views, _, height, width = x.shape
        rows, cols = height // PATCH_SIZE, width // PATCH_SIZE
        tokens = self.patch_embed(x.flatten(0, 1))
        tokens = torch.cat((self.cls_token.expand(tokens.shape[0], -1, -1), tokens), dim=1)
        tokens = tokens + self.interpolate_pos_encoding(tokens, height, width)
        num_tokens = tokens.shape[1]
        x = tokens.unflatten(0, (batch, views))
        view_positions, joint_positions = self.rope_positions(rows, cols, views, x.device)

        order: torch.Tensor | None = None
        view_x = x
        outputs = []
        for index, block in enumerate(self.blocks):
            rope = self.rope if index >= self.alt_start else None
            if index == self.alt_start - 1 and views >= REFERENCE_SELECTION_MIN_VIEWS:
                order = reference_first_order(select_reference_view(x), views)
                x, view_x = reorder_views(x, order), reorder_views(view_x, order)
            if index == self.alt_start:
                x[:, :, 0] = self.camera_token[:, 1:]
                x[:, 0, 0] = self.camera_token[:, 0]
            if index >= self.alt_start and index % 2 == 1:
                x = block(x.flatten(1, 2), rope, joint_positions, 2).unflatten(1, (views, num_tokens))
            else:
                x = block(x.flatten(0, 1), rope, view_positions, max(rows, cols) + 1).unflatten(0, (batch, views))
                view_x = x
            if index in self.out_layers:
                out = torch.cat((view_x, x), dim=-1)
                if order is not None:
                    out = reorder_views(out, torch.argsort(order, dim=1))
                outputs.append(out)
        dim = self.embed_dim
        return [
            (torch.cat((out[..., 1:, :dim], self.norm(out[..., 1:, dim:])), dim=-1), out[:, :, 0]) for out in outputs
        ]


def _sincos_embedding(position: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding [position.numel(), dim] of scalar positions, with periods from 1 to 100."""
    omega = torch.arange(dim // 2, dtype=torch.float32, device=position.device)
    omega /= dim / 2.0
    angles = torch.einsum("m,d->md", position.reshape(-1), 1.0 / 100**omega)
    return torch.cat((torch.sin(angles), torch.cos(angles)), dim=1).float()


def uv_position_embedding(
    channels: int, height: int, width: int, aspect_ratio: float, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """The sinusoidal embedding of normalized image coordinates that the reference adds to DPT features.

    Coordinates span the image symmetrically around its center, scaled so the
    image diagonal has length 2; half of the channels encode x, half y.

    Args:
        channels: Embedding width, divisible by 4.
        height: Feature map height.
        width: Feature map width.
        aspect_ratio: Width over height of the network input.
        dtype: Dtype of the coordinate grid.
        device: Device of the result.

    Returns:
        [channels, height, width] embedding.
    """
    diagonal = (aspect_ratio**2 + 1.0) ** 0.5
    span_x, span_y = aspect_ratio / diagonal, 1.0 / diagonal
    xs = torch.linspace(
        -span_x * (width - 1) / width, span_x * (width - 1) / width, steps=width, dtype=dtype, device=device
    )
    ys = torch.linspace(
        -span_y * (height - 1) / height, span_y * (height - 1) / height, steps=height, dtype=dtype, device=device
    )
    uu, vv = torch.meshgrid(xs, ys, indexing="xy")
    embedding = torch.cat((_sincos_embedding(uu, channels // 2), _sincos_embedding(vv, channels // 2)), dim=-1)
    return embedding.view(height, width, channels).permute(2, 0, 1)


class ResidualConvUnit(nn.Module):
    """Two 3x3 convolutions with pre-activation and a skip connection.

    Args:
        width: Channel count.
    """

    def __init__(self, width: int):
        """Build the two convolutions."""
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(width, width, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, C, H, W] -> [B, C, H, W]."""
        return self.conv2(F.relu(self.conv1(F.relu(x)))) + x


class FeatureFusionBlock(nn.Module):
    """One DPT fusion step: merge a skip level, refine, upsample and project.

    Args:
        width: Channel count.
        has_residual: Build the unit that merges a skip level. The coarsest
            fusion has none, and the checkpoints hold no weights for it.
    """

    def __init__(self, width: int, has_residual: bool = True):
        """Build the residual units and the output projection."""
        super().__init__()
        self.out_conv = nn.Conv2d(width, width, kernel_size=1)
        if has_residual:
            self.resConfUnit1 = ResidualConvUnit(width)
        self.resConfUnit2 = ResidualConvUnit(width)

    def forward(
        self, x: torch.Tensor, skip: torch.Tensor | None = None, size: tuple[int, int] | None = None
    ) -> torch.Tensor:
        """Fuse and upsample.

        Args:
            x: [B, C, h, w] features from the coarser level.
            skip: [B, C, h, w] features of this level; requires ``has_residual``.
            size: Output size; twice the input size when omitted.

        Returns:
            [B, C, *size] fused features.
        """
        if skip is not None:
            x = x + self.resConfUnit1(skip)
        x = self.resConfUnit2(x)
        size = size or (x.shape[-2] * 2, x.shape[-1] * 2)
        return self.out_conv(F.interpolate(x, size=size, mode="bilinear", align_corners=True))


class DualDPT(nn.Module):
    """The main (depth) branch of the reference ``DualDPT`` head; its auxiliary ray branch is not built.

    Args:
        config: The model to build.
    """

    def __init__(self, config: DepthAnything3Config):
        """Build the token projections, the fusion pyramid and the output convolutions."""
        super().__init__()
        dim_in, out_channels, width = 2 * config.embed_dim, config.out_channels, config.features
        self.norm = nn.LayerNorm(dim_in)
        self.projects = nn.ModuleList(nn.Conv2d(dim_in, channels, kernel_size=1) for channels in out_channels)
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4),
                nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2),
                nn.Identity(),
                nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
            ]
        )
        self.scratch = nn.Module()
        for index, channels in enumerate(out_channels, 1):
            setattr(self.scratch, f"layer{index}_rn", nn.Conv2d(channels, width, kernel_size=3, padding=1, bias=False))
        for index in range(1, 5):
            setattr(self.scratch, f"refinenet{index}", FeatureFusionBlock(width, has_residual=index < 4))
        self.scratch.output_conv1 = nn.Conv2d(width, width // 2, kernel_size=3, padding=1)
        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(width // 2, 32, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(32, 2, kernel_size=1),
        )

    def _add_position(self, x: torch.Tensor, aspect_ratio: float) -> torch.Tensor:
        """Add the coordinate embedding, scaled by 0.1, to features ``x`` [B, C, h, w]."""
        channels, height, width = x.shape[1:]
        return x + uv_position_embedding(channels, height, width, aspect_ratio, x.dtype, x.device) * 0.1

    def _decode(self, features: list[torch.Tensor], height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode one chunk of views.

        Args:
            features: Four [V, N, 2C] token maps, one per output layer.
            height: Network input height.
            width: Network input width.

        Returns:
            ``(depth, confidence)``, both [V, height, width]: the exponential
            of the first output channel, and one plus the exponential of the
            second.
        """
        rows, cols = height // PATCH_SIZE, width // PATCH_SIZE
        aspect_ratio = width / height
        levels = []
        for index, tokens in enumerate(features):
            x = self.norm(tokens).permute(0, 2, 1).reshape(tokens.shape[0], tokens.shape[-1], rows, cols)
            x = self._add_position(self.projects[index](x), aspect_ratio)
            levels.append(self.resize_layers[index](x))

        scratch = self.scratch
        layer_1, layer_2, layer_3, layer_4 = (
            getattr(scratch, f"layer{index}_rn")(level) for index, level in enumerate(levels, 1)
        )
        path = scratch.refinenet4(layer_4, size=layer_3.shape[2:])
        path = scratch.refinenet3(path, layer_3, size=layer_2.shape[2:])
        path = scratch.refinenet2(path, layer_2, size=layer_1.shape[2:])
        path = scratch.output_conv1(scratch.refinenet1(path, layer_1))
        path = F.interpolate(path, (rows * PATCH_SIZE, cols * PATCH_SIZE), mode="bilinear", align_corners=True)
        logits = scratch.output_conv2(self._add_position(path, aspect_ratio))
        return torch.exp(logits[:, 0]), torch.exp(logits[:, 1]) + 1

    def forward(self, features: list[torch.Tensor], height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode depth and confidence for every view.

        The head has no cross-view mixing, so like the reference it decodes
        ``HEAD_CHUNK_SIZE`` views at a time, and all at once when there are no
        more than that. Inputs above ``HEAD_CHUNK_PIXELS`` per chunk are
        decoded fewer views at a time. The reference does not do this, so
        above its default resolution depth and confidence differ from it at
        the level of TF32 convolution rounding (the recipe has the numbers).

        Args:
            features: Four [B, S, N, 2C] token maps, one per output layer.
            height: Network input height, a multiple of 14.
            width: Network input width, a multiple of 14.

        Returns:
            ``(depth, confidence)``, both [B, S, height, width].
        """
        batch, views = features[0].shape[:2]
        features = [tokens.flatten(0, 1) for tokens in features]
        step = min(HEAD_CHUNK_SIZE, max(1, HEAD_CHUNK_PIXELS // (height * width)))
        if step >= views:
            step = batch * views
        depth, confidence = [], []
        for start in range(0, batch * views, step):
            chunk = self._decode([tokens[start : start + step] for tokens in features], height, width)
            depth.append(chunk[0])
            confidence.append(chunk[1])
        return torch.cat(depth).unflatten(0, (batch, views)), torch.cat(confidence).unflatten(0, (batch, views))


class CameraDec(nn.Module):
    """Decodes a camera token into a pose encoding.

    Args:
        dim: Width of the camera token (twice the encoder's token width).
    """

    def __init__(self, dim: int):
        """Build the shared trunk and the translation, rotation and field-of-view heads."""
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU())
        self.fc_t = nn.Linear(dim, 3)
        self.fc_qvec = nn.Linear(dim, 4)
        self.fc_fov = nn.Sequential(nn.Linear(dim, 2), nn.ReLU())

    def forward(self, camera_token: torch.Tensor) -> torch.Tensor:
        """[B, S, dim] camera tokens -> [B, S, 9] pose encodings.

        An encoding holds the camera-to-world translation (3), an unnormalized
        scalar-last quaternion (4) and the vertical and horizontal field of
        view in radians (2, non-negative).
        """
        features = self.backbone(camera_token.flatten(0, 1)).float()
        pose = torch.cat((self.fc_t(features), self.fc_qvec(features), self.fc_fov(features)), dim=-1)
        return pose.unflatten(0, camera_token.shape[:2])


def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """Rotation matrices [..., 3, 3] of scalar-last (xyzw) quaternions [..., 4] of any non-zero norm."""
    i, j, k, r = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    matrix = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return matrix.reshape(quaternions.shape[:-1] + (3, 3))


def pose_encoding_to_cameras(pose: torch.Tensor, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn pose encodings into camera matrices.

    The encoding holds the camera-to-world pose; its inverse is returned,
    computed from the assembled ``[R | t]`` matrix as the reference does, which
    keeps the result bit-identical to it. The focal lengths follow from the
    two fields of view, each on its own, and the principal point is the image
    center.

    Args:
        pose: [B, S, 9] pose encodings from ``CameraDec``.
        height: Image height in pixels.
        width: Image width in pixels.

    Returns:
        ``(extrinsics [B, S, 3, 4], intrinsics [B, S, 3, 3])``: world-to-camera
        ``[R | t]`` and the pinhole matrix in pixels.
    """
    camera_to_world = torch.cat((quaternion_to_matrix(pose[..., 3:7]), pose[..., :3, None]), dim=-1)
    rotation = camera_to_world[..., :3, :3].mT
    extrinsics = torch.cat((rotation, -rotation @ camera_to_world[..., :3, 3:]), dim=-1)
    intrinsics = torch.zeros(pose.shape[:2] + (3, 3), device=pose.device)
    intrinsics[..., 0, 0] = (width / 2.0) / torch.clamp(torch.tan(pose[..., 8] / 2.0), 1e-6)
    intrinsics[..., 1, 1] = (height / 2.0) / torch.clamp(torch.tan(pose[..., 7] / 2.0), 1e-6)
    intrinsics[..., 0, 2] = width / 2
    intrinsics[..., 1, 2] = height / 2
    intrinsics[..., 2, 2] = 1.0
    return extrinsics, intrinsics


class Backbone(nn.Module):
    """Holds the encoder under the checkpoint's ``backbone.pretrained`` name.

    Args:
        config: The model to build.
    """

    def __init__(self, config: DepthAnything3Config):
        """Build the encoder."""
        super().__init__()
        self.pretrained = DinoVisionTransformer(config)

    def forward(self, x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """See ``DinoVisionTransformer.forward``."""
        return self.pretrained(x)


class DepthAnything3Net(nn.Module):
    """The any-view network: encoder, depth head and camera decoder.

    Args:
        config: The model to build.
    """

    def __init__(self, config: DepthAnything3Config):
        """Build the three parts under their checkpoint names."""
        super().__init__()
        self.backbone = Backbone(config)
        self.head = DualDPT(config)
        self.cam_dec = CameraDec(2 * config.embed_dim)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Estimate depth, confidence and cameras for a set of views.

        The encoder runs under the caller's autocast; both heads run in FP32
        with autocast disabled, as in the reference.

        Args:
            x: [B, S, 3, H, W] normalized views, H and W multiples of 14.

        Returns:
            ``depth`` and ``conf`` [B, S, H, W]; ``extrinsics`` [B, S, 3, 4],
            world-to-camera in the frame of the reference view the encoder
            picked; ``intrinsics`` [B, S, 3, 3] in pixels of the input.
        """
        height, width = x.shape[-2:]
        features = self.backbone(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            depth, confidence = self.head([tokens.float() for tokens, _ in features], height, width)
            pose = self.cam_dec(features[-1][1].float())
            extrinsics, intrinsics = pose_encoding_to_cameras(pose, height, width)
        return {"depth": depth, "conf": confidence, "extrinsics": extrinsics, "intrinsics": intrinsics}
