# SPDX-License-Identifier: LicenseRef-SAM-License
# SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
"""SAM 3D Body, body-only inference: one 3D human body per person crop.

``Sam3DBody`` is the reference's ``inference_type="body"`` path restructured as
one re-entrant ``forward``: the crops, their geometry and the camera intrinsics
go in as tensors and nothing is stored on the module between calls.
``Sam3DBodyConfig`` holds the network sizes of a checkpoint. Module and
parameter names follow the released checkpoint so its tensors load by name; the
image encoder is Transformers' DINOv3 (see ``..backbone``). The hand decoder,
its heads and the body decoder's hand-box outputs are not built.

The MHR body rig is passed to ``forward`` as a ``BodyRig`` callable (see
``..mhr_rig``): the decoder evaluates it after every layer to turn the pose
token into keypoints that steer the next layer. A rig maps ``shape [B, 45]``,
``model_params [B, 204]`` and ``expression [B, 72]`` to ``vertices [B, V, 3]``
in centimeters and ``skeleton_state [B, 127, 8]`` (joint position in
centimeters, quaternion, scale).

The pose vector the MHR head regresses has ``POSE_DIM`` entries: the global
rotation in 6D, the continuous body pose, shape, scale, two hands and the face
expression. ``PELVIS_KEYPOINTS`` are the left and right hip.

Derived from facebookresearch/sam-3d-body, commit
b5c765a0d89d789985e186d396315e7590887b94:
  sam_3d_body/models/meta_arch/sam3d_body.py
  sam_3d_body/models/meta_arch/base_model.py
  sam_3d_body/models/heads/mhr_head.py
  sam_3d_body/models/heads/camera_head.py
  sam_3d_body/models/decoders/promptable_decoder.py
  sam_3d_body/models/decoders/prompt_encoder.py
  sam_3d_body/models/modules/transformer.py
  sam_3d_body/models/modules/camera_embed.py
  sam_3d_body/models/modules/geometry_utils.py (perspective_projection)
Distributed under the SAM License, NOT under Apache-2.0. See LICENSE and
NOTICE in this directory.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..backbone import backbone_features, build_backbone
from . import mhr_params

BodyRig = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]

NUM_KEYPOINTS = 70
NUM_RIG_JOINTS = 127
NUM_RIG_KEYPOINTS = 308
NUM_SHAPE = 45
NUM_SCALE = 28
NUM_SCALE_RIG = 68
NUM_HAND = 54
NUM_EXPRESSION = 72
NUM_CAMERA = 3
POSE_DIM = 6 + mhr_params.BODY_CONT_DIM + NUM_SHAPE + NUM_SCALE + 2 * NUM_HAND + NUM_EXPRESSION
PELVIS_KEYPOINTS = (9, 10)
CENTIMETERS_PER_METER = 100
_MASK_STRIDE = 16


@dataclass(frozen=True)
class Sam3DBodyConfig:
    """The network sizes of one checkpoint; the defaults are ``facebook/sam-3d-body-dinov3``.

    ``patch_size`` must equal the mask prompt's total stride of 16 (four
    stride-2 convolutions), which ``Sam3DBody`` enforces.
    """

    image_size: int = 512
    image_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    image_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    patch_size: int = 16
    backbone_dim: int = 1280
    backbone_depth: int = 32
    backbone_heads: int = 20
    backbone_mlp_dim: int = 5120
    decoder_dim: int = 1024
    decoder_depth: int = 6
    decoder_heads: int = 8
    decoder_head_dim: int = 64
    decoder_mlp_dim: int = 1024
    num_vertices: int = 18439
    num_faces: int = 36874

    @classmethod
    def from_dict(cls, config: Mapping[str, object]) -> Sam3DBodyConfig:
        """Read the released ``model_config.yaml``.

        Args:
            config: The parsed YAML, with its ``MODEL`` section.

        Returns:
            The sizes of the DINOv3-H+ network with the decoder sizes of the
            config.

        Raises:
            ValueError: The config describes a checkpoint this port does not
                implement: another backbone (the ViT-H release), or a decoder,
                prompt encoder or head variant other than the released
                DINOv3-H+ one.
        """
        model = _section(config, "MODEL")
        backbone = _section(model, "BACKBONE").get("TYPE")
        if backbone != "dinov3_vith16plus":
            raise ValueError(
                f"SAM 3D Body backbone {backbone!r} is not supported; serve the DINOv3-H+ checkpoint "
                "(facebook/sam-3d-body-dinov3)"
            )
        decoder, prompt = _section(model, "DECODER"), _section(model, "PROMPT_ENCODER")
        person = _section(model, "PERSON_HEAD")
        mhr_head, camera_head = _section(model, "MHR_HEAD"), _section(model, "CAMERA_HEAD")
        expected = {
            "decoder type": (decoder.get("TYPE"), "sam"),
            "condition type": (decoder.get("CONDITION_TYPE"), "cliff"),
            "intrinsics center": (decoder.get("USE_INTRIN_CENTER"), True),
            "layer-wise position embedding": (decoder.get("REPEAT_PE"), True),
            "two-way attention": (decoder.get("ENABLE_TWOWAY"), False),
            "FFN type": (decoder.get("FFN_TYPE"), "origin"),
            "keypoint tokens": (decoder.get("DO_KEYPOINT_TOKENS"), True),
            "3D keypoint tokens": (decoder.get("DO_KEYPOINT3D_TOKENS"), True),
            "hand detection tokens": (decoder.get("DO_HAND_DETECT_TOKENS"), True),
            "keypoint token update": (decoder.get("KEYPOINT_TOKEN_UPDATE"), "v2"),
            "mask embedding": (prompt.get("MASK_EMBED_TYPE"), "v2"),
            "mask prompt": (prompt.get("MASK_PROMPT"), "v1"),
            "prompt keypoints": (prompt.get("PROMPT_KEYPOINTS"), "mhr70"),
            "pose type": (person.get("POSE_TYPE"), "mhr"),
            "camera type": (person.get("CAMERA_TYPE"), "perspective"),
            "MHR head MLP": ((mhr_head.get("MLP_DEPTH"), mhr_head.get("MLP_CHANNEL_DIV_FACTOR")), (2, 1)),
            "camera head MLP": ((camera_head.get("MLP_DEPTH"), camera_head.get("MLP_CHANNEL_DIV_FACTOR")), (2, 1)),
        }
        for what, (value, supported) in expected.items():
            if value != supported:
                raise ValueError(f"SAM 3D Body {what} {value!r} is not supported (expected {supported!r})")
        image_size = model.get("IMAGE_SIZE")
        if (
            not isinstance(image_size, (list, tuple))
            or len(image_size) != 2
            or image_size[0] != image_size[1]
            or not isinstance(image_size[0], int)
        ):
            raise ValueError(f"SAM 3D Body needs a square integer IMAGE_SIZE, got {image_size!r}")
        sizes = {
            name: decoder.get(key)
            for name, key in (
                ("decoder_dim", "DIM"),
                ("decoder_depth", "DEPTH"),
                ("decoder_heads", "HEADS"),
                ("decoder_head_dim", "DIM_HEAD"),
                ("decoder_mlp_dim", "MLP_DIM"),
            )
        }
        if not all(isinstance(value, int) for value in sizes.values()):
            raise ValueError(f"SAM 3D Body decoder sizes must be integers, got {sizes!r}")
        return cls(
            image_size=image_size[0],
            image_mean=_triple(model.get("IMAGE_MEAN"), "IMAGE_MEAN"),
            image_std=_triple(model.get("IMAGE_STD"), "IMAGE_STD"),
            **sizes,
        )


def _section(config: Mapping[str, object], key: str) -> Mapping[str, object]:
    """Return the sub-mapping ``config[key]``, or an empty mapping when it is absent or not a mapping."""
    value = config.get(key)
    return value if isinstance(value, Mapping) else {}


def _triple(value: object, key: str) -> tuple[float, float, float]:
    """Read three per-channel numbers of the config.

    Raises:
        ValueError: ``value`` is not a sequence of three numbers.
    """
    if not isinstance(value, (list, tuple)) or len(value) != 3 or not all(isinstance(v, (int, float)) for v in value):
        raise ValueError(f"SAM 3D Body {key} must list three numbers, got {value!r}")
    return float(value[0]), float(value[1]), float(value[2])


class LayerNorm32(nn.LayerNorm):
    """Layer normalization computed in float32 whatever the input precision is."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize ``x`` over its last dimension and return it in its own dtype."""
        return super().forward(x.float()).type(x.dtype)


class LayerNorm2d(nn.Module):
    """Layer normalization over the channel dimension of ``[B, C, H, W]`` features."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        """Create unit weights and zero biases for ``num_channels`` channels."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize every pixel's channel vector of ``x`` ``[B, C, H, W]``; the shape is kept."""
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class FFN(nn.Module):
    """Two fully connected layers with an activation in between."""

    def __init__(self, embed_dims: int, feedforward_channels: int, output_dims: int, act_layer: type[nn.Module]):
        """Build ``embed_dims -> feedforward_channels -> output_dims`` with ``act_layer`` after the first layer."""
        super().__init__()
        self.layers = nn.Sequential(
            nn.Sequential(nn.Linear(embed_dims, feedforward_channels), act_layer()),
            nn.Linear(feedforward_channels, output_dims),
        )

    def forward(self, x: torch.Tensor, identity: torch.Tensor | None = None) -> torch.Tensor:
        """Apply the layers to ``x`` ``[..., embed_dims]``.

        Args:
            x: Input features.
            identity: Residual added to the output; ``None`` for no residual.

        Returns:
            ``[..., output_dims]`` features.
        """
        out = self.layers(x)
        return out if identity is None else identity + out


class Attention(nn.Module):
    """Multi-head attention with separate query, key and value widths."""

    def __init__(self, embed_dims: int, num_heads: int, query_dims: int, key_dims: int, value_dims: int):
        """Project queries, keys and values to ``embed_dims`` and the result back to ``query_dims``."""
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.q_proj = nn.Linear(query_dims, embed_dims)
        self.k_proj = nn.Linear(key_dims, embed_dims)
        self.v_proj = nn.Linear(value_dims, embed_dims)
        self.proj = nn.Linear(embed_dims, query_dims)

    def _separate_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape ``[B, N, embed_dims]`` to ``[B, heads, N, embed_dims / heads]``."""
        batch, tokens, _ = x.shape
        return x.reshape(batch, tokens, self.num_heads, self.embed_dims // self.num_heads).transpose(1, 2)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Attend from ``q`` ``[B, N, query_dims]`` to ``k`` and ``v`` ``[B, M, ...]``.

        Returns:
            ``[B, N, query_dims]`` attended queries.
        """
        batch, tokens, _ = q.shape
        q = self._separate_heads(self.q_proj(q))
        k = self._separate_heads(self.k_proj(k))
        v = self._separate_heads(self.v_proj(v))
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(batch, tokens, self.embed_dims))


class TransformerDecoderLayer(nn.Module):
    """Token self-attention, cross-attention to the image, then an FFN.

    Position embeddings are normalized and re-added in every layer; the first
    layer's self-attention runs without them (``skip_first_pe``).
    """

    def __init__(self, config: Sam3DBodyConfig, skip_first_pe: bool):
        """Build the layer for ``config``'s token and image widths."""
        super().__init__()
        token_dims, context_dims = config.decoder_dim, config.backbone_dim
        attn_dims = config.decoder_heads * config.decoder_head_dim
        self.skip_first_pe = skip_first_pe
        self.ln_pe_1 = LayerNorm32(token_dims, eps=1e-6)
        self.ln_pe_2 = LayerNorm32(context_dims, eps=1e-6)
        self.ln1 = LayerNorm32(token_dims, eps=1e-6)
        self.self_attn = Attention(attn_dims, config.decoder_heads, token_dims, token_dims, token_dims)
        self.ln2_1 = LayerNorm32(token_dims, eps=1e-6)
        self.ln2_2 = LayerNorm32(context_dims, eps=1e-6)
        self.cross_attn = Attention(attn_dims, config.decoder_heads, token_dims, context_dims, context_dims)
        self.ln3 = LayerNorm32(token_dims, eps=1e-6)
        self.ffn = FFN(token_dims, config.decoder_mlp_dim, token_dims, nn.GELU)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor, x_pe: torch.Tensor, context_pe: torch.Tensor
    ) -> torch.Tensor:
        """Update the tokens.

        Args:
            x: ``[B, N, token_dims]`` tokens.
            context: ``[B, M, context_dims]`` image features.
            x_pe: ``[B, N, token_dims]`` token position embeddings.
            context_pe: ``[1, M, context_dims]`` image position embeddings.

        Returns:
            The updated ``[B, N, token_dims]`` tokens.
        """
        x_pe = self.ln_pe_1(x_pe)
        context_pe = self.ln_pe_2(context_pe)

        v = self.ln1(x)
        q = v if self.skip_first_pe else v + x_pe
        x = x + self.self_attn(q=q, k=q, v=v)

        v = self.ln2_2(context)
        x = x + self.cross_attn(q=self.ln2_1(x) + x_pe, k=v + context_pe, v=v)
        return self.ffn(self.ln3(x), identity=x)


class PromptableDecoder(nn.Module):
    """The decoder's layers and final norm; ``Sam3DBody.forward`` drives them."""

    def __init__(self, config: Sam3DBodyConfig):
        """Build ``config.decoder_depth`` layers and the norm applied before every pose readout."""
        super().__init__()
        self.layers = nn.ModuleList(
            TransformerDecoderLayer(config, skip_first_pe=index == 0) for index in range(config.decoder_depth)
        )
        self.norm_final = LayerNorm32(config.decoder_dim, eps=1e-6)


class PositionEmbeddingRandom(nn.Module):
    """Positional encoding using random spatial frequencies."""

    def __init__(self, num_pos_feats: int):
        """Create the ``[2, num_pos_feats]`` frequency matrix (overwritten by the checkpoint)."""
        super().__init__()
        self.register_buffer("positional_encoding_gaussian_matrix", torch.randn((2, num_pos_feats)))

    def _pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        """Encode points of the unit square, ``[..., 2]`` to ``[..., 2 * num_pos_feats]``."""
        coords = 2 * coords - 1
        coords = coords @ self.positional_encoding_gaussian_matrix
        coords = 2 * math.pi * coords
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

    def forward(self, size: tuple[int, int]) -> torch.Tensor:
        """Encode every cell center of an ``(h, w)`` grid; returns ``[2 * num_pos_feats, h, w]``."""
        h, w = size
        grid = torch.ones((h, w), device=self.positional_encoding_gaussian_matrix.device, dtype=torch.float32)
        y_embed = (grid.cumsum(dim=0) - 0.5) / h
        x_embed = (grid.cumsum(dim=1) - 0.5) / w
        return self._pe_encoding(torch.stack([x_embed, y_embed], dim=-1)).permute(2, 0, 1)


class PromptEncoder(nn.Module):
    """Embeds keypoint prompts (sparse) and the optional person mask (dense)."""

    def __init__(self, embed_dim: int, num_body_joints: int):
        """Build the point embeddings and the mask encoder, four stride-2 convolutions deep."""
        super().__init__()
        self.pe_layer = PositionEmbeddingRandom(embed_dim // 2)
        self.point_embeddings = nn.ModuleList(nn.Embedding(1, embed_dim) for _ in range(num_body_joints))
        self.not_a_point_embed = nn.Embedding(1, embed_dim)
        self.invalid_point_embed = nn.Embedding(1, embed_dim)
        chans = 256
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, chans // 64, kernel_size=2, stride=2),
            LayerNorm2d(chans // 64),
            nn.GELU(),
            nn.Conv2d(chans // 64, chans // 16, kernel_size=2, stride=2),
            LayerNorm2d(chans // 16),
            nn.GELU(),
            nn.Conv2d(chans // 16, chans // 4, kernel_size=2, stride=2),
            LayerNorm2d(chans // 4),
            nn.GELU(),
            nn.Conv2d(chans // 4, chans, kernel_size=2, stride=2),
            LayerNorm2d(chans),
            nn.GELU(),
            nn.Conv2d(chans, embed_dim, kernel_size=1),
        )
        self.no_mask_embed = nn.Embedding(1, embed_dim)

    def forward(self, keypoints: torch.Tensor) -> torch.Tensor:
        """Embed keypoint prompts.

        Args:
            keypoints: ``[B, N, 3]`` rows of ``(x, y, label)`` with x and y in
                [0, 1]. Label ``k >= 0`` names keypoint ``k``, -1 an incorrect
                point and -2 a dummy (no prompt).

        Returns:
            ``[B, N, embed_dim]`` prompt embeddings.
        """
        labels = keypoints[:, :, -1]
        embedding = self.pe_layer._pe_encoding(keypoints[:, :, :2].to(torch.float))
        embedding[labels == -2] = 0.0
        embedding[labels == -2] += self.invalid_point_embed.weight
        embedding[labels == -1] = 0.0
        embedding[labels == -1] += self.not_a_point_embed.weight
        for index, point_embedding in enumerate(self.point_embeddings):
            embedding[labels == index] += point_embedding.weight
        return embedding

    def mask_embeddings(self, masks: torch.Tensor, mask_scores: torch.Tensor) -> torch.Tensor:
        """Embed person masks.

        Args:
            masks: ``[B, 1, S, S]`` masks.
            mask_scores: ``[B]`` scores; 0 selects the learned "no mask"
                embedding for that crop.

        Returns:
            ``[B, embed_dim, S / 16, S / 16]`` embeddings to add to the image
            features.
        """
        scores = mask_scores.view(-1, 1, 1, 1)
        no_mask = self.no_mask_embed.weight.reshape(1, -1, 1, 1)
        return torch.where(scores > 0, scores * self.mask_downscaling(masks), no_mask)


class CameraEncoder(nn.Module):
    """Fuses a Fourier encoding of every patch's camera ray into the image features."""

    num_bands = 16
    max_resolution = 64

    def __init__(self, embed_dim: int, patch_size: int):
        """Build the 1x1 fusion convolution for ``embed_dim`` features and 99 ray features."""
        super().__init__()
        self.patch_size = patch_size
        self.conv = nn.Conv2d(embed_dim + 3 * (2 * self.num_bands + 1), embed_dim, kernel_size=1, bias=False)
        self.norm = LayerNorm2d(embed_dim)

    def forward(self, img_embeddings: torch.Tensor, rays: torch.Tensor) -> torch.Tensor:
        """Condition image features on camera rays.

        Args:
            img_embeddings: ``[B, C, h, w]`` patch features.
            rays: ``[B, 2, h * patch, w * patch]`` per-pixel ray directions
                ``(x / z, y / z)``.

        Returns:
            ``[B, C, h, w]`` ray-conditioned features.
        """
        batch, _, height, width = img_embeddings.shape
        scale = 1 / self.patch_size
        rays = F.interpolate(rays, scale_factor=(scale, scale), mode="bilinear", align_corners=False, antialias=True)
        rays = rays.permute(0, 2, 3, 1).contiguous()
        pos = torch.cat([rays, torch.ones_like(rays[..., :1])], dim=-1).reshape(batch, -1, 3)

        freq_bands = torch.linspace(
            1.0, self.max_resolution / 2, steps=self.num_bands, device=pos.device, dtype=pos.dtype
        )
        features = (pos[:, :, :, None] * freq_bands[None, None, None, :]).reshape(batch, pos.shape[1], -1)
        features = torch.cat([pos, torch.sin(math.pi * features), torch.cos(math.pi * features)], dim=-1)
        features = features.reshape(batch, height, width, -1).permute(0, 3, 1, 2).contiguous()
        return self.norm(self.conv(torch.cat([img_embeddings, features], dim=1)))


class MHRHead(nn.Module):
    """Regresses MHR pose, shape and scale from the pose token and evaluates the rig.

    Besides the regression MLP it holds rig constants stored in the checkpoint:
    the scale basis, the hand pose basis, the rig parameter indices of the
    hands, the mesh faces and the matrix that maps rig points to keypoints.
    """

    def __init__(self, config: Sam3DBodyConfig):
        """Build the MLP and placeholders for the rig constants of ``config``'s mesh."""
        super().__init__()
        dim = config.decoder_dim
        self.proj = FFN(dim, dim, POSE_DIM, nn.ReLU)
        self.scale_mean = nn.Parameter(torch.zeros(NUM_SCALE_RIG), requires_grad=False)
        self.scale_comps = nn.Parameter(torch.zeros(NUM_SCALE, NUM_SCALE_RIG), requires_grad=False)
        self.faces = nn.Parameter(torch.zeros(config.num_faces, 3, dtype=torch.long), requires_grad=False)
        self.hand_pose_mean = nn.Parameter(torch.zeros(NUM_HAND), requires_grad=False)
        self.hand_pose_comps = nn.Parameter(torch.eye(NUM_HAND), requires_grad=False)
        self.hand_joint_idxs_left = nn.Parameter(torch.zeros(NUM_HAND // 2, dtype=torch.long), requires_grad=False)
        self.hand_joint_idxs_right = nn.Parameter(torch.zeros(NUM_HAND // 2, dtype=torch.long), requires_grad=False)
        self.keypoint_mapping = nn.Parameter(
            torch.zeros(NUM_RIG_KEYPOINTS, config.num_vertices + NUM_RIG_JOINTS), requires_grad=False
        )

    def _hand_params(self, hand: torch.Tensor) -> torch.Tensor:
        """Map ``[B, 54]`` hand pose coefficients to the ``[B, 27]`` rig parameters of that hand."""
        return mhr_params.hand_cont_to_params(
            self.hand_pose_mean + torch.einsum("da,ab->db", hand, self.hand_pose_comps)
        )

    def forward(self, pose_token: torch.Tensor, init_pose: torch.Tensor, rig: BodyRig) -> dict[str, torch.Tensor]:
        """Regress the body and pose the rig.

        The rig input is assembled as translation (zero), global rotation, body
        pose with the hands dropped in, and scales. The hands are posed from
        the hand coefficients, the jaw is left at rest and the face has no
        expression. The rig works in centimeters with y up and z towards the
        viewer; the outputs are in meters with camera axes (y down, z forward).

        Args:
            pose_token: ``[B, decoder_dim]`` normalized pose token.
            init_pose: ``[B, POSE_DIM]`` learned initial pose the MLP output is
                added to.
            rig: The MHR body rig.

        Returns:
            ``global_rot`` ``[B, 3]``, ``body_pose`` ``[B, 133]``, ``shape``
            ``[B, 45]``, ``scale`` ``[B, 28]``, ``hand`` ``[B, 108]``, and the
            root-relative ``pred_keypoints_3d`` ``[B, 70, 3]`` and
            ``pred_vertices`` ``[B, V, 3]``.
        """
        pred = self.proj(pose_token) + init_pose
        global_rot_6d, pred = pred[:, :6], pred[:, 6:]
        pose_cont, shape, scale, hand, face = torch.split(
            pred, [mhr_params.BODY_CONT_DIM, NUM_SHAPE, NUM_SCALE, 2 * NUM_HAND, NUM_EXPRESSION], dim=1
        )
        global_rot = mhr_params.rotmat_to_euler_zyx(mhr_params.rot6d_to_rotmat(global_rot_6d))
        body_pose = mhr_params.body_cont_to_params(pose_cont)
        body_pose[:, list(mhr_params.BODY_HAND_IDXS)] = 0
        body_pose[:, -3:] = 0
        face = face * 0

        pose_params = torch.cat([torch.zeros_like(global_rot), global_rot, body_pose[:, :130]], dim=1)
        left, right = torch.split(hand, [NUM_HAND, NUM_HAND], dim=1)
        pose_params[:, self.hand_joint_idxs_left] = self._hand_params(left)
        pose_params[:, self.hand_joint_idxs_right] = self._hand_params(right)
        scales = self.scale_mean[None, :] + scale @ self.scale_comps
        model_params = torch.cat([pose_params, scales], dim=1)

        vertices, skeleton_state = rig(shape, model_params, face)
        vertices = vertices / CENTIMETERS_PER_METER
        joint_coords = skeleton_state[:, :, :3] / CENTIMETERS_PER_METER
        points = torch.cat([vertices, joint_coords], dim=1)
        keypoints = (
            (self.keypoint_mapping @ points.permute(1, 0, 2).flatten(1, 2))
            .reshape(-1, points.shape[0], 3)
            .permute(1, 0, 2)
        )
        keypoints = keypoints[:, :NUM_KEYPOINTS]
        vertices[..., [1, 2]] *= -1
        keypoints[..., [1, 2]] *= -1
        return {
            "global_rot": global_rot,
            "body_pose": body_pose,
            "shape": shape,
            "scale": scale,
            "hand": hand,
            "pred_keypoints_3d": keypoints,
            "pred_vertices": vertices,
        }


class PerspectiveHead(nn.Module):
    """Predicts a crop-relative camera and converts it to a translation in the full image's camera."""

    def __init__(self, config: Sam3DBodyConfig):
        """Build the MLP that regresses the three camera values from the pose token."""
        super().__init__()
        self.proj = FFN(config.decoder_dim, config.decoder_dim, NUM_CAMERA, nn.ReLU)

    def forward(self, pose_token: torch.Tensor, init_camera: torch.Tensor) -> torch.Tensor:
        """Regress the crop camera ``[B, 3]`` as ``(-s, tx, -ty)`` from the ``[B, decoder_dim]`` pose token."""
        return self.proj(pose_token) + init_camera

    @staticmethod
    def perspective_projection(
        points_3d: torch.Tensor,
        pred_cam: torch.Tensor,
        bbox_center: torch.Tensor,
        bbox_size: torch.Tensor,
        cam_int: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Place root-relative points in the camera frame and project them.

        Args:
            points_3d: ``[B, N, 3]`` root-relative points in meters.
            pred_cam: ``[B, 3]`` crop camera ``(-s, tx, -ty)`` from ``forward``.
            bbox_center: ``[B, 2]`` crop centers in full-image pixels.
            bbox_size: ``[B]`` crop side lengths in full-image pixels.
            cam_int: ``[B, 3, 3]`` intrinsics of the full image.

        Returns:
            ``pred_keypoints_2d`` ``[B, N, 2]`` in full-image pixels,
            ``pred_cam_t`` ``[B, 3]`` (the root in the camera frame),
            ``focal_length`` ``[B]`` and ``pred_keypoints_2d_depth`` ``[B, N]``.
        """
        s, tx, ty = -pred_cam[:, 0], pred_cam[:, 1], -pred_cam[:, 2]
        bs = bbox_size * s + 1e-8
        focal_length = cam_int[:, 0, 0]
        tz = 2 * focal_length / bs
        cx = 2 * (bbox_center[:, 0] - cam_int[:, 0, 2]) / bs
        cy = 2 * (bbox_center[:, 1] - cam_int[:, 1, 2]) / bs
        pred_cam_t = torch.stack([tx + cx, ty + cy, tz], dim=-1)

        points_cam = points_3d + pred_cam_t.unsqueeze(1)
        projected = points_cam / points_cam[:, :, -1].unsqueeze(-1)
        projected = torch.einsum("bij,bkj->bki", cam_int, projected)
        return {
            "pred_keypoints_2d": projected[:, :, :2],
            "pred_cam_t": pred_cam_t,
            "focal_length": focal_length,
            "pred_keypoints_2d_depth": points_cam[:, :, 2],
        }


class Sam3DBody(nn.Module):
    """Body-only SAM 3D Body.

    ``forward`` takes person crops and keeps no state on the module, so it is
    safe to call concurrently. The token sequence is: pose, previous estimate,
    one dummy keypoint prompt, two hand-box queries, 70 2D keypoint tokens and
    70 3D keypoint tokens. The hand-box outputs are not read in body-only
    inference, but their tokens take part in the decoder's self-attention.
    """

    def __init__(self, config: Sam3DBodyConfig):
        """Build the network.

        The image statistics are created in float32 explicitly, because the
        loader may build the model under a reduced default precision.

        Raises:
            ValueError: ``config.patch_size`` differs from the mask prompt's
                stride of 16.
        """
        super().__init__()
        if config.patch_size != _MASK_STRIDE:
            raise ValueError(f"SAM 3D Body's mask prompt needs a patch size of {_MASK_STRIDE}, got {config.patch_size}")
        self.config = config
        dim, context_dim = config.decoder_dim, config.backbone_dim
        mean = torch.tensor(config.image_mean, dtype=torch.float32).view(-1, 1, 1)
        std = torch.tensor(config.image_std, dtype=torch.float32).view(-1, 1, 1)
        self.register_buffer("image_mean", mean, persistent=False)
        self.register_buffer("image_std", std, persistent=False)

        self.backbone = build_backbone(
            hidden_size=context_dim,
            num_layers=config.backbone_depth,
            num_heads=config.backbone_heads,
            mlp_dim=config.backbone_mlp_dim,
            patch_size=config.patch_size,
            image_size=config.image_size,
        )
        self.head_pose = MHRHead(config)
        self.init_pose = nn.Embedding(1, POSE_DIM)
        self.head_camera = PerspectiveHead(config)
        self.init_camera = nn.Embedding(1, NUM_CAMERA)
        self.init_to_token_mhr = nn.Linear(POSE_DIM + NUM_CAMERA + 3, dim)
        self.prev_to_token_mhr = nn.Linear(POSE_DIM + NUM_CAMERA, dim)

        self.prompt_encoder = PromptEncoder(context_dim, NUM_KEYPOINTS)
        self.prompt_to_token = nn.Linear(context_dim, dim)
        self.decoder = PromptableDecoder(config)
        self.ray_cond_emb = CameraEncoder(context_dim, config.patch_size)

        self.keypoint_embedding = nn.Embedding(NUM_KEYPOINTS, dim)
        self.hand_box_embedding = nn.Embedding(2, dim)
        self.keypoint_posemb_linear = FFN(2, dim, dim, nn.ReLU)
        self.keypoint_feat_linear = nn.Linear(context_dim, dim)
        self.keypoint3d_embedding = nn.Embedding(NUM_KEYPOINTS, dim)
        self.keypoint3d_posemb_linear = FFN(3, dim, dim, nn.ReLU)

    @staticmethod
    def ray_condition(size: int, affine: torch.Tensor, cam_int: torch.Tensor) -> torch.Tensor:
        """Compute the camera ray through every crop pixel.

        Args:
            size: Side of the crop in pixels.
            affine: ``[B, 2, 3]`` full-image to crop pixel transforms (scale
                and shift, no rotation).
            cam_int: ``[B, 3, 3]`` intrinsics of the full image.

        Returns:
            ``[B, 2, size, size]`` ray directions ``(x / z, y / z)``.
        """
        grid = torch.arange(size, device=affine.device)
        pixels = torch.stack(torch.meshgrid(grid, grid, indexing="xy"), dim=2)[None]
        pixels = pixels / affine[:, None, None, [0, 1], [0, 1]]
        pixels = pixels - affine[:, None, None, [0, 1], [2, 2]] / affine[:, None, None, [0, 1], [0, 1]]
        pixels = pixels - cam_int[:, None, None, [0, 1], [2, 2]]
        pixels = pixels / cam_int[:, None, None, [0, 1], [0, 1]]
        return pixels.permute(0, 3, 1, 2)

    def _full_to_crop(self, keypoints_2d: torch.Tensor, affine: torch.Tensor) -> torch.Tensor:
        """Map ``[B, N, 2]`` full-image pixel coordinates to crop coordinates normalized to [-0.5, 0.5]."""
        homogeneous = torch.cat([keypoints_2d, torch.ones_like(keypoints_2d[:, :, [-1]])], dim=-1)
        return (homogeneous @ affine.mT)[..., :2] / self.config.image_size - 0.5

    def _update_keypoint_tokens(
        self,
        tokens: torch.Tensor,
        token_pe: torch.Tensor,
        image_embeddings: torch.Tensor,
        pose_output: dict[str, torch.Tensor],
        start_2d: int,
        start_3d: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Steer the keypoint tokens with the current estimate.

        Each 2D keypoint token gets the embedding of its projected position and
        the image feature sampled there, unless the keypoint falls outside the
        crop or behind the camera. Each 3D keypoint token gets the embedding of
        its pelvis-relative position.

        Args:
            tokens: ``[B, N, dim]`` decoder tokens, updated in place.
            token_pe: ``[B, N, dim]`` token position embeddings, updated in
                place.
            image_embeddings: ``[B, C, h, w]`` ray-conditioned image features.
            pose_output: The estimate read from the tokens.
            start_2d: Index of the first 2D keypoint token.
            start_3d: Index of the first 3D keypoint token.

        Returns:
            ``(tokens, token_pe)``.
        """
        cropped = pose_output["pred_keypoints_2d_cropped"]
        cropped_01 = cropped + 0.5
        invalid = (
            (cropped_01[:, :, 0] < 0)
            | (cropped_01[:, :, 0] > 1)
            | (cropped_01[:, :, 1] < 0)
            | (cropped_01[:, :, 1] > 1)
            | (pose_output["pred_keypoints_2d_depth"] < 1e-5)
        )
        token_pe[:, start_2d : start_2d + NUM_KEYPOINTS] = self.keypoint_posemb_linear(cropped) * ~invalid[:, :, None]
        features = (
            F.grid_sample(
                image_embeddings,
                (cropped * 2)[:, :, None, :],
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            .squeeze(3)
            .permute(0, 2, 1)
        )
        tokens[:, start_2d : start_2d + NUM_KEYPOINTS] += self.keypoint_feat_linear(features * ~invalid[:, :, None])

        keypoints_3d = pose_output["pred_keypoints_3d"]
        pelvis = (keypoints_3d[:, [PELVIS_KEYPOINTS[0]]] + keypoints_3d[:, [PELVIS_KEYPOINTS[1]]]) / 2
        token_pe[:, start_3d : start_3d + NUM_KEYPOINTS] = self.keypoint3d_posemb_linear(keypoints_3d - pelvis)
        return tokens, token_pe

    def _read_pose(
        self,
        normed_tokens: torch.Tensor,
        bbox_center: torch.Tensor,
        bbox_scale: torch.Tensor,
        affine: torch.Tensor,
        cam_int: torch.Tensor,
        rig: BodyRig,
    ) -> dict[str, torch.Tensor]:
        """Read the body, its camera and its projection off the normalized tokens.

        Args:
            normed_tokens: ``[B, N, dim]`` tokens after the decoder's final norm.
            bbox_center: ``[B, 2]`` crop centers in full-image pixels.
            bbox_scale: ``[B]`` crop side lengths in full-image pixels.
            affine: ``[B, 2, 3]`` full-image to crop pixel transforms.
            cam_int: ``[B, 3, 3]`` intrinsics of the full image.
            rig: The MHR body rig.

        Returns:
            The outputs of ``MHRHead.forward`` and
            ``PerspectiveHead.perspective_projection``, plus ``pred_cam`` and
            ``pred_keypoints_2d_cropped`` ``[B, 70, 2]`` in [-0.5, 0.5].
        """
        batch = normed_tokens.shape[0]
        pose_token = normed_tokens[:, 0]
        pose_output = self.head_pose(pose_token, self.init_pose.weight.expand(batch, -1), rig)
        pose_output["pred_cam"] = self.head_camera(pose_token, self.init_camera.weight.expand(batch, -1))
        pose_output.update(
            self.head_camera.perspective_projection(
                pose_output["pred_keypoints_3d"], pose_output["pred_cam"], bbox_center, bbox_scale, cam_int
            )
        )
        pose_output["pred_keypoints_2d_cropped"] = self._full_to_crop(pose_output["pred_keypoints_2d"], affine)
        return pose_output

    def forward(
        self,
        images: torch.Tensor,
        masks: torch.Tensor,
        mask_scores: torch.Tensor,
        bbox_center: torch.Tensor,
        bbox_scale: torch.Tensor,
        affine: torch.Tensor,
        cam_int: torch.Tensor,
        rig: BodyRig,
    ) -> dict[str, torch.Tensor]:
        """Reconstruct one body per crop.

        The decoder is conditioned on where the crop sits relative to the
        principal point and on its size, both over the focal length (the CLIFF
        condition). After every layer but the last, the pose is read out and
        the keypoint tokens are steered with it.

        Args:
            images: ``[B, 3, S, S]`` RGB crops in [0, 1].
            masks: ``[B, 1, S, S]`` person masks warped like the crops (zeros
                when absent).
            mask_scores: ``[B]``, 1 where a mask is given and 0 where not.
            bbox_center: ``[B, 2]`` crop centers in full-image pixels.
            bbox_scale: ``[B]`` crop side lengths in full-image pixels.
            affine: ``[B, 2, 3]`` full-image to crop pixel transforms.
            cam_int: ``[B, 3, 3]`` intrinsics of the full image.
            rig: The MHR body rig.

        Returns:
            The last decoder layer's estimate: root-relative
            ``pred_keypoints_3d`` ``[B, 70, 3]`` and ``pred_vertices`` in
            meters with camera axes, ``pred_cam_t`` ``[B, 3]``, full-image
            ``pred_keypoints_2d`` ``[B, 70, 2]``, ``focal_length`` ``[B]`` and
            the rig parameters ``global_rot``, ``body_pose``, ``hand``,
            ``shape`` and ``scale``.
        """
        batch = images.shape[0]
        x = (images - self.image_mean) / self.image_std
        ray_cond = self.ray_condition(self.config.image_size, affine, cam_int).to(x.dtype)

        backbone_dtype = self.backbone.embeddings.patch_embeddings.weight.dtype
        image_embeddings = backbone_features(self.backbone, x.to(backbone_dtype)).to(x.dtype)
        image_embeddings = image_embeddings + self.prompt_encoder.mask_embeddings(masks, mask_scores)

        focal_length = cam_int[:, 0, 0]
        condition = torch.stack(
            [
                (bbox_center[:, 0] - cam_int[:, 0, 2]) / focal_length,
                (bbox_center[:, 1] - cam_int[:, 1, 2]) / focal_length,
                bbox_scale / focal_length,
            ],
            dim=-1,
        )

        init_pose = self.init_pose.weight.expand(batch, -1)
        init_camera = self.init_camera.weight.expand(batch, -1)
        init_estimate = torch.cat([init_pose, init_camera], dim=-1).unsqueeze(1)
        prompt = images.new_zeros((batch, 1, 3))
        prompt[:, :, -1] = -2
        prev_embeddings = self.prev_to_token_mhr(init_estimate)
        prompt_embeddings = self.prompt_to_token(self.prompt_encoder(prompt))
        tokens = torch.cat(
            [
                self.init_to_token_mhr(torch.cat([condition.view(batch, 1, -1), init_estimate], dim=-1)),
                prev_embeddings,
                prompt_embeddings,
                self.hand_box_embedding.weight[None].repeat(batch, 1, 1),
            ],
            dim=1,
        )
        start_2d = tokens.shape[1]
        start_3d = start_2d + NUM_KEYPOINTS
        tokens = torch.cat(
            [
                tokens,
                self.keypoint_embedding.weight[None].repeat(batch, 1, 1),
                self.keypoint3d_embedding.weight[None].repeat(batch, 1, 1),
            ],
            dim=1,
        )
        token_pe = torch.zeros_like(tokens)
        token_pe[:, [1]] = prev_embeddings
        token_pe[:, 2:3] = prompt_embeddings

        image_pe = self.prompt_encoder.pe_layer(image_embeddings.shape[-2:]).unsqueeze(0)
        image_pe = image_pe.flatten(2).permute(0, 2, 1)
        image_embeddings = self.ray_cond_emb(image_embeddings, ray_cond)
        context = image_embeddings.flatten(2).permute(0, 2, 1)

        last = len(self.decoder.layers) - 1
        for index, layer in enumerate(self.decoder.layers):
            tokens = layer(tokens, context, token_pe, image_pe)
            if index < last:
                pose_output = self._read_pose(
                    self.decoder.norm_final(tokens), bbox_center, bbox_scale, affine, cam_int, rig
                )
                tokens, token_pe = self._update_keypoint_tokens(
                    tokens, token_pe, image_embeddings, pose_output, start_2d, start_3d
                )
        return self._read_pose(self.decoder.norm_final(tokens), bbox_center, bbox_scale, affine, cam_int, rig)
