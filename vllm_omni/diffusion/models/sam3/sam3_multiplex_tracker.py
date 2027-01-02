# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import regex as re
import torch
import torch.nn.functional as F
from torch import nn

from vllm_omni.diffusion.models.sam3.sam3_layernorm_kernel import can_use_layernorm2d_kernel, layernorm2d
from vllm_omni.diffusion.models.sam3.sam3_tracker import (
    NO_OBJ_SCORE,
    Sam3Tracker,
    Sam3TrackerConfig,
    Sam3TrackerVisionRotaryEmbedding,
    apply_rotary_pos_emb_2d,
    get_1d_sine_pe,
)


@dataclass
class Sam3MultiplexTrackerConfig(Sam3TrackerConfig):
    multiplex_count: int = 16
    num_maskmem: int = 7
    max_cond_frame_num: int = 4
    max_object_pointers_in_encoder: int = 16
    memory_attention_num_attention_heads: int = 8
    memory_attention_feed_forward_hidden_act: str = "gelu"
    memory_encoder_output_channels: int = 256
    mask_downsampler_interpolation_size: int = 1152
    mask_downsampler_starting_channels: int = 4
    mask_downsampler_input_channel_multiplier: int = 2
    sigmoid_scale_for_mem_enc: float = 2.0
    sigmoid_bias_for_mem_enc: float = -1.0
    condition_as_mask_input_fg: float = 1.0
    condition_as_mask_input_bg: float = 0.0
    object_score_logit_threshold: float = 0.0
    dynamic_multimask_stability_delta: float = 0.05
    dynamic_multimask_stability_thresh: float = 0.98


PADDING_SLOT = -1
REMOVED_SLOT = -1116


class MultiplexState:
    def __init__(self, assignments: list[list[int]], device: torch.device | str = "cpu", dtype=torch.float32):
        if not assignments:
            raise ValueError("MultiplexState needs at least one bucket")
        self.device, self.dtype = torch.device(device), dtype
        self._set_assignments(assignments)

    def _set_assignments(self, assignments: list[list[int]]) -> None:
        self.assignments = [list(bucket) for bucket in assignments]
        self.num_buckets = len(self.assignments)
        self.multiplex_count = len(self.assignments[0]) if self.assignments else 0
        if any(len(bucket) != self.multiplex_count for bucket in self.assignments):
            raise ValueError("All buckets need the same number of slots")
        slots, objects = [], []
        for b, bucket in enumerate(self.assignments):
            for s, obj in enumerate(bucket):
                if obj >= 0:
                    slots.append(b * self.multiplex_count + s)
                    objects.append(obj)
        if sorted(objects) != list(range(len(objects))):
            raise ValueError("Object indices must be unique and contiguous from 0")
        self.num_objects = len(objects)
        slot_of_object = torch.empty(self.num_objects, dtype=torch.long)
        slot_of_object[torch.tensor(objects, dtype=torch.long)] = torch.tensor(slots, dtype=torch.long)
        self.slot_of_object = slot_of_object.to(self.device)

    @property
    def num_free_slots(self) -> int:
        return sum(slot == PADDING_SLOT for bucket in self.assignments for slot in bucket)

    def add_objects(self, count: int, prefer_new_buckets: bool = False) -> list[int]:
        first = self.num_objects
        pending = list(range(first, first + count))
        assignments = [list(bucket) for bucket in self.assignments]
        if not prefer_new_buckets:
            for bucket in assignments:
                for slot, value in enumerate(bucket):
                    if value == PADDING_SLOT and pending:
                        bucket[slot] = pending.pop(0)
        while pending:
            bucket = [PADDING_SLOT] * self.multiplex_count
            for slot in range(min(self.multiplex_count, len(pending))):
                bucket[slot] = pending.pop(0)
            assignments.append(bucket)
        self._set_assignments(assignments)
        return list(range(first, first + count))

    def remove_objects(self, object_indices: list[int]) -> list[int]:
        missing = set(object_indices) - {obj for bucket in self.assignments for obj in bucket}
        if missing:
            raise ValueError(f"Objects {sorted(missing)} are not in the state")
        removed = set(object_indices)
        assignments = [[REMOVED_SLOT if obj in removed else obj for obj in bucket] for bucket in self.assignments]
        kept = [i for i, bucket in enumerate(assignments) if any(obj >= 0 for obj in bucket)]
        survivors = sorted(obj for bucket in assignments for obj in bucket if obj >= 0)
        renumber = {old: new for new, old in enumerate(survivors)}
        assignments = [[renumber.get(obj, obj) if obj >= 0 else obj for obj in assignments[i]] for i in kept]
        if not assignments:
            self.assignments, self.num_buckets, self.num_objects = [], 0, 0
            self.slot_of_object = torch.empty(0, dtype=torch.long, device=self.device)
            return kept
        self._set_assignments(assignments)
        return kept

    def mux(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] != self.num_objects:
            raise ValueError(f"expected {self.num_objects} objects, got {x.shape[0]}")
        out = x.new_zeros((self.num_buckets * self.multiplex_count, *x.shape[1:]))
        out[self.slot_of_object] = x
        return out.view(self.num_buckets, self.multiplex_count, *x.shape[1:])

    def demux(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[:2] != (self.num_buckets, self.multiplex_count):
            raise ValueError(f"expected [{self.num_buckets}, {self.multiplex_count}, ...], got {tuple(x.shape)}")
        return x.reshape(self.num_buckets * self.multiplex_count, *x.shape[2:])[self.slot_of_object]

    def valid_mask(self) -> torch.Tensor:
        mask = torch.zeros(self.num_buckets * self.multiplex_count, dtype=torch.bool, device=self.device)
        mask[self.slot_of_object] = True
        return mask.view(self.num_buckets, self.multiplex_count)


class Sam3MultiplexLayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x_nchw: torch.Tensor) -> torch.Tensor:
        if can_use_layernorm2d_kernel(x_nchw):
            return layernorm2d(x_nchw, self.weight, self.bias, self.eps)
        mean = x_nchw.mean(1, keepdim=True)
        var = (x_nchw - mean).pow(2).mean(1, keepdim=True)
        normalized = (x_nchw - mean) / torch.sqrt(var + self.eps)
        return self.weight[:, None, None] * normalized + self.bias[:, None, None]


class Sam3MultiplexMaskDownSampler(nn.Module):
    def __init__(self, config: Sam3MultiplexTrackerConfig):
        super().__init__()
        stride = config.mask_downsampler_stride
        num_layers = int(math.log2(config.mask_downsampler_total_stride) // math.log2(stride))
        in_channels = config.multiplex_count * config.mask_downsampler_input_channel_multiplier
        out_channels = config.mask_downsampler_starting_channels
        self.interpolation_size = config.mask_downsampler_interpolation_size
        layers: list[nn.Module] = []
        for _ in range(num_layers):
            out_channels *= stride**2
            layers += [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=config.mask_downsampler_kernel_size,
                    stride=stride,
                    padding=config.mask_downsampler_padding,
                ),
                Sam3MultiplexLayerNorm2d(out_channels),
                nn.GELU(),
            ]
            in_channels = out_channels
        layers.append(nn.Conv2d(out_channels, config.mask_downsampler_embed_dim, kernel_size=1))
        self.encoder = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = [self.interpolation_size, self.interpolation_size]
        if list(x.shape[-2:]) != size:
            x = F.interpolate(x.float(), size=size, mode="bilinear", align_corners=False, antialias=True)
            x = x.to(self.encoder[0].weight.dtype)
        return self.encoder(x)


class Sam3MultiplexCXBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 7, padding: int = 3, layer_scale_init_value: float = 1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=padding, groups=dim)
        self.norm = Sam3MultiplexLayerNorm2d(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.norm(self.dwconv(x)).permute(0, 2, 3, 1)
        out = self.gamma * self.pwconv2(self.act(self.pwconv1(out)))
        return x + out.permute(0, 3, 1, 2)


class Sam3MultiplexFuser(nn.Module):
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Sam3MultiplexCXBlock(dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class Sam3MultiplexMemoryEncoder(nn.Module):
    def __init__(self, config: Sam3MultiplexTrackerConfig):
        super().__init__()
        dim = config.hidden_dim
        self.mask_downsampler = Sam3MultiplexMaskDownSampler(config)
        self.pix_feat_proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.fuser = Sam3MultiplexFuser(dim, config.memory_fuser_num_layers)
        if config.memory_encoder_output_channels != dim:
            raise ValueError("The multiplex memory encoder keeps the hidden size")
        self.num_pos_feats = dim // 2

    def forward(self, pix_feat: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm_omni.diffusion.models.sam3.sam3_model import _sine_position_embedding

        x = self.pix_feat_proj(pix_feat) + self.mask_downsampler(masks)
        x = self.fuser(x)
        pos = _sine_position_embedding(
            torch.Size(x.shape), x.device, torch.float32, self.num_pos_feats, True, 2 * math.pi
        )
        return x, pos.to(x.dtype)


class Sam3MultiplexMemoryAttentionLayer(nn.Module):
    def __init__(self, config: Sam3MultiplexTrackerConfig):
        super().__init__()
        d = config.memory_attention_hidden_size
        self.num_heads = config.memory_attention_num_attention_heads
        self.self_attn_q_proj = nn.Linear(d, d)
        self.self_attn_k_proj = nn.Linear(d, d)
        self.self_attn_v_proj = nn.Linear(d, d)
        self.self_attn_out_proj = nn.Linear(d, d)
        self.cross_attn_q_proj = nn.Linear(d, d)
        self.cross_attn_k_proj = nn.Linear(d, d)
        self.cross_attn_v_proj = nn.Linear(d, d)
        self.cross_attn_out_proj = nn.Linear(d, d)
        self.image_cross_attn_q_proj = nn.Linear(d, d)
        self.image_cross_attn_k_proj = nn.Linear(d, d)
        self.linear1 = nn.Linear(d, config.memory_attention_feed_forward_hidden_size)
        self.linear2 = nn.Linear(config.memory_attention_feed_forward_hidden_size, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.norm3 = nn.LayerNorm(d)
        self.activation = nn.GELU() if config.memory_attention_feed_forward_hidden_act == "gelu" else nn.ReLU()

    def _attend(self, q, k, v, rope, num_k_exclude_rope: int, repeat_freqs_k: bool) -> torch.Tensor:
        batch, n, channels = q.shape
        heads = self.num_heads
        q, k, v = (x.reshape(x.shape[0], x.shape[1], heads, -1).transpose(1, 2) for x in (q, k, v))
        if k.shape[0] != batch:
            k, v = k.expand(batch, -1, -1, -1), v.expand(batch, -1, -1, -1)
        cos, sin = rope
        q, k = apply_rotary_pos_emb_2d(
            q, k, cos, sin, num_k_exclude_rope=num_k_exclude_rope, repeat_freqs_k=repeat_freqs_k
        )
        out = F.scaled_dot_product_attention(q, k, v)
        return out.transpose(1, 2).reshape(batch, n, channels)

    def forward(self, image, tgt, memory_image, memory, memory_image_pos, rope, num_k_exclude_rope: int = 0):
        x = self.norm1(tgt)
        out = self._attend(self.self_attn_q_proj(x), self.self_attn_k_proj(x), self.self_attn_v_proj(x), rope, 0, False)
        tgt = tgt + self.self_attn_out_proj(out)
        x = self.norm2(tgt)
        q = self.image_cross_attn_q_proj(image) + self.cross_attn_q_proj(x)
        k = self.image_cross_attn_k_proj(memory_image) + self.cross_attn_k_proj(memory) + memory_image_pos
        out = self._attend(q, k, self.cross_attn_v_proj(memory), rope, num_k_exclude_rope, True)
        tgt = tgt + self.cross_attn_out_proj(out)
        x = self.norm3(tgt)
        return tgt + self.linear2(self.activation(self.linear1(x)))


class Sam3MultiplexMemoryAttentionEncoder(nn.Module):
    def __init__(self, config: Sam3MultiplexTrackerConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [Sam3MultiplexMemoryAttentionLayer(config) for _ in range(config.memory_attention_num_layers)]
        )
        self.norm = nn.LayerNorm(config.memory_attention_hidden_size)
        self.rotary_emb = Sam3TrackerVisionRotaryEmbedding(config)
        width, height = config.memory_attention_rope_feat_sizes
        hpos, wpos = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        self.register_buffer("position_ids", torch.stack([wpos.flatten(), hpos.flatten()], dim=-1), persistent=False)

    def forward(
        self,
        image: torch.Tensor,
        src: torch.Tensor,
        memory_image: torch.Tensor,
        memory: torch.Tensor,
        src_pos: torch.Tensor,
        memory_image_pos: torch.Tensor,
        obj_ptr_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_obj_ptr_tokens = 0 if obj_ptr_pos is None else obj_ptr_pos.shape[1]
        if memory.shape[1] - memory_image.shape[1] != num_obj_ptr_tokens:
            raise ValueError("memory must hold memory_image tokens plus the object-pointer tokens")
        output = src + 0.1 * src_pos
        if output.shape[0] != memory.shape[0]:
            output = output.expand(memory.shape[0], -1, -1)
        if num_obj_ptr_tokens:
            pad = memory_image.new_zeros((memory_image.shape[0], num_obj_ptr_tokens, *memory_image.shape[2:]))
            memory_image = torch.cat([memory_image, pad], dim=1)
            memory_image_pos = torch.cat([memory_image_pos, obj_ptr_pos[0:1]], dim=1)
        rope = self.rotary_emb(self.position_ids)
        for layer in self.layers:
            output = layer(image, output, memory_image, memory, memory_image_pos, rope, num_obj_ptr_tokens)
        return self.norm(output)


class Sam3MultiplexPositionEmbeddingRandom(nn.Module):
    def __init__(self, num_pos_feats: int = 128):
        super().__init__()
        self.register_buffer("positional_encoding_gaussian_matrix", torch.randn(2, num_pos_feats))

    def _encode(self, coords: torch.Tensor) -> torch.Tensor:
        coords = 2 * math.pi * ((2 * coords - 1) @ self.positional_encoding_gaussian_matrix.to(coords.dtype))
        return torch.cat([coords.sin(), coords.cos()], dim=-1)

    def forward(self, size: tuple[int, int]) -> torch.Tensor:
        height, width = size
        grid = torch.ones((height, width), device=self.positional_encoding_gaussian_matrix.device)
        y = (grid.cumsum(dim=0) - 0.5) / height
        x = (grid.cumsum(dim=1) - 0.5) / width
        return self._encode(torch.stack([x, y], dim=-1)).permute(2, 0, 1)

    def encode_points(self, coords: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
        scale = coords.new_tensor([image_size[1], image_size[0]])
        return self._encode((coords / scale).float())


class Sam3MultiplexMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int):
        super().__init__()
        dims = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + dims, dims + [output_dim]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < len(self.layers) - 1 else layer(x)
        return x


class Sam3MultiplexAttention(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, downsample_rate: int = 1):
        super().__init__()
        internal = embedding_dim // downsample_rate
        self.num_heads = num_heads
        self.q_proj = nn.Linear(embedding_dim, internal)
        self.k_proj = nn.Linear(embedding_dim, internal)
        self.v_proj = nn.Linear(embedding_dim, internal)
        self.out_proj = nn.Linear(internal, embedding_dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        q, k, v = (proj(x) for proj, x in ((self.q_proj, q), (self.k_proj, k), (self.v_proj, v)))
        q, k, v = (x.reshape(x.shape[0], x.shape[1], self.num_heads, -1).transpose(1, 2) for x in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.transpose(1, 2).flatten(2))


class Sam3MultiplexTwoWayBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_dim: int, downsample_rate: int, skip_first_layer_pe: bool):
        super().__init__()
        self.self_attn = Sam3MultiplexAttention(dim, num_heads)
        self.norm1 = nn.LayerNorm(dim)
        self.cross_attn_token_to_image = Sam3MultiplexAttention(dim, num_heads, downsample_rate)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Module()
        self.mlp.lin1 = nn.Linear(dim, mlp_dim)
        self.mlp.lin2 = nn.Linear(mlp_dim, dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)
        self.cross_attn_image_to_token = Sam3MultiplexAttention(dim, num_heads, downsample_rate)
        self.skip_first_layer_pe = skip_first_layer_pe

    def forward(self, queries, keys, query_pe, key_pe):
        if self.skip_first_layer_pe:
            queries = self.self_attn(queries, queries, queries)
        else:
            q = queries + query_pe
            queries = queries + self.self_attn(q, q, queries)
        queries = self.norm1(queries)
        q, k = queries + query_pe, keys + key_pe
        queries = self.norm2(queries + self.cross_attn_token_to_image(q, k, keys))
        queries = self.norm3(queries + self.mlp.lin2(F.relu(self.mlp.lin1(queries))))
        q, k = queries + query_pe, keys + key_pe
        keys = self.norm4(keys + self.cross_attn_image_to_token(k, q, queries))
        return queries, keys


class Sam3MultiplexTwoWayTransformer(nn.Module):
    def __init__(
        self, dim: int = 256, depth: int = 2, num_heads: int = 8, mlp_dim: int = 2048, downsample_rate: int = 2
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [Sam3MultiplexTwoWayBlock(dim, num_heads, mlp_dim, downsample_rate, i == 0) for i in range(depth)]
        )
        self.final_attn_token_to_image = Sam3MultiplexAttention(dim, num_heads, downsample_rate)
        self.norm_final_attn = nn.LayerNorm(dim)

    def forward(self, image_embedding, image_pe, point_embedding):
        keys = image_embedding.flatten(2).transpose(1, 2)
        key_pe = image_pe.flatten(2).transpose(1, 2).to(keys.dtype)
        queries = point_embedding = point_embedding.to(keys.dtype)
        for layer in self.layers:
            queries, keys = layer(queries, keys, point_embedding, key_pe)
        queries = self.norm_final_attn(
            queries + self.final_attn_token_to_image(queries + point_embedding, keys + key_pe, keys)
        )
        return queries, keys


class Sam3MultiplexMaskDecoder(nn.Module):
    def __init__(self, config: Sam3MultiplexTrackerConfig):
        super().__init__()
        dim = config.hidden_dim
        self.multiplex_count = config.multiplex_count
        self.num_masks = config.num_multimask_outputs
        self.transformer = Sam3MultiplexTwoWayTransformer(
            dim,
            config.mask_decoder_num_hidden_layers,
            config.mask_decoder_num_attention_heads,
            config.mask_decoder_mlp_dim,
            config.mask_decoder_attention_downsample_rate,
        )
        self.iou_token = nn.Embedding(self.multiplex_count, dim)
        self.obj_score_token = nn.Embedding(self.multiplex_count, dim)
        self.mask_tokens = nn.Embedding(self.multiplex_count * self.num_masks, dim)
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(dim, dim // 4, kernel_size=2, stride=2),
            Sam3MultiplexLayerNorm2d(dim // 4),
            nn.GELU(),
            nn.ConvTranspose2d(dim // 4, dim // 8, kernel_size=2, stride=2),
            nn.GELU(),
        )
        self.conv_s0 = nn.Conv2d(dim, dim // 8, kernel_size=1)
        self.conv_s1 = nn.Conv2d(dim, dim // 4, kernel_size=1)
        self.output_hypernetworks_mlps = nn.ModuleList(
            [Sam3MultiplexMLP(dim, dim, dim // 8, 3) for _ in range(self.num_masks)]
        )
        self.iou_prediction_head = Sam3MultiplexMLP(
            dim, config.iou_head_hidden_dim, self.num_masks, config.iou_head_depth
        )
        self.pred_obj_score_head = Sam3MultiplexMLP(dim, dim, 1, 3)

    def project_high_res(self, feat_s0: torch.Tensor, feat_s1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.conv_s0(feat_s0), self.conv_s1(feat_s1)

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        high_res_features: tuple[torch.Tensor, torch.Tensor],
        extra_per_object_embeddings: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = image_embeddings.shape[0]
        multiplex, masks_per_slot = self.multiplex_count, self.num_masks
        mask_tokens = self.mask_tokens.weight.view(1, multiplex, masks_per_slot, -1).expand(batch, -1, -1, -1)
        if extra_per_object_embeddings is not None:
            mask_tokens = mask_tokens + extra_per_object_embeddings.unsqueeze(2)
        head_tokens = torch.cat([self.obj_score_token.weight, self.iou_token.weight], dim=0)
        tokens = torch.cat([head_tokens.unsqueeze(0).expand(batch, -1, -1), mask_tokens.flatten(1, 2)], dim=1)
        hs, src = self.transformer(image_embeddings, image_pe.expand(batch, -1, -1, -1), tokens)
        obj_score_out = hs[:, :multiplex]
        iou_out = hs[:, multiplex : 2 * multiplex]
        mask_tokens_out = hs[:, 2 * multiplex :].reshape(batch, multiplex, masks_per_slot, -1)
        _, channels, height, width = image_embeddings.shape
        src = src.transpose(1, 2).reshape(batch, channels, height, width)
        feat_s0, feat_s1 = high_res_features
        deconv1, norm, act1, deconv2, act2 = self.output_upscaling
        upscaled = act1(norm(deconv1(src) + feat_s1))
        upscaled = act2(deconv2(upscaled) + feat_s0)
        hyper_in = torch.stack(
            [mlp(mask_tokens_out[:, :, i]) for i, mlp in enumerate(self.output_hypernetworks_mlps)], dim=2
        )
        _, up_channels, up_h, up_w = upscaled.shape
        masks = torch.bmm(hyper_in.flatten(1, 2), upscaled.view(batch, up_channels, up_h * up_w))
        return {
            "masks": masks.view(batch, multiplex, masks_per_slot, up_h, up_w),
            "iou_pred": self.iou_prediction_head(iou_out),
            "sam_tokens_out": mask_tokens_out,
            "object_score_logits": self.pred_obj_score_head(obj_score_out),
        }


class Sam3MultiplexPromptEncoder(nn.Module):
    def __init__(self, config: Sam3MultiplexTrackerConfig):
        super().__init__()
        dim, chans = config.hidden_dim, config.mask_input_channels
        self.embed_dim = dim
        self.input_image_size = (config.image_size, config.image_size)
        self.feature_size = config.image_size // config.patch_size
        self.mask_input_size = (4 * self.feature_size, 4 * self.feature_size)
        self.pe_layer = Sam3MultiplexPositionEmbeddingRandom(dim // 2)
        self.point_embeddings = nn.ModuleList([nn.Embedding(1, dim) for _ in range(config.num_point_embeddings)])
        self.not_a_point_embed = nn.Embedding(1, dim)
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, chans // 4, kernel_size=2, stride=2),
            Sam3MultiplexLayerNorm2d(chans // 4),
            nn.GELU(),
            nn.Conv2d(chans // 4, chans, kernel_size=2, stride=2),
            Sam3MultiplexLayerNorm2d(chans),
            nn.GELU(),
            nn.Conv2d(chans, dim, kernel_size=1),
        )
        self.no_mask_embed = nn.Embedding(1, dim)

    def forward(
        self, coords: torch.Tensor, labels: torch.Tensor, masks: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        coords = torch.cat([coords + 0.5, coords.new_zeros(coords.shape[0], 1, 2)], dim=1)
        labels = torch.cat([labels, -labels.new_ones(labels.shape[0], 1)], dim=1)
        points = self.pe_layer.encode_points(coords, self.input_image_size)
        points = torch.where((labels == -1).unsqueeze(-1), self.not_a_point_embed.weight.expand_as(points), points)
        for index, embedding in enumerate(self.point_embeddings):
            points = torch.where((labels == index).unsqueeze(-1), points + embedding.weight, points)
        if masks is not None:
            dense = self.mask_downscaling(masks)
        else:
            dense = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
                coords.shape[0], -1, self.feature_size, self.feature_size
            )
        return points, dense

    def dense_position_encoding(self) -> torch.Tensor:
        return self.pe_layer((self.feature_size, self.feature_size)).unsqueeze(0)


class Sam3MultiplexInteractiveMaskDecoder(nn.Module):
    def __init__(self, config: Sam3MultiplexTrackerConfig):
        super().__init__()
        dim = config.hidden_dim
        self.num_mask_tokens = config.num_multimask_outputs + 1
        self.transformer = Sam3MultiplexTwoWayTransformer(
            dim,
            config.mask_decoder_num_hidden_layers,
            config.mask_decoder_num_attention_heads,
            config.mask_decoder_mlp_dim,
            config.mask_decoder_attention_downsample_rate,
        )
        self.iou_token = nn.Embedding(1, dim)
        self.obj_score_token = nn.Embedding(1, dim)
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, dim)
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(dim, dim // 4, kernel_size=2, stride=2),
            Sam3MultiplexLayerNorm2d(dim // 4),
            nn.GELU(),
            nn.ConvTranspose2d(dim // 4, dim // 8, kernel_size=2, stride=2),
            nn.GELU(),
        )
        self.conv_s0 = nn.Conv2d(dim, dim // 8, kernel_size=1)
        self.conv_s1 = nn.Conv2d(dim, dim // 4, kernel_size=1)
        self.output_hypernetworks_mlps = nn.ModuleList(
            [Sam3MultiplexMLP(dim, dim, dim // 8, 3) for _ in range(self.num_mask_tokens)]
        )
        self.iou_prediction_head = Sam3MultiplexMLP(
            dim, config.iou_head_hidden_dim, self.num_mask_tokens, config.iou_head_depth
        )
        self.pred_obj_score_head = Sam3MultiplexMLP(dim, dim, 1, 3)

    def project_high_res(self, feat_s0: torch.Tensor, feat_s1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.conv_s0(feat_s0), self.conv_s1(feat_s1)

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_embeddings: torch.Tensor,
        dense_embeddings: torch.Tensor,
        high_res_features: tuple[torch.Tensor, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        batch = sparse_embeddings.shape[0]
        output_tokens = torch.cat([self.obj_score_token.weight, self.iou_token.weight, self.mask_tokens.weight], dim=0)
        tokens = torch.cat([output_tokens.unsqueeze(0).expand(batch, -1, -1), sparse_embeddings], dim=1)
        src = image_embeddings.expand(batch, -1, -1, -1) + dense_embeddings
        hs, src = self.transformer(src, image_pe.expand(batch, -1, -1, -1), tokens)
        iou_out = hs[:, 1]
        mask_tokens_out = hs[:, 2 : 2 + self.num_mask_tokens]
        _, channels, height, width = dense_embeddings.shape
        src = src.transpose(1, 2).reshape(batch, channels, height, width)
        feat_s0, feat_s1 = high_res_features
        deconv1, norm, act1, deconv2, act2 = self.output_upscaling
        upscaled = act1(norm(deconv1(src) + feat_s1))
        upscaled = act2(deconv2(upscaled) + feat_s0)
        hyper_in = self.output_hypernetworks_mlps[0](mask_tokens_out[:, 0]).unsqueeze(1)
        _, up_channels, up_h, up_w = upscaled.shape
        masks = torch.bmm(hyper_in, upscaled.view(batch, up_channels, up_h * up_w)).view(batch, 1, up_h, up_w)
        return {
            "masks": masks,
            "iou_pred": self.iou_prediction_head(iou_out)[:, :1],
            "sam_tokens_out": mask_tokens_out[:, :1],
            "object_score_logits": self.pred_obj_score_head(hs[:, 0]),
        }


@dataclass
class Sam3MultiplexFrameOutput:
    pred_masks: torch.Tensor | None
    pred_masks_high_res: torch.Tensor | None
    object_score_logits: torch.Tensor | None
    ious: torch.Tensor | None
    obj_ptr: torch.Tensor
    image_features: torch.Tensor
    image_pos_enc: torch.Tensor
    maskmem_features: torch.Tensor | None = None
    conditioning_objects: frozenset[int] = frozenset()


@dataclass
class Sam3MultiplexFrameFeatures:
    interactive_features: torch.Tensor
    interactive_high_res: tuple[torch.Tensor, torch.Tensor]
    propagation_features: torch.Tensor
    propagation_high_res: tuple[torch.Tensor, torch.Tensor]
    propagation_pos: torch.Tensor

    def frame(self, index: int) -> Sam3MultiplexFrameFeatures:
        window = slice(index, index + 1)
        return Sam3MultiplexFrameFeatures(
            self.interactive_features[window],
            tuple(x[window] for x in self.interactive_high_res),
            self.propagation_features[window],
            tuple(x[window] for x in self.propagation_high_res),
            self.propagation_pos,
        )


class Sam3MultiplexTrackerNeck(nn.Module):
    SCALE_FACTORS = (4.0, 2.0, 1.0)

    def __init__(self, config: Sam3MultiplexTrackerConfig, vit_hidden_size: int = 1024):
        super().__init__()
        from vllm_omni.diffusion.models.sam3.sam3_model import Sam3FPNLayer

        def heads() -> nn.ModuleList:
            return nn.ModuleList([Sam3FPNLayer(vit_hidden_size, config.hidden_dim, s) for s in self.SCALE_FACTORS])

        self.interactive_convs = heads()
        self.propagation_convs = heads()

    def forward(self, vit_features: torch.Tensor, tracker: Sam3MultiplexTracker) -> Sam3MultiplexFrameFeatures:
        from vllm_omni.diffusion.models.sam3.sam3_model import _sine_position_embedding

        interactive = [layer(vit_features) for layer in self.interactive_convs]
        propagation = [layer(vit_features) for layer in self.propagation_convs]
        top = propagation[-1]
        pos = _sine_position_embedding(
            torch.Size((1, *top.shape[1:])), top.device, top.dtype, top.shape[1] // 2, True, 2 * math.pi
        )

        def tokens(x: torch.Tensor) -> torch.Tensor:
            return x.flatten(2).transpose(1, 2)

        return Sam3MultiplexFrameFeatures(
            interactive_features=tokens(interactive[-1]),
            interactive_high_res=tracker.interactive_sam_mask_decoder.project_high_res(*interactive[:2]),
            propagation_features=tokens(top),
            propagation_high_res=tracker.sam_mask_decoder.project_high_res(*propagation[:2]),
            propagation_pos=tokens(pos),
        )


class Sam3MultiplexTransformer(nn.Module):
    def __init__(self, config: Sam3MultiplexTrackerConfig):
        super().__init__()
        self.encoder = Sam3MultiplexMemoryAttentionEncoder(config)


class Sam3MultiplexTracker(nn.Module):
    def __init__(self, config: Sam3MultiplexTrackerConfig):
        super().__init__()
        self.config = config
        hidden = config.hidden_dim
        self.hidden_dim = hidden
        self.multiplex_count = config.multiplex_count
        self.num_maskmem = config.num_maskmem
        self.image_size = config.image_size
        self.feature_size = config.image_size // config.patch_size
        self.maskmem_tpos_enc = nn.Parameter(torch.zeros(config.num_maskmem, 1, 1, hidden))
        self.interactivity_no_mem_embed = nn.Parameter(torch.zeros(1, 1, hidden))
        self.no_obj_embed_spatial = nn.Parameter(torch.zeros(config.multiplex_count, hidden))
        self.output_valid_embed = nn.Parameter(torch.zeros(config.multiplex_count, hidden))
        self.output_invalid_embed = nn.Parameter(torch.zeros(config.multiplex_count, hidden))
        self.no_obj_ptr_linear = nn.Linear(hidden, hidden)
        self.obj_ptr_proj = Sam3MultiplexMLP(hidden, hidden, hidden, 3)
        self.interactive_obj_ptr_proj = Sam3MultiplexMLP(hidden, hidden, hidden, 3)
        self.obj_ptr_tpos_proj = nn.Linear(hidden, hidden)
        self.image_pe_layer = Sam3MultiplexPositionEmbeddingRandom(hidden // 2)
        self.transformer = Sam3MultiplexTransformer(config)
        self.maskmem_backbone = Sam3MultiplexMemoryEncoder(config)
        self.sam_mask_decoder = Sam3MultiplexMaskDecoder(config)
        self.interactive_mask_downsample = nn.Conv2d(1, 1, kernel_size=4, stride=4)
        self.interactive_sam_prompt_encoder = Sam3MultiplexPromptEncoder(config)
        self.interactive_sam_mask_decoder = Sam3MultiplexInteractiveMaskDecoder(config)

    def _pointer_position_encoding(self, offsets: list[int], max_abs_pos: int, device) -> torch.Tensor:
        positions = torch.tensor(offsets, dtype=torch.float32, device=device) / (max_abs_pos - 1)
        encoding = get_1d_sine_pe(positions, dim=self.hidden_dim)
        return self.obj_ptr_tpos_proj(encoding.to(self.obj_ptr_tpos_proj.weight.dtype))

    def memory_conditioned_features(
        self,
        frame_idx: int,
        image_features: torch.Tensor,
        image_pos_enc: torch.Tensor,
        cond_outputs: dict[int, Sam3MultiplexFrameOutput],
        non_cond_outputs: dict[int, Sam3MultiplexFrameOutput],
        num_frames: int,
        state: MultiplexState,
        reverse: bool = False,
    ) -> torch.Tensor:
        buckets, hidden = state.num_buckets, self.hidden_dim
        height = width = self.feature_size
        if not cond_outputs:
            raise ValueError("A non-conditioning frame needs at least one conditioning frame")
        sign = -1 if reverse else 1
        selected, unselected = Sam3Tracker._select_closest_cond_frames(
            frame_idx, cond_outputs, self.config.max_cond_frame_num
        )
        memory_frames: list[tuple[int, Sam3MultiplexFrameOutput | None]] = [
            ((frame_idx - t) * sign, out) for t, out in selected.items()
        ]
        for t_pos in range(1, self.num_maskmem):
            prev = frame_idx - (self.num_maskmem - t_pos) * sign
            memory_frames.append((t_pos, non_cond_outputs.get(prev, unselected.get(prev))))
        memory, memory_image, memory_image_pos = [], [], []
        for t_pos, out in memory_frames:
            if out is None or out.maskmem_features is None:
                continue
            slot = self.num_maskmem - 1 if (t_pos <= 0 or t_pos >= self.num_maskmem) else self.num_maskmem - t_pos - 1
            memory.append(out.maskmem_features.flatten(2).transpose(1, 2))
            memory_image.append(out.image_features)
            memory_image_pos.append(out.image_pos_enc + self.maskmem_tpos_enc[slot, 0])
        if not memory:
            return image_features.transpose(1, 2).reshape(1, hidden, height, width).expand(buckets, -1, -1, -1)

        max_pointers = min(num_frames, self.config.max_object_pointers_in_encoder)
        pointer_frames = [(abs(frame_idx - t), out) for t, out in selected.items()]
        for t_diff in range(1, max_pointers):
            t = frame_idx - t_diff * sign
            if t < 0 or t >= num_frames:
                break
            out = non_cond_outputs.get(t, unselected.get(t))
            if out is not None:
                pointer_frames.append((t_diff, out))
        obj_ptr_pos = None
        if pointer_frames:
            memory.append(torch.cat([out.obj_ptr for _, out in pointer_frames], dim=1))
            pos = self._pointer_position_encoding([d for d, _ in pointer_frames], max_pointers, image_features.device)
            obj_ptr_pos = pos.repeat_interleave(self.multiplex_count, dim=0).unsqueeze(0)
        encoder = self.transformer.encoder
        fused = encoder(
            image=image_features,
            src=image_features,
            memory_image=torch.cat(memory_image, dim=1),
            memory=torch.cat(memory, dim=1),
            src_pos=image_pos_enc,
            memory_image_pos=torch.cat(memory_image_pos, dim=1),
            obj_ptr_pos=obj_ptr_pos,
        )
        return fused.transpose(1, 2).reshape(buckets, hidden, height, width)

    def dense_position_encoding(self) -> torch.Tensor:
        return self.image_pe_layer((self.feature_size, self.feature_size)).unsqueeze(0)

    def propagate_heads(
        self,
        pix_feat_with_mem: torch.Tensor,
        high_res_features: tuple[torch.Tensor, torch.Tensor],
        state: MultiplexState,
    ) -> dict[str, torch.Tensor]:
        valid = state.valid_mask().unsqueeze(-1).to(pix_feat_with_mem.dtype)
        extra = valid * self.output_valid_embed + (1 - valid) * self.output_invalid_embed
        out = self.sam_mask_decoder(pix_feat_with_mem, self.dense_position_encoding(), high_res_features, extra)
        masks = state.demux(out["masks"])
        ious = state.demux(out["iou_pred"])
        scores = state.demux(out["object_score_logits"])
        tokens = state.demux(out["sam_tokens_out"])
        appearing = scores > self.config.object_score_logit_threshold
        masks = torch.where(appearing[:, None, None], masks, NO_OBJ_SCORE).float()
        rows, best, low_res, high_res = self._upsample_best_candidate(masks, ious)
        obj_ptr = self.obj_ptr_proj(tokens[rows, best])
        weight = appearing.to(obj_ptr.dtype)
        obj_ptr = weight * obj_ptr + (1 - weight) * self.no_obj_ptr_linear(obj_ptr)
        return {
            "low_res_masks": low_res,
            "high_res_masks": high_res,
            "ious": ious,
            "object_score_logits": scores,
            "obj_ptr": obj_ptr,
        }

    def _upsample_best_candidate(
        self, masks: torch.Tensor, ious: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        best = ious.argmax(dim=-1)
        rows = torch.arange(ious.shape[0], device=ious.device)
        low_res = masks[rows, best].unsqueeze(1)
        high_res = F.interpolate(low_res, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return rows, best, low_res, high_res

    def mask_as_output(
        self,
        interactive_features: torch.Tensor,
        interactive_high_res_features: tuple[torch.Tensor, torch.Tensor],
        masks: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        hidden, height = self.hidden_dim, self.feature_size
        pix_feat = (interactive_features + self.interactivity_no_mem_embed).transpose(1, 2)
        pix_feat = pix_feat.reshape(1, hidden, height, height)
        masks_float = masks.to(pix_feat.dtype)

        def mask_to_logits(m: torch.Tensor) -> torch.Tensor:
            return m * 20.0 - 10.0

        high_res = mask_to_logits(masks_float)
        size = (high_res.shape[-2] // 4, high_res.shape[-1] // 4)
        low_res = F.interpolate(high_res, size=size, mode="bilinear", align_corners=False, antialias=True)

        prompt_encoder = self.interactive_sam_prompt_encoder
        prompt = self.interactive_mask_downsample(masks_float)
        if tuple(prompt.shape[-2:]) != prompt_encoder.mask_input_size:
            size = prompt_encoder.mask_input_size
            prompt = F.interpolate(prompt.float(), size=size, mode="bilinear", align_corners=False, antialias=True)
        count = masks.shape[0]
        coords = torch.zeros(count, 1, 2, device=masks.device)
        labels = -torch.ones(count, 1, dtype=torch.int32, device=masks.device)
        sparse, dense = prompt_encoder(coords, labels, prompt)
        sparse, dense = sparse.to(pix_feat.dtype), dense.to(pix_feat.dtype)
        out = self.interactive_sam_mask_decoder(
            pix_feat, prompt_encoder.dense_position_encoding(), sparse, dense, interactive_high_res_features
        )
        obj_ptr = self.interactive_obj_ptr_proj(out["sam_tokens_out"][:, 0])
        weight = (out["object_score_logits"] > self.config.object_score_logit_threshold).to(obj_ptr.dtype)
        obj_ptr = weight * obj_ptr + (1 - weight) * self.no_obj_ptr_linear(obj_ptr)
        weight = (masks.flatten(1).float() > 0.0).any(dim=1, keepdim=True).to(obj_ptr.dtype)
        obj_ptr = weight * obj_ptr + (1 - weight) * self.no_obj_ptr_linear(obj_ptr)
        return {
            "low_res_masks": low_res,
            "high_res_masks": high_res,
            "ious": masks.new_ones(count, 1, dtype=pix_feat.dtype),
            "object_score_logits": 20.0 * weight - 10.0,
            "obj_ptr": obj_ptr,
        }

    def encode_memory(
        self,
        image_features: torch.Tensor,
        high_res_masks: torch.Tensor,
        object_score_logits: torch.Tensor,
        state: MultiplexState,
        conditioning_objects: frozenset[int] | set[int] = frozenset(),
    ) -> torch.Tensor:
        config = self.config
        height = width = self.feature_size
        pix_feat = image_features.transpose(1, 2).reshape(1, self.hidden_dim, height, width)
        mask_for_mem = torch.sigmoid(high_res_masks)
        mask_for_mem = mask_for_mem * config.sigmoid_scale_for_mem_enc + config.sigmoid_bias_for_mem_enc
        condition = mask_for_mem.new_full((mask_for_mem.shape[0],), config.condition_as_mask_input_bg)
        if conditioning_objects:
            condition[sorted(conditioning_objects)] = config.condition_as_mask_input_fg
        condition = condition.view(-1, 1, 1, 1).expand_as(mask_for_mem)
        mux_masks = torch.cat([state.mux(mask_for_mem).squeeze(2), state.mux(condition).squeeze(2)], dim=1)
        features, _ = self.maskmem_backbone(pix_feat, mux_masks.to(pix_feat.dtype))
        appearing = (state.mux(object_score_logits) > config.object_score_logit_threshold).to(features.dtype)
        no_obj = ((1 - appearing) * self.no_obj_embed_spatial.unsqueeze(0)).sum(dim=1)
        return features + no_obj[..., None, None]

    def track_frame(
        self,
        frame_idx: int,
        image_features: torch.Tensor,
        image_pos_enc: torch.Tensor,
        high_res_features: tuple[torch.Tensor, torch.Tensor],
        cond_outputs: dict[int, Sam3MultiplexFrameOutput],
        non_cond_outputs: dict[int, Sam3MultiplexFrameOutput],
        num_frames: int,
        state: MultiplexState,
        reverse: bool = False,
        run_memory_encoder: bool = True,
    ) -> Sam3MultiplexFrameOutput:
        pix_feat = self.memory_conditioned_features(
            frame_idx, image_features, image_pos_enc, cond_outputs, non_cond_outputs, num_frames, state, reverse
        )
        heads = self.propagate_heads(pix_feat, high_res_features, state)
        output = Sam3MultiplexFrameOutput(
            pred_masks=heads["low_res_masks"],
            pred_masks_high_res=heads["high_res_masks"],
            object_score_logits=heads["object_score_logits"],
            ious=heads["ious"],
            obj_ptr=state.mux(heads["obj_ptr"]),
            image_features=image_features,
            image_pos_enc=image_pos_enc,
        )
        if run_memory_encoder and self.num_maskmem > 0:
            output.maskmem_features = self.encode_memory(
                image_features, output.pred_masks_high_res, output.object_score_logits, state
            )
        return output

    def conditioning_frame(
        self,
        image_features: torch.Tensor,
        image_pos_enc: torch.Tensor,
        interactive_features: torch.Tensor,
        interactive_high_res_features: tuple[torch.Tensor, torch.Tensor],
        masks: torch.Tensor,
        state: MultiplexState,
    ) -> Sam3MultiplexFrameOutput:
        heads = self.mask_as_output(interactive_features, interactive_high_res_features, masks)
        output = Sam3MultiplexFrameOutput(
            pred_masks=heads["low_res_masks"],
            pred_masks_high_res=heads["high_res_masks"],
            object_score_logits=heads["object_score_logits"],
            ious=heads["ious"],
            obj_ptr=state.mux(heads["obj_ptr"]),
            image_features=image_features,
            image_pos_enc=image_pos_enc,
            conditioning_objects=frozenset(range(state.num_objects)),
        )
        if self.num_maskmem > 0:
            output.maskmem_features = self.encode_memory(
                image_features,
                output.pred_masks_high_res,
                output.object_score_logits,
                state,
                output.conditioning_objects,
            )
        return output


_NECK_KEY = re.compile(
    r"^detector\.backbone\.vision_backbone\.(interactive_convs|propagation_convs)\.(\d+)\."
    r"(dconv_2x2_0|dconv_2x2_1|dconv_2x2|conv_1x1|conv_3x3)\.(weight|bias)$"
)
_NECK_MEMBER = {
    "dconv_2x2_0": "scale_layers.0",
    "dconv_2x2": "scale_layers.0",
    "dconv_2x2_1": "scale_layers.2",
    "conv_1x1": "proj1",
    "conv_3x3": "proj2",
}


def is_sam3_multiplex_tensor(name: str) -> bool:
    return name.startswith("tracker.model.") or _NECK_KEY.match(name) is not None


def load_sam3_multiplex_weights(
    tracker: Sam3MultiplexTracker,
    neck: Sam3MultiplexTrackerNeck,
    weights: Iterable[tuple[str, torch.Tensor]],
) -> tuple[set[str], set[str]]:
    tracker_params = dict(tracker.state_dict(keep_vars=True))
    neck_params = dict(neck.state_dict(keep_vars=True))
    loaded_tracker: set[str] = set()
    loaded_neck: set[str] = set()
    for name, tensor in weights:
        if name.startswith("tracker.model."):
            target, params, loaded = name[len("tracker.model.") :], tracker_params, loaded_tracker
        elif match := _NECK_KEY.match(name):
            head, layer, member, kind = match.groups()
            target = f"{head}.{layer}.{_NECK_MEMBER[member]}.{kind}"
            params, loaded = neck_params, loaded_neck
        else:
            continue
        if target not in params:
            raise ValueError(f"SAM 3.1 checkpoint tensor {name!r} maps to unknown parameter {target!r}")
        if params[target].shape != tensor.shape:
            raise ValueError(f"{name!r}: shape {tuple(tensor.shape)} != {tuple(params[target].shape)}")
        with torch.no_grad():
            params[target].copy_(tensor)
        loaded.add(target)
    for label, params, loaded in (("tracker", tracker_params, loaded_tracker), ("neck", neck_params, loaded_neck)):
        if missing := set(params) - loaded:
            raise ValueError(f"SAM 3.1 checkpoint has no weights for the {label}: {sorted(missing)[:8]}")
    return loaded_tracker, loaded_neck
