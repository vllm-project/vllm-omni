# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.models.sam3.sam3_multiplex_tracker import (
    MultiplexState,
    Sam3MultiplexFrameOutput,
    Sam3MultiplexLayerNorm2d,
    Sam3MultiplexMemoryAttentionEncoder,
    Sam3MultiplexTrackerConfig,
    Sam3MultiplexTrackerNeck,
    is_sam3_multiplex_tensor,
    load_sam3_multiplex_weights,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

HIDDEN, GRID = 64, 4


def tiny_config() -> Sam3MultiplexTrackerConfig:
    return Sam3MultiplexTrackerConfig(
        hidden_dim=HIDDEN,
        multiplex_count=2,
        mask_downsampler_embed_dim=HIDDEN,
        mask_downsampler_interpolation_size=16 * GRID,
        memory_fuser_embed_dim=HIDDEN,
        memory_encoder_hidden_size=HIDDEN,
        memory_encoder_output_channels=HIDDEN,
        memory_attention_hidden_size=HIDDEN,
        memory_attention_num_attention_heads=2,
        memory_attention_num_layers=2,
        memory_attention_feed_forward_hidden_size=128,
        memory_attention_rope_feat_sizes=[GRID, GRID],
    )


def test_multiplex_state_roundtrip_and_padding():
    state = MultiplexState([[2, 0, -1], [1, -1, -1]])
    assert (state.num_buckets, state.multiplex_count, state.num_objects) == (2, 3, 3)
    x = torch.arange(3 * 5, dtype=torch.float32).view(3, 5) + 1
    muxed = state.mux(x)
    assert muxed.shape == (2, 3, 5)
    assert torch.equal(muxed[0, 0], x[2]) and torch.equal(muxed[0, 1], x[0]) and torch.equal(muxed[1, 0], x[1])
    assert muxed[0, 2].abs().sum() == 0 and muxed[1, 1:].abs().sum() == 0
    assert torch.equal(state.demux(muxed), x)
    assert state.valid_mask().tolist() == [[True, True, False], [True, False, False]]


def test_multiplex_state_add_objects_fills_free_slots_then_opens_buckets():
    state = MultiplexState([[0, 1, -1], [2, -1, -1]])
    assert state.num_free_slots == 3
    assert state.add_objects(4) == [3, 4, 5, 6]
    assert state.assignments == [[0, 1, 3], [2, 4, 5], [6, -1, -1]]
    assert state.add_objects(1, prefer_new_buckets=True) == [7]
    assert state.assignments[-1] == [7, -1, -1] and state.num_buckets == 4 and state.num_objects == 8


def test_multiplex_state_remove_objects_drops_empty_buckets_and_renumbers():
    state = MultiplexState([[0, 1, -1], [2, 3, 4], [5, -1, -1]])
    assert state.remove_objects([2, 3, 4]) == [0, 2]
    assert state.assignments == [[0, 1, -1], [2, -1, -1]]
    assert state.remove_objects([0]) == [0, 1]
    assert state.assignments == [[-1116, 0, -1], [1, -1, -1]]
    assert state.num_free_slots == 3
    assert state.add_objects(1) == [2] and state.assignments[0] == [-1116, 0, 2]
    x = torch.arange(3.0).view(3, 1)
    assert torch.equal(state.demux(state.mux(x)), x)
    assert state.remove_objects([0, 1, 2]) == []
    assert state.num_buckets == 0 and state.num_objects == 0
    with pytest.raises(ValueError):
        MultiplexState([[0, -1]]).remove_objects([3])


def test_memory_attention_shapes_and_bucket_independence():
    attention = Sam3MultiplexMemoryAttentionEncoder(tiny_config()).eval()
    n, frames, pointers, buckets = GRID * GRID, 2, 4, 2
    torch.manual_seed(0)
    image = torch.randn(1, n, HIDDEN)
    src = torch.randn(buckets, n, HIDDEN)
    memory_image = torch.randn(1, frames * n, HIDDEN)
    memory = torch.randn(buckets, frames * n + pointers, HIDDEN)
    kwargs = dict(
        src_pos=torch.randn(1, n, HIDDEN),
        memory_image_pos=torch.randn(1, frames * n, HIDDEN),
        obj_ptr_pos=torch.randn(1, pointers, HIDDEN),
    )
    with torch.no_grad():
        out = attention(image, src, memory_image, memory, **kwargs)
        assert out.shape == (buckets, n, HIDDEN)
        src2, memory2 = src.clone(), memory.clone()
        src2[1] += 1.0
        memory2[1] += 1.0
        out2 = attention(image, src2, memory_image, memory2, **kwargs)
        assert torch.allclose(out[0], out2[0], atol=1e-5)
        assert not torch.allclose(out[1], out2[1], atol=1e-3)


def test_mask_decoder_shapes_and_slot_embeddings():
    from vllm_omni.diffusion.models.sam3.sam3_multiplex_tracker import (
        Sam3MultiplexMaskDecoder,
        Sam3MultiplexPositionEmbeddingRandom,
    )

    config = tiny_config()
    decoder = Sam3MultiplexMaskDecoder(config).eval()
    state = decoder.state_dict()
    multiplex, masks = config.multiplex_count, config.num_multimask_outputs
    assert state["iou_token.weight"].shape == (multiplex, HIDDEN)
    assert state["obj_score_token.weight"].shape == (multiplex, HIDDEN)
    assert state["mask_tokens.weight"].shape == (multiplex * masks, HIDDEN)

    image_pe = Sam3MultiplexPositionEmbeddingRandom(HIDDEN // 2)((GRID, GRID)).unsqueeze(0)
    assert image_pe.shape == (1, HIDDEN, GRID, GRID)
    embeddings = torch.randn(2, HIDDEN, GRID, GRID)
    high_res = decoder.project_high_res(
        torch.randn(2, HIDDEN, 4 * GRID, 4 * GRID), torch.randn(2, HIDDEN, 2 * GRID, 2 * GRID)
    )
    with torch.no_grad():
        out = decoder(embeddings, image_pe, high_res)
        assert out["masks"].shape == (2, multiplex, masks, 4 * GRID, 4 * GRID)
        assert out["iou_pred"].shape == (2, multiplex, masks)
        assert out["sam_tokens_out"].shape == (2, multiplex, masks, HIDDEN)
        assert out["object_score_logits"].shape == (2, multiplex, 1)
        shifted = decoder(embeddings, image_pe, high_res, torch.randn(2, multiplex, HIDDEN))
    assert not torch.allclose(out["masks"], shifted["masks"], atol=1e-4)


def _tiny_tracker():
    from vllm_omni.diffusion.models.sam3.sam3_multiplex_tracker import Sam3MultiplexTracker

    config = tiny_config()
    config.image_size = 14 * GRID
    torch.manual_seed(0)
    tracker = Sam3MultiplexTracker(config).eval()
    for param in tracker.parameters():
        if not param.abs().any():
            torch.nn.init.normal_(param, std=0.5)
    return config, tracker


def _frame_inputs(tracker, seed):
    generator = torch.Generator().manual_seed(seed)
    n = GRID * GRID
    features = torch.randn(1, n, HIDDEN, generator=generator)
    pos = torch.randn(1, n, HIDDEN, generator=generator)
    high_res = tracker.sam_mask_decoder.project_high_res(
        torch.randn(1, HIDDEN, 4 * GRID, 4 * GRID, generator=generator),
        torch.randn(1, HIDDEN, 2 * GRID, 2 * GRID, generator=generator),
    )
    return features, pos, high_res


def test_tracker_propagation_steps_and_memory_bank():
    config, tracker = _tiny_tracker()
    state = MultiplexState([[0, 1], [2, -1]])
    cond, non_cond = {}, {}
    with torch.no_grad():
        features, pos, _ = _frame_inputs(tracker, 0)
        masks = torch.randn(3, 1, config.image_size, config.image_size) * 5
        scores = torch.tensor([[5.0], [-5.0], [5.0]])
        cond[0] = Sam3MultiplexFrameOutput(
            pred_masks=masks[..., ::14, ::14],
            pred_masks_high_res=masks,
            object_score_logits=scores,
            ious=torch.ones(3, 3),
            obj_ptr=state.mux(torch.randn(3, HIDDEN)),
            image_features=features,
            image_pos_enc=pos,
            maskmem_features=tracker.encode_memory(features, masks, scores, state, {0, 1, 2}),
            conditioning_objects=frozenset({0, 1, 2}),
        )
        assert cond[0].maskmem_features.shape == (2, HIDDEN, GRID, GRID)
        outputs = []
        for frame in range(1, 4):
            features, pos, high_res = _frame_inputs(tracker, frame)
            out = tracker.track_frame(frame, features, pos, high_res, cond, non_cond, 8, state)
            assert out.pred_masks.shape == (3, 1, 4 * GRID, 4 * GRID)
            assert out.pred_masks_high_res.shape == (3, 1, config.image_size, config.image_size)
            assert out.object_score_logits.shape == (3, 1) and out.ious.shape == (3, 3)
            assert out.obj_ptr.shape == (2, config.multiplex_count, HIDDEN)
            assert out.maskmem_features.shape == (2, HIDDEN, GRID, GRID)
            non_cond[frame] = out
            outputs.append(out)
        features, pos, high_res = _frame_inputs(tracker, 3)
        full = {1: non_cond[1], 2: non_cond[2]}
        fused = tracker.memory_conditioned_features(3, features, pos, cond, full, 8, state)
        again = tracker.memory_conditioned_features(3, features, pos, cond, full, 8, state)
        reduced = tracker.memory_conditioned_features(3, features, pos, cond, {2: non_cond[2]}, 8, state)
        assert fused.shape == (2, HIDDEN, GRID, GRID)
        assert torch.equal(fused, again)
        assert not torch.allclose(fused, reduced, atol=1e-4)


def test_upsample_best_candidate_resizes_only_the_highest_iou_candidate():
    config, tracker = _tiny_tracker()
    torch.manual_seed(1)
    masks = torch.randn(4, 3, 2 * GRID, 2 * GRID)
    ious = torch.tensor([[0.1, 0.9, 0.5], [0.8, 0.2, 0.3], [0.1, 0.2, 0.7], [0.4, 0.4, 0.9]])
    rows, best, low_res, high_res = tracker._upsample_best_candidate(masks, ious)
    assert rows.tolist() == [0, 1, 2, 3]
    assert best.tolist() == [1, 0, 2, 2]
    assert torch.equal(low_res, masks[rows, best].unsqueeze(1))
    size = (config.image_size, config.image_size)
    resized_all = F.interpolate(masks, size=size, mode="bilinear", align_corners=False)
    assert high_res.shape == (4, 1, *size)
    assert torch.allclose(high_res[:, 0], resized_all[rows, best], atol=1e-6)


def test_tracker_neck_features_and_frame_slicing():
    config, tracker = _tiny_tracker()
    neck = Sam3MultiplexTrackerNeck(config, vit_hidden_size=32).eval()
    keys = set(neck.state_dict())
    assert {"interactive_convs.0.scale_layers.0.weight", "propagation_convs.2.proj2.bias"} <= keys
    vit = torch.randn(3, 32, GRID, GRID)
    with torch.no_grad():
        features = neck(vit, tracker)
    n = GRID * GRID
    assert features.interactive_features.shape == (3, n, HIDDEN)
    assert features.propagation_features.shape == (3, n, HIDDEN)
    assert features.propagation_pos.shape == (1, n, HIDDEN)
    assert features.propagation_high_res[0].shape == (3, HIDDEN // 8, 4 * GRID, 4 * GRID)
    assert features.propagation_high_res[1].shape == (3, HIDDEN // 4, 2 * GRID, 2 * GRID)
    assert features.interactive_high_res[0].shape == (3, HIDDEN // 8, 4 * GRID, 4 * GRID)
    one = features.frame(1)
    assert one.propagation_features.shape == (1, n, HIDDEN)
    assert torch.equal(one.propagation_features[0], features.propagation_features[1])
    assert torch.equal(one.interactive_high_res[1][0], features.interactive_high_res[1][1])


def test_tracker_checkpoint_keys():
    _, tracker = _tiny_tracker()
    keys = set(tracker.state_dict())
    expected = {
        "maskmem_tpos_enc",
        "interactivity_no_mem_embed",
        "no_obj_embed_spatial",
        "output_valid_embed",
        "output_invalid_embed",
        "no_obj_ptr_linear.weight",
        "obj_ptr_proj.layers.2.bias",
        "interactive_obj_ptr_proj.layers.0.weight",
        "obj_ptr_tpos_proj.weight",
        "image_pe_layer.positional_encoding_gaussian_matrix",
        "interactive_mask_downsample.weight",
        "transformer.encoder.layers.0.self_attn_q_proj.weight",
        "transformer.encoder.norm.weight",
        "transformer.encoder.layers.0.cross_attn_out_proj.bias",
        "transformer.encoder.layers.1.image_cross_attn_k_proj.weight",
        "transformer.encoder.layers.0.linear1.weight",
        "transformer.encoder.layers.1.norm3.bias",
        "maskmem_backbone.mask_downsampler.encoder.0.weight",
        "maskmem_backbone.mask_downsampler.encoder.1.bias",
        "maskmem_backbone.mask_downsampler.encoder.12.weight",
        "maskmem_backbone.pix_feat_proj.weight",
        "maskmem_backbone.fuser.layers.0.gamma",
        "maskmem_backbone.fuser.layers.1.gamma",
        "maskmem_backbone.fuser.layers.1.pwconv2.bias",
        "sam_mask_decoder.iou_token.weight",
        "sam_mask_decoder.output_upscaling.0.weight",
        "sam_mask_decoder.output_upscaling.1.bias",
        "sam_mask_decoder.output_upscaling.3.weight",
        "sam_mask_decoder.output_hypernetworks_mlps.2.layers.2.bias",
        "sam_mask_decoder.transformer.layers.1.mlp.lin1.weight",
        "sam_mask_decoder.pred_obj_score_head.layers.0.weight",
        "sam_mask_decoder.conv_s0.weight",
        "interactive_sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix",
        "interactive_sam_prompt_encoder.point_embeddings.3.weight",
        "interactive_sam_prompt_encoder.mask_downscaling.6.weight",
        "interactive_sam_mask_decoder.mask_tokens.weight",
        "interactive_sam_mask_decoder.conv_s1.bias",
    }
    assert expected <= keys
    assert tracker.state_dict()["interactive_sam_mask_decoder.mask_tokens.weight"].shape == (4, HIDDEN)


def test_tracker_mask_as_output_and_conditioning_frame():
    config, tracker = _tiny_tracker()
    state = MultiplexState([[0, 1], [2, -1]])
    count, size = 3, config.image_size
    features, pos, _ = _frame_inputs(tracker, 0)
    decoder = tracker.interactive_sam_mask_decoder
    high_res = decoder.project_high_res(
        torch.randn(count, HIDDEN, 4 * GRID, 4 * GRID), torch.randn(count, HIDDEN, 2 * GRID, 2 * GRID)
    )
    masks = torch.zeros(count, 1, size, size)
    masks[0, :, 10:30, 10:30] = 1
    masks[1, :, 20:50, 5:40] = 1
    with torch.no_grad():
        heads = tracker.mask_as_output(features, high_res, masks)
        assert heads["low_res_masks"].shape == (count, 1, size // 4, size // 4)
        assert heads["high_res_masks"].shape == masks.shape and heads["obj_ptr"].shape == (count, HIDDEN)
        assert heads["object_score_logits"].flatten().tolist() == [10.0, 10.0, -10.0]
        assert torch.equal(heads["high_res_masks"][0, 0, 10:30, 10:30], torch.full((20, 20), 10.0))
        assert heads["high_res_masks"][0, 0, 0, 0] == -10.0
        frame = tracker.conditioning_frame(features, pos, features, high_res, masks, state)
    assert frame.conditioning_objects == frozenset({0, 1, 2})
    assert frame.maskmem_features.shape == (2, HIDDEN, GRID, GRID) and frame.obj_ptr.shape == (2, 2, HIDDEN)


def test_layer_norm_2d_matches_channel_layer_norm_of_nchw_input():
    norm = Sam3MultiplexLayerNorm2d(8, eps=1e-6)
    torch.nn.init.uniform_(norm.weight, 0.5, 1.5)
    torch.nn.init.uniform_(norm.bias, -0.5, 0.5)
    x = torch.randn(2, 8, 3, 5)
    expected = F.layer_norm(x.permute(0, 2, 3, 1), (8,), norm.weight, norm.bias, eps=1e-6).permute(0, 3, 1, 2)
    torch.testing.assert_close(norm(x), expected)


@pytest.mark.parametrize(
    ("name", "belongs"),
    [
        ("tracker.model.maskmem_backbone.pix_feat_proj.weight", True),
        ("detector.backbone.vision_backbone.propagation_convs.0.conv_1x1.weight", True),
        ("detector.backbone.vision_backbone.interactive_convs.2.dconv_2x2_1.bias", True),
        ("detector.backbone.vision_backbone.convs.0.conv_1x1.weight", False),
        ("tracker_model.mask_decoder.conv_s0.bias", False),
        ("tracker_neck.convs.0.conv_1x1.weight", False),
        ("detector.text_projection.weight", False),
    ],
)
def test_is_sam3_multiplex_tensor_selects_tracker_and_neck_heads(name, belongs):
    assert is_sam3_multiplex_tensor(name) is belongs


NATIVE_NECK_MEMBER = {
    "scale_layers.0": "dconv_2x2_0",
    "scale_layers.2": "dconv_2x2_1",
    "proj1": "conv_1x1",
    "proj2": "conv_3x3",
}


def native_checkpoint(tracker, neck):
    weights = [(f"tracker.model.{name}", tensor.clone()) for name, tensor in tracker.state_dict().items()]
    for name, tensor in neck.state_dict().items():
        head, layer, *member, kind = name.split(".")
        native = NATIVE_NECK_MEMBER[".".join(member)]
        weights.append((f"detector.backbone.vision_backbone.{head}.{layer}.{native}.{kind}", tensor.clone()))
    return weights


def test_load_multiplex_weights_maps_native_names_and_rejects_bad_checkpoints():
    config, source = _tiny_tracker()
    source_neck = Sam3MultiplexTrackerNeck(config, vit_hidden_size=32)
    weights = native_checkpoint(source, source_neck)
    torch.manual_seed(7)
    _, target = _tiny_tracker()
    target_neck = Sam3MultiplexTrackerNeck(config, vit_hidden_size=32)

    loaded_tracker, loaded_neck = load_sam3_multiplex_weights(
        target, target_neck, iter(weights + [("detector.text_projection.weight", torch.zeros(1))])
    )

    assert loaded_tracker == set(source.state_dict()) and loaded_neck == set(source_neck.state_dict())
    for name, tensor in source.state_dict().items():
        assert torch.equal(target.state_dict()[name], tensor)
    for name, tensor in source_neck.state_dict().items():
        assert torch.equal(target_neck.state_dict()[name], tensor)

    with pytest.raises(ValueError, match="unknown parameter"):
        load_sam3_multiplex_weights(target, target_neck, weights + [("tracker.model.not_a_parameter", torch.zeros(1))])
    name, tensor = weights[0]
    with pytest.raises(ValueError, match="shape"):
        load_sam3_multiplex_weights(target, target_neck, [(name, torch.zeros(*tensor.shape, 1))] + weights[1:])
    with pytest.raises(ValueError, match="no weights for the tracker"):
        load_sam3_multiplex_weights(target, target_neck, weights[1:])
