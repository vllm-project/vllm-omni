# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import math
from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.models.sam3 import sam3_multiplex_video as video_module
from vllm_omni.diffusion.models.sam3.sam3_model import Sam3DetectorOutput, Sam3VisionOutput
from vllm_omni.diffusion.models.sam3.sam3_multiplex_tracker import (
    MultiplexState,
    Sam3MultiplexFrameFeatures,
    Sam3MultiplexFrameOutput,
    Sam3MultiplexTracker,
    Sam3MultiplexTrackerConfig,
)
from vllm_omni.diffusion.models.sam3.sam3_multiplex_video import (
    Sam3MultiplexVideoConfig,
    Sam3MultiplexVideoFrameOutput,
    Sam3MultiplexVideoSegmenter,
    Sam3MultiplexVideoState,
    _Group,
    mask_iom,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SIZE = 16


def make_segmenter(**overrides) -> Sam3MultiplexVideoSegmenter:
    segmenter = object.__new__(Sam3MultiplexVideoSegmenter)
    segmenter.config = Sam3MultiplexVideoConfig(**overrides)
    return segmenter


def make_state() -> Sam3MultiplexVideoState:
    return Sam3MultiplexVideoState(num_frames=100, video_height=SIZE, video_width=SIZE, dtype=torch.float32)


def box_mask(y0: int, y1: int, x0: int, x1: int, value: float = 5.0) -> torch.Tensor:
    mask = torch.full((SIZE, SIZE), -value)
    mask[y0:y1, x0:x1] = value
    return mask


def test_associate_uses_iom_and_flags_new_unmatched_and_empty():
    segmenter = make_segmenter()
    trk = torch.stack([box_mask(0, 8, 0, 8), box_mask(8, 16, 8, 16), torch.full((SIZE, SIZE), -5.0)])
    det = torch.stack([box_mask(1, 3, 1, 3), box_mask(0, 2, 12, 16)])
    new, unmatched, det_to_trk, trk_to_det, empty = segmenter._associate(det, torch.tensor([0.9, 0.9]), trk)
    assert new == [1]
    assert unmatched == [1]
    assert empty == [2]
    assert det_to_trk[0] == [0] and det_to_trk[1] == []
    assert trk_to_det == {0: 0}


def test_associate_drops_ambiguous_recondition_matches():
    segmenter = make_segmenter()
    trk = torch.stack([box_mask(0, 8, 0, 8), box_mask(0, 8, 0, 8)])
    det = box_mask(0, 8, 0, 8).unsqueeze(0)
    _, _, det_to_trk, trk_to_det, _ = segmenter._associate(det, torch.tensor([0.95]), trk)
    assert det_to_trk[0] == [0, 1]
    assert trk_to_det == {}


def test_hotstart_removes_objects_unmatched_too_often_only_within_the_delay():
    segmenter = make_segmenter()
    state = make_state()
    state.obj_first_frame = {0: 0, 1: 0}
    removed: set[int] = set()
    for frame in range(1, 8):
        removed = segmenter._hotstart(state, frame, [0, 1], {}, [0])
    assert removed == set()
    assert segmenter._hotstart(state, 8, [0, 1], {}, [0]) == {0}
    state2 = make_state()
    state2.obj_first_frame = {0: 0}
    state2.unmatch_count = {0: 8}
    assert segmenter._hotstart(state2, 20, [0], {}, []) == set()


def test_hotstart_duplicates_only_remove_the_later_born_object():
    segmenter = make_segmenter()
    state = make_state()
    state.obj_first_frame = {0: 0, 1: 3, 2: 3}
    for frame in range(4, 12):
        removed = segmenter._hotstart(state, frame, [0, 1, 2], {0: [0, 1, 2]}, [])
    assert removed == {1, 2}
    state = make_state()
    state.obj_first_frame = {0: 3, 1: 3}
    for frame in range(4, 12):
        removed = segmenter._hotstart(state, frame, [0, 1], {0: [0, 1]}, [])
    assert removed == set()


def test_confirmation_needs_three_consecutive_matches_and_resets_on_a_miss():
    segmenter = make_segmenter()
    state = make_state()
    state.obj_first_frame = {0: 0}
    segmenter._update_confirmation(state, 0, [], {}, [0], set())
    assert state.consecutive_det[0] == 1
    state.groups = [_Group(MultiplexState([[0, -1]]), [0])]
    segmenter._update_confirmation(state, 1, [0], {0: [0]}, [], set())
    assert 0 not in state.confirmed and state.unconfirmed_per_frame[1] == {0}
    segmenter._update_confirmation(state, 2, [0], {}, [], set())
    assert state.consecutive_det[0] == 0
    for frame in (3, 4, 5):
        segmenter._update_confirmation(state, frame, [0], {0: [0]}, [], set())
    assert 0 in state.confirmed and state.unconfirmed_per_frame[5] == set()


def frame_output(num_objects: int, buckets: int, multiplex: int = 3) -> Sam3MultiplexFrameOutput:
    return Sam3MultiplexFrameOutput(
        pred_masks=torch.arange(num_objects, dtype=torch.float32).view(-1, 1, 1, 1),
        pred_masks_high_res=None,
        object_score_logits=torch.arange(num_objects, dtype=torch.float32).view(-1, 1),
        ious=None,
        obj_ptr=torch.zeros(buckets, multiplex, 4),
        image_features=torch.zeros(1, 2, 4),
        image_pos_enc=torch.zeros(1, 2, 4),
        maskmem_features=torch.arange(buckets, dtype=torch.float32).view(buckets, 1, 1, 1),
        conditioning_objects=frozenset(range(num_objects)),
    )


def test_remove_objects_drops_empty_groups_slices_memory_and_renumbers():
    segmenter = make_segmenter()
    state = make_state()
    first = _Group(MultiplexState([[0, 1, 2], [3, -1, -1]]), [10, 11, 12, 13])
    first.non_cond[5] = frame_output(4, 2)
    first.non_cond[5].conditioning_objects = frozenset({0, 2, 3})
    first.non_cond[4] = frame_output(4, 2)
    second = _Group(MultiplexState([[0, -1, -1]]), [20])
    second.non_cond[5] = frame_output(1, 1)
    state.groups = [first, second]
    segmenter._remove_objects(state, 5, {11, 13, 20})
    assert [g.obj_ids for g in state.groups] == [[10, 12]]
    group = state.groups[0]
    assert group.mux.num_buckets == 1 and group.mux.num_objects == 2
    assert group.mux.assignments == [[0, -1116, 1]]
    for frame in (4, 5):
        assert group.non_cond[frame].maskmem_features.flatten().tolist() == [0.0]
        assert group.non_cond[frame].obj_ptr.shape[0] == 1
    current = group.non_cond[5]
    assert current.pred_masks.flatten().tolist() == [0.0, 2.0]
    assert current.conditioning_objects == frozenset({0, 1})


def test_postprocess_hides_unconfirmed_objects_and_resolves_overlaps_by_score():
    segmenter = make_segmenter()
    state = make_state()
    masks = {
        0: box_mask(0, 8, 0, 8).unsqueeze(0),
        1: box_mask(4, 12, 4, 12).unsqueeze(0),
        2: box_mask(12, 16, 0, 4).unsqueeze(0),
    }
    out = Sam3MultiplexVideoFrameOutput(
        frame_idx=0,
        obj_id_to_mask=masks,
        obj_id_to_score={0: 0.9, 1: 0.8, 2: 0.7},
        obj_id_to_tracker_score={0: 0.6, 1: 0.9, 2: 0.9},
        hidden_obj_ids={2},
    )
    result = segmenter.postprocess(state, out)
    assert result["object_ids"].tolist() == [0, 1]
    assert result["masks"][0, 4:8, 4:8].sum() == 0 and result["masks"][1, 4:8, 4:8].all()
    assert result["boxes"][0].tolist() == [0.0, 0.0, 7.0, 7.0]


class _StubTracker:
    image_size = 8
    multiplex_count = 3

    def mask_as_output(self, interactive_features, interactive_high_res, masks):
        count = masks.shape[0]
        return {
            "low_res_masks": torch.zeros(count, 1, 4, 4),
            "high_res_masks": torch.zeros(count, 1, 12, 12),
            "object_score_logits": torch.full((count, 1), 10.0),
            "obj_ptr": torch.ones(count, 4),
        }

    def encode_memory(self, image_features, masks, scores, mux, conditioning=frozenset()):
        assert masks.shape[0] == scores.shape[0] == mux.num_objects
        return torch.zeros(mux.num_buckets, 1, 1, 1)


def test_objects_added_to_a_group_can_be_removed_on_the_same_frame():
    segmenter = make_segmenter()
    segmenter.tracker = _StubTracker()
    state = make_state()
    state.features = type("Features", (), {"interactive_features": None, "interactive_high_res": None})()
    group = _Group(MultiplexState([[0, 1, -1]]), [0, 1])
    out = frame_output(2, 1)
    out.pred_masks = torch.zeros(2, 1, 4, 4)
    out.pred_masks_high_res = torch.zeros(2, 1, 8, 8)
    out.ious = torch.ones(2, 3)
    group.non_cond[4] = out
    state.groups = [group]
    segmenter._add_objects(state, 4, [5], torch.zeros(1, 4, 4))
    assert group.obj_ids == [0, 1, 5] and group.mux.num_objects == 3
    assert out.pred_masks.shape[0] == out.pred_masks_high_res.shape[0] == out.object_score_logits.shape[0] == 3
    segmenter._remove_objects(state, 4, {1})
    assert group.obj_ids == [0, 5]
    assert out.pred_masks.shape[0] == out.pred_masks_high_res.shape[0] == out.object_score_logits.shape[0] == 2


Rect = tuple[int, int, int, int]


@dataclass(frozen=True)
class Scene:
    grid: int
    num_frames: int
    rects: dict[str, Rect]
    detected: dict[str, dict[int, float]]
    a_drifted: Rect
    a_exact_frames: frozenset[int]

    @property
    def labels(self) -> list[str]:
        return list(self.rects)


SCENE = Scene(
    grid=24,
    num_frames=24,
    rects={
        "A": (4, 10, 4, 10),
        "B": (14, 20, 4, 10),
        "C": (4, 10, 14, 20),
        "E": (14, 20, 14, 20),
        "F": (11, 15, 11, 15),
        "H": (20, 23, 10, 16),
        "D": (0, 1, 10, 14),
        "G": (20, 23, 0, 3),
    },
    detected={
        "A": dict.fromkeys(range(24), 0.9),
        "B": dict.fromkeys((f for f in range(24) if f != 8), 0.9),
        "C": dict.fromkeys(range(3, 9), 0.9),
        "E": {5: 0.9},
        "F": dict.fromkeys(range(14, 24), 0.9),
        "H": {20: 0.9, 21: 0.9},
        "D": dict.fromkeys(range(6, 10), 0.9),
        "G": dict.fromkeys(range(4, 21), 0.6),
    },
    a_drifted=(4, 10, 5, 11),
    a_exact_frames=frozenset({0, 1, 16, 17}),
)


def rect_mask(rect: Rect | None) -> torch.Tensor:
    mask = torch.full((SCENE.grid, SCENE.grid), -5.0)
    if rect is not None:
        y0, y1, x0, x1 = rect
        mask[y0:y1, x0:x1] = 5.0
    return mask


class ScriptedDetector:
    def __init__(self):
        self.batches: list[int] = []
        self.vision_encoder = self._encode

    def _encode(self, pixel_values):
        self.batches.append(pixel_values.shape[0])
        return Sam3VisionOutput(fpn_hidden_states=(), fpn_position_encoding=(), last_hidden_state=pixel_values)

    def detect(self, vision, prompt, prompt_mask):
        frames = vision.last_hidden_state[:, 0].long().tolist()
        labels, grid = SCENE.labels, SCENE.grid
        logits = torch.full((len(frames), len(labels)), -20.0)
        masks = torch.full((len(frames), len(labels), grid, grid), -5.0)
        boxes = torch.tensor([0.4, 0.4, 0.6, 0.6]).repeat(len(frames), len(labels), 1)
        for b, frame in enumerate(frames):
            for q, label in enumerate(labels):
                score = SCENE.detected[label].get(frame)
                if score is not None:
                    y0, y1, x0, x1 = SCENE.rects[label]
                    logits[b, q] = math.log(score / (1 - score))
                    masks[b, q] = rect_mask(SCENE.rects[label])
                    boxes[b, q] = torch.tensor([x0, y0, x1, y1]) / grid
        return Sam3DetectorOutput(
            pred_masks=masks,
            pred_boxes=boxes,
            pred_logits=logits,
            presence_logits=torch.full((len(frames), 1), 20.0),
            semantic_seg=torch.zeros(0),
        )


def scripted_neck(hidden, tracker):
    frame = hidden.float().view(-1, 1, 1)
    return Sam3MultiplexFrameFeatures(frame, (frame, frame), frame, (frame, frame), torch.zeros(1, 1, 1))


class ScriptedTracker(Sam3MultiplexTracker):
    def __init__(self):
        hidden = 8
        super().__init__(
            Sam3MultiplexTrackerConfig(
                hidden_dim=hidden,
                multiplex_count=3,
                image_size=56,
                mask_downsampler_embed_dim=hidden,
                mask_downsampler_interpolation_size=64,
                memory_fuser_embed_dim=hidden,
                memory_encoder_hidden_size=hidden,
                memory_encoder_output_channels=hidden,
                memory_attention_hidden_size=hidden,
                memory_attention_num_attention_heads=2,
                memory_attention_num_layers=1,
                memory_attention_feed_forward_hidden_size=16,
                memory_attention_rope_feat_sizes=[4, 4],
            )
        )
        self.encoded: list[tuple[int, tuple[bool, ...]]] = []
        self._next_heads: dict[str, torch.Tensor] | None = None

    def _heads(self, masks, labels, fresh):
        count = len(labels)
        pointer = torch.zeros(count, self.hidden_dim)
        pointer[:, 0], pointer[:, 1] = torch.tensor(labels, dtype=torch.float32), float(fresh)
        return {
            "low_res_masks": masks.unsqueeze(1),
            "high_res_masks": torch.zeros(count, 1, self.image_size, self.image_size),
            "ious": torch.ones(count, 3),
            "object_score_logits": torch.full((count, 1), 10.0),
            "obj_ptr": pointer,
        }

    def mask_as_output(self, interactive_features, interactive_high_res_features, masks):
        frame = int(interactive_features.flatten()[0])
        names = [label for label in SCENE.labels if frame in SCENE.detected[label]]
        given = F.avg_pool2d(masks.float(), 4)[:, 0] > 0.5
        scripted = torch.stack([rect_mask(SCENE.rects[name]) > 0 for name in names])
        labels = [SCENE.labels.index(names[i]) for i in mask_iom(given, scripted).argmax(dim=1).tolist()]
        return self._heads(torch.where(given, 5.0, -5.0), labels, fresh=True)

    def memory_conditioned_features(
        self, frame_idx, image_features, image_pos_enc, cond_outputs, non_cond_outputs, num_frames, state, reverse=False
    ):
        previous = max(f for f in (*cond_outputs, *non_cond_outputs) if f < frame_idx)
        out = cond_outputs[previous] if previous in cond_outputs else non_cond_outputs[previous]
        rects, labels = [], []
        for label, fresh in state.demux(out.obj_ptr)[:, :2].tolist():
            name = SCENE.labels[int(label)]
            rect = SCENE.rects[name]
            if name == "A" and not fresh:
                rect = SCENE.a_drifted
            if (name, frame_idx) in {("B", 8), ("C", 9)}:
                rect = None
            if name == "C" and frame_idx >= 10:
                rect = SCENE.rects["B"]
            rects.append(rect_mask(rect))
            labels.append(int(label))
        self._next_heads = self._heads(torch.stack(rects), labels, fresh=False)
        return image_features

    def propagate_heads(self, pix_feat_with_mem, high_res_features, state):
        return self._next_heads

    def encode_memory(self, image_features, high_res_masks, object_score_logits, state, conditioning_objects=()):
        assert high_res_masks.shape[0] == object_score_logits.shape[0] == state.num_objects
        masks = (high_res_masks.flatten(1) > 0).any(1).tolist()
        self.encoded.append((int(image_features.flatten()[0]), tuple(masks)))
        return torch.zeros(state.num_buckets, 1, 1, 1)


def run_scripted_scene(monkeypatch, **config):
    monkeypatch.setattr(video_module, "TRACKER_INPUT_MASK_SIZE", 96)
    detector, tracker = ScriptedDetector(), ScriptedTracker()
    segmenter = Sam3MultiplexVideoSegmenter(
        Sam3MultiplexVideoConfig(low_res_mask_size=SCENE.grid, **config), detector, tracker, scripted_neck
    )
    state = Sam3MultiplexVideoState(
        num_frames=SCENE.num_frames, video_height=SCENE.grid, video_width=SCENE.grid, dtype=torch.float32
    )
    state.prompt_features = (torch.zeros(1, 2, 4), torch.ones(1, 2, dtype=torch.bool))
    outs = list(segmenter.propagate(state, (torch.full((1, 1), float(i)) for i in range(SCENE.num_frames))))
    return detector, tracker, state, outs, [segmenter.postprocess(state, out) for out in outs]


def test_max_num_objects_defaults_to_128_and_stops_births_beyond_the_cap(monkeypatch):
    assert Sam3MultiplexVideoConfig().max_num_objects == 128
    _, _, state, _, results = run_scripted_scene(monkeypatch, max_num_objects=2)
    assert state.obj_first_frame == {0: 0, 1: 0}
    assert all(len(result["object_ids"]) <= 2 for result in results)


def test_scripted_video_end_to_end(monkeypatch):
    detector, tracker, state, outs, results = run_scripted_scene(monkeypatch)
    num_frames = SCENE.num_frames

    A, B, C, E, F_, H = range(6)
    assert [out.frame_idx for out in outs] == list(range(num_frames))
    assert detector.batches == [16, 8]

    visible = [result["object_ids"].tolist() for result in results]
    assert visible == [[A] if y == 8 else [A, B] for y in range(14)] + [[A, B, F_]] * 10

    for y, result in enumerate(results):
        rect = SCENE.rects["A"] if y in SCENE.a_exact_frames else SCENE.a_drifted
        assert torch.equal(result["masks"][0], rect_mask(rect) > 0)

    assert state.unconfirmed_per_frame[0] == {A, B} and state.unconfirmed_per_frame[1] == set()
    assert state.confirmed == {A, B, C, F_}

    assert state.obj_first_frame == {A: 0, B: 0, C: 3, E: 5, F_: 14, H: 20}
    assert state.unmatch_count[E] == 8 and state.overlap_count[(B, C)] == 8
    assert state.hotstart_removed == {C, E}
    assert all(E in outs[y].hidden_obj_ids for y in range(5, num_frames))
    assert all(C in outs[y].hidden_obj_ids for y in range(3, num_frames))
    assert all(H in outs[y].obj_id_to_mask and H in outs[y].hidden_obj_ids for y in range(20, num_frames))

    assert [g.obj_ids for g in state.groups] == [[A, B], [F_, H]]
    assert [g.mux.assignments for g in state.groups] == [[[0, 1, -1116]], [[0, 1, -1]]]

    group1 = {frame: [m for f, m in tracker.encoded if f == frame and len(m) == 3] for frame in (7, 8, 9, 10)}
    assert group1 == {
        7: [(True,) * 3],
        8: [(True, False, True)],
        9: [(True, True, False)],
        10: [(True, True, False)],
    }
