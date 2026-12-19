# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torchvision.ops import masks_to_boxes

from vllm_omni.diffusion.models.sam3.sam3_model import Sam3Detector, _fields
from vllm_omni.diffusion.models.sam3.sam3_multiplex_tracker import (
    MultiplexState,
    Sam3MultiplexFrameFeatures,
    Sam3MultiplexFrameOutput,
    Sam3MultiplexTracker,
    Sam3MultiplexTrackerNeck,
)
from vllm_omni.diffusion.models.sam3.sam3_video import (
    _non_overlapping,
    _object_wise_non_overlapping,
    _suppress_shrinkage,
    generic_nms,
    mask_iou,
)

NO_OBJ_LOGIT = -10.0
NEVER_OCCLUDED = -1
REMOVED_OBJECT_OCCLUSION = 100000
REMOVED_SCORE = -1e4
TRACKER_INPUT_MASK_SIZE = 1152


@dataclass
class Sam3MultiplexVideoConfig:
    low_res_mask_size: int = 288
    score_threshold_detection: float = 0.4
    det_nms_thresh: float = 0.1
    assoc_iou_thresh: float = 0.1
    trk_assoc_iou_thresh: float = 0.5
    new_det_thresh: float = 0.65
    high_conf_thresh: float = 0.8
    recondition_iom_thresh: float = 0.5
    recondition_every_nth_frame: int = 16
    hotstart_delay: int = 15
    hotstart_unmatch_thresh: int = 8
    hotstart_dup_thresh: int = 8
    suppress_overlapping_based_on_recent_occlusion_threshold: float = 0.7
    boundary_margin: float = 0.025
    max_num_objects: int = 128
    masklet_confirmation_consecutive_det_thresh: int = 3
    unconfirmed_lookahead: int = 2
    detection_batch_size: int = 16

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> Sam3MultiplexVideoConfig:
        return cls(**_fields(cls, values))


def mask_iom(masks_a: torch.Tensor, masks_b: torch.Tensor) -> torch.Tensor:
    flat_a = masks_a.flatten(1).to(torch.float32)
    flat_b = masks_b.flatten(1).to(torch.float32)
    intersection = flat_a @ flat_b.T
    smaller = torch.minimum(flat_a.sum(1)[:, None], flat_b.sum(1)[None, :])
    return intersection / smaller.clamp(min=1)


def _best_unambiguous_match(metric: torch.Tensor, thresh: float) -> tuple[torch.Tensor, torch.Tensor]:
    recondition = metric.clone()
    strong = recondition >= thresh
    recondition[:, strong.sum(dim=0) > 1] = 0
    strong = recondition >= thresh
    recondition[strong.sum(dim=1) > 1] = 0
    return recondition.max(dim=1)


def _append_mask_output(out, heads: dict, image_size: int) -> None:
    new_masks = F.interpolate(heads["high_res_masks"], size=(image_size, image_size), mode="bilinear")
    out.pred_masks = torch.cat([out.pred_masks, heads["low_res_masks"].to(out.pred_masks.dtype)])
    out.pred_masks_high_res = torch.cat([out.pred_masks_high_res, new_masks.to(out.pred_masks_high_res.dtype)])
    out.object_score_logits = torch.cat([out.object_score_logits, heads["object_score_logits"]])
    out.ious = None


@dataclass
class _Group:
    mux: MultiplexState
    obj_ids: list[int]
    cond: dict[int, Sam3MultiplexFrameOutput] = field(default_factory=dict)
    non_cond: dict[int, Sam3MultiplexFrameOutput] = field(default_factory=dict)

    def frame(self, frame_idx: int) -> Sam3MultiplexFrameOutput:
        return self.cond[frame_idx] if frame_idx in self.cond else self.non_cond[frame_idx]


@dataclass
class Sam3MultiplexVideoState:
    num_frames: int
    video_height: int
    video_width: int
    dtype: torch.dtype
    prompt_features: tuple[torch.Tensor, torch.Tensor] | None = None
    groups: list[_Group] = field(default_factory=list)
    max_obj_id: int = -1
    obj_id_to_score: dict[int, float] = field(default_factory=dict)
    score_frame_wise: dict[int, dict[int, float]] = field(default_factory=dict)
    obj_first_frame: dict[int, int] = field(default_factory=dict)
    unmatch_count: dict[int, int] = field(default_factory=dict)
    overlap_count: dict[tuple[int, int], int] = field(default_factory=dict)
    last_occluded: dict[int, int] = field(default_factory=dict)
    consecutive_det: dict[int, int] = field(default_factory=dict)
    confirmed: set[int] = field(default_factory=set)
    hotstart_removed: set[int] = field(default_factory=set)
    unconfirmed_per_frame: dict[int, set[int]] = field(default_factory=dict)
    features: Sam3MultiplexFrameFeatures | None = None
    detections: dict[str, torch.Tensor] | None = None
    prefetched: dict[int, tuple[dict[str, torch.Tensor], Sam3MultiplexFrameFeatures]] = field(default_factory=dict)

    @property
    def obj_ids(self) -> list[int]:
        return [obj_id for group in self.groups for obj_id in group.obj_ids]


@dataclass
class Sam3MultiplexVideoFrameOutput:
    frame_idx: int
    obj_id_to_mask: dict[int, torch.Tensor]
    obj_id_to_score: dict[int, float]
    obj_id_to_tracker_score: dict[int, float]
    hidden_obj_ids: set[int] = field(default_factory=set)


class Sam3MultiplexVideoSegmenter:
    def __init__(
        self,
        config: Sam3MultiplexVideoConfig,
        detector: Sam3Detector,
        tracker: Sam3MultiplexTracker,
        tracker_neck: Sam3MultiplexTrackerNeck,
    ):
        self.config = config
        self.detector = detector
        self.tracker = tracker
        self.tracker_neck = tracker_neck
        self.memory_horizon = max(tracker.num_maskmem, tracker.config.max_object_pointers_in_encoder)

    def _prefetch(self, state: Sam3MultiplexVideoState, start: int, pixel_values: torch.Tensor) -> None:
        vision = self.detector.vision_encoder(pixel_values)
        features = self.tracker_neck(vision.last_hidden_state, self.tracker)
        batch = pixel_values.shape[0]
        prompt, prompt_mask = state.prompt_features
        out = self.detector.detect(vision, prompt.expand(batch, -1, -1), prompt_mask.expand(batch, -1))
        probs = out.pred_logits.sigmoid() * out.presence_logits.sigmoid()
        for i in range(batch):
            detections = self._select_detections(probs[i], out.pred_masks[i], out.pred_boxes[i])
            state.prefetched[start + i] = (detections, features.frame(i))

    def _select_detections(self, probs, masks, boxes) -> dict[str, torch.Tensor]:
        cfg = self.config
        valid = probs > cfg.score_threshold_detection
        if cfg.det_nms_thresh > 0 and valid.any():
            candidate = torch.where(valid)[0]
            binary = masks[candidate] > 0
            kept = generic_nms(mask_iom(binary, binary), probs[candidate], cfg.det_nms_thresh)
            keep = torch.zeros_like(valid)
            keep[candidate[kept]] = True
            valid = keep
        center = (boxes[:, :2] + boxes[:, 2:]) / 2
        inside = ((center > cfg.boundary_margin) & (center < 1 - cfg.boundary_margin)).all(dim=1)
        index = torch.where(valid & inside)[0]
        return {"mask": masks[index], "scores": probs[index].float(), "bbox": boxes[index]}

    def _propagate(self, state: Sam3MultiplexVideoState, frame_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        size = self.config.low_res_mask_size
        feats = state.features
        masks, scores = [], []
        for group in state.groups:
            out = self.tracker.track_frame(
                frame_idx,
                feats.propagation_features,
                feats.propagation_pos,
                feats.propagation_high_res,
                group.cond,
                group.non_cond,
                state.num_frames,
                group.mux,
                run_memory_encoder=False,
            )
            group.non_cond[frame_idx] = out
            masks.append(out.pred_masks[:, 0])
            scores.append(out.object_score_logits[:, 0])
        if not masks:
            device = feats.propagation_features.device
            return torch.zeros(0, size, size, device=device), torch.zeros(0, device=device)
        return torch.cat(masks), torch.cat(scores)

    def _associate(self, det_masks, det_scores, trk_masks):
        cfg = self.config
        num_det, num_trk = det_masks.size(0), trk_masks.size(0)
        trk_binary = trk_masks > 0
        trk_nonempty = trk_binary.any(dim=(1, 2))
        if num_trk == 0:
            return list(range(num_det)), [], {}, {}, []
        if num_det == 0:
            return [], torch.where(trk_nonempty)[0].tolist(), {}, {}, torch.where(~trk_nonempty)[0].tolist()
        metric = mask_iom(det_masks > 0, trk_binary)
        matched = (metric >= cfg.trk_assoc_iou_thresh).any(dim=0)
        unmatched = torch.where(trk_nonempty & ~matched)[0].tolist()
        empty = torch.where(~trk_nonempty)[0].tolist()
        is_new = (det_scores >= cfg.new_det_thresh) & ~(metric >= cfg.assoc_iou_thresh).any(dim=1)
        new_inds = torch.where(is_new)[0].tolist()
        det_to_trk = {d: torch.where(metric[d] >= cfg.assoc_iou_thresh)[0].tolist() for d in range(num_det)}

        best_value, best_trk = _best_unambiguous_match(metric, cfg.recondition_iom_thresh)
        high = (det_scores >= cfg.high_conf_thresh) & ~is_new & (best_value >= cfg.recondition_iom_thresh)
        trk_to_det = {int(best_trk[d]): d for d in torch.where(high)[0].tolist()}
        return new_inds, unmatched, det_to_trk, trk_to_det, empty

    def _hotstart(self, state, frame_idx, trk_obj_ids, det_to_trk, unmatched) -> set[int]:
        cfg = self.config
        for position in unmatched:
            obj_id = trk_obj_ids[position]
            state.unmatch_count[obj_id] = state.unmatch_count.get(obj_id, 0) + 1
        for positions in det_to_trk.values():
            for a in range(len(positions)):
                for b in range(a + 1, len(positions)):
                    pair = (trk_obj_ids[positions[a]], trk_obj_ids[positions[b]])
                    state.overlap_count[pair] = state.overlap_count.get(pair, 0) + 1
        removed: set[int] = set()
        for obj_id in trk_obj_ids:
            if state.obj_first_frame[obj_id] <= frame_idx - cfg.hotstart_delay:
                continue
            if state.unmatch_count.get(obj_id, 0) >= cfg.hotstart_unmatch_thresh:
                removed.add(obj_id)
                continue
            for earlier in trk_obj_ids:
                if state.obj_first_frame[earlier] < state.obj_first_frame[obj_id] and (
                    state.overlap_count.get((earlier, obj_id), 0) >= cfg.hotstart_dup_thresh
                ):
                    removed.add(obj_id)
                    break
        return removed

    def _recondition(self, state, frame_idx, trk_obj_ids, trk_masks, trk_scores, det_masks, trk_to_det) -> set[int]:
        confident = {p: d for p, d in trk_to_det.items() if trk_scores[p].sigmoid() > self.config.high_conf_thresh}
        if not confident:
            return set()
        positions = list(confident)
        det = det_masks[[confident[p] for p in positions]]
        trk = trk_masks[positions]
        trk_masks[positions] = torch.where((det > 0) == (trk > 0), trk, det)
        inputs = F.interpolate(
            det.unsqueeze(1), size=(TRACKER_INPUT_MASK_SIZE, TRACKER_INPUT_MASK_SIZE), mode="bilinear"
        )
        feats = state.features
        heads = self.tracker.mask_as_output(
            feats.interactive_features, feats.interactive_high_res, (inputs > 0).float()
        )
        offset = 0
        for group in state.groups:
            rows = [(i, p - offset) for i, p in enumerate(positions) if offset <= p < offset + len(group.obj_ids)]
            offset += len(group.obj_ids)
            if not rows:
                continue
            out = group.frame(frame_idx)
            src = torch.tensor([i for i, _ in rows], device=trk_masks.device)
            dst = torch.tensor([j for _, j in rows], device=trk_masks.device)
            obj_ptr = group.mux.demux(out.obj_ptr).clone()
            obj_ptr[dst] = heads["obj_ptr"][src].to(obj_ptr.dtype)
            out.obj_ptr = group.mux.mux(obj_ptr)
            out.object_score_logits = out.object_score_logits.clone()
            out.object_score_logits[dst] = heads["object_score_logits"][src].to(out.object_score_logits.dtype)
            out.conditioning_objects = out.conditioning_objects | frozenset(dst.tolist())
        return {trk_obj_ids[p] for p in positions}

    def _suppress_recently_occluded(self, state, frame_idx, trk_obj_ids, trk_masks, newly_removed) -> None:
        binary = trk_masks > 0
        last = torch.tensor(
            [
                REMOVED_OBJECT_OCCLUSION if o in newly_removed else state.last_occluded.get(o, NEVER_OCCLUDED)
                for o in trk_obj_ids
            ],
            device=binary.device,
        )
        to_suppress = torch.zeros(len(trk_obj_ids), dtype=torch.bool, device=binary.device)
        if len(trk_obj_ids) > 1:
            overlapping = torch.triu(
                mask_iou(binary, binary) >= self.config.suppress_overlapping_based_on_recent_occlusion_threshold,
                diagonal=1,
            )
            last_i, last_j = last.unsqueeze(1), last.unsqueeze(0)
            suppress_i = overlapping & (last_i > last_j) & (last_j > -1)
            suppress_j = overlapping & (last_j > last_i) & (last_i > -1)
            to_suppress = suppress_i.any(dim=1) | suppress_j.any(dim=0)
        occluded = ~binary.any(dim=(-1, -2)) | to_suppress
        new_last = torch.where(occluded, frame_idx, last).tolist()
        state.last_occluded = {o: v for o, v in zip(trk_obj_ids, new_last)}
        for o in newly_removed:
            state.last_occluded.pop(o, None)
        trk_masks[to_suppress] = NO_OBJ_LOGIT

    def _update_memories(self, state, frame_idx, trk_masks) -> None:
        masks = F.interpolate(trk_masks.unsqueeze(1), size=(TRACKER_INPUT_MASK_SIZE,) * 2, mode="bilinear")
        masks = _suppress_shrinkage(masks)
        scores = torch.where((masks > 0).any(dim=(-1, -2)), 10.0, -10.0)
        feats = state.features
        offset = 0
        for group in state.groups:
            count = len(group.obj_ids)
            out = group.frame(frame_idx)
            out.maskmem_features = self.tracker.encode_memory(
                feats.propagation_features,
                masks[offset : offset + count],
                scores[offset : offset + count],
                group.mux,
                out.conditioning_objects,
            )
            offset += count

    def _add_objects(self, state, frame_idx, obj_ids: list[int], det_masks: torch.Tensor) -> None:
        feats = state.features
        inputs = F.interpolate(det_masks.unsqueeze(1), size=(TRACKER_INPUT_MASK_SIZE,) * 2, mode="bilinear")
        inputs = (inputs > 0).to(state.dtype)
        count = len(obj_ids)
        fitting = [g for g in state.groups if g.mux.num_free_slots >= count]
        if not fitting:
            multiplex = self.tracker.multiplex_count
            assignments = [
                [i if i < count else -1 for i in range(start, start + multiplex)]
                for start in range(0, count, multiplex)
            ]
            mux = MultiplexState(assignments, device=inputs.device, dtype=state.dtype)
            group = _Group(mux, list(obj_ids))
            group.cond[frame_idx] = self.tracker.conditioning_frame(
                feats.propagation_features,
                feats.propagation_pos,
                feats.interactive_features,
                feats.interactive_high_res,
                inputs,
                mux,
            )
            state.groups.append(group)
            return
        group = min(fitting, key=lambda g: g.mux.num_free_slots)
        out = group.frame(frame_idx)
        heads = self.tracker.mask_as_output(feats.interactive_features, feats.interactive_high_res, inputs)
        first = len(group.obj_ids)
        old_ptr = group.mux.demux(out.obj_ptr)
        group.mux.add_objects(count)
        group.obj_ids.extend(obj_ids)
        _append_mask_output(out, heads, self.tracker.image_size)
        out.obj_ptr = group.mux.mux(torch.cat([old_ptr, heads["obj_ptr"].to(old_ptr.dtype)]))
        out.conditioning_objects = out.conditioning_objects | frozenset(range(first, first + count))
        self._encode_group_memory(out, group)

    def _encode_group_memory(self, out, group) -> None:
        out.maskmem_features = self.tracker.encode_memory(
            out.image_features,
            _non_overlapping(out.pred_masks_high_res),
            out.object_score_logits,
            group.mux,
            out.conditioning_objects,
        )

    def _remove_objects(self, state, frame_idx, removed: set[int]) -> None:
        for group in list(state.groups):
            indices = [i for i, obj_id in enumerate(group.obj_ids) if obj_id in removed]
            if not indices:
                continue
            kept_buckets = group.mux.remove_objects(indices)
            if not kept_buckets:
                state.groups.remove(group)
                continue
            keep = [i for i in range(len(group.obj_ids)) if i not in set(indices)]
            renumber = {old: new for new, old in enumerate(keep)}
            group.obj_ids = [group.obj_ids[i] for i in keep]
            bucket_index = torch.tensor(kept_buckets, device=group.frame(frame_idx).obj_ptr.device)
            for outputs in (group.cond, group.non_cond):
                for t, out in outputs.items():
                    out.obj_ptr = out.obj_ptr[bucket_index]
                    if out.maskmem_features is not None:
                        out.maskmem_features = out.maskmem_features[bucket_index]
                    if t == frame_idx:
                        rows = torch.tensor(keep, device=out.obj_ptr.device)
                        for name in ("pred_masks", "pred_masks_high_res", "object_score_logits", "ious"):
                            value = getattr(out, name)
                            if value is not None:
                                setattr(out, name, value[rows])
                        out.conditioning_objects = frozenset(
                            renumber[i] for i in out.conditioning_objects if i in renumber
                        )

    def _prune(self, state, frame_idx: int) -> None:
        stale = frame_idx - self.memory_horizon
        for group in state.groups:
            group.non_cond.pop(stale, None)
            out = group.frame(frame_idx) if (frame_idx in group.cond or frame_idx in group.non_cond) else None
            if out is not None:
                out.pred_masks = out.pred_masks_high_res = out.object_score_logits = out.ious = None

    def _stored_masks(self, state, frame_idx) -> tuple[torch.Tensor, torch.Tensor]:
        outs = [group.frame(frame_idx) for group in state.groups]
        return torch.cat([o.pred_masks[:, 0] for o in outs]), torch.cat([o.object_score_logits[:, 0] for o in outs])

    def step(
        self,
        state: Sam3MultiplexVideoState,
        frame_idx: int,
        pixel_values: torch.Tensor,
        replay: bool = False,
        keep_outputs: bool = False,
    ) -> Sam3MultiplexVideoFrameOutput:
        cfg = self.config
        if replay:
            det = state.detections
            trk_masks, trk_scores = self._stored_masks(state, frame_idx)
        else:
            if frame_idx not in state.prefetched:
                self._prefetch(state, frame_idx, pixel_values)
            det, state.features = state.prefetched.pop(frame_idx)
            state.detections = det
            trk_masks, trk_scores = self._propagate(state, frame_idx)
        trk_obj_ids = state.obj_ids
        det_masks, det_scores = det["mask"], det["scores"]

        new_inds, unmatched, det_to_trk, trk_to_det, empty = self._associate(det_masks, det_scores, trk_masks)
        if len(trk_obj_ids) + len(new_inds) > cfg.max_num_objects:
            keep = max(cfg.max_num_objects - len(trk_obj_ids), 0)
            top = torch.topk(det_scores[torch.tensor(new_inds, device=det_scores.device)], k=keep).indices
            new_inds = [new_inds[i] for i in top.tolist()]
        new_obj_ids = list(range(state.max_obj_id + 1, state.max_obj_id + 1 + len(new_inds)))
        newly_removed = self._hotstart(state, frame_idx, trk_obj_ids, det_to_trk, unmatched)

        if cfg.recondition_every_nth_frame > 0 and frame_idx % cfg.recondition_every_nth_frame == 0 and trk_to_det:
            self._recondition(state, frame_idx, trk_obj_ids, trk_masks, trk_scores, det_masks, trk_to_det)
        if trk_masks.size(0) > 0:
            if cfg.suppress_overlapping_based_on_recent_occlusion_threshold > 0:
                self._suppress_recently_occluded(state, frame_idx, trk_obj_ids, trk_masks, newly_removed)
            self._update_memories(state, frame_idx, trk_masks)

        frame_scores = state.score_frame_wise.setdefault(frame_idx, {})
        if new_inds:
            index = torch.tensor(new_inds, dtype=torch.long, device=det_masks.device)
            new_scores = det_scores[index].tolist()
            state.obj_id_to_score.update(zip(new_obj_ids, new_scores))
            frame_scores.update(zip(new_obj_ids, new_scores))
            state.max_obj_id = new_obj_ids[-1]
            for obj_id in new_obj_ids:
                state.obj_first_frame[obj_id] = frame_idx
            self._add_objects(state, frame_idx, new_obj_ids, det_masks[index])
        if newly_removed:
            state.hotstart_removed |= newly_removed
            for obj_id in newly_removed:
                state.obj_id_to_score[obj_id] = REMOVED_SCORE
                frame_scores[obj_id] = REMOVED_SCORE
            self._remove_objects(state, frame_idx, newly_removed)

        self._update_confirmation(state, frame_idx, trk_obj_ids, det_to_trk, new_obj_ids, newly_removed)

        obj_id_to_mask = {obj_id: mask.unsqueeze(0) for obj_id, mask in zip(trk_obj_ids, trk_masks)}
        if new_inds:
            obj_id_to_mask.update((o, m.unsqueeze(0)) for o, m in zip(new_obj_ids, det_masks[index]))
        if trk_scores.shape[0] > 0:
            frame_scores.update(zip(trk_obj_ids, trk_scores.sigmoid().tolist()))
        if not keep_outputs:
            self._prune(state, frame_idx)
        return Sam3MultiplexVideoFrameOutput(frame_idx, obj_id_to_mask, dict(state.obj_id_to_score), dict(frame_scores))

    def _update_confirmation(self, state, frame_idx, trk_obj_ids, det_to_trk, new_obj_ids, newly_removed) -> None:
        matched = {trk_obj_ids[p] for positions in det_to_trk.values() for p in positions} | set(new_obj_ids)
        for obj_id in trk_obj_ids + new_obj_ids:
            if obj_id in newly_removed:
                continue
            count = state.consecutive_det.get(obj_id, 0) + 1 if obj_id in matched else 0
            state.consecutive_det[obj_id] = count
            if count >= self.config.masklet_confirmation_consecutive_det_thresh:
                state.confirmed.add(obj_id)
        tracked = set(state.obj_ids)
        state.unconfirmed_per_frame[frame_idx] = {o for o in tracked if o not in state.confirmed}

    def propagate(
        self, state: Sam3MultiplexVideoState, frames: Iterator[torch.Tensor]
    ) -> Iterator[Sam3MultiplexVideoFrameOutput]:
        buffer: list[Sam3MultiplexVideoFrameOutput] = []
        last_frame = -1

        def release(out: Sam3MultiplexVideoFrameOutput) -> Sam3MultiplexVideoFrameOutput:
            look = min(out.frame_idx + self.config.unconfirmed_lookahead, last_frame)
            out.hidden_obj_ids = set(state.unconfirmed_per_frame.get(look, ())) | state.hotstart_removed
            return out

        frame_idx = -1
        iterator = iter(frames)
        while chunk := list(itertools.islice(iterator, self.config.detection_batch_size)):
            self._prefetch(state, frame_idx + 1, torch.cat(chunk))
            for pixel_values in chunk:
                frame_idx += 1
                last_frame = frame_idx
                if frame_idx == 0:
                    self.step(state, 0, pixel_values, keep_outputs=True)
                    out = self.step(state, 0, pixel_values, replay=True)
                else:
                    out = self.step(state, frame_idx, pixel_values)
                if self.config.hotstart_delay <= 0:
                    yield release(out)
                    continue
                buffer.append(out)
                if len(buffer) >= self.config.hotstart_delay:
                    yield release(buffer.pop(0))
        for out in buffer:
            yield release(out)

    def postprocess(
        self, state: Sam3MultiplexVideoState, out: Sam3MultiplexVideoFrameOutput
    ) -> dict[str, torch.Tensor]:
        height, width = state.video_height, state.video_width
        obj_ids = sorted(o for o in out.obj_id_to_mask if o not in out.hidden_obj_ids)
        if not obj_ids:
            return {
                "object_ids": torch.zeros(0, dtype=torch.int64),
                "scores": torch.zeros(0),
                "boxes": torch.zeros(0, 4),
                "masks": torch.zeros(0, height, width, dtype=torch.bool),
            }
        low_res = torch.cat([out.obj_id_to_mask[o] for o in obj_ids], dim=0)
        masks = F.interpolate(low_res.unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False)
        masks = masks.squeeze(1) > 0
        keep = masks.any(dim=(1, 2)).cpu()
        kept_ids = [o for o, k in zip(obj_ids, keep.tolist()) if k]
        masks = masks[keep.to(masks.device)]
        ids = torch.tensor(kept_ids, dtype=torch.int64)
        scores = torch.tensor([out.obj_id_to_score[o] for o in kept_ids])
        tracker_scores = torch.tensor([out.obj_id_to_tracker_score.get(o, 0.0) for o in kept_ids])
        boxes = masks_to_boxes(masks) if masks.shape[0] else torch.zeros(0, 4, device=masks.device)
        if masks.shape[0] > 1:
            masks = _object_wise_non_overlapping(masks.unsqueeze(1), tracker_scores.unsqueeze(1).to(masks.device))
            masks = masks.squeeze(1) > 0
        return {"object_ids": ids, "scores": scores, "boxes": boxes, "masks": masks}
