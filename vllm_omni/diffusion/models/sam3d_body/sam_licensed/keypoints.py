# SPDX-License-Identifier: LicenseRef-SAM-License
# SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
"""The 70 MHR keypoints SAM 3D Body predicts and their skeleton links.

``KEYPOINT_NAMES`` names the first 70 of the rig's 308 keypoints in output
order. ``SKELETON`` lists pairs of keypoint indices joined by a bone, for
drawing: legs, torso, arms, face, feet, then both hands.

Derived from facebookresearch/sam-3d-body, commit
b5c765a0d89d789985e186d396315e7590887b94:
  sam_3d_body/metadata/mhr70.py
Distributed under the SAM License, NOT under Apache-2.0. See LICENSE and
NOTICE in this directory.
"""

from __future__ import annotations

# fmt: off
KEYPOINT_NAMES = (
    "nose", "left-eye", "right-eye", "left-ear", "right-ear", "left-shoulder", "right-shoulder", "left-elbow",
    "right-elbow", "left-hip", "right-hip", "left-knee", "right-knee", "left-ankle", "right-ankle",
    "left-big-toe-tip", "left-small-toe-tip", "left-heel", "right-big-toe-tip", "right-small-toe-tip", "right-heel",
    "right-thumb-tip", "right-thumb-first-joint", "right-thumb-second-joint", "right-thumb-third-joint",
    "right-index-tip", "right-index-first-joint", "right-index-second-joint", "right-index-third-joint",
    "right-middle-tip", "right-middle-first-joint", "right-middle-second-joint", "right-middle-third-joint",
    "right-ring-tip", "right-ring-first-joint", "right-ring-second-joint", "right-ring-third-joint",
    "right-pinky-tip", "right-pinky-first-joint", "right-pinky-second-joint", "right-pinky-third-joint",
    "right-wrist", "left-thumb-tip", "left-thumb-first-joint", "left-thumb-second-joint", "left-thumb-third-joint",
    "left-index-tip", "left-index-first-joint", "left-index-second-joint", "left-index-third-joint",
    "left-middle-tip", "left-middle-first-joint", "left-middle-second-joint", "left-middle-third-joint",
    "left-ring-tip", "left-ring-first-joint", "left-ring-second-joint", "left-ring-third-joint", "left-pinky-tip",
    "left-pinky-first-joint", "left-pinky-second-joint", "left-pinky-third-joint", "left-wrist", "left-olecranon",
    "right-olecranon", "left-cubital-fossa", "right-cubital-fossa", "left-acromion", "right-acromion", "neck",
)
SKELETON = (
    (13, 11), (11, 9), (14, 12), (12, 10), (9, 10), (5, 9), (6, 10), (5, 6), (5, 7), (6, 8), (7, 62), (8, 41),
    (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (13, 15), (13, 16), (13, 17), (14, 18), (14, 19),
    (14, 20), (62, 45), (45, 44), (44, 43), (43, 42), (62, 49), (49, 48), (48, 47), (47, 46), (62, 53), (53, 52),
    (52, 51), (51, 50), (62, 57), (57, 56), (56, 55), (55, 54), (62, 61), (61, 60), (60, 59), (59, 58), (41, 24),
    (24, 23), (23, 22), (22, 21), (41, 28), (28, 27), (27, 26), (26, 25), (41, 32), (32, 31), (31, 30), (30, 29),
    (41, 36), (36, 35), (35, 34), (34, 33), (41, 40), (40, 39), (39, 38), (38, 37),
)
# fmt: on
