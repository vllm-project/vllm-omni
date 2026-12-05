# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_4_5.ops.talker_frame_io import collect_frame, upload_frame

pytestmark = pytest.mark.core_model


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize(
    "rows,frames,vocab,last_frame",
    [(1, 3, 31, False), (7, 16, 257, True), (64, 16, 31, True), (64, 3, 257, False)],
)
def test_upload_preserves_strided_noise_and_independent_metadata(rows, frames, vocab, last_frame):
    frame = frames - 1 if last_frame else 0
    cursor = torch.tensor(frame, device="cuda")
    positions = torch.arange(rows * frames * 3, device="cuda").reshape(rows, frames * 3)[:, ::3]
    slots = (torch.arange(rows * frames * 2, device="cuda") - 3).reshape(rows, frames * 2)[:, ::2]
    lengths = (torch.arange(rows * frames * 2, device="cuda", dtype=torch.int) + 17).reshape(rows, frames * 2)[:, ::2]
    noise = torch.randn((frames, rows, vocab * 2), device="cuda")[:, :, ::2]
    mini = SimpleNamespace(exponential_noise=torch.full((1, rows, vocab * 2), float("nan"), device="cuda")[:, :, ::2])

    def metadata():
        return SimpleNamespace(
            slot_mapping=torch.full((rows * 2,), -999, device="cuda", dtype=torch.long)[::2],
            seq_lens=torch.full((rows * 3,), -999, device="cuda", dtype=torch.int)[::3],
        )

    first, second = metadata(), metadata()
    narrow = SimpleNamespace(
        rows=rows,
        positions=torch.full((rows * 2,), -999, device="cuda", dtype=torch.long)[::2],
        step_positions=positions,
        step_slots=slots,
        step_seq_lens=lengths,
        metadata={"one": first, "alias": first, "two": second},
        layer_steps={"one": (slots, lengths), "alias": (slots, lengths), "two": (slots + 29, lengths + 77)},
    )
    upload_frame(cursor, narrow, SimpleNamespace(exponential_noise=noise), mini)
    torch.testing.assert_close(narrow.positions, positions[:, frame], rtol=0, atol=0)
    torch.testing.assert_close(first.slot_mapping, slots[:, frame], rtol=0, atol=0)
    torch.testing.assert_close(first.seq_lens, lengths[:, frame], rtol=0, atol=0)
    torch.testing.assert_close(second.slot_mapping, slots[:, frame] + 29, rtol=0, atol=0)
    torch.testing.assert_close(second.seq_lens, lengths[:, frame] + 77, rtol=0, atol=0)
    torch.testing.assert_close(mini.exponential_noise[0], noise[frame], rtol=0, atol=0)
    assert cursor.item() == frame


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize(
    "rows,frames,width,last_frame,dtype",
    [
        (1, 3, 31, False, torch.float32),
        (7, 16, 768, True, torch.bfloat16),
        (64, 16, 31, True, torch.float16),
        (64, 3, 768, False, torch.float32),
        (7, 3, 31, True, torch.bfloat16),
        (1, 16, 768, False, torch.float16),
    ],
)
def test_collect_preserves_outputs_and_untouched_frames(rows, frames, width, last_frame, dtype):
    frame = frames - 1 if last_frame else 0
    cursor = torch.tensor(frame, device="cuda")
    hidden = torch.randn((rows, width * 2), device="cuda", dtype=dtype)[:, ::2]
    stop = torch.randn((rows, 4), device="cuda", dtype=dtype)[:, ::2]
    mini = SimpleNamespace(
        tokens=torch.arange(rows * 2, device="cuda")[None, ::2],
        emits=(torch.arange(rows * 2, device="cuda")[None, ::2] % 3 == 0),
        stops=(torch.arange(rows * 2, device="cuda")[None, ::2] % 5 == 0),
    )
    workspace = SimpleNamespace(
        tokens=torch.full((frames, rows * 2), -999, device="cuda", dtype=torch.long)[:, ::2],
        emits=torch.zeros((frames, rows * 2), device="cuda", dtype=torch.bool)[:, ::2],
        stops=torch.zeros((frames, rows * 2), device="cuda", dtype=torch.bool)[:, ::2],
    )
    hidden_frames = torch.full((rows, frames, width), -999.0, device="cuda", dtype=dtype)
    stop_frames = torch.full((rows, frames, 2), -999.0, device="cuda", dtype=dtype)
    expected_hidden, expected_stop = hidden_frames.cpu(), stop_frames.cpu()
    expected_hidden[:, frame] = hidden.cpu()
    expected_stop[:, frame] = stop.cpu()
    expected = {name: getattr(workspace, name).cpu() for name in ("tokens", "emits", "stops")}
    for name in expected:
        expected[name][frame] = getattr(mini, name)[0].cpu()

    collect_frame(cursor, hidden, stop, mini, workspace, hidden_frames, stop_frames)
    torch.testing.assert_close(hidden_frames.cpu(), expected_hidden, rtol=0, atol=0)
    torch.testing.assert_close(stop_frames.cpu(), expected_stop, rtol=0, atol=0)
    for name in expected:
        torch.testing.assert_close(getattr(workspace, name).cpu(), expected[name], rtol=0, atol=0)
    assert cursor.item() == frame
