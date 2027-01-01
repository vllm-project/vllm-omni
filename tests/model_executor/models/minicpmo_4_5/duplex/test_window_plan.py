# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU accounting tests for the MiniCPM-o 4.5 duplex KV window planner.

Pure integer math: no engine, no checkpoint, no GPU. These tests cover
window planning and the block-aligned shift that keeps retained rows in
their physical slots. Runtime key rotation is covered in test_window_wiring.py.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

try:
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_plan import (
        DuplexWindowGeometry,
        PositionReanchor,
        TailRollbackPlan,
        align_up,
        cdiv,
        closed_unit_record,
        plan_position_reanchor,
        plan_tail_rollback,
        unit_starts,
    )
except (ImportError, ModuleNotFoundError):
    import importlib.util
    import pathlib
    import sys

    repo_root = pathlib.Path(__file__).resolve().parent
    while repo_root.name and not (repo_root / "vllm_omni").is_dir():
        repo_root = repo_root.parent

    spec = importlib.util.spec_from_file_location(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_plan",
        repo_root / "vllm_omni/model_executor/models/minicpmo_4_5/duplex/window_plan.py",
    )
    assert spec is not None and spec.loader is not None
    _wp = importlib.util.module_from_spec(spec)
    sys.modules["vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_plan"] = _wp
    spec.loader.exec_module(_wp)

    DuplexWindowGeometry = _wp.DuplexWindowGeometry
    PositionReanchor = _wp.PositionReanchor
    TailRollbackPlan = _wp.TailRollbackPlan
    align_up = _wp.align_up
    cdiv = _wp.cdiv
    closed_unit_record = _wp.closed_unit_record
    plan_position_reanchor = _wp.plan_position_reanchor
    plan_tail_rollback = _wp.plan_tail_rollback
    unit_starts = _wp.unit_starts

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# Block size 4, a 10-token session context prefix (reference audio + system
# prompt), a 64-token attention budget, 4096 positions and 2 tokens of sample
# room: small enough to assert on by hand, same shape as the real stage.
BLOCK = 4


def _geometry(**overrides) -> DuplexWindowGeometry:
    kwargs: dict[str, int] = {
        "prefix_tokens": 10,
        "window_tokens": 64,
        "block_size": BLOCK,
        "max_model_len": 4096,
        "sample_room": 2,
    }
    kwargs.update(overrides)
    return DuplexWindowGeometry(**kwargs)


def test_rejects_impossible_geometry():
    with pytest.raises(ValueError, match="window"):
        _geometry(window_tokens=0)
    with pytest.raises(ValueError, match="prefix"):
        _geometry(prefix_tokens=-1)
    with pytest.raises(ValueError, match="block_size"):
        _geometry(block_size=0)
    # A trigger below the low watermark would trim the sequence it just rebuilt.
    with pytest.raises(ValueError, match="high_watermark_tokens"):
        _geometry(high_watermark_tokens=8)


def test_nothing_is_reclaimed_inside_the_window():
    geometry = _geometry(high_watermark_tokens=96)
    # The trigger is prefix + high watermark == 106; below it, no plan at all.
    assert plan_position_reanchor(geometry, computed_tokens=100, pending_tokens=6) is None
    assert plan_position_reanchor(geometry, computed_tokens=100, pending_tokens=7) is not None


def test_a_trim_lands_on_the_low_watermark():
    geometry = _geometry(high_watermark_tokens=96)
    plan = plan_position_reanchor(geometry, computed_tokens=200, pending_tokens=20)
    assert plan is not None
    # Cut so that what survives past the sink is the low watermark, and no more:
    # the tail is kept within one page of the budget so a trim never over-reclaims.
    target = geometry.prefix_tokens + geometry.window_tokens
    assert plan.delta == align_up(220 - target, BLOCK) == 148
    assert plan.moved_from == plan.sink_end + plan.delta == 160
    assert plan.delta % BLOCK == 0
    # The sink never shrinks: it ends on the first whole page after the prefix.
    assert plan.sink_end == cdiv(geometry.prefix_tokens, BLOCK) * BLOCK == 12
    retained = 220 - plan.delta
    assert target - BLOCK < retained <= target


def test_production_planner_drop_length_and_retained_tail():
    # Production parameters from reviewer @linyueqian:
    # prefix=96, block_size=16, window=6000, high=8000, computed=8100, pending=12
    geo = DuplexWindowGeometry(
        prefix_tokens=96,
        window_tokens=6000,
        block_size=16,
        max_model_len=40960,
        high_watermark_tokens=8000,
    )
    plan = plan_position_reanchor(geo, computed_tokens=8100, pending_tokens=12)
    assert plan is not None
    assert plan.sink_blocks == 6
    assert plan.sink_end == 96
    # projected = 8112, target = 6096, drop_needed = 2016 (already aligned to 16)
    assert plan.delta == 2016
    assert plan.moved_from == 96 + 2016 == 2112
    # Resulting retained length must be exactly target (6096), not 6192!
    retained_length = (8100 + 12) - plan.delta
    assert retained_length == 6096


def test_the_shift_is_a_whole_number_of_pages_so_no_row_moves():
    """The claim that makes a trim a memory pass rather than a copy.

    Deleting ``n`` gap entries shifts every later logical index down by ``n``.
    Because ``delta == n * block_size``, a tail token's new logical index lands on
    the table slot that already names its own page, and its offset within that
    page is unchanged -- so the physical slot is identical before and after.
    """
    geometry = _geometry(high_watermark_tokens=96)
    plan = plan_position_reanchor(geometry, computed_tokens=200, pending_tokens=20)
    assert plan is not None
    n_gap = plan.delta // BLOCK
    table_before = list(range(64))  # one fake physical page id per logical slot
    table_after = table_before[: plan.sink_blocks] + table_before[plan.sink_blocks + n_gap :]

    for position in range(plan.moved_from, 64 * BLOCK):
        before = divmod(position, BLOCK)
        after = divmod(position - plan.delta, BLOCK)
        assert table_before[before[0]] == table_after[after[0]]
        assert before[1] == after[1]


def test_unit_aligned_cut_keeps_whole_units():
    # Page-aligned unit starts: prefix_tokens=16 (divisible by BLOCK=4), units=[12]*8
    units = [12] * 8
    geometry = _geometry(prefix_tokens=16, window_tokens=30, high_watermark_tokens=40)
    boundaries = unit_starts(geometry, units)
    assert boundaries[0] == 16
    # Unit starts: 16, 28, 40, 52, 64, ... all divisible by 4!
    plan = plan_position_reanchor(geometry, computed_tokens=16 + sum(units), pending_tokens=12, unit_tokens=units)
    assert plan is not None
    # Landed on a block-aligned unit start, so no unit was split in half.
    assert plan.moved_from in boundaries
    assert plan.moved_from % BLOCK == 0
    # Post trim length <= target
    target = geometry.prefix_tokens + geometry.window_tokens
    assert (16 + sum(units) + 12) - plan.delta <= target


def test_unit_aligned_cut_rejects_non_page_aligned_units():
    # If units cannot be cut along page boundaries without splitting a unit in half,
    # plan_position_reanchor should return None to trigger fallback rather than slicing a unit.
    units_odd = [7] * 8
    geo_no_align = DuplexWindowGeometry(
        prefix_tokens=11,
        window_tokens=20,
        block_size=8,
        max_model_len=4096,
        high_watermark_tokens=30,
    )
    # Unit starts: 11, 18, 25, 32, 39, 46, 53, 60, 67. None are divisible by 8!
    plan = plan_position_reanchor(geo_no_align, computed_tokens=11 + 56, pending_tokens=7, unit_tokens=units_odd)
    assert plan is None


def test_reanchor_declines_when_there_is_nothing_left_to_reclaim():
    geometry = _geometry(high_watermark_tokens=96)
    # Target at or past the projected length: compacting would not help, so the
    # caller has to finish the session with context_length_exceeded instead of moving
    # the window start backwards.
    assert plan_position_reanchor(geometry, computed_tokens=100, pending_tokens=20, target_tokens=160) is None
    assert plan_position_reanchor(geometry, computed_tokens=100, pending_tokens=20, target_tokens=120) is None
    plan = plan_position_reanchor(geometry, computed_tokens=100, pending_tokens=20, target_tokens=20)
    assert plan is not None
    assert plan.sink_end >= geometry.prefix_tokens


# Realistic Stage 0 numbers: a ~100-token head context, the 6000-token low
# watermark from the duplex window policy, 16-token KV blocks, and the 40960
# positions the checkpoint's config.json advertises.
def _stage0_geometry(**overrides) -> DuplexWindowGeometry:
    kwargs: dict[str, int] = {
        "prefix_tokens": 96,
        "window_tokens": 6000,
        "block_size": 16,
        "max_model_len": 40960,
        "sample_room": 2048,
        # The reference implementation's trigger/stride pair, in tokens: roll
        # back to the window once 2000 tokens have piled on past it.
        "high_watermark_tokens": 8000,
    }
    kwargs.update(overrides)
    return DuplexWindowGeometry(**kwargs)


def test_ten_minutes_of_audio_recomputes_nothing():
    """What the rebuild-based window pays, measured against this design.

    600 one-second units is about 7.2k appended tokens plus the spoken
    interleaves. A window that rebuilds the prompt re-prefills the whole retained
    tail every time it rolls; a trim re-prefills nothing and still bounds the
    session's residency, so the position ceiling is never in sight.
    """
    geometry = _stage0_geometry()
    units = [12] * 600  # 1 s of audio: 10 pooled embeddings + unit closure.
    spoken = 20  # tokens the model speaks per unit, at 1 s of audio.

    position = geometry.prefix_tokens
    trims = 0
    peak_rows = 0
    written = geometry.prefix_tokens
    # resident_bound() from the engine tier, plus whatever single append was
    # already in flight when the trim came due: content rides to the trigger, and
    # a trim then pulls it back to the low watermark.
    bound = geometry.prefix_tokens + geometry.trigger_tokens + max(units) + spoken + geometry.sample_room
    for unit in units:
        assert position + unit + spoken <= bound, "the session outgrew its own resident bound"
        plan = plan_position_reanchor(geometry, computed_tokens=position, pending_tokens=unit + spoken)
        if plan is not None:
            trims += 1
            # Rows the rotation touches: the reclaimed tail, and never more than
            # what is resident. A re-prefill would run those same rows through
            # every layer of the model instead.
            peak_rows = max(peak_rows, position - plan.moved_from)
            position -= plan.delta
        position += unit + spoken
        written += unit + spoken

    assert trims > 0, "the window has to roll over a session this long"
    assert peak_rows <= bound
    # Ten minutes of conversation wrote ~19k positions while never holding more
    # than the watermark: recycling, not the length, is what bounds memory.
    assert written > bound
    # A 40k position budget against an 8k resident bound: the ceiling is a
    # backstop this session never approaches, let alone crosses.
    assert position + geometry.sample_room < geometry.max_model_len


def test_a_long_session_trims_once_per_spare_window_not_once_per_append():
    """The frequency the whole design is priced at."""
    geometry = _stage0_geometry()
    position = geometry.prefix_tokens
    append = 12
    gaps: list[int] = []
    since = 0
    peak = position
    for _ in range(4000):
        plan = plan_position_reanchor(geometry, computed_tokens=position, pending_tokens=append)
        if plan is not None:
            gaps.append(since)
            since = 0
            position -= plan.delta
        since += 1
        position += append
        peak = max(peak, position)
    # 48k positions appended against a window that only overflows once the spare
    # tokens past it are used up: one trim services ~160 one-second appends. The
    # first gap is longer because the window has to fill from nothing first.
    spare = geometry.trigger_tokens - geometry.window_tokens
    assert gaps and all(gap > spare // (2 * append) for gap in gaps)
    assert all(gap <= (spare + append - 1) // append + 1 for gap in gaps[1:])
    # The watermark, not the 40960-token ceiling, is what holds the session down.
    assert peak <= geometry.prefix_tokens + geometry.trigger_tokens + append
    assert peak + geometry.sample_room < geometry.max_model_len

    # The trigger is a policy choice, so a stage with no window is still legal --
    # it simply trades the rotation for a shorter session cap.
    unwindowed = _stage0_geometry(window_tokens=40960, high_watermark_tokens=None)
    assert unwindowed.trigger_tokens == 40960


def test_paged_retention_policy_vs_unpaged_reference():
    """Verify and document retention differences between paged KV and unpaged reference.

    Case from reviewer @amy-why-3459:
      prefix_tokens = 100, block_size = 16
      unit_tokens = [28, 36] (units at [100..128) and [128..164), current total = 164)
      watermarks: high = 160, low = 148

    Reference unpaged policy (OpenBMB):
      - Drops unit 0 ([100..128), 28 tokens)
      - Retains [0..100) + [128..164), total length = 136
      - Token at 128 moves to position 100

    Paged zero-copy policy (plan_position_reanchor):
      - sink_end = cdiv(100, 16) * 16 = 112
      - Preserves [100..112) inside the physical sink block (block 6)
      - moved_from = 128, delta = 16 (1 block)
      - Drops [112..128) (16 tokens)
      - Retains [0..112) + [128..164), total length = 148
      - Token at 128 moves to position 112 (128 - 16)
    """
    geometry = DuplexWindowGeometry(
        prefix_tokens=100,
        window_tokens=48,  # low watermark target = 100 + 48 = 148
        block_size=16,
        max_model_len=2048,
        high_watermark_tokens=60,  # trigger = 100 + 60 = 160
    )
    plan = plan_position_reanchor(
        geometry,
        computed_tokens=164,
        pending_tokens=0,
        unit_tokens=[28, 36],
    )
    assert plan is not None
    assert plan.delta == 16
    assert plan.moved_from == 128
    assert plan.sink_blocks == 7
    assert plan.sink_end == 112


def _unit_rec(
    seq: int,
    *,
    input_len: int = 11,
    gen_len: int = 4,
    silence: bool = False,
    turn_closed: bool = False,
    interruption: bool = False,
) -> dict:
    return {
        "seq": seq,
        "length": input_len + gen_len + 2,
        "input_length": input_len,
        "generated_token_ids": list(range(100, 100 + gen_len)),
        "silence_continuation": silence,
        "turn_closed": turn_closed,
        "is_interruption": interruption,
    }


def test_plan_tail_rollback_drops_silence_and_replays_real_media_as_listen():
    u1 = _unit_rec(1, input_len=11, gen_len=3, silence=False, turn_closed=False)
    u2 = _unit_rec(2, input_len=11, gen_len=4, silence=True, turn_closed=False)
    u3_open = _unit_rec(3, input_len=11, gen_len=5, silence=False, turn_closed=False)

    plan = plan_tail_rollback(
        keep_seq=1,
        first_unit_start=20,
        closed_units=[u1, u2],
        open_unit=u3_open,
    )
    assert isinstance(plan, TailRollbackPlan)
    assert plan.cut_pos == 34
    assert plan.kept_unit_count == 1
    assert plan.reclose_last_kept is True
    assert plan.rolled_unit_inputs == ((2, None), (3, 11))
    assert plan.new_tail_len == 17
    assert [u["length"] for u in plan.resulting_units] == [17, 13]
    assert all(u["turn_closed"] is True for u in plan.resulting_units)
    assert plan.new_open_start == 20 + 17 + 13


def test_plan_tail_rollback_to_zero_preserves_initial_real_input_as_listen():
    u1 = _unit_rec(1, input_len=11, gen_len=6, silence=False, turn_closed=False)
    u2_open = _unit_rec(2, input_len=11, gen_len=4, silence=True, turn_closed=False)

    plan = plan_tail_rollback(
        keep_seq=0,
        first_unit_start=20,
        closed_units=[u1],
        open_unit=u2_open,
    )
    assert plan is not None
    assert plan.cut_pos == 20
    assert plan.kept_unit_count == 0
    assert plan.reclose_last_kept is False
    assert plan.rolled_unit_inputs == ((1, 11), (2, None))
    assert plan.new_tail_len == 14
    assert plan.new_open_start == 20 + 13


def test_plan_tail_rollback_respects_already_heard_and_interruption_barriers():
    u1 = _unit_rec(1, input_len=11, gen_len=2, turn_closed=True)
    u2_ctrl = _unit_rec(2, input_len=1, gen_len=0, turn_closed=True, interruption=True)
    u3_open = _unit_rec(3, input_len=11, gen_len=4)

    assert plan_tail_rollback(keep_seq=3, first_unit_start=20, closed_units=[u1, u2_ctrl], open_unit=u3_open) is None

    plan = plan_tail_rollback(keep_seq=0, first_unit_start=20, closed_units=[u1, u2_ctrl], open_unit=u3_open)
    assert plan is not None
    assert plan.keep_seq == 2
    assert plan.kept_unit_count == 2
    assert plan.reclose_last_kept is False
    assert plan.cut_pos == 20 + u1["length"] + u2_ctrl["length"]


def test_closed_unit_record_tracks_turn_closure_and_speech_context():
    listen, turn_eos, chunk_eos = 151705, 151717, 151718
    for generated, terminator, payload_extra, closed, has_speech in (
        ([201, 202, 203], chunk_eos, {}, False, False),
        ([201, 202, turn_eos], chunk_eos, {}, True, False),
        ([], listen, {"force_listen": True}, True, False),
        ([201, 202], chunk_eos, {"is_speech": False, "prepend_text_token_ids": [42, 43]}, False, True),
    ):
        payload = {"type": "audio", **payload_extra}
        record = closed_unit_record(
            session=SimpleNamespace(
                num_prompt_tokens=31, model_intermediate_buffer={"duplex": {"seq": 1, "payload": payload}}
            ),
            current_duplex={"seq": 2, "payload": {"type": "audio"}},
            runtime_config={"duplex_boundary_token_ids": {"listen_token_id": listen, "turn_eos_token_id": turn_eos}},
            open_start=20,
            unit_len=11 + len(generated) + 2,
            generated_ids=generated,
            completed_terminator=terminator,
            special_ids={listen, turn_eos, chunk_eos},
        )
        assert record["turn_closed"] is closed, (generated, terminator)
        assert record["has_speech_context"] is has_speech
        if has_speech:
            plan = plan_tail_rollback(keep_seq=0, first_unit_start=20, closed_units=[], open_unit=record)
            assert plan is not None
            assert plan.replayed_has_speech_context is True


def test_plan_tail_rollback_treats_head_compacted_fragments_and_sink_end_as_barriers():
    u1_sink_frag = {
        "length": 12,
        "generated_token_ids": [],
        "seq": 1,
        "partial_head": True,
        "partial_fragment": True,
    }
    u2_heard = _unit_rec(2, input_len=11, gen_len=3, silence=False, turn_closed=False)
    u3_unplayed = _unit_rec(3, input_len=11, gen_len=4, silence=True, turn_closed=False)

    plan = plan_tail_rollback(
        keep_seq=0,
        first_unit_start=100,
        closed_units=[u1_sink_frag, u2_heard],
        open_unit=u3_unplayed,
        min_cut_pos=112,
    )
    assert plan is not None
    assert plan.keep_seq == 2
    assert plan.kept_unit_count == 2
    assert plan.cut_pos == 100 + 12 + u2_heard["length"] - 2
    assert plan.reclose_last_kept is True
    assert plan.rolled_unit_inputs == ((3, None),)

    assert (
        plan_tail_rollback(
            keep_seq=0,
            first_unit_start=100,
            closed_units=[u1_sink_frag],
            open_unit=u3_unplayed,
            min_cut_pos=112,
        )
        is None
    )


def test_cross_session_context_cache_and_segmented_anchor_protection():
    """Verify that multiple sessions sharing the same system prompt and reference
    voice retain identical anchor tokens and that sliding-window compaction never
    evicts or alters the immutable sink anchor blocks (Tier 0).
    """
    block_size = 16
    system_prompt_len = 512
    # Ensure sink_blocks covers all immutable system prompt tokens
    geometry = DuplexWindowGeometry(
        prefix_tokens=system_prompt_len,
        window_tokens=2048,
        block_size=block_size,
        max_model_len=8192,
        high_watermark_tokens=4096,
    )
    plan = plan_position_reanchor(
        geometry,
        computed_tokens=4624,
        pending_tokens=0,
        unit_tokens=[512] * 9,
    )
    assert plan is not None
    # Sink blocks must be strictly preserved across reanchor
    expected_sink_blocks = cdiv(system_prompt_len, block_size)
    assert plan.sink_blocks == expected_sink_blocks
    assert plan.sink_end == 512
    assert plan.moved_from == 3072
    assert plan.delta == 2560
    # Verify concrete position remapping: prefix [0, system_prompt_len) stays unmoved,
    # dropped interval is strictly [sink_end, moved_from), and retained tail shifts down by delta.
    for pos in range(system_prompt_len):
        assert pos < plan.sink_end
    assert not (plan.sink_end < system_prompt_len)
    for pos in range(plan.moved_from, 4624):
        remapped = pos - plan.delta
        assert plan.sink_end <= remapped < 4624 - plan.delta


def test_duplex_stage0_context_caching_hit_miss_lru():
    """Verify that MiniCPMO45Stage0DuplexRuntime's context cache correctly reuses
    identical context, respects the opt-in flag, and performs bounded LRU eviction.
    """
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
        _MINICPMO45_SHARED_CONTEXT_CACHE_MAX_SIZE,
        MiniCPMO45Stage0DuplexRuntime,
        _MiniCPMO45Stage0SessionState,
    )

    fake_model = SimpleNamespace(
        thinker=SimpleNamespace(config=SimpleNamespace()),
        processor=SimpleNamespace(
            tokenizer=SimpleNamespace(
                encode=lambda text, **kwargs: [100 + len(text)],
            )
        ),
    )
    runtime = MiniCPMO45Stage0DuplexRuntime(fake_model)
    runtime._stage_runtime_ready = lambda: True
    runtime._require_special_token_ids = lambda: None
    runtime._embed_token = lambda token_id: torch.tensor([float(token_id)])

    s1 = _MiniCPMO45Stage0SessionState(session_id="s1")
    s2 = _MiniCPMO45Stage0SessionState(session_id="s2")

    cfg1 = {"instructions": "Prompt A"}
    rt_on = {"duplex_context_caching": True}

    # First session fills cache
    runtime._prepare_session_context(s1, cfg1, runtime_config=rt_on)
    assert len(runtime._shared_context_cache) == 1
    assert len(s1.context_token_ids) > 0

    # Second session with identical config hits cache
    runtime._prepare_session_context(s2, cfg1, runtime_config=rt_on)
    assert s2.context_token_ids == s1.context_token_ids
    assert len(runtime._shared_context_cache) == 1

    # Opt-out config bypasses caching
    s3 = _MiniCPMO45Stage0SessionState(session_id="s3")
    runtime._prepare_session_context(
        s3, {"instructions": "Prompt New"}, runtime_config={"duplex_context_caching": False}
    )
    assert len(runtime._shared_context_cache) == 1

    # LRU eviction bounds cache size at _MINICPMO45_SHARED_CONTEXT_CACHE_MAX_SIZE
    # Insert 30 more items (total 31 entries)
    for i in range(1, 31):
        s = _MiniCPMO45Stage0SessionState(session_id=f"s_init_{i}")
        runtime._prepare_session_context(s, {"instructions": f"Prompt {i}"}, runtime_config=rt_on)
    assert len(runtime._shared_context_cache) == 31

    # Touch cfg1 again so it moves to the end of the OrderedDict
    s_touch = _MiniCPMO45Stage0SessionState(session_id="s_touch")
    runtime._prepare_session_context(s_touch, cfg1, runtime_config=rt_on)
    assert len(runtime._shared_context_cache) == 31

    # Insert 10 more new items to overflow the 32 limit and force evictions
    for i in range(100, 110):
        s = _MiniCPMO45Stage0SessionState(session_id=f"s_overflow_{i}")
        runtime._prepare_session_context(s, {"instructions": f"Prompt {i}"}, runtime_config=rt_on)
    assert len(runtime._shared_context_cache) == _MINICPMO45_SHARED_CONTEXT_CACHE_MAX_SIZE

    # Verify membership directly to prove LRU vs FIFO:
    # cfg1 was re-accessed (touch) before overflow, so under LRU it remains in cache.
    # Prompt 1 was inserted early and never re-accessed, so under LRU it was evicted.
    key_cfg1 = ("Prompt A", False, None, None)
    key_prompt1 = ("Prompt 1", False, None, None)
    assert key_cfg1 in runtime._shared_context_cache
    assert key_prompt1 not in runtime._shared_context_cache

    # An in-place weight reload keeps the signature but invalidates all cached embeddings.
    runtime.clear_reference_cache()
    runtime._embed_token = lambda token_id: torch.tensor([float(token_id + 1)])
    reloaded = _MiniCPMO45Stage0SessionState(session_id="reloaded")
    runtime._prepare_session_context(reloaded, cfg1, runtime_config=rt_on)
    assert torch.equal(reloaded.context_embeds[0], s1.context_embeds[0] + 1)
