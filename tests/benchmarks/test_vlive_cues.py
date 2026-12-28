# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from benchmarks.vlive_cues.__main__ import evaluate, generate, main
from benchmarks.vlive_cues.metrics import Click, score
from benchmarks.vlive_cues.workload import CUE_START_MS, WIDTHS_MS, Trial, make_trials

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]

BRIGHT = (32, 74)
DIM = (135, 86)
SWAP = Trial(0, BRIGHT, DIM, "swap", 80)
BLANK = Trial(0, BRIGHT, DIM, "blank", 80)


def test_matched_scenes() -> None:
    trials = make_trials(3, 8)
    assert trials == make_trials(3, 8)
    assert trials != make_trials(4, 8)
    assert {t.width_ms for t in trials if t.symbol == "swap"} == set(WIDTHS_MS)
    assert {t.symbol for t in trials} == {"swap", "parallel", "blank"}
    for control in (t for t in trials if t.symbol != "swap"):
        (cue,) = [t for t in trials if t.pair == control.pair and t.symbol == "swap"]
        end = CUE_START_MS + cue.width_ms
        for t in (0, CUE_START_MS - 1, end, 190):
            assert cue.frame(t).tobytes() == control.frame(t).tobytes()
        for t in (CUE_START_MS, end - 1):
            frame = cue.frame(t)
            other = control.frame(t)
            assert frame.crop((0, 45, 192, 112)).tobytes() == other.crop((0, 45, 192, 112)).tobytes()
            assert _arrow_wings(frame) == ((True, False) if cue.mirrored else (False, True))
            if control.symbol == "parallel":
                assert other.tobytes() != control.frame(0).tobytes()
                assert _arrow_wings(other) == (control.mirrored, control.mirrored)
            else:
                assert other.tobytes() == control.frame(0).tobytes()
            assert frame.getpixel(cue.bright)[0] > frame.getpixel(cue.dim)[0]


@pytest.mark.parametrize(("period_ms", "rate", "windows"), [(200, 5, 26), (250, 4, 33)])
def test_correct_pairs_and_always_bright(period_ms: int, rate: int, windows: int) -> None:
    trials = make_trials(7, 75)
    bright = [Click(i, i * period_ms + 190, *t.bright) for i, t in enumerate(trials)]
    blind = score(trials, period_ms, bright)
    assert blind["pair_accuracy"] == 0
    assert blind["correct_per_s"] == rate / 2
    assert blind["cue_miss_rate"] == 1
    assert blind["false_switch_rate"] == 0
    assert blind["cue_to_correct_p50_ms"] is None
    assert blind["windows_4_to_5_hz"] == 0
    clicks = [Click(i, i * period_ms + 190, *(t.dim if t.symbol == "swap" else t.bright)) for i, t in enumerate(trials)]
    exact = score(trials, period_ms, clicks)
    assert exact["pair_accuracy"] == 1
    assert exact["correct_per_s"] == rate
    assert exact["windows_4_to_5_hz"] == exact["windows_5s"] == windows
    assert exact["correct_after_cue"] == 75
    assert exact["correct_while_visible"] == 0


@pytest.mark.parametrize(("at", "visible", "after"), [(20, 1, 0), (99, 1, 0), (100, 0, 1), (199, 0, 1)])
def test_cue_time_boundaries(at: int, visible: int, after: int) -> None:
    result = score([SWAP, BLANK], 200, [Click(0, at, *DIM)])
    assert result["correct_while_visible"] == visible
    assert result["correct_after_cue"] == after
    assert result["cue_to_correct_p95_ms"] == result["cue_to_correct_p50_ms"] == at - 20
    assert result["windows_5s"] == 0


def test_bad_first_choices_cannot_be_repaired() -> None:
    clicks = [
        Click(0, 19, *DIM),
        Click(0, 25, *DIM),
        Click(0, 200, *BRIGHT),
        Click(1, 225, *DIM),
        Click(1, 225, *BRIGHT),
    ]
    r = score([SWAP, BLANK], 200, clicks)
    assert r["correct"] == r["timeouts"] == 0
    assert r["false_switches"] == r["missed_cues"] == r["premature"] == r["late_clicks"] == 1
    assert r["ignored_retries"] == 2


def test_no_valid_clicks() -> None:
    r = score([SWAP, BLANK], 200, [Click(0, 200, *DIM), Click(1, 400, *BRIGHT)])
    assert r["correct_per_s"] == 0
    assert r["timeouts"] == r["late_clicks"] == 2
    assert r["missed_cues"] == r["control_failures"] == 1
    assert r["false_switch_rate"] == 0
    assert r["cue_to_correct_p95_ms"] is None


def test_off_target_and_square_edges() -> None:
    r = score([SWAP, BLANK], 200, [Click(0, 50, 149, 100), Click(1, 235, 47, 74)])
    assert r["correct"] == 1
    assert r["false_switches"] == 0
    assert r["control_failures"] == 1


@pytest.mark.parametrize(
    "clicks",
    [
        [Click(2, 500, *DIM)],
        [Click(-1, 10, *BRIGHT)],
        [Click(1, 199, *DIM)],
        [Click(0, 60, *DIM), Click(0, 55, *DIM)],
        [Click(True, 250, *BRIGHT)],
    ],
)
def test_invalid_trace(clicks: list[Click]) -> None:
    with pytest.raises(ValueError):
        score([SWAP, BLANK], 200, clicks)


def test_export_and_score(tmp_path: Path) -> None:
    root = tmp_path / "run"
    generate(root, 3, 1, 200)
    frames = root / "input"
    meta = json.loads((frames / "manifest.json").read_text())
    assert set(meta) == {"run_id", "trials", "period_ms", "frame_ms"}
    assert len(list(frames.glob("*.png"))) == 40
    with Image.open(frames / "0_190.png") as a, Image.open(frames / "1_190.png") as b:
        assert a.tobytes() == b.tobytes()
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"run_id": meta["run_id"], "clicks": []}))
    assert evaluate(root, trace)["timeouts"] == 2
    trace.write_text(json.dumps({"run_id": "other", "clicks": []}))
    with pytest.raises(ValueError, match="does not match"):
        evaluate(root, trace)
    with pytest.raises(FileExistsError):
        generate(root, 3, 1, 200)


def test_latency_and_rate_denominators() -> None:
    trials = make_trials(2, 4)
    clicks = []
    delays = iter((0, 10, 20, 100))
    for i, t in enumerate(trials):
        if t.symbol == "swap":
            clicks.append(Click(i, i * 200 + 20 + next(delays), *t.dim))
        elif t.symbol == "parallel":
            clicks.append(Click(i, i * 200 + 60, *t.dim))
    r = score(trials, 200, clicks)
    assert r["cue_to_correct_p50_ms"] == 10
    assert r["cue_to_correct_p95_ms"] == 100
    assert r["false_switch_rate"] == 0.5
    assert r["cue_miss_rate"] == 0
    assert r["pair_accuracy"] == 0
    assert r["timeouts"] == 2


def test_bad_pairings_and_empty_trace() -> None:
    for trials in ([], [SWAP], [SWAP, BLANK, BLANK], [SWAP, Trial(0, DIM, BRIGHT, "blank", 80)]):
        with pytest.raises(ValueError, match="pair"):
            score(trials, 200, [])
    assert score([SWAP, BLANK], 200, [])["timeouts"] == 2


@pytest.mark.parametrize("bad", [{}, {"clicks": {}}, {"clicks": [{}]}, {"clicks": [None]}])
def test_bad_trace_payload(tmp_path: Path, bad: dict[str, object]) -> None:
    root = tmp_path / "run"
    generate(root, 3, 1, 250)
    meta = json.loads((root / "input" / "manifest.json").read_text())
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"run_id": meta["run_id"], **bad}))
    with pytest.raises(ValueError, match="click"):
        evaluate(root, trace)


def _arrow_wings(image: Image.Image) -> tuple[bool, bool]:
    gray = image.convert("L")
    upper_left = gray.crop((87, 7, 93, 12)).getextrema()[1] == 255
    lower_left = gray.crop((87, 25, 93, 30)).getextrema()[1] == 255
    return upper_left, lower_left


@pytest.mark.parametrize("period", [200, 250])
def test_clicks_from_exported_pixels(
    tmp_path: Path, period: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "run"
    monkeypatch.setattr(
        sys, "argv", ["vlive_cues", "generate", str(root), "--seed", "17", "--pairs", "16", "--period-ms", str(period)]
    )
    main()
    frames = root / "input"
    meta = json.loads((frames / "manifest.json").read_text())
    clicks = []
    for i in range(meta["trials"]):
        with Image.open(frames / f"{i}_20.png") as cue:
            upper, lower = _arrow_wings(cue)
        with Image.open(frames / f"{i}_{period - 10}.png") as final:
            target = 128 if upper != lower else 238
            bounds = final.convert("L").point([255 if p == target else 0 for p in range(256)]).getbbox()
            assert bounds is not None
            x, y, _, _ = bounds
            clicks.append({"trial": i, "at_ms": i * period + period - 10, "x": x, "y": y})
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"run_id": meta["run_id"], "clicks": clicks}))
    monkeypatch.setattr(sys, "argv", ["vlive_cues", "score", str(root), str(trace)])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["correct"] == 32
    assert result["pair_accuracy"] == 1
    assert result["correct_after_cue"] == 16
    assert result["correct_while_visible"] == 0


def test_distractor_and_short_cue_breakdowns() -> None:
    trials = make_trials(6, 16)
    for symbol in ("parallel", "swap"):
        assert {(t.width_ms, t.mirrored) for t in trials if t.symbol == symbol} == {
            (ms, m) for ms in WIDTHS_MS for m in (True, False)
        }
    choices = []
    for i, t in enumerate(trials):
        choose_dim = t.symbol == "parallel" or (t.symbol == "swap" and t.width_ms != 40)
        choices.append(Click(i, 200 * i + 70, *(t.dim if choose_dim else t.bright)))
    r = score(trials, 200, choices)
    assert r["controls_by_symbol"] == {
        "blank": {"trials": 8, "false_switches": 0, "false_switch_rate": 0.0},
        "parallel": {"trials": 8, "false_switches": 8, "false_switch_rate": 1.0},
    }
    widths = r["cues_by_width_ms"]
    assert isinstance(widths, dict)
    assert widths["40"] == {
        "trials": 4,
        "missed_cues": 4,
        "cue_miss_rate": 1.0,
        "cue_to_correct_p50_ms": None,
        "cue_to_correct_p95_ms": None,
    }
    assert widths["80"]["cue_to_correct_p95_ms"] == 50
    assert r["cue_miss_rate"] == 0.25


def test_run_id_is_specific_to_each_export(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    for root in [first, second]:
        generate(root, 7, 1, 200)
    assert (first / "input/0_20.png").read_bytes() == (second / "input/0_20.png").read_bytes()
    trace = tmp_path / "clicks.json"
    manifest = json.loads((first / "input/manifest.json").read_text())
    trace.write_text(json.dumps({"run_id": manifest["run_id"], "clicks": []}))
    with pytest.raises(ValueError, match="does not match"):
        evaluate(second, trace)
    config = first / "config.json"
    data = json.loads(config.read_text())
    data["seed"] = 9
    config.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="schedule"):
        evaluate(first, trace)


def test_invalid_conditions() -> None:
    with pytest.raises(ValueError, match="positive"):
        make_trials(3, True)
    with pytest.raises(ValueError, match="period"):
        score([SWAP, BLANK], json.loads("200.0"), [])
    with pytest.raises(ValueError, match="condition"):
        Trial(0, BRIGHT, DIM, "blank", 0)
