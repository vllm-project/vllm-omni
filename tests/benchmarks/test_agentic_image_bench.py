# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.agentic.bench import breakdowns, image_digest, prompt_sensitivity, summarize  # noqa: E402
from benchmarks.agentic.instances import PAGE_FORMATS, coloring_page_instances  # noqa: E402
from benchmarks.agentic.scorers import coloring  # noqa: E402
from benchmarks.agentic.scorers.coloring import score_coloring_page  # noqa: E402

W, H = 896, 1152
ASPECT = PAGE_FORMATS["us_letter_portrait"]["aspect"]


def line_art(ink=(0, 0, 0), size=(W, H)) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """A page of closed outlined shapes: a 4x5 grid of boxes, each with a circle inside."""
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    w, h = size
    bw, bh = (w - 80) // 4, (h - 80) // 5
    for i in range(4):
        for j in range(5):
            x0, y0 = 40 + i * bw, 40 + j * bh
            d.rectangle([x0 + 8, y0 + 8, x0 + bw - 8, y0 + bh - 8], outline=ink, width=5)
            d.ellipse([x0 + 30, y0 + 30, x0 + bw - 30, y0 + bh - 30], outline=ink, width=5)
    return img, d


def test_clean_line_art_passes():
    img, _ = line_art()
    s = score_coloring_page(img, target_aspect=ASPECT, complexity="medium")
    assert s.passed, s.to_dict()
    assert s.closed_regions >= 40  # 20 boxes x (ring + disc)


def test_colored_lines_fail_no_color():
    img, _ = line_art(ink=(200, 30, 30))
    s = score_coloring_page(img, target_aspect=ASPECT)
    assert not s.checks["no_color"]


def test_gray_shading_fails():
    img, d = line_art()
    d.rectangle([100, 100, 700, 600], fill=(160, 160, 160))
    s = score_coloring_page(img, target_aspect=ASPECT)
    assert not s.checks["no_shading"]


def test_solid_black_fill_fails():
    img, d = line_art()
    d.ellipse([200, 300, 600, 700], fill="black")
    s = score_coloring_page(img, target_aspect=ASPECT)
    assert not s.checks["no_solid_fill"]
    assert s.checks["no_shading"]  # a solid fill is not shading


def test_modest_solid_fill_still_fails():
    """A blob far smaller than the obvious case must still trip the check.

    Guards the threshold itself: at the original 0.05 default a blob over 3% of
    the page passed, which a mock-endpoint run surfaced.
    """
    img, d = line_art()
    d.ellipse([W // 4, H // 3, W // 2, H // 2], fill="black")
    s = score_coloring_page(img, target_aspect=ASPECT)
    assert 0.02 < s.fill_fraction < 0.05, s.fill_fraction
    assert not s.checks["no_solid_fill"]


def test_tiny_solid_detail_passes():
    """Legitimate small solid areas (pupils) must not trip the fill check."""
    img, d = line_art()
    for cx in (300, 360):
        d.ellipse([cx, 400, cx + 24, 424], fill="black")
    s = score_coloring_page(img, target_aspect=ASPECT)
    assert s.checks["no_solid_fill"], s.fill_fraction


def test_open_strokes_have_no_regions():
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    for k in range(30):  # parallel open strokes enclose nothing
        d.line([(60, 40 + k * 36), (W - 60, 40 + k * 36 + 10)], fill="black", width=6)
    s = score_coloring_page(img, target_aspect=ASPECT)
    assert not s.checks["enough_regions"]


def test_wrong_aspect_fails():
    img, _ = line_art(size=(1024, 1024))
    s = score_coloring_page(img, target_aspect=ASPECT)
    assert not s.checks["aspect_ratio"]
    assert s.checks["no_color"] and s.checks["enough_regions"]


def test_blank_page_fails_ink_amount():
    s = score_coloring_page(Image.new("RGB", (W, H), "white"), target_aspect=ASPECT)
    assert not s.checks["ink_amount"]


def test_score_is_resolution_independent():
    small, _ = line_art()
    big = small.resize((W * 2, H * 2), Image.NEAREST)
    a = score_coloring_page(small, target_aspect=ASPECT)
    b = score_coloring_page(big, target_aspect=ASPECT)
    assert a.passed and b.passed
    assert a.closed_regions == b.closed_regions


def test_instances_are_deterministic_and_agent_shaped():
    a = coloring_page_instances(n=100, seed=0)
    b = coloring_page_instances(n=100, seed=0)
    assert [i.to_dict() for i in a] == [i.to_dict() for i in b]
    assert len({i.id for i in a}) == 100
    # Agent prompts are long and explicit; production median is ~450 characters.
    lengths = sorted(len(i.prompt) for i in a)
    assert 350 <= lengths[len(lengths) // 2] <= 700
    for inst in a:
        assert inst.width % 64 == 0 and inst.height % 64 == 0
        # Served size must pass the scorer's own aspect check for the requested format.
        assert abs(inst.width / inst.height - inst.target_aspect) / inst.target_aspect <= 0.03
    assert {i.meta["audience"] for i in a} == {"toddler", "kids", "adult"}
    assert {i.meta["format"] for i in a} == set(PAGE_FORMATS)
    # Category-specific knobs live in meta, so Instance stays general.
    assert {i.meta["complexity"] for i in a} == {"simple", "medium", "detailed"}
    assert not hasattr(a[0], "complexity")


def test_registry_scorer_reads_everything_from_the_instance():
    inst = coloring_page_instances(n=3, seed=0)[0]
    img, _ = line_art(size=(inst.width, inst.height))
    s = coloring.score(img, inst)
    assert s.checks["aspect_ratio"]  # it picked up target_aspect
    # and the complexity bar, from meta rather than a field
    assert s.closed_regions >= 1


def test_digest_groups_lookalikes_and_separates_different_images():
    plain, _ = line_art()
    noisy = plain.copy()
    ImageDraw.Draw(noisy).point([(5, 5), (7, 9)], fill=(250, 250, 250))
    blank = Image.new("RGB", (W, H), "white")
    assert image_digest(plain) == image_digest(noisy)  # sampling noise is not a new image
    assert image_digest(plain) != image_digest(blank)


def test_prompt_independent_model_is_flagged_degenerate():
    # One image returned for every prompt: the structural checks still pass, so
    # only this diagnostic can say the pass rate is meaningless.
    same = [{"digest": "aaaa", "passed": True} for _ in range(20)]
    flagged = prompt_sensitivity(same)
    assert flagged["degenerate"]
    assert flagged["distinct_images"] == 1

    varied = [{"digest": f"d{i}", "passed": True} for i in range(20)]
    assert not prompt_sensitivity(varied)["degenerate"]
    assert prompt_sensitivity(varied)["distinct_ratio"] == 1.0


def test_prompt_sensitivity_flags_a_dominant_cluster():
    # A model with some variety but one generic fallback it returns a third of
    # the time is still not answering the prompt.
    mixed = [{"digest": "fallback"} for _ in range(7)] + [{"digest": f"d{i}"} for i in range(13)]
    assert prompt_sensitivity(mixed)["degenerate"]


def test_prompt_sensitivity_handles_no_results():
    assert prompt_sensitivity([])["degenerate"] is None


def test_summarize_goodput_and_cost():
    class Args:
        model, seed, num_inference_steps, concurrency = "m", 0, 20, 2
        gpu_hour_price, num_gpus = 2.0, 1

    results = [
        {
            "id": "a",
            "subtype": "coloring_page",
            "ok": True,
            "latency_s": 4.0,
            "passed": True,
            "score": {"checks": {"no_color": True, "aspect_ratio": True}},
            "meta": {"audience": "kids", "format": "square"},
        },
        {
            "id": "b",
            "subtype": "coloring_page",
            "ok": True,
            "latency_s": 6.0,
            "passed": False,
            "score": {"checks": {"no_color": False, "aspect_ratio": True}},
            "meta": {"audience": "adult", "format": "square"},
        },
        {
            "id": "c",
            "subtype": "coloring_page",
            "ok": True,
            "latency_s": 5.0,
            "passed": True,
            "score": {"checks": {"no_color": True, "aspect_ratio": True}},
            "meta": {"audience": "adult", "format": "square"},
        },
        {"id": "d", "subtype": "coloring_page", "ok": False, "latency_s": 1.0, "passed": False, "error": "500"},
    ]
    s = summarize(results, wall_s=3600.0, args=Args)
    sub = s["subtypes"]["coloring_page"]
    assert sub["pass_rate"] == pytest.approx(2 / 4, abs=1e-3)
    assert sub["request_errors"] == 1
    assert sub["check_rates"] == {"aspect_ratio": 1.0, "no_color": pytest.approx(2 / 3, abs=1e-3)}
    assert sub["pass_rate_by"]["audience"] == {"adult": 0.5, "kids": 1.0}
    # A single value across every row is not a split worth reporting.
    assert "format" not in sub["pass_rate_by"]
    assert s["goodput_images_per_hour"] == 2.0
    assert s["cost_per_acceptable_image_usd"] == 1.0


def test_breakdowns_follow_the_instances_not_a_hardcoded_list():
    # A category with entirely different meta keys gets its own breakdowns,
    # with nothing in bench.py naming them.
    rows = [
        {"passed": True, "meta": {"paper": "matte", "ref": "a-001"}},
        {"passed": False, "meta": {"paper": "gloss", "ref": "a-002"}},
        {"passed": True, "meta": {"paper": "gloss", "ref": "a-003"}},
    ]
    b = breakdowns(rows)
    assert b["paper"] == {"gloss": 0.5, "matte": 1.0}
    # A key whose every value is distinct is an identifier, not a dimension.
    assert "ref" not in b


def test_breakdowns_ignore_non_string_meta():
    rows = [{"passed": True, "meta": {"size": 1024, "tag": "x"}}, {"passed": False, "meta": {"size": 512, "tag": "y"}}]
    assert "size" not in breakdowns(rows)
