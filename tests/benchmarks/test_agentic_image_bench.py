# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.agentic import dataset  # noqa: E402
from benchmarks.agentic.bench import (  # noqa: E402
    blame,
    breakdowns,
    dimension_preview,
    format_report,
    image_digest,
    main,
    parse_budget,
    prompt_sensitivity,
    run_one,
    run_trajectory,
    summarize,
    tasks,
)
from benchmarks.agentic.scorers import coloring  # noqa: E402
from benchmarks.agentic.scorers.coloring import score_coloring_page  # noqa: E402
from benchmarks.agentic.scorers.photo_edit import score_photo_edit  # noqa: E402
from benchmarks.agentic.sources import draw_product, product_mask  # noqa: E402
from benchmarks.agentic.steps import (  # noqa: E402
    PAGE_FORMATS,
    PAGES_PER_BOOK,
    Step,
    Trajectory,
    coloring_page_steps,
    photo_edit_steps,
)

W, H = 896, 1152
ASPECT = PAGE_FORMATS["us_letter_portrait"]["aspect"]


def _args(**overrides):
    """Run settings as the CLI would produce them, with ``overrides``."""
    import types

    base = dict(model="m", seed=0, num_inference_steps=6, guidance_scale=None, image_seed=1, gen_param={},
                concurrency=1, gpu_hour_price=None, num_gpus=1, dataset_size=2, budget=None)  # fmt: skip
    return types.SimpleNamespace(**{**base, **overrides})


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
    assert s.closed_regions >= 40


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
    assert s.checks["no_shading"]


def test_modest_solid_fill_still_fails():
    """A blob far smaller than the obvious case must still trip the check."""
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


def test_thick_outlines_are_lines_when_the_prompt_asks_for_them():
    """Toddler pages ask for very thick outlines; the fill check read them as fill."""
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    for i in range(2):
        for j in range(3):
            x0, y0 = 80 + i * 380, 80 + j * 330
            d.ellipse([x0, y0, x0 + 320, y0 + 280], outline="black", width=22)
    assert score_coloring_page(img, target_aspect=ASPECT, complexity="simple").passed
    assert not score_coloring_page(img, target_aspect=ASPECT, complexity="medium").checks["no_solid_fill"]


def test_small_regions_count_when_the_prompt_asks_for_detail():
    """Detailed pages ask for many small areas; the default area floor dropped them all."""
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    for i in range(24):
        for j in range(32):
            x0, y0 = 40 + i * 34, 40 + j * 34
            d.rectangle([x0, y0, x0 + 20, y0 + 20], outline="black", width=3)
    detailed = score_coloring_page(img, target_aspect=ASPECT, complexity="detailed")
    assert detailed.passed, detailed.to_dict()
    assert score_coloring_page(img, target_aspect=ASPECT, complexity="medium").closed_regions == 0


def test_open_strokes_have_no_regions():
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    for k in range(30):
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
    a = coloring_page_steps(n=100, seed=0)
    b = coloring_page_steps(n=100, seed=0)
    assert [i.to_dict() for i in a] == [i.to_dict() for i in b]
    assert len(a) >= 100
    assert len({i.id for i in a}) == len(a)
    assert len({i.prompt for i in a}) == len(a)
    lengths = sorted(len(i.prompt) for i in a)
    assert 350 <= lengths[len(lengths) // 2] <= 700
    for step in a:
        assert step.width % 64 == 0 and step.height % 64 == 0
        assert abs(step.width / step.height - step.target_aspect) / step.target_aspect <= 0.03
    assert {i.meta["format"] for i in a} == set(PAGE_FORMATS)
    assert {i.meta["complexity"] for i in a} == {"simple", "medium", "detailed"}
    assert not hasattr(a[0], "complexity")
    books = dataset.group(a)
    assert len(books) < len(a)
    for book in books:
        assert [s.meta["step"] for s in book] == list(range(1, len(book) + 1))
        assert {s.meta["task_steps"] for s in book} == {len(book)}
        for key in ("subject", "format", "complexity"):
            assert len({s.meta[key] for s in book}) == 1


def test_registry_scorer_reads_everything_from_the_instance():
    step = coloring_page_steps(n=3, seed=0)[0]
    img, _ = line_art(size=(step.width, step.height))
    s = coloring.score(img, step)
    assert s.checks["aspect_ratio"]
    assert s.closed_regions >= 1


def test_digest_groups_lookalikes_and_separates_different_images():
    plain, _ = line_art()
    noisy = plain.copy()
    ImageDraw.Draw(noisy).point([(5, 5), (7, 9)], fill=(250, 250, 250))
    blank = Image.new("RGB", (W, H), "white")
    assert image_digest(plain) == image_digest(noisy)
    assert image_digest(plain) != image_digest(blank)


def test_prompt_independent_model_is_flagged_degenerate():
    same = [{"digest": "aaaa", "passed": True} for _ in range(20)]
    flagged = prompt_sensitivity(same)
    assert flagged["degenerate"]
    assert flagged["distinct_images"] == 1

    varied = [{"digest": f"d{i}", "passed": True} for i in range(20)]
    assert not prompt_sensitivity(varied)["degenerate"]
    assert prompt_sensitivity(varied)["distinct_ratio"] == 1.0


def test_prompt_sensitivity_flags_a_dominant_cluster():
    mixed = [{"digest": "fallback"} for _ in range(7)] + [{"digest": f"d{i}"} for i in range(13)]
    assert prompt_sensitivity(mixed)["degenerate"]


def test_prompt_sensitivity_handles_no_results():
    assert prompt_sensitivity([])["degenerate"] is None


def test_summarize_goodput_and_cost():
    Args = _args(num_inference_steps=20, concurrency=2, gpu_hour_price=2.0)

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
    assert "format" not in sub["pass_rate_by"]
    assert s["goodput_images_per_hour"] == 2.0
    assert s["cost_per_acceptable_image_usd"] == 1.0


def write_jsonl(tmp_path, records):
    p = tmp_path / "requests.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records))
    return p


def test_load_takes_a_builtin_name_or_a_path(tmp_path):
    built_in = dataset.load("coloring_page", n=5, seed=0)
    assert 5 <= len(built_in.steps) < 5 + PAGES_PER_BOOK
    assert "built-in" in built_in.source

    p = write_jsonl(tmp_path, [{"id": "a", "category": "coloring_page", "prompt": "a fox"}])
    mine = dataset.load(str(p))
    assert [i.id for i in mine.steps] == ["a"]
    assert mine.source == str(p)

    with pytest.raises(ValueError, match="no built-in dataset"):
        dataset.load("not_a_dataset_or_path")


def test_imported_records_keep_the_teams_own_fields_as_dimensions(tmp_path):
    p = write_jsonl(
        tmp_path,
        [
            {"id": "a", "category": "coloring_page", "prompt": "x", "campaign": "spring", "lang": "en"},
            {"id": "b", "category": "coloring_page", "prompt": "y", "campaign": "spring", "lang": "de"},
            {"id": "c", "category": "coloring_page", "prompt": "z", "campaign": "autumn", "lang": "en"},
        ],
    )
    insts = dataset.load(str(p)).steps
    assert insts[0].meta == {"campaign": "spring", "lang": "en"}
    rows = [{"passed": i % 2 == 0, "meta": x.meta} for i, x in enumerate(insts)]
    assert "campaign" in breakdowns(rows)


def test_shape_comes_from_the_request_not_our_rounding(tmp_path):
    p = write_jsonl(
        tmp_path,
        [
            {"id": "ratio", "category": "coloring_page", "prompt": "x", "aspect_ratio": "3:4"},
            {"id": "size", "category": "coloring_page", "prompt": "x", "size": "1024x512"},
            {"id": "odd", "category": "coloring_page", "prompt": "x", "aspect_ratio": "8.5:11"},
            {"id": "none", "category": "coloring_page", "prompt": "x"},
        ],
    )
    by_id = {i.id: i for i in dataset.load(str(p)).steps}
    assert by_id["ratio"].width / by_id["ratio"].height == pytest.approx(0.75)
    assert (by_id["size"].width, by_id["size"].height) == (1024, 512)
    assert by_id["size"].target_aspect == 2.0
    assert by_id["odd"].target_aspect == pytest.approx(8.5 / 11)
    assert by_id["odd"].width % 64 == 0 and by_id["odd"].height % 64 == 0
    assert (by_id["none"].width, by_id["none"].height) == (1024, 1024)


def skewed(n_common=80, n_rare=20):
    """A dataset like a real one: one plan dominates, another is a minority."""
    mk = lambda i, tier: Step(  # noqa: E731
        id=f"{tier}-{i}",
        subtype="coloring_page",
        prompt="x",
        width=1024,
        height=1024,
        target_aspect=1.0,
        meta={"tier": tier},
    )
    steps = [mk(i, "eco") for i in range(n_common)] + [mk(i, "auto") for i in range(n_rare)]
    return dataset.group(steps)


def test_sample_keeps_the_minority_stratum():
    picked = dataset.sample(skewed(), 20, seed=0)
    assert len(picked) == 20
    tiers = Counter(t.steps[0].meta["tier"] for t in picked)
    assert tiers["auto"] >= 8, tiers


def test_a_budget_truncated_run_is_still_balanced():
    picked = dataset.sample(skewed(), 40, seed=0)
    prefix = Counter(t.steps[0].meta["tier"] for t in picked[:12])
    assert prefix["auto"] >= 3 and prefix["eco"] >= 3, prefix


def test_sample_is_deterministic_and_bounded():
    a = dataset.sample(skewed(), 30, seed=0)
    b = dataset.sample(skewed(), 30, seed=0)
    assert [t.task for t in a] == [t.task for t in b]
    assert [t.task for t in dataset.sample(skewed(), 30, seed=1)] != [t.task for t in a]
    everything = dataset.sample(skewed(), 999, seed=0)
    assert len(everything) == 100


def test_budget_parsing():
    assert parse_budget("90s") == 90
    assert parse_budget("20m") == 1200
    assert parse_budget("1h") == 3600
    assert parse_budget("45") == 45
    assert parse_budget(None) is None
    for bad in ("", "0m", "-5s", "soon"):
        if bad == "":
            assert parse_budget(bad) is None
        else:
            with pytest.raises(ValueError):
                parse_budget(bad)


def test_any_prefix_of_a_loaded_dataset_is_balanced(tmp_path):
    """A budget stops the run mid-dataset, so the prefix has to stand alone."""
    rows = [
        {"id": f"{tier}-{i}", "category": "coloring_page", "prompt": "x", "task": f"{tier}-{i}", "tier": tier}
        for tier, count in (("eco", 80), ("auto", 20))
        for i in range(count)
    ]
    runs = dataset.load(str(write_jsonl(tmp_path, rows)), n=40, seed=0).trajectories

    for cut in (10, 20, 30):
        prefix = Counter(t.steps[0].meta["tier"] for t in runs[:cut])
        assert prefix["auto"] >= 2, (cut, prefix)
        assert prefix["eco"] >= 2, (cut, prefix)


def test_a_small_localised_edit_counts_as_applied():
    """The regression: a real edit covering ~2% of the frame was called "not applied"."""
    rng = np.random.default_rng(0)
    src = Image.fromarray(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8))
    d = ImageDraw.Draw(src)
    d.ellipse([60, 60, 110, 110], fill=(240, 240, 60))
    out = src.copy()
    d2 = ImageDraw.Draw(out)
    d2.ellipse([130, 60, 180, 110], fill=(240, 240, 60))
    d2.ellipse([200, 60, 250, 110], fill=(240, 240, 60))

    s = score_photo_edit(out, src, target_aspect=1.0)
    assert s.checks["edit_applied"], s.to_dict()
    changed = np.abs(np.asarray(out, float) - np.asarray(src, float)).mean(axis=2)
    assert (changed > 25).mean() < 0.05


def test_a_redrawing_model_is_not_punished_for_redrawing():
    """The regression: whole-frame preservation ranked doing nothing first."""
    rng = np.random.default_rng(1)
    src = Image.fromarray(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8))
    redrawn = Image.fromarray(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8))

    s = score_photo_edit(redrawn, src, target_aspect=1.0)
    assert s.keep_similarity is None
    assert s.checks["edit_applied"]

    scoped = score_photo_edit(redrawn, src, target_aspect=1.0, keep_box=(0.0, 0.0, 0.5, 0.5))
    assert scoped.keep_similarity is not None and scoped.keep_similarity < 0.2
    assert set(scoped.checks) == {"edit_applied", "aspect_ratio"}

    kept = src.copy()
    ImageDraw.Draw(kept).rectangle([300, 300, 500, 500], fill=(10, 200, 10))
    ok = score_photo_edit(kept, src, target_aspect=1.0, keep_box=(0.0, 0.0, 0.5, 0.5))
    assert ok.keep_similarity > 0.95, ok.to_dict()


def test_an_untouched_image_is_still_not_applied():
    src = Image.new("RGB", (512, 512), (120, 140, 160))
    ImageDraw.Draw(src).ellipse([60, 60, 110, 110], fill=(240, 240, 60))
    s = score_photo_edit(src.copy(), src, target_aspect=1.0)
    assert not s.checks["edit_applied"]
    assert s.local_change < 0.01


def test_every_task_is_one_trajectory_in_step_order(tmp_path):
    """One concept above the image, whether or not the steps depend on-each other."""
    p = write_jsonl(
        tmp_path,
        [
            {"id": "c-2", "category": "coloring_page", "prompt": "y", "task": "c", "step": 2, "source_from_step": 1},
            {"id": "c-1", "category": "coloring_page", "prompt": "x", "task": "c", "step": 1},
            {"id": "f-1", "category": "coloring_page", "prompt": "p", "task": "f", "step": 1},
            {"id": "f-2", "category": "coloring_page", "prompt": "q", "task": "f", "step": 2},
        ],
    )
    runs = dataset.load(str(p)).trajectories

    assert sorted([s.id for s in t.steps] for t in runs) == [["c-1", "c-2"], ["f-1", "f-2"]]
    assert sorted(t.task for t in runs) == ["c", "f"]


def test_a_trajectory_hands_each_output_to_the_next_step(tmp_path):
    """Steps reach earlier images through what ran, not through their names."""
    calls = [
        Step("first_one", "coloring_page", "x", 64, 64, 1.0, {"task": "t", "step": 1}),
        Step("second_one", "coloring_page", "y", 64, 64, 1.0, {"task": "t", "step": 2, "source_from_step": 1}),
    ]
    seen: list[str | None] = []

    class Client:
        def generate_text_to_image(self, **kw):
            return Image.new("RGB", (64, 64), (255, 255, 255))

        def generate_image_edit(self, *, images, **kw):
            seen.append("edit")
            return Image.new("RGB", (64, 64), (255, 255, 255))

    Args = _args()

    rows = run_trajectory(Trajectory(task="t", steps=calls), Client(), Args, tmp_path)

    assert [r["ok"] for r in rows] == [True, True]
    assert seen == ["edit"]
    assert rows[1]["meta"]["source_image"].endswith("first_one.png")


def test_a_step_whose_source_never_arrived_is_a_trajectory_outcome(tmp_path):
    step = Step(
        id="c-2",
        subtype="coloring_page",
        prompt="x",
        width=1024,
        height=1024,
        target_aspect=1.0,
        meta={"task": "c", "step": 2, "source_from_step": 1},
    )

    Args = _args()

    row = run_one(client=None, args=Args, step=step, out=tmp_path)
    assert row["ok"] is False and row["passed"] is False
    assert "source step 1" in row["error"]


def test_check_dataset_reports_without_touching_an_endpoint(tmp_path, capsys):
    p = write_jsonl(
        tmp_path,
        [
            {"id": "a", "category": "coloring_page", "prompt": "x", "tier": "free"},
            {"id": "b", "category": "coloring_page", "prompt": "y", "aspect_ratio": "3:4", "tier": "paid"},
            {"id": "c", "category": "nope", "prompt": "z"},
        ],
    )
    code = main(["--base-url", "http://127.0.0.1:1", "--model", "m", "--dataset", str(p), "--check-dataset"])
    assert code == 0
    out = capsys.readouterr()
    assert "2 trajectories, 2 steps" in out.err and "no scorer for category 'nope'" in out.err
    assert "tier" in out.out
    assert "ready: 2 trajectories, 2 steps" in out.out


def test_every_ratio_gets_a_size_its_own_aspect_check_accepts():
    for ratio in ("1:1", "3:4", "4:3", "2:3", "3:2", "4:5", "5:4", "9:16", "16:9", "8.5:11", "21:9"):
        a, b = (float(v) for v in ratio.split(":"))
        target = a / b
        w, h = dataset.size_for_ratio(target)
        assert w % 64 == 0 and h % 64 == 0, ratio
        assert abs(w / h - target) / target <= 0.03, f"{ratio} -> {w}x{h}"
        assert 0.4e6 <= w * h <= 2.2e6, f"{ratio} -> {w}x{h}"


def test_unusable_records_are_counted_and_named(tmp_path):
    p = write_jsonl(
        tmp_path,
        [
            {"id": "ok", "category": "coloring_page", "prompt": "a fox"},
            {"id": "dup", "category": "coloring_page", "prompt": "x"},
            {"id": "dup", "category": "coloring_page", "prompt": "y"},
            {"id": "nocat", "category": "poster_ad", "prompt": "x"},
            {"id": "noprompt", "category": "coloring_page", "prompt": "   "},
        ],
    )
    p.write_text(p.read_text() + "\n{ not json\n")
    ds = dataset.load(str(p), n=99)
    assert sorted(i.id for i in ds.steps) == ["dup", "ok"]
    assert ds.skipped["duplicate id"] == 1
    assert ds.skipped["no prompt"] == 1
    assert ds.skipped["unparsable lines"] == 1
    assert ds.skipped["no scorer for category 'poster_ad'"] == 1
    assert "skipped" in ds.describe()


def test_breakdowns_follow_the_instances_not_a_hardcoded_list():
    rows = [
        {"passed": True, "meta": {"paper": "matte", "ref": "a-001"}},
        {"passed": False, "meta": {"paper": "gloss", "ref": "a-002"}},
        {"passed": True, "meta": {"paper": "gloss", "ref": "a-003"}},
    ]
    b = breakdowns(rows)
    assert b["paper"] == {"gloss": 0.5, "matte": 1.0}
    assert "ref" not in b


def test_breakdowns_ignore_non_string_meta():
    rows = [{"passed": True, "meta": {"size": 1024, "tag": "x"}}, {"passed": False, "meta": {"size": 512, "tag": "y"}}]
    assert "size" not in breakdowns(rows)


def test_num_instances_applies_to_a_file_dataset_too(tmp_path):
    """A small n used to reach only the built-in samples."""
    rows = [
        {"id": f"t{t}-{s}", "category": "coloring_page", "prompt": "x", "task": f"t{t}", "step": s}
        for t in range(10)
        for s in (1, 2)
    ]
    ds = dataset.load(str(write_jsonl(tmp_path, rows)), n=4, seed=0)

    assert len(ds.steps) < len(rows)
    whole = Counter(i.meta["task"] for i in ds.steps)
    assert set(whole.values()) == {2}, whole


def test_delivery_is_split_by_dimension_and_mixed_trajectories_are_left_out():
    """One delivery rate cannot say which kind of task a model is fit for."""

    def steps(task, kind, passed):
        return [
            {"passed": p, "meta": {"task": task, "step": i, "task_steps": len(passed), "kind": k}}
            for i, (p, k) in enumerate(zip(passed, kind), 1)
        ]

    results = (
        steps("a", ["book", "book"], [True, True])
        + steps("b", ["book", "book"], [True, True])
        + steps("c", ["poster", "poster"], [True, False])
        + steps("d", ["poster", "poster"], [False, False])
        + steps("e", ["book", "poster"], [True, True])
    )

    at = tasks(results)

    assert at["success_by"]["kind"]["book"] == {"rate": 1.0, "trajectories": 2}
    assert at["success_by"]["kind"]["poster"] == {"rate": 0.0, "trajectories": 2}
    assert at["tasks"] == 5
    assert sum(c["trajectories"] for c in at["success_by"]["kind"].values()) == 4


def test_a_server_error_fails_its_trajectory_rather_than_removing_it():
    """A failed request used to inflate the headline rate, silently."""
    rows = [
        {"id": "a-1", "ok": True, "passed": True, "meta": {"task": "a", "step": 1, "task_steps": 2}},
        {"id": "a-2", "ok": True, "passed": True, "meta": {"task": "a", "step": 2, "task_steps": 2}},
        {"id": "b-1", "ok": True, "passed": True, "meta": {"task": "b", "step": 1, "task_steps": 2}},
        {"id": "b-2", "ok": False, "passed": False, "error": "500", "meta": {"task": "b", "step": 2, "task_steps": 2}},
    ]

    at = tasks(rows)

    assert at["tasks"] == 2, "the failed trajectory still counts"
    assert at["partial_tasks"] == 0, "a scored failure is not an unscorable step"
    assert at["task_success_rate"] == 0.5


def test_the_report_shows_failure_rates_under_what_failed():
    """The heading said "what failed" over a column of pass rates."""

    Args = _args()

    results = [
        {
            "id": f"i{i}",
            "subtype": "coloring_page",
            "ok": True,
            "passed": i == 0,
            "latency_s": 1.0,
            "digest": f"d{i}",
            "score": {"checks": {"ink_amount": True, "enough_regions": i == 0}},
            "meta": {},
        }
        for i in range(2)
    ]

    report = format_report(summarize(results, 10.0, Args), Path("/tmp/x"))

    assert "ink_amount" not in report
    assert "enough_regions" in report
    assert "50%" in report


def test_check_dataset_predicts_dimensions_by_the_rules_the_report_uses(tmp_path):
    """It used to list every string field, which is not the question asked."""
    rows = [
        {
            "id": f"{task}-{i}",
            "category": "coloring_page",
            "prompt": "x",
            "task": task,
            "step": i,
            "task_steps": 2,
            "tier": tier,
            "kind": "book",
            "note": f"{task}-{i}",
        }
        for task, tier in (("a", "eco"), ("b", "eco"), ("c", "auto"))
        for i in (1, 2)
    ]
    runs = dataset.load(str(write_jsonl(tmp_path, rows)), n=99).trajectories

    verdict = dimension_preview(runs)

    assert verdict["tier"].startswith("yes")
    assert verdict["kind"] == "no: every step left is 'book', so there is nothing to compare"
    assert verdict["note"].startswith("no:")
    assert verdict["task"].startswith("no: names the trajectory")

    scored = [{"id": s.id, "ok": True, "passed": True, "meta": s.meta} for t in runs for s in t.steps]
    assert set(tasks(scored)["success_by"]) == {"tier"}


def test_a_check_that_rejects_few_images_can_still_cost_many_trajectories():
    """The report gave two rates and no bridge between them."""

    def steps(task, failing):
        return [
            {
                "id": f"{task}-{i}",
                "subtype": "coloring_page",
                "ok": True,
                "passed": check is None,
                "score": {"checks": {"spread": check != "spread", "clumped": check != "clumped"}},
                "meta": {"task": task, "step": i, "task_steps": 2},
            }
            for i, check in enumerate(failing, 1)
        ]

    results = steps("a", ["spread", None]) + steps("b", ["spread", None]) + steps("c", ["clumped", "clumped"])

    cost = blame(results)

    assert cost["spread"]["trajectories_lost"] == 2
    assert cost["clumped"]["trajectories_lost"] == 1
    assert cost["spread"]["images"] == cost["clumped"]["images"]
    assert list(cost) == ["spread", "clumped"]


def test_without_task_links_the_report_claims_no_trajectory_cost():
    """Loose images have no trajectories; a column of zeros read as "cost nothing"."""

    Args = _args()

    results = [
        {
            "id": f"i{i}",
            "subtype": "coloring_page",
            "ok": True,
            "passed": i == 0,
            "latency_s": 1.0,
            "digest": f"d{i}",
            "score": {"checks": {"enough_regions": i == 0}},
            "meta": {},
        }
        for i in range(2)
    ]

    assert blame(results)["enough_regions"]["trajectories_lost"] is None
    report = format_report(summarize(results, 10.0, Args), Path("/tmp/x"))
    assert "enough_regions" in report
    assert "trajectories it cost" not in report


def test_the_report_prints_every_dimension_it_announced():
    """It announced four dimensions and printed the first two."""

    Args = _args(dataset_size=4)

    dims = ("alpha", "beta", "gamma", "delta")
    results = [
        {
            "id": f"i{i}",
            "subtype": "coloring_page",
            "ok": True,
            "passed": i % 2 == 0,
            "latency_s": 1.0,
            "digest": f"d{i}",
            "score": {"checks": {"enough_regions": i % 2 == 0}},
            "meta": {d: f"{d}{i % 2}" for d in dims},
        }
        for i in range(4)
    ]

    report = format_report(summarize(results, 10.0, Args), Path("/tmp/x"))
    for d in dims:
        assert f"images by {d}" in report


def test_edit_sample_is_three_rounds_on_one_drawn_product():
    steps = photo_edit_steps(n=100, seed=0)
    assert [s.to_dict() for s in steps] == [s.to_dict() for s in photo_edit_steps(n=100, seed=0)]
    assert len({s.prompt for s in steps}) == len(steps)
    for traj in dataset.group(steps):
        assert [s.meta["edit"] for s in traj] == ["background", "add_object", "relight"]
        first, *rest = traj.steps
        assert Path(first.meta["source_image"]).exists()
        assert [s.meta["source_from_step"] for s in rest] == [1, 2]
        assert len({s.meta["product"] for s in traj}) == 1
        assert Path(first.meta["keep_mask"]).exists()


def test_preservation_ignores_a_changed_background_but_not_a_changed_product():
    """The box around a product also holds background."""
    src, box = draw_product("mug", "red")
    mask = product_mask("mug", "red")
    dark = draw_product("mug", "red", background=((40, 40, 40), (70, 60, 50)))[0]
    swapped = draw_product("vase", "blue", background=((40, 40, 40), (70, 60, 50)))[0]

    def score(img, **kw):
        return score_photo_edit(img, src, target_aspect=1.0, keep_box=box, **kw)

    assert score(dark).keep_similarity < 0.55
    assert score(dark, keep_mask=mask).keep_similarity > 0.9
    assert score(swapped, keep_mask=mask).keep_similarity < 0.3
    assert not score(src, keep_mask=mask).checks["edit_applied"]


def test_a_teams_keep_mask_is_read_relative_to_its_file(tmp_path):
    for name in ("in.png", "m.png"):
        Image.new("RGB", (8, 8)).save(tmp_path / name)
    p = write_jsonl(
        tmp_path,
        [{"id": "a", "category": "photo_edit", "prompt": "x", "source_image": "in.png", "keep_mask": "m.png"}],
    )
    step = dataset.load(str(p)).steps[0]
    assert step.meta["keep_mask"] == str(tmp_path / "m.png")


def test_a_missing_source_or_mask_is_a_counted_skip_not_a_crash(tmp_path):
    """A wrong path used to raise out of the worker and abort the run with no results written."""
    Image.new("RGB", (8, 8)).save(tmp_path / "in.png")
    p = write_jsonl(
        tmp_path,
        [
            {"id": "ok", "category": "photo_edit", "prompt": "x", "source_image": "in.png"},
            {"id": "a", "category": "photo_edit", "prompt": "x", "source_image": "gone.png"},
            {"id": "b", "category": "photo_edit", "prompt": "x", "source_image": "in.png", "keep_mask": "gone.png"},
        ],
    )
    ds = dataset.from_jsonl(p)
    assert [s.id for s in ds.steps] == ["ok"]
    assert ds.skipped == {"source_image not found": 1, "keep_mask not found": 1}


class _FakeClient:
    """Answers every request after a delay with a valid line-art page."""

    def __init__(self, *args, delay=0.3, **kwargs):
        self.delay = delay

    def _page(self, width, height):
        time.sleep(self.delay)
        img, _ = line_art(size=(width, height))
        return img

    def generate_text_to_image(self, *, width, height, **kwargs):
        return self._page(width, height)

    def generate_image_edit(self, *, width, height, **kwargs):
        return self._page(width, height)


def test_a_budget_cut_counts_the_work_it_waited_for(tmp_path, monkeypatch):
    """At the deadline, running trajectories finish and every image they produced is counted."""
    import benchmarks.agentic.bench as bench

    monkeypatch.setattr(bench, "ImageClient", _FakeClient)
    code = main(
        [
            "--base-url", "http://fake", "--model", "m", "--dataset", "coloring_page",
            "--num-steps", "40", "--concurrency", "4", "--budget", "1s", "--output-dir", str(tmp_path),
        ]
    )  # fmt: skip
    assert code == 0
    (run,) = tmp_path.iterdir()
    rows = json.loads((run / "results.json").read_text())["results"]
    saved = list((run / "images").glob("*.png"))
    assert rows and len(rows) == len(saved)
    summary = json.loads((run / "summary.json").read_text())
    assert summary["dataset_coverage"]["fraction"] < 1


def test_file_paths_in_meta_are_never_report_dimensions():
    """A five-trajectory run printed a breakdown by mask file path."""
    rows = [
        {"meta": {"keep_mask": f"/tmp/m{i % 2}.png", "source_image": f"/tmp/s{i % 2}.png", "kind": f"k{i % 2}"},
         "passed": i % 2 == 0}
        for i in range(6)
    ]  # fmt: skip
    assert set(breakdowns(rows)) == {"kind"}


def test_preservation_is_reported_but_never_decides_a_pass():
    Args = _args()

    results = [
        {
            "id": f"e{i}",
            "subtype": "photo_edit",
            "ok": True,
            "passed": True,
            "latency_s": 1.0,
            "digest": f"d{i}",
            "score": {"keep_similarity": keep, "checks": {"edit_applied": True, "aspect_ratio": True}},
            "meta": {},
        }
        for i, keep in enumerate((0.1, 0.9))
    ]
    summary = summarize(results, 10.0, Args)
    assert summary["pass_rate"] == 1.0
    assert summary["subtypes"]["photo_edit"]["keep_similarity"]["n"] == 2
    assert "measured, not gated" in format_report(summary, Path("/tmp/x"))


def test_the_report_separates_queueing_from_throughput_and_flags_partial_runs():
    """A model 15x slower read as 130 s per image when the server took 35 s."""

    Args = _args(concurrency=4, dataset_size=4)

    results = [
        {
            "id": f"i{i}",
            "subtype": "coloring_page",
            "ok": True,
            "passed": True,
            "latency_s": 8.0,
            "digest": f"d{i}",
            "score": {"checks": {"aspect_ratio": True}},
            "meta": {},
        }
        for i in range(2)
    ]
    summary = summarize(results, 4.0, Args)
    assert summary["images_per_minute"] == 30.0
    report = format_report(summary, Path("/tmp/x"))
    assert "incl. queueing, concurrency 4" in report and "30.0 images/min" in report
    assert "partial run" in report


def test_an_edit_line_without_a_source_is_a_counted_skip(tmp_path):
    """Valid per the README, but the edit scorer needs the image it edited."""
    p = write_jsonl(tmp_path, [{"id": "a", "category": "photo_edit", "prompt": "make it red"}])
    ds = dataset.from_jsonl(p)
    assert ds.steps == []
    assert ds.skipped == {"photo_edit without source_image or source_from_step": 1}


def test_an_unscorable_image_fails_its_row_and_the_run_still_reports(tmp_path, monkeypatch):
    import benchmarks.agentic.bench as bench

    def broken(image, step):
        raise KeyError("boom")

    monkeypatch.setattr(bench, "ImageClient", _FakeClient)
    monkeypatch.setitem(bench.SCORERS, "coloring_page", broken)
    args = ["--base-url", "http://fake", "--model", "m", "--dataset", "coloring_page", "--num-steps", "4"]
    assert main([*args, "--output-dir", str(tmp_path)]) == 0
    (run,) = tmp_path.iterdir()
    rows = json.loads((run / "results.json").read_text())["results"]
    assert rows and all(r["error"].startswith("could not score") for r in rows)


def test_gen_param_cannot_shadow_a_named_field():
    """A --gen-param for a field the client sets itself was ignored while the report printed it."""
    with pytest.raises(SystemExit):
        main(["--base-url", "x", "--model", "m", "--gen-param", "num_inference_steps=6", "--check-dataset"])


def test_a_trajectory_past_the_deadline_does_not_start(tmp_path):
    import types

    import benchmarks.agentic.bench as bench

    traj = dataset.load("coloring_page", n=1).trajectories[0]
    args = types.SimpleNamespace(deadline=time.perf_counter() - 1)
    assert bench.run_trajectory(traj, _FakeClient(), args, tmp_path) == []


def test_an_unreadable_source_fails_its_row_and_the_run_still_reports(tmp_path, monkeypatch):
    """A source that exists but cannot be decoded passed --check-dataset, then aborted the run."""
    import benchmarks.agentic.bench as bench

    (tmp_path / "broken.png").write_bytes(b"not an image")
    data = write_jsonl(tmp_path, [{"id": "a", "category": "photo_edit", "prompt": "x", "source_image": "broken.png"}])
    monkeypatch.setattr(bench, "ImageClient", _FakeClient)
    out_dir = tmp_path / "out"
    assert (
        main(["--base-url", "http://fake", "--model", "m", "--dataset", str(data), "--output-dir", str(out_dir)]) == 0
    )
    (run,) = out_dir.iterdir()
    (row,) = json.loads((run / "results.json").read_text())["results"]
    assert row["ok"] is False and row["passed"] is False


def test_an_image_that_cannot_be_saved_fails_its_row_and_the_run_still_reports(tmp_path, monkeypatch):
    """A write error between the request and the score aborted the run before results.json."""
    import benchmarks.agentic.bench as bench

    def full_disk(path, image):
        raise OSError("No space left on device")

    monkeypatch.setattr(bench, "ImageClient", _FakeClient)
    monkeypatch.setattr(bench, "save_image", full_disk)
    args = ["--base-url", "http://fake", "--model", "m", "--dataset", "coloring_page", "--num-steps", "4"]
    assert main([*args, "--output-dir", str(tmp_path)]) == 0
    (run,) = tmp_path.iterdir()
    rows = json.loads((run / "results.json").read_text())["results"]
    assert rows and all(not r["ok"] and r["error"].startswith("could not save") for r in rows)
    assert (run / "summary.json").exists()


def test_a_run_where_every_request_fails_says_why_in_the_report(tmp_path, monkeypatch, capsys):
    """An all-400 run printed 0% accepted, no cause and `p50 None`; the error sat only in the JSON."""
    import benchmarks.agentic.bench as bench

    class Rejecting(_FakeClient):
        def _page(self, width, height):
            raise RuntimeError("400 Bad Request:\nnum_inference_steps must be 6")

    monkeypatch.setattr(bench, "ImageClient", Rejecting)
    args = ["--base-url", "http://fake", "--model", "m", "--dataset", "coloring_page", "--num-steps", "4"]
    assert main([*args, "--output-dir", str(tmp_path)]) == 0
    report = capsys.readouterr().out
    assert "4 of 4 steps produced no scored image (coloring_page)" in report
    assert "first: 400 Bad Request: num_inference_steps must be 6" in report
    assert "latency       n/a" in report and "None" not in report
    (run,) = tmp_path.iterdir()
    sub = json.loads((run / "summary.json").read_text())["subtypes"]["coloring_page"]
    assert sub["request_errors"] == 4 and sub["first_error"].startswith("400 Bad Request")


def test_non_integer_step_fields_are_a_counted_skip(tmp_path):
    p = write_jsonl(
        tmp_path,
        [
            {"id": "a", "category": "coloring_page", "prompt": "x", "task": "t", "step": "first"},
            {"id": "b", "category": "coloring_page", "prompt": "x", "task": "t", "step": 2},
            {"id": "c", "category": "coloring_page", "prompt": "x", "task": "t", "step": 2.0, "task_steps": 1.5},
            {"id": "d", "category": "photo_edit", "prompt": "x", "task": "t", "step": 3, "source_from_step": 1.9},
            {"id": "e", "category": "photo_edit", "prompt": "x", "task": "t", "step": 4, "source_from_step": True},
        ],
    )
    ds = dataset.from_jsonl(p)
    assert [s.id for s in ds.steps] == ["b"]
    assert ds.skipped == {"non-integer step, task_steps or source_from_step": 4}


def test_whole_float_step_fields_are_accepted(tmp_path):
    p = write_jsonl(tmp_path, [{"id": "a", "category": "coloring_page", "prompt": "x", "task": "t", "step": 1.0}])
    assert dataset.from_jsonl(p).steps[0].meta["step"] == 1


def test_extra_generation_fields_reach_the_server_and_named_ones_win(monkeypatch):
    """`extra` adds model-specific fields, never replaces named ones, and is JSON-encoded in forms."""
    import benchmarks.accuracy.common as common
    import benchmarks.agentic.client as agentic_client

    sent = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"b64_json": common.pil_to_base64(Image.new("RGB", (8, 8)))}]}

    def post(url, json=None, data=None, **kwargs):
        sent["json"], sent["data"] = json, data
        return Response()

    monkeypatch.setattr(agentic_client.requests, "post", post)
    client = agentic_client.ImageClient("http://x")
    extra = {"true_cfg_scale": 4.0, "num_inference_steps": 99, "flag": True, "nothing": None, "text": "a b"}
    client.generate_text_to_image(model="m", prompt="p", width=8, height=8, num_inference_steps=6, extra=extra)
    assert sent["json"]["true_cfg_scale"] == 4.0 and sent["json"]["num_inference_steps"] == 6
    client.generate_image_edit(
        model="m", prompt="p", images=Image.new("RGB", (8, 8)), width=8, height=8, num_inference_steps=6, extra=extra
    )
    form = sent["data"]
    assert (form["true_cfg_scale"], form["num_inference_steps"]) == ("4.0", "6")
    assert (form["flag"], form["nothing"], form["text"]) == ("true", "null", "a b")


def test_summary_records_what_cost_is_computed_from():
    Args = _args(concurrency=2, gpu_hour_price=2.0, num_gpus=4, dataset=["photo_edit"])

    rows = [{"id": "a", "subtype": "photo_edit", "ok": True, "passed": True, "latency_s": 1.0, "digest": "d",
             "score": {"checks": {"edit_applied": True}}, "meta": {}}]  # fmt: skip
    s = summarize(rows, 3600.0, Args)
    assert (s["num_gpus"], s["gpu_hour_price"], s["datasets"]) == (4, 2.0, ["photo_edit"])
    assert "benchmark_revision" in s


def test_a_non_string_path_is_a_counted_skip(tmp_path):
    p = write_jsonl(tmp_path, [{"id": "a", "category": "photo_edit", "prompt": "x", "source_image": 123}])
    ds = dataset.from_jsonl(p)
    assert ds.steps == [] and ds.skipped == {"source_image is not a path": 1}


def test_gen_param_values_keep_their_json_type_and_the_summary_has_no_endpoint():
    from benchmarks.agentic.bench import parse_args

    args = parse_args(["--base-url", "http://10.0.0.1:8000", "--model", "m", "--gen-param", "true_cfg_scale=4.0",
                       "--gen-param", "negative_prompt= "])  # fmt: skip
    assert args.gen_param == {"true_cfg_scale": 4.0, "negative_prompt": " "}
    args.dataset_size, args.deadline = 0, None
    assert "base_url" not in summarize([], 1.0, args)


def test_a_run_where_every_task_is_partial_still_prints_a_report():
    """tasks() returns no interval when nothing is fully scorable; the report indexed it anyway."""

    Args = _args(dataset_size=1)

    rows = [{"id": "a", "subtype": "coloring_page", "ok": True, "passed": True, "latency_s": 1.0, "digest": "d",
             "score": {"checks": {"aspect_ratio": True}},
             "meta": {"task": "t", "step": 1, "task_steps": 2}}]  # fmt: skip
    report = format_report(summarize(rows, 1.0, Args), Path("/tmp/x"))
    assert "none fully scorable (1 partly scorable" in report


def test_shared_results_show_home_paths_as_tilde():
    from benchmarks.agentic.bench import _without_home

    row = {"id": "a", "meta": {"source_image": str(Path.home() / ".cache" / "x.png"), "step": 1}}
    assert _without_home(row)["meta"] == {"source_image": "~/.cache/x.png", "step": 1}


def test_user_file_mistakes_are_counted_skips_not_model_failures(tmp_path):
    Image.new("RGB", (8, 8)).save(tmp_path / "in.png")
    base = {"category": "photo_edit", "prompt": "x"}
    p = write_jsonl(
        tmp_path,
        [
            {**base, "id": "a", "task": "t", "source_image": "in.png"},
            {**base, "id": "b", "task": "t", "source_from_step": 1},
            {**base, "id": "c", "source_image": "in.png", "keep_box": [0.5, 0.0, 0.2, 1.0]},
        ],
    )
    ds = dataset.from_jsonl(p)
    assert [s.id for s in ds.steps] == ["a"]
    assert ds.skipped == {
        "source_from_step names no earlier step of its task": 1,
        "keep_box is not [left, top, right, bottom] within 0-1": 1,
    }


def test_ids_repeating_across_dataset_files_stop_the_run(tmp_path, capsys):
    """Two files' default line-<n> ids used to overwrite each other's images and merge tasks."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = write_jsonl(tmp_path / "a", [{"id": "Page1", "category": "coloring_page", "prompt": "x"}])
    b = write_jsonl(tmp_path / "b", [{"id": "page1", "category": "coloring_page", "prompt": "x"}])
    assert main(["--base-url", "x", "--model", "m", "--dataset", str(a), str(b), "--check-dataset"]) == 2
    assert "repeat across --dataset entries" in capsys.readouterr().err


def test_step_references_must_name_an_earlier_step_that_survived_load(tmp_path):
    """A chain broken by a skipped step, a forward reference and a self reference are all skips."""
    Image.new("RGB", (8, 8)).save(tmp_path / "in.png")
    base = {"category": "photo_edit", "prompt": "x"}
    p = write_jsonl(
        tmp_path,
        [
            {**base, "id": "a1", "task": "a", "step": 1, "source_image": "gone.png"},
            {**base, "id": "a2", "task": "a", "step": 2, "source_from_step": 1},
            {**base, "id": "a3", "task": "a", "step": 3, "source_from_step": 2},
            {**base, "id": "b1", "task": "b", "step": 1, "source_image": "in.png"},
            {**base, "id": "b2", "task": "b", "step": 2, "source_from_step": 3},
            {**base, "id": "b3", "task": "b", "step": 3, "source_from_step": 3},
        ],
    )
    ds = dataset.from_jsonl(p)
    assert [s.id for s in ds.steps] == ["b1"]
    assert ds.skipped == {"source_image not found": 1, "source_from_step names no earlier step of its task": 4}


def test_ids_that_are_not_safe_file_names_are_skipped(tmp_path):
    rows = [{"id": i, "category": "coloring_page", "prompt": "x"} for i in ("ok-1", "../x", "a" * 300, " sp")]
    ds = dataset.from_jsonl(write_jsonl(tmp_path, rows))
    assert [s.id for s in ds.steps] == ["ok-1"] and ds.skipped == {"id is not a safe file name": 3}


def test_a_missing_dataset_file_exits_with_a_message(capsys):
    assert main(["--base-url", "x", "--model", "m", "--dataset", "nope.jsonl", "--check-dataset"]) == 2
    assert "no built-in dataset 'nope.jsonl'" in capsys.readouterr().err


def test_label_preview_says_when_there_are_too_few_tasks():
    runs = dataset.load("photo_edit", n=6).trajectories
    assert dimension_preview(runs)["product"].startswith("images only: 2 of 2 trajectories carry it throughout")


def test_a_teams_file_runs_whole_unless_num_steps_asks_for_less(tmp_path):
    """--num-steps defaulted to 100 and silently cut a team's file, while coverage still read 100%."""
    p = write_jsonl(tmp_path, [{"id": f"r{i}", "category": "coloring_page", "prompt": "x"} for i in range(150)])
    assert len(dataset.load(str(p)).steps) == 150
    cut = dataset.load(str(p), n=40)
    assert len(cut.steps) == 40 and "sampled from 150" in cut.describe()


def test_ids_differing_only_in_case_or_equal_to_a_task_are_skipped(tmp_path):
    """Item and item are one file on macOS and Windows; a standalone id T used to join task T."""
    rows = [
        {"id": "Item", "category": "coloring_page", "prompt": "x"},
        {"id": "item", "category": "coloring_page", "prompt": "x"},
        {"id": "t1", "category": "coloring_page", "prompt": "x", "task": "T", "step": 1},
        {"id": "T", "category": "coloring_page", "prompt": "x"},
    ]
    ds = dataset.from_jsonl(write_jsonl(tmp_path, rows))
    assert sorted(s.id for s in ds.steps) == ["Item", "t1"]
    assert ds.skipped == {"duplicate id": 1, "id equals a task name": 1}


def test_label_preview_does_not_call_a_mostly_missing_label_varying():
    steps = [Step(id=f"s{i}", subtype="coloring_page", prompt="x", width=8, height=8, target_aspect=1.0,
                  meta={"task": f"t{i}", "region": {0: "eu", 1: "us"}.get(i)}) for i in range(10)]  # fmt: skip
    assert dimension_preview(dataset.group(steps))["region"].startswith("images only: 2 of 10 trajectories")


def test_gen_param_text_that_json_would_rewrite_is_sent_as_written():
    from benchmarks.agentic.bench import parse_args

    args = parse_args(["--base-url", "x", "--model", "m", "--gen-param", "a=1e3", "--gen-param", "b=4.0"])
    assert args.gen_param == {"a": "1e3", "b": 4.0}
