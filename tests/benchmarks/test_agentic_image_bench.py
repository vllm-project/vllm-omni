# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import sys
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.agentic import dataset  # noqa: E402
from benchmarks.agentic.bench import (  # noqa: E402
    breakdowns,
    chains,
    fit_to_budget,
    image_digest,
    main,
    parse_budget,
    prompt_sensitivity,
    run_one,
    summarize,
)
from benchmarks.agentic.instances import PAGE_FORMATS, Instance, coloring_page_instances  # noqa: E402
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


def write_jsonl(tmp_path, records):
    p = tmp_path / "requests.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records))
    return p


def test_load_takes_a_builtin_name_or_a_path(tmp_path):
    built_in = dataset.load("coloring_page", n=5, seed=0)
    assert len(built_in.instances) == 5
    assert "built-in" in built_in.source

    p = write_jsonl(tmp_path, [{"id": "a", "category": "coloring_page", "prompt": "a fox"}])
    mine = dataset.load(str(p))
    assert [i.id for i in mine.instances] == ["a"]
    assert mine.source == str(p)

    with pytest.raises(ValueError, match="no built-in dataset"):
        dataset.load("not_a_dataset_or_path")


def test_imported_records_keep_the_teams_own_fields_as_dimensions(tmp_path):
    # Anything the team adds travels in meta, so their dimensions appear in the
    # report without this repository knowing their names.
    p = write_jsonl(
        tmp_path,
        [
            {"id": "a", "category": "coloring_page", "prompt": "x", "campaign": "spring", "lang": "en"},
            {"id": "b", "category": "coloring_page", "prompt": "y", "campaign": "spring", "lang": "de"},
            {"id": "c", "category": "coloring_page", "prompt": "z", "campaign": "autumn", "lang": "en"},
        ],
    )
    insts = dataset.load(str(p)).instances
    assert insts[0].meta == {"campaign": "spring", "lang": "en"}
    rows = [{"passed": i % 2 == 0, "meta": x.meta} for i, x in enumerate(insts)]
    assert "campaign" in breakdowns(rows)  # a dimension this repo never named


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
    by_id = {i.id: i for i in dataset.load(str(p)).instances}
    # 3:4 is served exactly, not at a "near enough" size that fails its own check.
    assert by_id["ratio"].width / by_id["ratio"].height == pytest.approx(0.75)
    # An explicit size is honoured as given, odd ratio and all.
    assert (by_id["size"].width, by_id["size"].height) == (1024, 512)
    assert by_id["size"].target_aspect == 2.0
    # An unusual ratio is still scored against what was asked for.
    assert by_id["odd"].target_aspect == pytest.approx(8.5 / 11)
    assert by_id["odd"].width % 64 == 0 and by_id["odd"].height % 64 == 0
    assert (by_id["none"].width, by_id["none"].height) == (1024, 1024)


def skewed(n_common=80, n_rare=20):
    """A dataset like a real one: one plan dominates, another is a minority."""
    mk = lambda i, tier: Instance(  # noqa: E731
        id=f"{tier}-{i}",
        subtype="coloring_page",
        prompt="x",
        width=1024,
        height=1024,
        target_aspect=1.0,
        meta={"tier": tier},
    )
    return [mk(i, "eco") for i in range(n_common)] + [mk(i, "auto") for i in range(n_rare)]


def test_sample_keeps_the_minority_stratum():
    picked = dataset.sample(skewed(), 20, seed=0)
    assert len(picked) == 20
    tiers = Counter(i.meta["tier"] for i in picked)
    # Taking the first 20 would have been all eco. Balanced sampling must not
    # let the common plan crowd the rare one out.
    assert tiers["auto"] >= 8, tiers


def test_a_budget_truncated_run_is_still_balanced():
    # The shuffle is what makes this true: a prefix of a balanced, shuffled
    # sample is itself roughly balanced, so stopping at a deadline does not
    # silently report one stratum.
    picked = dataset.sample(skewed(), 40, seed=0)
    prefix = Counter(i.meta["tier"] for i in picked[:12])
    assert prefix["auto"] >= 3 and prefix["eco"] >= 3, prefix


def test_sample_is_deterministic_and_bounded():
    a = dataset.sample(skewed(), 30, seed=0)
    b = dataset.sample(skewed(), 30, seed=0)
    assert [i.id for i in a] == [i.id for i in b]
    assert [i.id for i in dataset.sample(skewed(), 30, seed=1)] != [i.id for i in a]
    everything = dataset.sample(skewed(), 999, seed=0)
    assert len(everything) == 100  # never invents instances


def test_budget_parsing():
    assert parse_budget("90s") == 90
    assert parse_budget("20m") == 1200
    assert parse_budget("1h") == 3600
    assert parse_budget("45") == 45  # bare number is seconds
    assert parse_budget(None) is None
    for bad in ("", "0m", "-5s", "soon"):
        if bad == "":
            assert parse_budget(bad) is None
        else:
            with pytest.raises(ValueError):
                parse_budget(bad)


def test_fit_to_budget_leaves_headroom():
    insts = skewed()
    # 10 images/minute for 6 minutes is 60, minus 10% headroom.
    fitted = fit_to_budget(insts, budget_s=360, rate_per_s=10 / 60, seed=0)
    assert len(fitted) == 54
    # A budget bigger than the dataset takes all of it, not more.
    assert len(fit_to_budget(insts, budget_s=36000, rate_per_s=10 / 60, seed=0)) == 100


def test_sequential_chains_run_in_order_others_do_not(tmp_path):
    p = write_jsonl(
        tmp_path,
        [
            # A chain: step 2 edits what step 1 produced.
            {"id": "c-1", "category": "coloring_page", "prompt": "x", "task": "c", "step": 1},
            {"id": "c-2", "category": "coloring_page", "prompt": "y", "task": "c", "step": 2, "source_from_step": 1},
            # An independent call, same dataset.
            {"id": "solo", "category": "coloring_page", "prompt": "z", "task": "s", "step": 1},
        ],
    )
    insts = dataset.load(str(p)).instances
    sequential, free = chains(insts)
    assert [[i.id for i in c] for c in sequential] == [["c-1", "c-2"]]  # ordered by step
    assert [i.id for i in free] == ["solo"]


def test_a_step_whose_source_never_arrived_is_a_trajectory_outcome(tmp_path):
    # The earlier step failed, so this one had no input. That is the chain
    # breaking, not the model refusing: it must be recorded, not raised.
    inst = Instance(
        id="c-2",
        subtype="coloring_page",
        prompt="x",
        width=1024,
        height=1024,
        target_aspect=1.0,
        meta={"task": "c", "step": 2, "source_from_step": 1},
    )

    class Args:
        model, image_seed, num_inference_steps, guidance_scale = "m", 1, 6, None

    row = run_one(client=None, args=Args, inst=inst, out=tmp_path)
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
    # base-url is deliberately unreachable: checking a dataset must not need a server.
    code = main(["--base-url", "http://127.0.0.1:1", "--model", "m", "--dataset", str(p), "--check-dataset"])
    assert code == 0
    out = capsys.readouterr()
    assert "2 requests" in out.err and "no scorer for category 'nope'" in out.err
    assert "tier" in out.out  # the team's own field, named back to them
    assert "ready: 2 requests" in out.out


def test_every_ratio_gets_a_size_its_own_aspect_check_accepts():
    # The regression this guards: a hand-written table mapped 3:4 to 896x1152,
    # which is 0.778 and failed the scorer's 3% check, so an imported request
    # was rejected for a shape the loader itself chose.
    for ratio in ("1:1", "3:4", "4:3", "2:3", "3:2", "4:5", "5:4", "9:16", "16:9", "8.5:11", "21:9"):
        a, b = (float(v) for v in ratio.split(":"))
        target = a / b
        w, h = dataset.size_for_ratio(target)
        assert w % 64 == 0 and h % 64 == 0, ratio
        assert abs(w / h - target) / target <= 0.03, f"{ratio} -> {w}x{h}"
        assert 0.4e6 <= w * h <= 2.2e6, f"{ratio} -> {w}x{h}"  # near a megapixel, not 4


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
    ds = dataset.load(str(p))
    assert [i.id for i in ds.instances] == ["ok", "dup"]
    assert ds.skipped["duplicate id"] == 1
    assert ds.skipped["no prompt"] == 1
    assert ds.skipped["unparseable lines"] == 1
    # An unscorable category is named in the report, never guessed at.
    assert ds.skipped["no scorer for category 'poster_ad'"] == 1
    assert "skipped" in ds.describe()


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
