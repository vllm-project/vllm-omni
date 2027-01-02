# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Contracts for the documented minimum-memory index."""

import json

import pytest
import yaml

from tools import gen_memory_tiers as cli

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _write_recipe(root, vendor, name, variants, tasks=None, extra=None):
    path = root / vendor / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "meta": {"title": name, "provider": vendor, "tasks": ["omni"]},
                "model": {"model_id": f"{vendor}/{name}"},
                "omni": {"tasks": tasks if tasks is not None else [{"id": "t2a", "label": "Text to speech"}]},
                "variants": variants,
                **(extra or {}),
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def recipes(tmp_path):
    models = tmp_path / "recipes" / "models"
    _write_recipe(models, "acme", "big", {"default": {"precision": "bf16", "vram_minimum_gb": 24}})
    _write_recipe(
        models,
        "acme",
        "small",
        {
            "default": {"precision": "bf16", "vram_minimum_gb": 8},
            # A variant without a documented minimum must not invent one.
            "unmeasured": {"precision": "fp8"},
        },
        tasks=[{"id": "t2i"}, {"id": "i2i"}],
    )
    return models


def test_load_variants_sorts_by_memory_and_skips_undocumented(recipes):
    variants, sources = cli.load_variants(recipes)

    assert len(sources) == 2
    assert [(variant.model_id, variant.minimum_gib) for variant in variants] == [
        ("acme/small", 8),
        ("acme/big", 24),
    ]
    assert variants[0].tasks == ("Text-to-image", "Image-to-image")
    assert variants[0].source == "recipes/models/acme/small.yaml"


def test_render_groups_variants_into_the_first_tier_that_fits(recipes):
    variants, sources = cli.load_variants(recipes)
    page = cli.render(variants, len(sources), markdown_recipe_count=0)

    eight = page.split("### 8 GiB")[1].split("### 12 GiB")[0]
    sixteen = page.split("### 16 GiB")[1].split("### 24 GiB")[0]
    twenty_four = page.split("### 24 GiB")[1].split("## All documented minimums")[0]

    assert "`acme/small`" in eight
    assert "1 variant documented at or below this tier." in eight
    assert "1 variants" not in eight
    assert "first fit here" not in eight
    assert "`acme/big`" not in eight
    # The 16 GiB band is empty for this fixture, so it only reports the backlog.
    assert "`acme/small`" not in sixteen
    assert "No variant documents a minimum in this band" in sixteen
    assert "`acme/big`" in twenty_four
    assert "2 variants documented at or below this tier; 1 first fits here." in twenty_four
    assert "`acme/small`" not in twenty_four


def test_render_keeps_the_unmeasured_wording(recipes):
    variants, sources = cli.load_variants(recipes)
    page = cli.render(variants, len(sources), markdown_recipe_count=0)

    assert "not yet measured" in page
    assert "unsupported" in page
    assert "acme/small" in page


def _run_cli(recipes, tmp_path, *extra):
    return cli.main(
        [
            "--recipes-dir",
            str(recipes),
            "--output",
            str(tmp_path / "memory_tiers.md"),
            "--json-output",
            str(tmp_path / "memory_tiers.json"),
            *extra,
        ]
    )


def test_cli_emits_both_artifacts_and_json(recipes, tmp_path, capsys):
    assert _run_cli(recipes, tmp_path) == 0
    assert "acme/small" in (tmp_path / "memory_tiers.md").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "memory_tiers.json").read_text(encoding="utf-8"))[0]["minimum_gib"] == 8

    assert _run_cli(recipes, tmp_path, "--check") == 0
    capsys.readouterr()

    assert _run_cli(recipes, tmp_path, "--format", "json") == 0
    payload = json.loads(capsys.readouterr().out)
    assert [entry["minimum_gib"] for entry in payload] == [8, 24]
    assert payload[0]["source"] == "recipes/models/acme/small.yaml"


@pytest.mark.parametrize("artifact", ["memory_tiers.md", "memory_tiers.json"])
def test_check_flags_a_stale_artifact(recipes, tmp_path, artifact):
    assert _run_cli(recipes, tmp_path) == 0
    (tmp_path / artifact).write_text("stale", encoding="utf-8")

    assert _run_cli(recipes, tmp_path, "--check") == 1


def test_check_flags_a_missing_artifact(recipes, tmp_path):
    assert _run_cli(recipes, tmp_path, "--check") == 1


def test_check_runs_even_when_format_json_is_set(recipes, tmp_path, capsys):
    assert _run_cli(recipes, tmp_path) == 0
    (tmp_path / "memory_tiers.md").write_text("stale", encoding="utf-8")
    capsys.readouterr()

    assert _run_cli(recipes, tmp_path, "--check", "--format", "json") == 1
    assert capsys.readouterr().out == ""

    assert _run_cli(recipes, tmp_path) == 0
    assert _run_cli(recipes, tmp_path, "--check", "--format", "json") == 0
    assert "generated artifacts are up to date" in capsys.readouterr().out


def test_checked_in_artifacts_match_the_rendered_output():
    """The docs page and the packaged index must track recipes/models/."""
    page, variants = cli.build()

    assert cli.DEFAULT_OUTPUT.read_text(encoding="utf-8") == page
    assert cli.DEFAULT_JSON_OUTPUT.read_text(encoding="utf-8") == cli.render_json(variants)


@pytest.fixture
def declared(tmp_path):
    """Recipes that do and do not declare a platform."""
    models = tmp_path / "recipes" / "models"
    _write_recipe(
        models,
        "acme",
        "declared",
        {
            "cuda_only": {
                "precision": "nvfp4",
                "vram_minimum_gb": 13,
                "supported_hardware": ["b200", "gb200"],
                "precision_hardware": {"brand": "NVIDIA"},
            },
            "both": {
                "precision": "bf16",
                "vram_minimum_gb": 48,
                "supported_hardware": ["h100", "mi300x"],
            },
        },
    )
    _write_recipe(models, "acme", "silent", {"default": {"precision": "bf16", "vram_minimum_gb": 8}})
    _write_recipe(
        models,
        "acme",
        "tuned",
        {"default": {"precision": "bf16", "vram_minimum_gb": 80}},
        extra={"hardware_overrides": {"amd": {"extra_env": {"VLLM_ROCM_USE_AITER": "0"}}}},
    )
    return models


def test_a_declared_allowlist_supplies_backends_and_hardware(declared):
    variants, _ = cli.load_variants(declared)
    by_variant = {(variant.model_id, variant.variant): variant for variant in variants}

    cuda_only = by_variant[("acme/declared", "cuda_only")]
    assert cuda_only.backends == ("cuda",)
    assert cuda_only.hardware == ("b200", "gb200")
    assert cuda_only.brand == "NVIDIA"

    both = by_variant[("acme/declared", "both")]
    assert both.backends == ("cuda", "rocm")


def test_a_recipe_that_declares_no_platform_reports_no_backend(declared):
    """Silence is not a claim of support: the backend stays undeclared."""
    variants, _ = cli.load_variants(declared)
    silent = next(variant for variant in variants if variant.model_id == "acme/silent")

    assert silent.backends == ()
    assert silent.backends_label == "not declared"


def test_hardware_overrides_record_tuning_not_support(declared):
    variants, _ = cli.load_variants(declared)
    tuned = next(variant for variant in variants if variant.model_id == "acme/tuned")

    assert tuned.backends == ()
    assert tuned.tuned_for == ("rocm",)


def test_minimum_memory_is_always_a_dedicated_pool_number(declared):
    variants, _ = cli.load_variants(declared)

    payload = json.loads(cli.render_json(variants))
    assert {entry["memory_kind"] for entry in payload} == {"dedicated"}
    assert {tuple(entry["backends"]) for entry in payload} == {(), ("cuda",), ("cuda", "rocm")}


def test_the_rendered_table_exposes_backends_and_hardware(declared):
    variants, sources = cli.load_variants(declared)
    page = cli.render(variants, len(sources), markdown_recipe_count=0)

    assert "| Min memory (GiB) | Model | Variant | Precision | Backends | Requires | Tasks | Source |" in page
    assert "| `acme/declared` | cuda_only | nvfp4 | cuda | b200, gb200, brand: NVIDIA |" in page
    assert "not declared" in page


@pytest.fixture
def platform_slugs(tmp_path):
    """One variant for each non-CUDA platform, plus one declaring all of them."""
    models = tmp_path / "recipes" / "models"
    _write_recipe(
        models,
        "acme",
        "platforms",
        {
            "ascend": {"precision": "bf16", "vram_minimum_gb": 80, "supported_hardware": ["ascend_950dt"]},
            "intel": {"precision": "mxfp8", "vram_minimum_gb": 1280, "supported_hardware": ["intel_d_series_8x"]},
            "moore_threads": {"precision": "bf16", "vram_minimum_gb": 1224, "supported_hardware": ["mtt_s5000_8x"]},
            "all_families": {
                "precision": "bf16",
                "vram_minimum_gb": 1280,
                "supported_hardware": ["h100", "mi300x", "ascend_910b", "intel_d_series_8x", "mtt_s5000_8x"],
            },
        },
        extra={
            "hardware_overrides": {
                "npu": {"extra_env": {}},
                "intel_d_series_8x": {"extra_env": {}},
                "mtt_s5000_8x": {"extra_env": {}},
            }
        },
    )
    return models


def test_platform_slug_families_and_overrides_are_mapped(platform_slugs):
    variants, _ = cli.load_variants(platform_slugs)
    by_variant = {variant.variant: variant for variant in variants}

    assert by_variant["ascend"].backends == ("npu",)
    assert by_variant["intel"].backends == ("xpu",)
    assert by_variant["moore_threads"].backends == ("musa",)
    assert by_variant["all_families"].backends == ("cuda", "musa", "npu", "rocm", "xpu")
    # Per-card tuning records what was tuned, not what the recipe supports.
    assert by_variant["all_families"].tuned_for == ("musa", "npu", "xpu")
