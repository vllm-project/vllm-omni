# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request parameter resolution of the Kandinsky ImageSR port: scale, timestep, overlap, limits."""

import dataclasses
import json

import pytest

from tests.diffusion.models.kandinsky_image_sr_omni.checkpoint_layout import BAKED_26
from vllm_omni.diffusion.models.kandinsky_image_sr.request_params import (
    MAX_OUTPUT_PIXELS_ENV,
    KandinskyImageSRBundleConfig,
    baked_timestep_index,
    max_output_pixels,
    resolve_params,
)
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams as P
from vllm_omni.model_extras import MAX_GENERATED_IMAGE_SIZE_EXTRA_ARG

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

CONFIG = KandinskyImageSRBundleConfig(
    upscale_factors=(1, 2, 4),
    one_step_t_by_factor={"1": 0.05, "2": 0.15, "4": 0.244},
    tile_size=1024,
    overlap=0.25,
    scale_factor=(1.0, 1.0, 1.0),
    baked_timesteps=BAKED_26,
    baked_latent_size=128,
)
LIMIT = 8192 * 8192
INPUT = (200, 300)


def resolve(params: P, input_size: tuple[int, int] = INPUT, config: KandinskyImageSRBundleConfig = CONFIG):
    return resolve_params(params, input_size, config, LIMIT)


def test_default_is_x4_with_calibrated_t():
    p = resolve(P())
    assert (p.upscale_factor, p.one_step_t, p.overlap, p.output_type) == (4, 0.244, 0.25, "pil")
    assert BAKED_26[p.timestep_index] == 0.244


def test_extra_args_factor_wins():
    p = resolve(P(extra_args={"upscale_factor": 2}))
    assert (p.upscale_factor, p.one_step_t) == (2, 0.15)
    assert BAKED_26[p.timestep_index] == 0.15


def test_explicit_size_selects_factor():
    assert resolve(P(height=400, width=600)).upscale_factor == 2


def test_size_auto_means_x4():
    params = P(height=200, width=300, height_not_provided=True, width_not_provided=True)
    assert resolve(params).upscale_factor == 4


def test_size_equal_to_input_is_x1():
    p = resolve(P(height=512, width=512), (512, 512))
    assert (p.upscale_factor, p.one_step_t) == (1, 0.05)


def test_factor_matching_size_is_accepted():
    assert resolve(P(height=400, width=600, extra_args={"upscale_factor": 2})).upscale_factor == 2


def test_factor_conflicting_with_size():
    with pytest.raises(OmniClientError, match="conflicts"):
        resolve(P(height=400, width=600, extra_args={"upscale_factor": 4}))


@pytest.mark.parametrize("h,w", [(600, 900), (300, 450), (400, 300)])
def test_bad_size_ratio_is_rejected(h, w):
    with pytest.raises(OmniClientError, match="1, 2, 4"):
        resolve(P(height=h, width=w))


def test_single_dimension_is_rejected():
    with pytest.raises(OmniClientError, match="both"):
        resolve(P(height=400))


@pytest.mark.parametrize("bad", [3, 8, 0, True, 2.0, "2"])
def test_upscale_factor_must_be_a_supported_int(bad):
    with pytest.raises(OmniClientError, match="upscale_factor"):
        resolve(P(extra_args={"upscale_factor": bad}))


@pytest.mark.parametrize("f,level,t", [(4, 0, 0.17), (4, 8, 0.38), (2, 4, 0.15), (1, 8, 0.118), (1, 1, 0.015)])
def test_creativity_maps_to_preset(f, level, t):
    p = resolve(P(extra_args={"upscale_factor": f, "creativity": level}))
    assert p.one_step_t == t
    assert BAKED_26[p.timestep_index] == t


def test_legacy_x1_presets():
    legacy = dataclasses.replace(CONFIG, one_step_t_by_factor={"1": 0.025, "2": 0.15, "4": 0.244})
    assert resolve(P(extra_args={"upscale_factor": 1, "creativity": 1}), config=legacy).one_step_t == 0.01
    assert resolve(P(extra_args={"upscale_factor": 1}), config=legacy).one_step_t == 0.025


@pytest.mark.parametrize("bad", [9, -1, 2.0, True, "4"])
def test_creativity_must_be_int_0_to_8(bad):
    with pytest.raises(OmniClientError, match="creativity"):
        resolve(P(extra_args={"creativity": bad}))


def test_creativity_and_one_step_t_exclusive():
    with pytest.raises(OmniClientError, match="exclusive"):
        resolve(P(extra_args={"creativity": 4, "one_step_t": 0.244}))


def test_one_step_t_from_extra_args():
    p = resolve(P(extra_args={"one_step_t": 0.17}))
    assert (p.upscale_factor, p.one_step_t) == (4, 0.17)
    assert BAKED_26[p.timestep_index] == 0.17


def test_strength_is_raw_t():
    p = resolve(P(strength=0.17))
    assert (p.upscale_factor, p.one_step_t) == (4, 0.17)


def test_strength_conflicts_with_creativity():
    with pytest.raises(OmniClientError, match="strength"):
        resolve(P(strength=0.17, extra_args={"creativity": 4}))


def test_strength_equal_to_extra_args_t_is_accepted():
    assert resolve(P(strength=0.244, extra_args={"creativity": 4})).one_step_t == 0.244


@pytest.mark.parametrize("bad", ["0.17", True, [0.17]])
def test_strength_must_be_a_number(bad):
    with pytest.raises(OmniClientError, match="strength must be a number"):
        resolve(P(strength=bad))


def test_baked_timestep_index_within_tolerance():
    assert baked_timestep_index(0.2 + 5e-7, (0.1, 0.2)) == 1
    assert baked_timestep_index(0.1, (0.1, 0.2)) == 0
    with pytest.raises(OmniClientError, match="available"):
        baked_timestep_index(0.15, (0.1, 0.2))


def test_unbaked_t_lists_allowed_values():
    with pytest.raises(OmniClientError, match="0.244") as error:
        resolve(P(strength=0.33))
    assert "0.38" in str(error.value)


@pytest.mark.parametrize("t", [0.0, 1.0, -0.1])
def test_t_outside_open_interval(t):
    with pytest.raises(OmniClientError, match=r"\(0, 1\)"):
        resolve(P(extra_args={"one_step_t": t}))


def test_baked_tolerance():
    p = resolve(P(extra_args={"one_step_t": 0.244 + 5e-7}))
    assert BAKED_26[p.timestep_index] == 0.244
    assert p.one_step_t == pytest.approx(0.2440005, abs=1e-9)
    with pytest.raises(OmniClientError, match="not baked"):
        resolve(P(extra_args={"one_step_t": 0.244 + 2e-6}))


@pytest.mark.parametrize("o,ok", [(0.25, True), (0.5, True), (0.01, True), (0.51, False), (0.0, False), (-0.1, False)])
def test_overlap_bounds(o, ok):
    params = P(extra_args={"overlap": o})
    if ok:
        assert resolve(params).overlap == o
    else:
        with pytest.raises(OmniClientError, match="overlap"):
            resolve(params)


@pytest.mark.parametrize("bad", [True, "0.25", [0.25]])
def test_overlap_must_be_a_number(bad):
    with pytest.raises(OmniClientError, match="overlap"):
        resolve(P(extra_args={"overlap": bad}))


def test_n_must_be_one():
    with pytest.raises(OmniClientError, match="one image"):
        resolve(P(num_outputs_per_prompt=2))


def test_n_from_extra_args_must_be_one():
    """The chat API routes its standard ``n`` field to ``extra_args["n"]``, as ``n`` is a registered extra field."""
    assert resolve(P(extra_args={"n": 1})).upscale_factor == 4
    for n in (2, 0, "2", True):
        with pytest.raises(OmniClientError, match="one image"):
            resolve(P(extra_args={"n": n}))


@pytest.mark.parametrize("height,width", [("400", "600"), (400.0, 600.0), (True, 600), (0, 600), (400, -600)])
def test_explicit_size_must_be_positive_integers(height, width):
    """The chat API passes ``height`` and ``width`` from the request body as they come: they are checked before any
    arithmetic, so a string or a float is a client error (400), not a server error (500)."""
    with pytest.raises(OmniClientError, match="positive integers"):
        resolve(P(height=height, width=width))


def test_output_types():
    assert resolve(P()).output_type == "pil"
    assert resolve(P(output_type="pt")).output_type == "pt"
    assert resolve(P(output_type="np")).output_type == "np"
    with pytest.raises(OmniClientError, match="output_type"):
        resolve(P(output_type="latent"))


def test_output_limit_edges():
    assert resolve(P(), (2048, 2048)).upscale_factor == 4
    with pytest.raises(OmniClientError, match="pixels"):
        resolve(P(), (2048, 2049))
    with pytest.raises(OmniClientError, match="pixels"):
        resolve_params(P(extra_args={"upscale_factor": 1}), (100, 100), CONFIG, 100 * 100 - 1)


def test_server_image_size_limit_applies_after_the_scale():
    """``/v1/images/edits`` checks --max-generated-image-size against the input when ``size=auto`` and hands the
    limit over in ``extra_args``; the lower of the two limits applies to the output once the scale is known."""
    server = {MAX_GENERATED_IMAGE_SIZE_EXTRA_ARG: 1024 * 1024}
    auto = {"height_not_provided": True, "width_not_provided": True}
    with pytest.raises(OmniClientError, match="max-generated-image-size"):
        resolve(P(height=512, width=512, **auto, extra_args=server), (512, 512))
    assert resolve(P(height=256, width=256, **auto, extra_args=server), (256, 256)).upscale_factor == 4
    assert resolve(P(extra_args={MAX_GENERATED_IMAGE_SIZE_EXTRA_ARG: LIMIT * 4}), (2048, 2048)).upscale_factor == 4
    with pytest.raises(OmniClientError, match=MAX_GENERATED_IMAGE_SIZE_EXTRA_ARG):
        resolve(P(extra_args={MAX_GENERATED_IMAGE_SIZE_EXTRA_ARG: "1048576"}))


def test_padded_tile_grid_counts_against_the_limit():
    """A side shorter than the low-quality tile is padded to it, and the blend buffers cover the padded grid.

    16384x1 at x4 is processed as 65536x1024 = 8192^2 pixels and fits the limit; one more column does not, although
    its output alone (65540x4) would.
    """
    assert resolve(P(extra_args={"upscale_factor": 4}), (1, 16384)).upscale_factor == 4
    with pytest.raises(OmniClientError, match="padded"):
        resolve(P(extra_args={"upscale_factor": 4}), (1, 16385))
    with pytest.raises(OmniClientError, match="padded"):
        resolve(P(extra_args={"upscale_factor": 4}), (1, 65536))


def test_one_tile_fits_any_limit():
    """One tile is processed at full size whatever the limit; under a smaller limit only its real output must fit."""
    assert resolve_params(P(extra_args={"upscale_factor": 1}), (100, 100), CONFIG, 100 * 100).upscale_factor == 1
    assert resolve_params(P(extra_args={"upscale_factor": 4}), (1, 2), CONFIG, 100).upscale_factor == 4


@pytest.mark.parametrize("size", [(0, 10), (10, 0)])
def test_empty_input_is_rejected(size):
    with pytest.raises(OmniClientError, match="empty"):
        resolve(P(), size)


def test_null_extra_args_mean_not_provided():
    p = resolve(P(extra_args={"upscale_factor": None, "creativity": None, "one_step_t": None, "overlap": None}))
    assert (p.upscale_factor, p.one_step_t, p.overlap) == (4, 0.244, 0.25)


def test_unknown_extra_args_ignored():
    p = resolve(P(extra_args={"cfg_text_scale": 1.0, "unrelated": "x"}))
    assert (p.upscale_factor, p.one_step_t) == (4, 0.244)


@pytest.mark.parametrize("raw,expected", [(None, 67108864), ("1000", 1000)])
def test_max_output_pixels(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(MAX_OUTPUT_PIXELS_ENV, raising=False)
    else:
        monkeypatch.setenv(MAX_OUTPUT_PIXELS_ENV, raw)
    assert max_output_pixels() == expected


@pytest.mark.parametrize("raw", ["abc", "0", "-5", ""])
def test_max_output_pixels_invalid(monkeypatch, raw):
    monkeypatch.setenv(MAX_OUTPUT_PIXELS_ENV, raw)
    with pytest.raises(ValueError, match="VLLM_OMNI_KANDINSKY_IMAGE_SR_MAX_OUTPUT_PIXELS"):
        max_output_pixels()


def test_bundle_config_from_files(tmp_path):
    (tmp_path / "transformer").mkdir()
    (tmp_path / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "KandinskyImageSRPipeline",
                "upscale_factors": [1, 2, 4],
                "one_step_t_by_factor": {"2": 0.15, "4": 0.244},
                "tile_size": 1024,
                "overlap": 0.25,
                "scale_factor": [1, 1, 1],
            }
        )
    )
    (tmp_path / "transformer" / "config.json").write_text(
        json.dumps({"baked_timesteps": list(BAKED_26), "baked_latent_size": 128})
    )
    config = KandinskyImageSRBundleConfig.from_bundle(tmp_path)
    assert config == CONFIG
