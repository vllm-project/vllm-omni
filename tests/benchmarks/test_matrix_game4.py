# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys

import pytest

from benchmarks.diffusion import benchmark_matrix_game4 as benchmark

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("source_option", ["--input", "--captions", "--compare"])
@pytest.mark.parametrize("suffix", [".npy", ".json"])
@pytest.mark.parametrize("alias", ["same", "normalized", "symlink", "hardlink"])
def test_output_alias_rejected_before_rendering(tmp_path, monkeypatch, source_option, suffix, alias):
    output = tmp_path / "result"
    destination = output.with_suffix(suffix)
    source = destination if alias in {"same", "normalized"} else tmp_path / "source"
    original = b"original source artifact; must survive even a failed benchmark"
    source.write_bytes(original)
    if alias == "normalized":
        (tmp_path / "subdir").mkdir()
        source = tmp_path / "subdir" / ".." / source.name
    elif alias == "symlink":
        destination.symlink_to(source)
    elif alias == "hardlink":
        destination.hardlink_to(source)

    inputs = {"--input": tmp_path / "geometry.npy", source_option: source}
    argv = ["benchmark", "--resources", str(tmp_path), "--scene", "racing", "--output", str(output)]
    for option, path in inputs.items():
        argv.extend([option, str(path)])
    if source_option == "--compare":
        argv.append("--require-exact")
    monkeypatch.setattr(sys, "argv", argv)

    def unexpected_render(*args):
        pytest.fail("An invalid output path must be rejected before rendering")

    monkeypatch.setattr(benchmark, "render_omni", unexpected_render)
    with pytest.raises(ValueError, match="aliases source artifact"):
        benchmark.main()
    assert source.read_bytes() == original
    assert destination.read_bytes() == original
    assert not output.with_suffix(".json" if suffix == ".npy" else ".npy").exists()


def test_distinct_output_paths_are_allowed(tmp_path, monkeypatch):
    argv = ["benchmark", "--resources", str(tmp_path), "--scene", "racing"]
    for option, name in (
        ("--input", "geometry.npy"),
        ("--captions", "captions.jsonl"),
        ("--compare", "reference.npy"),
        ("--output", "result"),
    ):
        argv.extend([option, str(tmp_path / name)])
    monkeypatch.setattr(sys, "argv", argv)
    benchmark.validate_output_paths(benchmark.arguments())
    assert not list(tmp_path.iterdir())
