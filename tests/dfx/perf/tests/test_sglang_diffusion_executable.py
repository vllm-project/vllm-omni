# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from tests.dfx.perf.scripts import sglang_omni_server


def test_diffusion_executable_finds_sglang_without_sgl_omni(monkeypatch, tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    sglang = bindir / "sglang"
    sglang.write_text("#!/bin/sh\n")
    sglang.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.delenv("SGLANG_OMNI_EXECUTABLE", raising=False)
    assert sglang_omni_server.diffusion_executable() == str(sglang.resolve())
