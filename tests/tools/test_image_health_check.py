# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for tools/image_health_check.py.

Fixture-based: fake site-packages trees are built in tmpdir and every
subprocess call is injected, so the suite needs no NPU, no network and
no vllm/vllm_omni install. Run with:

    python3 -m pytest tests/tools/test_image_health_check.py -v
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "tools" / "image_health_check.py"


def _load():
    spec = importlib.util.spec_from_file_location("image_health_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["image_health_check"] = mod
    spec.loader.exec_module(mod)
    return mod


ihc = _load()


def _sitepackages(tmp_path):
    sp = tmp_path / "site-packages"
    sp.mkdir()
    return sp


def _finder_editable(sp, target):
    """PEP 660 finder-style editable: pth does `import __editable___X_finder`."""
    mod = "__editable___demo_1_0_finder"
    (sp / ("__editable__.demo-1.0.pth")).write_text(
        "import %s; %s.install()\n" % (mod, mod)
    )
    (sp / (mod + ".py")).write_text(
        "MAPPING: dict[str, str] = {'demo': '%s'}\n" % target
    )


# ---- editable survival -------------------------------------------------------


def test_editables_dangling_missing_fails(tmp_path):
    sp = _sitepackages(tmp_path)
    (sp / "__editable__.demo-1.0.pth").write_text("/nonexistent/demo-src\n")
    r = ihc.check_editables(sp)
    assert not r.ok and r.hard
    assert "(missing)" in r.detail


def test_editables_empty_dir_fails(tmp_path):
    sp = _sitepackages(tmp_path)
    target = tmp_path / "empty-src"
    target.mkdir()
    (sp / "__editable__.demo-1.0.pth").write_text(str(target) + "\n")
    r = ihc.check_editables(sp)
    assert not r.ok and r.hard
    assert "(no .py files)" in r.detail


def test_editables_relative_pth_resolves_against_site(tmp_path):
    # Relative .pth entries are relative to site-packages, not the CWD.
    sp = _sitepackages(tmp_path)
    src = sp / "demo-src"
    src.mkdir()
    (src / "demo.py").write_text("X = 1\n")
    (sp / "__editable__.demo-1.0.pth").write_text("demo-src\n")
    r = ihc.check_editables(sp)
    assert r.ok and r.hard
    assert "1 editable target(s) alive" in r.detail


def test_editables_finder_alive_passes(tmp_path):
    # The vllm/vllm_ascend/vllm_omni editables in the real images are
    # finder-style (PEP 660), not plain path lines.
    sp = _sitepackages(tmp_path)
    src = tmp_path / "demo-src"
    src.mkdir()
    (src / "demo.py").write_text("X = 1\n")
    _finder_editable(sp, str(src))
    r = ihc.check_editables(sp)
    assert r.ok and r.hard
    assert "1 editable target(s) alive" in r.detail


def test_editables_finder_missing_fails(tmp_path):
    sp = _sitepackages(tmp_path)
    _finder_editable(sp, str(tmp_path / "src"))
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "demo.py").write_text("X = 1\n")
    (sp / "__editable___demo_1_0_finder.py").unlink()
    r = ihc.check_editables(sp)
    assert not r.ok and r.hard
    assert "(finder module missing)" in r.detail


def test_editables_wheel_install_ignored(tmp_path):
    # Plain wheel install (archive_info, no dir_info): the wheel artifact is
    # deleted after install by design and must not be flagged.
    sp = _sitepackages(tmp_path)
    di = sp / "pkg-2.0.dist-info"
    di.mkdir()
    (di / "direct_url.json").write_text(
        '{"url": "file:///tmp/pkg-2.0-py3-none-any.whl", '
        '"archive_info": {"hash": "sha256=abc"}}\n'
    )
    r = ihc.check_editables(sp)
    assert r.ok and r.hard
    assert "no editable installs found" in r.detail


def test_editables_single_file_module_alive(tmp_path):
    sp = _sitepackages(tmp_path)
    mod = tmp_path / "solo.py"
    mod.write_text("X = 1\n")
    (sp / "__editable__.demo-1.0.pth").write_text(str(mod) + "\n")
    r = ihc.check_editables(sp)
    assert r.ok and r.hard
    assert "1 editable target(s) alive" in r.detail


def test_editables_single_file_non_py_fails(tmp_path):
    sp = _sitepackages(tmp_path)
    mod = tmp_path / "solo.txt"
    mod.write_text("not python\n")
    (sp / "__editable__.demo-1.0.pth").write_text(str(mod) + "\n")
    r = ihc.check_editables(sp)
    assert not r.ok and r.hard
    assert "(not a .py file)" in r.detail


def test_editables_alive_passes(tmp_path):
    sp = _sitepackages(tmp_path)
    t1 = tmp_path / "src1"
    t1.mkdir()
    (t1 / "a.py").write_text("X = 1\n")
    (sp / "__editable__.demo-1.0.pth").write_text(str(t1) + "\n")
    t2 = tmp_path / "sp ace"
    t2.mkdir()
    (t2 / "b.py").write_text("Y = 2\n")
    di = sp / "other-2.0.dist-info"
    di.mkdir()
    (di / "direct_url.json").write_text(
        '{"url": "file://%s", "dir_info": {"editable": true}}\n'
        % str(t2).replace(" ", "%20")
    )
    r = ihc.check_editables(sp)
    assert r.ok and r.hard
    assert "2 editable target(s) alive" in r.detail


def test_editables_none_passes(tmp_path):
    sp = _sitepackages(tmp_path)
    r = ihc.check_editables(sp)
    assert r.ok and r.hard
    assert "no editable installs found" in r.detail


# ---- import smoke -------------------------------------------------------------


def test_import_command_shape():
    cmd = ihc.build_import_command()
    assert cmd[0] == "bash"
    body = cmd[2]
    for module in ihc.ENTRY_MODULES:
        assert module in body
    assert "vllm_omni" in body
    assert ihc.MARKER in body
    assert "set_env.sh" in body


def test_import_smoke_passes():
    def runner(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=ihc.MARKER + "\n", stderr="")

    r = ihc.run_import_smoke(runner=runner)
    assert r.ok and r.hard
    assert r.status == "PASS"


def test_import_smoke_fails_with_tail():
    def runner(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 1, stdout="",
            stderr="ModuleNotFoundError: No module named 'vllm_ascend'\n",
        )

    r = ihc.run_import_smoke(runner=runner)
    assert not r.ok and r.hard
    assert "rc=1" in r.detail
    assert "vllm_ascend" in r.detail


def test_import_smoke_runs_from_neutral_cwd():
    # `python -c` puts the cwd on sys.path[0]; inheriting the build WORKDIR
    # (the source checkout) would let a broken vllm_omni editable
    # registration still import and pass. The subprocess must run from a
    # neutral directory instead.
    calls = []

    def runner(cmd, **kwargs):
        calls.append(kwargs)
        return subprocess.CompletedProcess(cmd, 0, stdout=ihc.MARKER + "\n", stderr="")

    r = ihc.run_import_smoke(runner=runner)
    assert r.ok and r.hard
    assert calls[0].get("cwd") == ihc.SMOKE_CWD
    assert Path(ihc.SMOKE_CWD).is_absolute()


def test_import_smoke_broken_registration_neutral_cwd_fails(tmp_path):
    # Regression (P2): the source tree is intact but its editable
    # registration (.pth/finder) is gone. From a neutral cwd the import
    # must fail, so the gate cannot pass on the checkout being on
    # sys.path[0]; editable-survival alone sees no registration and is
    # neutral, which is why this scenario needs the neutral-cwd smoke.
    checkout = tmp_path / "checkout"
    (checkout / "vllm_omni").mkdir(parents=True)
    (checkout / "vllm_omni" / "__init__.py").write_text("X = 1\n")
    sp = _sitepackages(tmp_path)  # no .pth, no finder: registration removed

    def runner(cmd, **kwargs):
        # Emulate the real subprocess: cwd is neutral, so the checkout is
        # NOT importable.
        assert kwargs.get("cwd") == ihc.SMOKE_CWD
        return subprocess.CompletedProcess(
            cmd, 1, stdout="",
            stderr="ModuleNotFoundError: No module named 'vllm_omni'\n",
        )

    r = ihc.run_import_smoke(runner=runner)
    assert not r.ok and r.hard
    assert "vllm_omni" in r.detail
    assert ihc.check_editables(sp).detail == "no editable installs found"


# ---- main(): exit code + report text ------------------------------------------


def test_main_green_exit0(tmp_path, monkeypatch, capsys):
    sp = _sitepackages(tmp_path)
    t = tmp_path / "src"
    t.mkdir()
    (t / "a.py").write_text("X = 1\n")
    (sp / "__editable__.demo-1.0.pth").write_text(str(t) + "\n")
    monkeypatch.setattr(ihc, "run_import_smoke",
                       lambda **kw: ihc.CheckResult("import-smoke", True, True, "ok"))
    rc = ihc.main(["--site-packages", str(sp)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "IMAGE_HEALTH_GATE: PASS" in out
    assert "[PASS] editable-survival" in out


def test_main_red_exit1(tmp_path, monkeypatch, capsys):
    sp = _sitepackages(tmp_path)
    (sp / "__editable__.demo-1.0.pth").write_text("/nonexistent/demo-src\n")
    monkeypatch.setattr(ihc, "run_import_smoke",
                       lambda **kw: ihc.CheckResult("import-smoke", True, True, "ok"))
    rc = ihc.main(["--site-packages", str(sp)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "IMAGE_HEALTH_GATE: FAIL" in out
    assert "[FAIL] editable-survival" in out


def test_main_missing_site_fails(tmp_path, capsys):
    rc = ihc.main(["--site-packages", str(tmp_path / "does-not-exist")])
    out = capsys.readouterr().out
    assert rc == 1
    assert "does not exist" in out
    assert "IMAGE_HEALTH_GATE: FAIL" in out
