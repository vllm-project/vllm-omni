# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pre-release image health gate for vLLM-Omni NPU images.

The NPU image (docker/Dockerfile.npu) is built on top of the vllm-ascend
base image and adds the editable vllm_omni install on top of it. The
base-image build gates triton consistency itself
(vllm-project/vllm-ascend#27106); this gate covers what the final image
adds on top:

   1. import-smoke        the full entry chain (vllm, vllm_ascend, torch_npu,
                          vllm_omni) imports inside the image, with the CANN
                          environment sourced and the subprocess run from a
                          neutral cwd (/tmp, not the build WORKDIR: with the
                          checkout on sys.path[0] a broken vllm_omni editable
                          registration would still import and pass). This is
                          the check the v0.32.0 A2 arm64 incident
                          (vllm-project/vllm-ascend#26731) showed is required
                          before a tag is published.
  2. editable-survival   every editable (PEP 660) install target still
                         exists: plain path .pth lines, finder-style .pth
                         files (their MAPPING / NAMESPACES dicts) and PEP 610
                         direct_url.json records with dir_info.editable.
                         vllm_omni itself is installed editable by
                         Dockerfile.npu, so a deleted source tree is caught
                         here.

Exit status: 0 when no check hard-fails, 1 otherwise.

The default site-packages path is resolved from the running interpreter,
so `python3 tools/image_health_check.py` works unmodified inside the built
image.
"""

import argparse
import json
import re
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

ENTRY_MODULES = ("vllm", "vllm_ascend", "torch_npu", "vllm_omni")
MARKER = "IMAGE_HEALTH_IMPORT_OK"
CANN_ENV_SCRIPTS = (
    "/usr/local/Ascend/ascend-toolkit/set_env.sh",
    "/usr/local/Ascend/nnal/atb/set_env.sh",
)
# The smoke subprocess must not inherit the build WORKDIR: `python -c`
# puts the cwd on sys.path[0], so with WORKDIR = the source checkout a
# broken vllm_omni editable registration would still import from the
# checkout and pass the gate. Run from a neutral directory instead.
SMOKE_CWD = "/tmp"

# PEP 660 editable finders always use module names of the form
# __editable___<name>_finder; other `import ...` lines in .pth files
# (e.g. distutils-precedence.pth's `import os; ...`) are not editables.
FINDER_PTH_RE = re.compile(r"^\s*import\s+(__editable__\w+)")
PATH_IN_QUOTE_RE = re.compile(r"['\"](/[^\s'\"]+)['\"]")


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    hard: bool
    detail: str
    extra: str = ""

    @property
    def status(self) -> str:
        if self.ok:
            return "PASS" if self.hard else "WARN"
        return "FAIL"


def default_site_packages() -> Path:
    return Path(sysconfig.get_paths()["purelib"])


def _cann_import_command(modules, marker) -> list:
    """Bash command that sources CANN (if present) then imports the given modules."""
    parts = []
    for script in CANN_ENV_SCRIPTS:
        parts.append("[ -f %s ] && . %s || true" % (script, script))
    parts.append(
        "%s -c \"import %s; print('%s')\"" % (sys.executable, ", ".join(modules), marker)
    )
    return ["bash", "-c", " ; ".join(parts)]


def build_import_command() -> list:
    """Command for the import smoke test: the entry chain must import."""
    return _cann_import_command(ENTRY_MODULES, MARKER)


def run_import_smoke(runner=subprocess.run, **_kwargs) -> CheckResult:
    """Check 1: the entry chain must import inside the image.

    Requires the CANN environment plus the full vllm -> vllm_ascend ->
    torch_npu -> vllm_omni chain; a bare `import vllm` is not sufficient,
    the original broken image passed it. The subprocess runs from SMOKE_CWD
    (neutral): inheriting the checkout WORKDIR would put the source tree on
    sys.path[0] and mask a broken editable registration of vllm_omni.
    """
    proc = runner(
        build_import_command(),
        capture_output=True,
        text=True,
        cwd=SMOKE_CWD,
    )
    if proc.returncode == 0 and MARKER in proc.stdout:
        return CheckResult(
            "import-smoke", True, True,
            "entry chain imported: %s" % ", ".join(ENTRY_MODULES),
        )
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()
    tail = " | ".join(tail[-3:]) if tail else "(no output)"
    return CheckResult(
        "import-smoke", False, True, "rc=%d :: %s" % (proc.returncode, tail),
    )


def _finder_targets(site: Path, finder_mod: str):
    """Targets recorded by a finder-style editable's `__editable___X_finder.py`.

    Returns (path, require_py) pairs: MAPPING values are code dirs (must
    contain .py), NAMESPACES values are data dirs (existence only).
    """
    finder = site / (finder_mod + ".py")
    if not finder.exists():
        return []
    out = []
    for line in finder.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if stripped.startswith("MAPPING"):
            out.extend((p, True) for p in PATH_IN_QUOTE_RE.findall(stripped))
        elif stripped.startswith("NAMESPACES"):
            out.extend((p, False) for p in PATH_IN_QUOTE_RE.findall(stripped))
    return out


def _editable_targets(site: Path):
    """All editable (PEP 660) install targets recorded under site-packages.

    Returns (targets, broken): targets maps path -> require_py, broken lists
    dangling references (e.g. a .pth importing a finder module whose .py
    file no longer exists) that must fail the gate.
    """
    targets = {}
    broken = []
    for pth in sorted(site.glob("*.pth")):
        for line in pth.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("import "):
                m = FINDER_PTH_RE.match(line)
                if not m:
                    continue
                finder_mod = m.group(1)
                if not (site / (finder_mod + ".py")).exists():
                    broken.append("%s (finder module missing)" % pth.name)
                    continue
                for path, require_py in _finder_targets(site, finder_mod):
                    targets[path] = require_py
            else:
                target_path = Path(line)
                if not target_path.is_absolute():
                    target_path = site / target_path
                targets[str(target_path.resolve())] = True
    for du in sorted(site.glob("*.dist-info/direct_url.json")):
        try:
            data = json.loads(du.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        url = data.get("url") or ""
        if data.get("dir_info", {}).get("editable") and urlparse(url).scheme == "file":
            targets[unquote(urlparse(url).path) or "/"] = True
    return targets, broken


def check_editables(site: Path) -> CheckResult:
    """Check 2: editable install sources must still be on disk.

    An image that deleted the editable source tree after install still
    "installs" cleanly, then dies on first import (the vllm_ascend failure
    in vllm-project/vllm-ascend#26731).
    """
    targets, broken = _editable_targets(site)
    if not targets and not broken:
        return CheckResult("editable-survival", True, True, "no editable installs found")
    dead = list(broken)
    for path, require_py in sorted(targets.items()):
        t = Path(path)
        if not t.exists():
            dead.append("%s (missing)" % path)
        elif require_py:
            if t.is_dir() and not any(t.rglob("*.py")):
                dead.append("%s (no .py files)" % path)
            elif t.is_file() and t.suffix != ".py":
                dead.append("%s (not a .py file)" % path)
    if dead:
        return CheckResult(
            "editable-survival", False, True,
            "dangling editable target(s): %s" % "; ".join(dead[:5]),
        )
    return CheckResult(
        "editable-survival", True, True,
        "%d editable target(s) alive" % len(targets),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Pre-release image health gate for vLLM-Omni NPU images "
                    "(vllm-project/vllm-omni#12508)."
    )
    parser.add_argument(
        "--site-packages",
        default=None,
        help="override the site-packages dir (defaults to this interpreter's)",
    )
    parser.add_argument("--python", default="python3", help=argparse.SUPPRESS)
    parser.add_argument(
        "--verbose", action="store_true", help="print the import command line"
    )
    args = parser.parse_args(argv)

    site = Path(args.site_packages) if args.site_packages else default_site_packages()
    if not site.is_dir():
        print("site-packages directory %s does not exist; refusing to report "
              "on a nonexistent target" % site)
        print("IMAGE_HEALTH_GATE: FAIL")
        return 1
    if args.verbose:
        print("site-packages: %s" % site)
        print("import command: %s" % " ".join(build_import_command()))

    results = [
        run_import_smoke(),
        check_editables(site),
    ]

    hard_failed = [r for r in results if (not r.ok) and r.hard]
    for r in results:
        print("[%s] %s: %s" % (r.status, r.name, r.detail))
        if r.extra:
            print(r.extra)

    if hard_failed:
        print("IMAGE_HEALTH_GATE: FAIL")
        return 1
    print("IMAGE_HEALTH_GATE: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
