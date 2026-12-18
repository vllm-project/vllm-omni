#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# Source from the repository root in the installed serving environment.
# Use a subshell so sourcing does not change the caller's options. Explicitly
# propagate failures: Bash ignores errexit inside a conditional subshell.
if ! (
    set -euo pipefail
    reference_env="${P_IMAGE_REFERENCE_ENV:-$PWD/tests/e2e/accuracy/p_image_oss/.venv}"
    # Keep local reference packages first. Inherit only the serving interpreter's
    # enabled dependency roots below, rather than implicitly adding base packages.
    python -m venv "$reference_env" || exit 1
    python - "$reference_env" <<'PY' || exit 1
import subprocess
import sys
from pathlib import Path

reference_python = Path(sys.argv[1]).resolve() / "bin/python"
target = subprocess.check_output(
    [str(reference_python), "-c", "import site; print(site.getsitepackages()[0])"], text=True
).strip()
# sys.path carries the effective order, including an enabled user-site before
# system dist-packages. site.getsitepackages() alone loses that precedence.
dependency_roots = list(dict.fromkeys(
    str(Path(entry).resolve()) for entry in sys.path
    if entry and Path(entry).name in {"site-packages", "dist-packages"}
))
assert dependency_roots, "No serving dependency roots found"
Path(target, "serving_dependencies.pth").write_text(
    "\n".join(dependency_roots) + "\n", encoding="utf-8"
)
PY
    # Inherit torch/CUDA and serving dependencies. Pin the reference-only
    # Diffusers revision that adds the P-Image-OSS modular pipeline locally.
    "$reference_env/bin/python" -m pip install --no-deps \
        'diffusers @ git+https://github.com/huggingface/diffusers.git@40992e4044186e292c46c3e4a4c9350d51e1b99e'
); then
    return 1
fi
P_IMAGE_REFERENCE_PYTHON=$(python - "${P_IMAGE_REFERENCE_ENV:-$PWD/tests/e2e/accuracy/p_image_oss/.venv}" <<'PY'
import sys
from pathlib import Path
print(Path(sys.argv[1]).resolve() / "bin/python")
PY
) || return 1
export P_IMAGE_REFERENCE_PYTHON
