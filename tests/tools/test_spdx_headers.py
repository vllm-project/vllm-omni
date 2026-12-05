# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The header gate preserves retained licensing and rejects ambiguous headers."""

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
CHECKER = Path(__file__).resolve().parents[2] / "tools/pre_commit/check_spdx_header.py"
COPYRIGHT = "# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project\n"


def check(path):
    return subprocess.run([sys.executable, str(CHECKER), str(path)], capture_output=True, text=True)


@pytest.mark.parametrize("expression", ["Apache-2.0", "Apache-2.0 AND OpenMDW-1.1"])
def test_single_supported_header_passes_without_rewriting(tmp_path, expression):
    path = tmp_path / "derived.py"
    source = f"# SPDX-License-Identifier: {expression}\n{COPYRIGHT}\nvalue = 1\n"
    path.write_text(source)
    assert check(path).returncode == 0
    assert path.read_text() == source


def test_adding_project_copyright_preserves_combined_license(tmp_path):
    path = tmp_path / "derived.py"
    original = "# SPDX-FileCopyrightText: Copyright NVIDIA CORPORATION\n"
    expression = "# SPDX-License-Identifier: Apache-2.0 AND OpenMDW-1.1\n"
    path.write_text(expression + original + "value = 1\n")
    assert check(path).returncode == 1
    assert check(path).returncode == 0
    source = path.read_text()
    assert source.count("SPDX-License-Identifier:") == 1
    assert expression in source and original in source and COPYRIGHT in source


@pytest.mark.parametrize(
    "licenses",
    [
        "# SPDX-License-Identifier: Apache-2.0\n# SPDX-License-Identifier: OpenMDW-1.1\n",
        "# SPDX-License-Identifier: Apache-2.0\n# SPDX-License-Identifier: Apache-2.0\n",
        "# SPDX-License-Identifier: Unknown-License\n",
        "# SPDX-License-Identifier: OpenMDW-1.1\n",
    ],
)
def test_duplicate_or_unsupported_license_is_reported_without_rewriting(tmp_path, licenses):
    path = tmp_path / "derived.py"
    source = licenses + COPYRIGHT + "value = 1\n"
    path.write_text(source)
    result = check(path)
    assert result.returncode == 1
    assert "Unsupported or duplicate" in result.stdout
    assert path.read_text() == source


@pytest.mark.parametrize("prefix,suffix", [("#", ".py"), ("//", ".rs")])
@pytest.mark.parametrize("spacing", ["", "  ", "\t"])
@pytest.mark.parametrize("duplicate", [False, True])
def test_noncanonical_comment_spacing_cannot_hide_existing_license(tmp_path, prefix, suffix, spacing, duplicate):
    path = tmp_path / ("derived" + suffix)
    source = f"{prefix}{spacing}SPDX-License-Identifier: MIT\n"
    if duplicate:
        source = f"{prefix} SPDX-License-Identifier: Apache-2.0\n" + source
    source += f"{prefix} SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project\n"
    path.write_text(source)
    assert check(path).returncode == 1
    assert path.read_text() == source


@pytest.mark.parametrize("suffix,prefix", [(".py", "#"), (".rs", "//")])
@pytest.mark.parametrize("expression", ["Apache-2.0", "Apache-2.0 AND OpenMDW-1.1"])
def test_missing_final_newline_does_not_join_license_and_copyright(tmp_path, suffix, prefix, expression):
    path = tmp_path / ("derived" + suffix)
    license_line = f"{prefix}SPDX-License-Identifier: {expression}"
    path.write_text(license_line)
    assert check(path).returncode == 1
    assert check(path).returncode == 0
    assert path.read_text().splitlines() == [
        license_line,
        f"{prefix} SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project",
    ]
