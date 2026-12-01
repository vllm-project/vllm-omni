# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CHECKER = Path(__file__).resolve().parents[2] / "tools" / "pre_commit" / "check_removed_serve_flag.py"


@pytest.mark.parametrize("separator", [" ", "="], ids=["separate-value", "equals-value"])
def test_rejects_removed_flag_with_unclosed_quote(tmp_path: Path, separator: str) -> None:
    script = tmp_path / "serve.sh"
    script.write_text(f'vllm serve model --stage-configs-path{separator}"unclosed\n', encoding="utf-8")

    result = subprocess.run([sys.executable, str(CHECKER), str(script)], capture_output=True, text=True, check=False)

    assert result.returncode == 1
    assert "Replace --stage-configs-path with --deploy-config" in result.stdout
