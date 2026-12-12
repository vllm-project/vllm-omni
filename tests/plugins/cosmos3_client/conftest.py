# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
import sys
from pathlib import Path

if os.environ.get("COSMOS3_TEST_INSTALLED_CLIENT") != "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "plugins/cosmos3_client"))
