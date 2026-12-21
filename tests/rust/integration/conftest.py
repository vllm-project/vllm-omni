# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from tests.rust import require_native


@pytest.fixture(params=["python", "rust"])
def backend(request):
    if request.param == "rust":
        require_native()
    return request.param
