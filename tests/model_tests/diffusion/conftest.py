# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest


@pytest.fixture(scope="session", autouse=True)
def _isolated_server_storage(tmp_path_factory):
    # Generated videos are saved through ``STORAGE_MANAGER``. The default
    # /tmp/storage may belong to another user on shared hosts, turning every
    # /v1/videos status poll into a 500. Set this before the per-test
    # ``OmniServer`` subprocesses start; mirrors
    # tests/dfx/reliability/invalid_param_test/conftest.py and
    # tests/e2e/online_serving/test_lingbot_video.py.
    directory = tmp_path_factory.mktemp("diffusion-video-storage")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_OMNI_SERVER_STORAGE__PATH", str(directory))
        yield directory
