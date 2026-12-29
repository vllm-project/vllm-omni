# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Start the ordinary Omni server with a process-local benchmark pipeline."""

from vllm_omni.entrypoints.cli.main import main

from . import register_pipeline

if __name__ == "__main__":
    register_pipeline()
    main()
