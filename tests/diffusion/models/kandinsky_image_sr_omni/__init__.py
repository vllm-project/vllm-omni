# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the native Kandinsky ImageSR 2.0 port.

The folder is not named ``kandinsky_image_sr``: pytest puts ``tests/diffusion/models`` on ``sys.path``, and a test
package with that name would shadow the reference ``kandinsky_image_sr`` package these tests compare against.
"""
