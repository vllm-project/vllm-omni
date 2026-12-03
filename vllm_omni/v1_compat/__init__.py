# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vendored pre-#61452 KV-cache spec types retired by upstream vLLM.

Upstream moved the KV-cache allocation policy out of ``KVCacheSpec``
(#61452, present at pin eff4de9be3): window geometry now lives in the
manager config and the spec-level ``SlidingWindowSpec`` was removed. Omni's
chunk-window / duplex-window stacks are spec-driven, so the retired spec is
vendored here verbatim.
"""
