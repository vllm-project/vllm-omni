#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

omni_source="$PWD/vllm_omni"
omni_wheel=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/vllm_omni
if [ ! -f "$omni_wheel/__init__.py" ]; then
    echo "Missing installed Omni wheel at $omni_wheel" >&2
    exit 1
fi
if [ "$omni_source" -ef "$omni_wheel" ]; then
    return 0
fi
if [ ! "$PWD" -ef "${BUILDKITE_BUILD_CHECKOUT_PATH:?}" ] || [ ! -d "$omni_source" ] || [ -L "$omni_source" ]; then
    echo "Expected the Buildkite source checkout at $PWD" >&2
    exit 1
fi

restore_omni_source() {
    if [ -L "$omni_source" ] && [ "$omni_source" -ef "$omni_wheel" ]; then
        unlink "$omni_source"
    fi
    mv -T "$omni_backup/vllm_omni" "$omni_source"
    rmdir "$omni_backup"
}

omni_backup=$(mktemp -d "$PWD/.omni-source.XXXXXX") || exit 1
mv -T "$omni_source" "$omni_backup/vllm_omni" || exit 1
trap restore_omni_source EXIT
ln -sT "$omni_wheel" "$omni_source" || exit 1
