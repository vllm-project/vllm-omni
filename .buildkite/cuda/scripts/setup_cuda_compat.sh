#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# Source this before any Python command in a CUDA CI job.
omni_cuda_driver_version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | awk 'NR == 1 {print $1}')
omni_cuda_driver_branch=${omni_cuda_driver_version%%.*}
case "$omni_cuda_driver_branch" in
    ''|*[!0-9]*)
        echo "Cannot determine the NVIDIA driver version for CUDA CI" >&2
        exit 1
        ;;
    535|570|580|590)
        omni_cuda_compat_dir=${VLLM_CUDA_COMPATIBILITY_PATH:-/opt/vllm-omni-cuda-compat}
        if [ ! -r "$omni_cuda_compat_dir/libcuda.so.1" ] || [ ! -r "$omni_cuda_compat_dir/libnvidia-ptxjitcompiler.so.1" ]; then
            echo "CUDA 13.2 forward compatibility libraries missing from $omni_cuda_compat_dir" >&2
            exit 1
        fi
        export LD_LIBRARY_PATH="$omni_cuda_compat_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        echo "Using CUDA 13.2 forward compatibility libraries with NVIDIA driver $omni_cuda_driver_version"
        ;;
    595)
        if ! dpkg --compare-versions "$omni_cuda_driver_version" ge 595.45.04; then
            echo "NVIDIA driver $omni_cuda_driver_version predates native CUDA 13.2" >&2
            exit 1
        fi
        ;;
    *)
        if [ "$omni_cuda_driver_branch" -lt 595 ]; then
            echo "NVIDIA driver $omni_cuda_driver_version is outside the supported CUDA 13.2 branches" >&2
            exit 1
        fi
        ;;
esac
