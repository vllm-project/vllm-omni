#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#
# Publish Docker images from ECR staging to DockerHub.
#
# Usage:
#   publish-release-images.sh            # release mode (default)
#   publish-release-images.sh release
#   publish-release-images.sh nightly
#   publish-release-images.sh {release|nightly} xpu   # vllm/vllm-omni-xpu, x86_64 only
#
# Release tags: latest, v<version>
# Nightly tags: nightly, nightly-<commit>

set -euo pipefail

MODE="${1:-release}"
VARIANT="${2:-}"

DOCKERHUB_REPO="vllm/vllm-omni${VARIANT:+-$VARIANT}"
ECR_REPO="public.ecr.aws/q9t5s3a7/vllm-omni-release-repo"
COMMIT="$BUILDKITE_COMMIT"
PRIMARY_TAGS=()
EXTRA_MANIFEST_TAGS=()

case "${MODE}" in
  release)
    RELEASE_VERSION=$(buildkite-agent meta-data get release-version --default "" | sed 's/^v//')
    if [ -z "${RELEASE_VERSION}" ]; then
      echo "ERROR: release-version metadata not set"
      exit 1
    fi
    PRIMARY_TAGS=("latest" "v${RELEASE_VERSION}")
    ;;
  nightly)
    # Commit-pinned manifest reuses nightly-{x86_64,aarch64} arch images.
    PRIMARY_TAGS=("nightly")
    EXTRA_MANIFEST_TAGS=("nightly-${COMMIT}")
    ;;
  *)
    echo "Usage: $0 {release|nightly}"
    exit 2
    ;;
esac

if [ "${VARIANT}" = "cu135" ]; then
  if [ "${MODE}" != "nightly" ]; then
    echo "The cu135 variant supports nightly publication only"
    exit 2
  fi
  DOCKERHUB_REPO="vllm/vllm-omni"
  PRIMARY_TAGS=("cu135-nightly")
  EXTRA_MANIFEST_TAGS=("cu135-nightly-${COMMIT}")
fi

echo "========================================"
echo "Publishing ${MODE} images to ${DOCKERHUB_REPO}"
echo "  Commit: ${COMMIT}"
echo "  Primary tags: ${PRIMARY_TAGS[*]}"
if [ ${#EXTRA_MANIFEST_TAGS[@]} -gt 0 ]; then
  echo "  Extra manifests: ${EXTRA_MANIFEST_TAGS[*]}"
fi
echo "========================================"

aws ecr-public get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin public.ecr.aws/q9t5s3a7

if [ -n "${VARIANT}" ] && [ "${VARIANT}" != "cu135" ]; then
  SRC="${ECR_REPO}:${COMMIT}-${VARIANT}"
  docker pull "${SRC}"
  for tag in "${PRIMARY_TAGS[@]}" ${EXTRA_MANIFEST_TAGS[@]+"${EXTRA_MANIFEST_TAGS[@]}"}; do
    docker tag "${SRC}" "${DOCKERHUB_REPO}:${tag}"
    docker push "${DOCKERHUB_REPO}:${tag}"
  done
  echo "Successfully published ${MODE} ${VARIANT} images"
  exit 0
fi

SRC_X86="${ECR_REPO}:${COMMIT}-x86_64${VARIANT:+-$VARIANT}"
SRC_ARM="${ECR_REPO}:${COMMIT}-aarch64${VARIANT:+-$VARIANT}"

docker pull "${SRC_X86}"
docker pull "${SRC_ARM}"

publish_manifest() {
  local tag="$1"
  local arch_tag_base="$2"
  docker manifest rm "${DOCKERHUB_REPO}:${tag}" || true
  docker manifest create \
    "${DOCKERHUB_REPO}:${tag}" \
    "${DOCKERHUB_REPO}:${arch_tag_base}-x86_64" \
    "${DOCKERHUB_REPO}:${arch_tag_base}-aarch64"
  docker manifest push "${DOCKERHUB_REPO}:${tag}"
}

for tag in "${PRIMARY_TAGS[@]}"; do
  docker tag "${SRC_X86}" "${DOCKERHUB_REPO}:${tag}-x86_64"
  docker tag "${SRC_ARM}" "${DOCKERHUB_REPO}:${tag}-aarch64"
  docker push "${DOCKERHUB_REPO}:${tag}-x86_64"
  docker push "${DOCKERHUB_REPO}:${tag}-aarch64"
  publish_manifest "${tag}" "${tag}"
done

ARCH_BASE="${PRIMARY_TAGS[0]}"
for tag in "${EXTRA_MANIFEST_TAGS[@]}"; do
  publish_manifest "${tag}" "${ARCH_BASE}"
done

echo ""
echo "Successfully published ${MODE} images"
