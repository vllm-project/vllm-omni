#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail

PORT="${VLLM_OMNI_TEST_S3_PORT:-5000}"
BUCKET="${VLLM_OMNI_TEST_S3_BUCKET:-vllm-omni-storage-itest}"
ENDPOINT="http://127.0.0.1:${PORT}"
export AWS_ACCESS_KEY_ID=testing
export AWS_SECRET_ACCESS_KEY=testing
export AWS_DEFAULT_REGION=us-east-1

MOTO_DIR="$(mktemp -d)"
MOTO_LOG="${MOTO_DIR}/moto-s3.log"
if command -v uv >/dev/null 2>&1; then
    uv pip install --quiet --target "${MOTO_DIR}" "moto[server]==5.2.5"
else
    python3 -m pip install --quiet --target "${MOTO_DIR}" "moto[server]==5.2.5"
fi
export PYTHONPATH="${MOTO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

python3 -m moto.server -H 127.0.0.1 -p "${PORT}" >"${MOTO_LOG}" 2>&1 &
SERVER_PID=$!
cleanup() {
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    rm -rf "${MOTO_DIR}"
}
trap cleanup EXIT

ready=0
for _ in $(seq 1 100); do
    if python3 - "${PORT}" <<'PY'
import socket
import sys

try:
    with socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=0.2):
        pass
except OSError:
    raise SystemExit(1)
PY
    then
        ready=1
        break
    fi
    sleep 0.1
done

if [ "${ready}" -ne 1 ]; then
    cat "${MOTO_LOG}" >&2
    exit 1
fi

python3 - "${ENDPOINT}" "${BUCKET}" <<'PY'
import os
import sys

import boto3

endpoint, bucket = sys.argv[1:3]
client = boto3.client("s3", endpoint_url=endpoint, region_name=os.environ["AWS_DEFAULT_REGION"])
existing = {item["Name"] for item in client.list_buckets().get("Buckets", [])}
if bucket not in existing:
    client.create_bucket(Bucket=bucket)
PY

VLLM_OMNI_TEST_S3_BUCKET="${BUCKET}" \
VLLM_OMNI_TEST_S3_ENDPOINT_URL="${ENDPOINT}" \
VLLM_OMNI_TEST_S3_REGION=us-east-1 \
python3 -m pytest tests/entrypoints/openai_api/test_storage_s3_integration.py -q
