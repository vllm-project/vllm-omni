# Cosmos3 HTTP client

Install with `python -m pip install ./plugins/cosmos3_client`. The base package
requires only NumPy, Pillow, pybase64, requests and urllib3. It contains no LIBERO assets,
simulator, Torch, inference-server dependency or implicit resource downloader.

```bash
vllm-omni-cosmos3-client --server-url http://127.0.0.1:8101 \
  --image observation.png --prompt 'pick up the object' --stream
```

`ActionEnvironmentClient` provides `predict`, `predict_batch`, `predict_stream`
and `predict_batch_stream`. Streaming callbacks run on the caller thread;
`_StreamingActionRequest` and `_BatchStreamingActionRequest` run reception on a
background thread and deliver indexed actions in order for concurrent execution.
EOF without a final event and background request failures raise errors.

Tests live in `tests/plugins/cosmos3_client/` and use fake clients or loopback
HTTP. Install the package before running those tests. LIBERO evaluation and
rendering are separate optional benchmark integrations.
