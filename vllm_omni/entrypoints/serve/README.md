# Serve Entrypoint Helpers

This package contains server-level helpers for assembling and operating the
HTTP/FastAPI serving process.

## What Belongs Here

- Helpers that are about the server app rather than a public OpenAI endpoint
  family.
- Operational route packages such as profiling and Omni control.
- Shared server utilities that mirror upstream `vllm.entrypoints.serve.utils`
  concepts.

## What Does Not Belong Here

- OpenAI protocol schemas or response bodies.
- Image, video, audio, or streaming-input request parsing.
- Serving model implementations.

`openai/api_server.py` mounts the Omni control router and conditionally mounts
the profiler router. Media routes remain in the OpenAI package.
