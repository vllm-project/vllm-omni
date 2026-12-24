# Profile Routes

This package owns the profiling request schema and HTTP routes.

## Put Here

- Request/response models for `/start_profile` and `/stop_profile`.
- Profile-specific helper functions.
- The profile router in `api_router.py`. Server startup still decides when to mount it.

## Do Not Put Here

- General server error handling.
- Engine profiling implementation internals.
- OpenAI modality endpoint logic.
