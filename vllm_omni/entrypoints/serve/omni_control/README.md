# Omni Control Routes

This package owns operational Omni server-control routes such as sleep and
wakeup.

## Put Here

- Request/response models for `/v1/omni/*` operational controls.
- The sleep and wakeup routes in `api_router.py`.
- Small helpers that are specific to these operational controls.

## Do Not Put Here

- OpenAI modality endpoints.
- Generic server utilities that are shared outside Omni control.
- Engine implementation details for sleep or wakeup.
