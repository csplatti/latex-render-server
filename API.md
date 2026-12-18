# API

`POST /api/v1/texpng` accepts `application/json` with one required string field, `fragment`, of at most 20,000 Unicode characters. Extra fields are rejected. Successful responses contain PNG bytes with `Content-Type: image/png` and `Cache-Control: no-store`.

When `PLOM_LATEX_TOKEN` is set, send `Authorization: Bearer <token>`. Production configuration is disabled until renderer isolation is verified; it also requires a token. Liveness and readiness endpoints are unauthenticated. `GET /health/live` reports process liveness; `GET /health/ready` always returns 503 while isolation is unverified.

Invalid requests return 422 without echoing the input. Render failures return 406 with a generic message; unavailable renderer tools return 503. Request protection may return 413, 503, or 504 for body size, concurrency, or timeout. The default body limit is 262144 bytes, concurrency is two requests per worker, and the response timeout is 30 seconds. Configure these with `PLOM_API_MAX_REQUEST_BYTES`, `PLOM_API_MAX_CONCURRENT_INFERENCE`, and `PLOM_API_REQUEST_TIMEOUT_SECONDS`. The byte limit includes JSON encoding and can reject a fragment within the character limit if configured too low.

This service is not safe to expose. See the security status in the README.
