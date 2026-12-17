# Plom ML Server API

Status: draft v1.

This service performs synchronous digit and MCQ checkbox inference. Plom can
call the single-crop digit endpoint for one digit at a time, the n-digits
endpoint when it already has several prepared crops to send together, or the MCQ
checkbox endpoint when it has already cropped individual checkbox images.

## Authentication

All endpoints except `GET /health/live`, `GET /health/ready`, and
`GET /omr/health/ready` require bearer-token authentication when
`PLOM_DIGIT_TOKEN` is configured:

```text
Authorization: Bearer <PLOM_DIGIT_TOKEN>
```

`PLOM_DIGIT_ENV` controls whether an empty token is allowed:

- `PLOM_DIGIT_ENV=development`: `PLOM_DIGIT_TOKEN` is optional. If empty,
  authenticated endpoints accept unauthenticated requests.
- `PLOM_DIGIT_ENV=production`: `PLOM_DIGIT_TOKEN` is required at startup. The
  service refuses to start without it.

Production deployments should always set both:

```bash
PLOM_DIGIT_ENV=production
PLOM_DIGIT_TOKEN=<strong-shared-secret>
```

Every response includes a server-generated `X-Request-ID` header. Clients may
record this value when reporting a failed request, but must not place student or
exam metadata in request headers for logging purposes. Client-supplied
`X-Request-ID` values are ignored.

The container image provisions exact, checksum-verified model revisions into
`/model_cache` during its build. At runtime the API only loads and verifies local
artifacts; it never downloads models while serving requests. Local development
defaults to a `model_cache` directory in the current working directory and uses
`python -m plom_model_assets` to provision the pinned files.

## Classes

The probability vector always has 11 entries in this fixed order:

| Index | Class     |
| ----: | --------- |
|     0 | digit `0` |
|     1 | digit `1` |
|     2 | digit `2` |
|     3 | digit `3` |
|     4 | digit `4` |
|     5 | digit `5` |
|     6 | digit `6` |
|     7 | digit `7` |
|     8 | digit `8` |
|     9 | digit `9` |
|    10 | `blank`   |

## `GET /health/live`

Liveness probe. No authentication. This only confirms that the HTTP process is
running.

Response:

```json
{ "status": "ok" }
```

## `GET /health/ready`

Readiness probe. No authentication. This confirms that the service can load the
digit predictor.

Response:

```json
{ "status": "ok" }
```

If the model cannot be loaded, the endpoint returns HTTP `503` with
`MODEL_NOT_READY`.

## `POST /v1/digitid/`

Run synchronous inference for one digit crop.

Request:

```json
{
  "crop_id": "paper17-pos3",
  "paper_number": 17,
  "digit_position": 3,
  "image": "base64-encoded-png-or-jpeg"
}
```

The `image` field can be plain base64 or a PNG/JPEG data URL such as
`data:image/png;base64,...`. Other image formats are rejected for v1.

Plom should send an already-segmented single digit crop. If Plom has already
prepared the crop as a 28x28 thresholded image, the service uses it directly. If
the crop has another size, the service resizes it to 28x28 before model
inference. The service does not locate digits, find contours, split ID boxes, or
make Plom-specific preprocessing decisions.

Response:

```json
{
  "crop_id": "paper17-pos3",
  "paper_number": 17,
  "digit_position": 3,
  "prediction": "5",
  "prediction_index": 5,
  "confidence": 0.92,
  "probabilities": [
    0.01, 0.0, 0.02, 0.0, 0.01, 0.92, 0.01, 0.01, 0.01, 0.01, 0.0
  ],
  "classes": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "blank"],
  "model": {
    "name": "digit-blank-cnn",
    "version": "v1",
    "filename": "mnist_emnist_blank_cnn_v1.onnx",
    "revision": "c0a7ecbbcc54210fa7d43b4c607a29fff29d6123",
    "sha256": "c715ca1b26e16bb58cc6937c501730cddfd526fbd92fd50e9cf41a666123f4b8"
  }
}
```

If `prediction_index` is `10`, then `prediction` is `"blank"`.

## `POST /v1/digitid/ndigits/`

Run synchronous inference for several digit crops in one request. The server
uses the same validation, preprocessing, model, and response shape as
`POST /v1/digitid/` for each item.

The request may contain at most `PLOM_DIGIT_MAX_BATCH_ITEMS` items. The default
maximum is `16`.

Request:

```json
{
  "items": [
    {
      "crop_id": "paper17-pos1",
      "paper_number": 17,
      "digit_position": 1,
      "image": "base64-encoded-png-or-jpeg"
    },
    {
      "crop_id": "paper17-pos2",
      "paper_number": 17,
      "digit_position": 2,
      "image": "base64-encoded-png-or-jpeg"
    }
  ]
}
```

Response:

```json
{
  "predictions": [
    {
      "crop_id": "paper17-pos1",
      "paper_number": 17,
      "digit_position": 1,
      "prediction": "1",
      "prediction_index": 1,
      "confidence": 0.91,
      "probabilities": [
        0.01, 0.91, 0.02, 0.0, 0.01, 0.01, 0.01, 0.01, 0.01, 0.0, 0.01
      ],
      "classes": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "blank"],
      "model": {
        "name": "digit-blank-cnn",
        "version": "v1",
        "filename": "mnist_emnist_blank_cnn_v1.onnx",
        "revision": "c0a7ecbbcc54210fa7d43b4c607a29fff29d6123",
        "sha256": "c715ca1b26e16bb58cc6937c501730cddfd526fbd92fd50e9cf41a666123f4b8"
      }
    },
    {
      "crop_id": "paper17-pos2",
      "paper_number": 17,
      "digit_position": 2,
      "prediction": "2",
      "prediction_index": 2,
      "confidence": 0.94,
      "probabilities": [
        0.01, 0.01, 0.94, 0.0, 0.01, 0.0, 0.01, 0.01, 0.0, 0.0, 0.01
      ],
      "classes": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "blank"],
      "model": {
        "name": "digit-blank-cnn",
        "version": "v1",
        "filename": "mnist_emnist_blank_cnn_v1.onnx",
        "revision": "c0a7ecbbcc54210fa7d43b4c607a29fff29d6123",
        "sha256": "c715ca1b26e16bb58cc6937c501730cddfd526fbd92fd50e9cf41a666123f4b8"
      }
    }
  ]
}
```

Predictions are returned in the same order as the submitted `items`, but callers
should still use the echoed metadata rather than relying on order alone.

If any item fails image validation or model inference, the request fails with
the same error shape as the single-digit endpoint and includes that item's
`crop_id` when available.

## `GET /omr/health/ready`

Readiness probe for Plom's cropped-checkbox predictor. No authentication. This
confirms that the service can download and load the checkbox model.

Response:

```json
{ "status": "ok" }
```

If the model cannot be loaded, the endpoint returns HTTP `503` with
`OMR_NOT_READY`.

## `POST /omr/infer`

Run synchronous inference for already-cropped MCQ checkbox images. Plom sends
one item per checkbox and keeps the mapping from that item back to paper,
question, page, version, and option label locally.

The only caller metadata sent to the ML service is an opaque `id`. Do not encode
paper numbers, question numbers, page numbers, versions, student identifiers, or
option labels in this field if the deployment wants that information to remain
inside Plom.

The request may contain at most `OMR_MAX_BATCH_ITEMS` items. The default maximum
is `128`.

Request:

```json
{
  "items": [
    {
      "id": "opaque-0",
      "image": "base64-encoded-png-or-jpeg"
    },
    {
      "id": "opaque-1",
      "image": "base64-encoded-png-or-jpeg"
    }
  ]
}
```

Response:

```json
{
  "predictions": [
    {
      "id": "opaque-0",
      "marked": false,
      "prediction": "empty",
      "confidence": 0.91,
      "prob_fill": 0.04,
      "prob_empty": 0.96,
      "fill_ratio": 0.02,
      "uncertain": false
    },
    {
      "id": "opaque-1",
      "marked": true,
      "prediction": "filled",
      "confidence": 0.87,
      "prob_fill": 0.93,
      "prob_empty": 0.07,
      "fill_ratio": 0.31,
      "uncertain": false
    }
  ],
  "model": {
    "name": "omr-checkbox-classifier",
    "version": "v1",
    "filename": "omr_model.onnx",
    "revision": "2de4f663e8799ad2536008ee6e0fc91c5e6e1676",
    "sha256": "ada735da9eef990edc82e0c98c0621426b8b85bc35f204e3256f7ea89057e115"
  }
}
```

`marked` is derived from the model threshold. `uncertain` is true when the model
score is near the decision threshold, confidence is low, or the model score
strongly disagrees with a simple dark-pixel fill-ratio check.

## Error Shape

For request-specific errors, the response includes the crop identifier when it is
available:

```json
{
  "detail": {
    "crop_id": "paper17-pos3",
    "error": {
      "code": "INVALID_IMAGE",
      "message": "Could not decode image as PNG or JPEG."
    }
  }
}
```

Common error codes:

| Status | Code                     | Meaning                                                                     |
| -----: | ------------------------ | --------------------------------------------------------------------------- |
|    400 | `INVALID_IMAGE`          | Image is missing, malformed, not PNG/JPEG, or cannot be decoded.            |
|    401 | `MISSING_BEARER_TOKEN`   | Auth is configured but the request has no bearer token.                     |
|    403 | `INVALID_BEARER_TOKEN`   | Auth token does not match `PLOM_DIGIT_TOKEN`.                               |
|    413 | `BATCH_TOO_LARGE`        | A batch request exceeds the configured endpoint limit.                      |
|    413 | `BATCH_BYTES_TOO_LARGE`  | Compressed images exceed the aggregate batch byte limit.                    |
|    413 | `BATCH_PIXELS_TOO_LARGE` | Source images exceed the aggregate batch pixel limit.                       |
|    413 | `IMAGE_TOO_LARGE`        | One image exceeds its encoded, decoded-byte, dimension, or pixel limit.     |
|    413 | `REQUEST_TOO_LARGE`      | The complete HTTP request body exceeds its configured limit.                |
|    500 | `MODEL_INFERENCE_FAILED` | Digit inference failed after the predictor loaded.                          |
|    500 | `OMR_INFERENCE_FAILED`   | OMR inference failed after the predictor loaded.                            |
|    503 | `SERVER_BUSY`            | This worker is already at its configured inference concurrency limit.       |
|    503 | `MODEL_NOT_READY`        | Digit readiness or inference could not load the digit predictor.            |
|    503 | `OMR_NOT_READY`          | OMR readiness or inference could not load the checkbox predictor.           |
|    504 | `REQUEST_TIMEOUT`        | Inference did not complete before the configured response deadline.         |

Digit recognition and OMR have independent readiness. An unavailable model only
causes `503` responses for its own inference routes; the other service remains
available. Container liveness is therefore checked using `GET /health/live`.
