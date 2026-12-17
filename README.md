# Plom ML Server

Lightweight synchronous ML service for recognizing cropped student-ID digit
images and cropped MCQ checkbox images.

## Versioning

The project uses semantic versions with Python development-release suffixes.
The `main` branch carries the next patch version as `X.Y.Z.dev0`. To make a
release, remove `.dev0`, tag that commit as `vX.Y.Z`, and then advance `main`
to the following patch version with `.dev0` restored.

## API Shape

```text
POST /v1/digitid/
POST /v1/digitid/ndigits/
POST /omr/infer
```

The single-digit endpoint accepts one crop and returns one probability vector.
The n-digits endpoint accepts a list of crops and returns one prediction per
item. The MCQ checkbox endpoint accepts already-cropped checkbox images with
opaque caller IDs and returns filled/empty predictions without requiring Plom to
send paper, question, page, version, or option-label metadata.

The model has 11 output classes:

```text
0, 1, 2, 3, 4, 5, 6, 7, 8, 9, blank
```

That means `probabilities[10]` is the probability that the crop is blank.

See [API.md](API.md) for the full request and response contract.

## Run Locally

The simplest local setup uses Docker Compose. It runs only the ML API, without
production Nginx or TLS:

```bash
docker compose -f compose.local.yaml up --build
```

The API is then available at `http://localhost:8080` with bearer token
`local-test-token`. In another terminal:

```bash
curl http://localhost:8080/health/live
curl http://localhost:8080/health/ready
curl http://localhost:8080/omr/health/ready
```

Stop and remove the local container with:

```bash
docker compose -f compose.local.yaml down
```

To use a different host port or local token, set `PLOM_LOCAL_PORT` or
`PLOM_LOCAL_TOKEN` before starting Compose.

For development directly in Python instead of Docker:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements-dev.lock
export PYTHONPATH="$PWD/src"
python -m plom_model_assets
uvicorn api:app --reload --port 8080
```

`python -m plom_model_assets` is the only runtime-adjacent command that accesses
Hugging Face. It downloads exact revisions, verifies their SHA-256 digests, and
installs them atomically. The API process only loads verified local artifacts
and never downloads a model while serving traffic.

`requirements.lock` and `requirements-dev.lock` pin every transitive Python
dependency and its accepted distribution hashes. Regenerate both intentionally
after changing dependencies, then review and audit the resulting diff:

```bash
uv pip compile pyproject.toml --universal --generate-hashes \
  --python-version 3.12 -o requirements.lock
uv pip compile pyproject.toml --extra dev --universal --generate-hashes \
  --python-version 3.12 -o requirements-dev.lock
```

To reuse the model already cached by a local Plom checkout, point the service at
that cache before starting it. For example, if this repo sits next to the Plom
repo:

```bash
export PLOM_MODEL_CACHE=../plom/model_cache
python -m plom_model_assets
```

Health checks:

```bash
curl http://localhost:8080/health/live
curl http://localhost:8080/health/ready
curl http://localhost:8080/omr/health/ready
```

The container health check uses `/health/live` because digit recognition and OMR
are independently available services. Monitor the two readiness endpoints
separately. If one model is unavailable, its inference routes return `503` while
the other service continues accepting requests.

## Configuration

| Variable                            |                                 Default | Purpose                                                  |
| ----------------------------------- | --------------------------------------: | -------------------------------------------------------- |
| `PLOM_DIGIT_ENV`                    |                           `development` | Runtime mode. Use `production` for deployed services.    |
| `PLOM_DIGIT_TOKEN`                  |                                   empty | Bearer token. Required when `PLOM_DIGIT_ENV=production`. |
| `PLOM_MODEL_CACHE`                  |                           `model_cache` | Directory for the ONNX model cache.                      |
| `PLOM_DIGIT_MODEL_FILENAME`         |        `mnist_emnist_blank_cnn_v1.onnx` | Model artifact filename.                                 |
| `PLOM_DIGIT_HF_REPO_ID`             | `deepshah23/digit-blank-classifier-cnn` | Hugging Face repo used only by the provisioner.          |
| `PLOM_DIGIT_MODEL_REVISION`         |                    `c0a7ecbb...29d6123` | Immutable Hugging Face revision for the digit model.     |
| `PLOM_DIGIT_MODEL_SHA256`           |                    `c715ca1b...123f4b8` | Required SHA-256 digest for the digit model.             |
| `PLOM_DIGIT_MAX_IMAGE_BYTES`        |                               `1048576` | Maximum decoded image size accepted per crop.            |
| `PLOM_DIGIT_MAX_BATCH_ITEMS`        |                                    `16` | Maximum crops accepted by `/v1/digitid/ndigits/`.        |
| `PLOM_API_MAX_REQUEST_BYTES`        |                              `16777216` | Maximum complete HTTP request-body size.                 |
| `PLOM_API_MAX_BASE64_CHARS`         |                               `1400000` | Maximum characters in one base64 image field.            |
| `PLOM_API_MAX_BATCH_IMAGE_BYTES`    |                               `8388608` | Maximum compressed image bytes across one batch.         |
| `PLOM_API_MAX_IMAGE_WIDTH`          |                                  `4096` | Maximum source-image width in pixels.                    |
| `PLOM_API_MAX_IMAGE_HEIGHT`         |                                  `4096` | Maximum source-image height in pixels.                   |
| `PLOM_API_MAX_IMAGE_PIXELS`         |                               `4194304` | Maximum pixels in one source image.                      |
| `PLOM_API_MAX_BATCH_PIXELS`         |                              `16777216` | Maximum source pixels across one batch.                  |
| `PLOM_API_MAX_CONCURRENT_INFERENCE` |                                     `2` | Concurrent inference requests allowed per worker.        |
| `PLOM_API_REQUEST_TIMEOUT_SECONDS`  |                                    `30` | Inference response deadline in seconds.                  |
| `PLOM_DIGIT_ONNX_PROVIDERS`         |                  `CPUExecutionProvider` | Comma-separated ONNX Runtime providers.                  |
| `OMR_HF_REPO_ID`                    |      `hermitkk/omr-checkbox-classifier` | Hugging Face repo used only by the provisioner.          |
| `OMR_MODEL_FILENAME`                |                        `omr_model.onnx` | Checkbox model artifact filename.                        |
| `OMR_MODEL_REVISION`                |                     `2de4f663...6e1676` | Immutable Hugging Face revision for the OMR model.       |
| `OMR_MODEL_SHA256`                  |                     `ada735da...57e115` | Required SHA-256 digest for the OMR model.               |
| `OMR_MAX_BATCH_ITEMS`               |                                   `128` | Maximum crops accepted by `/omr/infer`.                  |
| `OMR_IMG_SIZE`                      |                                    `64` | Checkbox model input image size.                         |
| `OMR_THRESHOLD`                     |                                   `0.5` | Filled/empty decision threshold.                         |

In development, `PLOM_DIGIT_TOKEN` can be left empty for quick local testing.
In production, the service refuses to start unless a token is configured.

The API enforces request limits independently of the reverse proxy. A timed-out
model call keeps its concurrency slot until the underlying work actually
finishes, preventing repeated timeouts from creating unbounded background work.
Concurrency is counted per Uvicorn worker, so the default command permits four
active inference requests per container (`2` workers times `2` requests). Tune
these values only after load testing on the production CPU. Nginx should enforce
an equal or smaller body limit and should use an upstream timeout slightly above
the API response deadline.

## Production Logging

Every HTTP response includes a server-generated `X-Request-ID`. Application
logs contain only that request ID, the HTTP method and known endpoint, status,
duration, batch count, model revision, timing, and sanitized exception class.
They never contain bearer tokens, request images, caller-supplied crop IDs,
paper numbers, digit positions, opaque OMR IDs, predictions, probabilities, or
confidence values. Client-provided request IDs are ignored so callers cannot
inject sensitive values into logs. Successful health probes are debug-only to
avoid routine container checks flooding production logs; readiness failures are
still logged as errors.

The container disables Uvicorn's access logger because it records client IP
addresses and duplicates the privacy-safe request log.

## Production with Docker Compose

The production Compose stack follows the same basic layout as Plom: Nginx
terminates HTTPS on port 443 and forwards requests over a private Docker network
to the ML API on port 8080. Port 8080 is not published on the host.

The host needs Docker Compose and a TLS certificate and private key. By default,
the stack expects these certificate paths:

```text
/etc/ssl/certs/plom_server.crt
/etc/ssl/private/plom_server.key
```

Prepare the deployment configuration:

```bash
cp .env.example .env
chmod 600 .env
```

Edit `.env` and set a strong `PLOM_DIGIT_TOKEN`. The `.env` file is ignored by
Git and must not be committed. Start or update the stack with:

```bash
docker compose up -d --build
docker compose ps
```

Only TCP port 443 needs to be allowed through the host firewall. The API is
available at the host's HTTPS address, for example:

```bash
curl https://lml.example.com/health/live
curl https://lml.example.com/health/ready
curl https://lml.example.com/omr/health/ready
```

Use `docker compose logs -f` to inspect container logs. Nginx access logs omit
client IP addresses, query strings, authorization headers, and request bodies.
The digit and OMR readiness endpoints should be monitored separately.

Configure Plom with the HTTPS base URL and the same token:

```text
PLOM_DIGIT_SERVICE_URL=https://lml.example.com
PLOM_DIGIT_SERVICE_TOKEN=<matching-production-token>
PLOM_DIGIT_SERVICE_TIMEOUT=30
```

The application is stateless, so no persistent application-data volume is
needed. The only bind mounts are the Nginx configuration and the host's TLS
certificate and private key.

## Container Image

The image build uses a digest-pinned Python base and provisions both pinned
models into `/model_cache`. At runtime that directory is root-owned and
read-only to the `plom` user. A deployment can instead mount a pre-provisioned
model directory read-only, but its files must match the configured SHA-256
digests or readiness and inference will fail.

GitLab CI installs from the hash-locked files, audits production dependencies,
publishes a CycloneDX Python SBOM as a job artifact, and provisions and exercises
both real models. The smoke-test inference runs with Hugging Face offline mode
enabled, so it proves the serving path does not require runtime network access.

The container runs uvicorn with two workers by default:

```text
uvicorn api:app --host 0.0.0.0 --port 8080 --workers 2 --no-access-log
```

Tune `--workers` for the target host. Local examples above use a single worker
for simplicity; deployments should run at least two so one worker can serve
traffic while the other is restarting.
