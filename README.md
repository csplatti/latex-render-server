# LaTeX render server

A synchronous HTTP API converts a LaTeX fragment to a PNG. The renderer in `src/latex_service/renderer.py` retains the upstream copyright and AGPL attribution. See [API.md](API.md) for request and response details.

This workspace is for trusted local development only. TeX can access resources available to the renderer and exhaust system resources. Shell-escape restrictions, timeouts and request limits do not isolate it. Production configuration is disabled, readiness returns 503, and the container default command does not start the server. Do not expose or deploy the service without a strong, independently verified isolation boundary.

With the project dependencies, `latex`, `dvipng` and the required LaTeX packages already installed, run the tests with `PYTHONPATH=src python -m pytest`. For a local in-process request that does not bind a network port:

```python
from fastapi.testclient import TestClient
from api import app

response = TestClient(app).post("/api/v1/texpng", json={"fragment": r"$x^2 + 1$"})
assert response.status_code == 200
png = response.content
```

To run the HTTP API on loopback for trusted local input, start it in one terminal:

```sh
PLOM_LATEX_ENV=development PLOM_LATEX_TOKEN=local-test-token PYTHONPATH=src \
  .venv/bin/python -m uvicorn api:app --host 127.0.0.1 --port 8080 --no-access-log
```

In another terminal, send a fixed fragment and save the PNG:

```sh
curl --fail-with-body -X POST http://127.0.0.1:8080/api/v1/texpng \
  -H 'Authorization: Bearer local-test-token' \
  -H 'Content-Type: application/json' \
  -d '{"fragment":"$x^2 + 1$"}' --output render.png
```

The sample token is for local testing only. Stop the server after use.

Run that example with `PYTHONPATH=src` and use only trusted input. Set `PLOM_LATEX_TOKEN` and send a bearer token if authentication is enabled. The default HTTP request timeout is 30 seconds and the renderer's total subprocess deadline is at most 25 seconds. A timed-out request can continue running, with its concurrency slot held until it finishes. Limits apply per worker and do not bound intermediate files, subprocess descendants, memory or disk.
