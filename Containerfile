FROM python:3.12-slim@sha256:57cd7c3a7a273101a6485ba99423ee568157882804b1124b4dd04266317710de

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    TMPDIR=/tmp

WORKDIR /app

COPY requirements.lock /app/

RUN DEBIAN_FRONTEND=noninteractive apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends texlive-latex-base texlive-latex-recommended texlive-latex-extra dvipng \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir --upgrade pip==26.1.2 \
    && python -m pip install --no-cache-dir --require-hashes -r requirements.lock

COPY src /app/src


RUN useradd --create-home --uid 1000 plom && \
    chown -R plom:plom /app
USER plom


# This image does not isolate a render from the API process. Do not start it
# as a service until a reviewed per-render isolation boundary is implemented.
CMD ["python", "-c", "raise SystemExit('Service disabled: renderer isolation is not verified')"]
