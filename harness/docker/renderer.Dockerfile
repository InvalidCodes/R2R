# Deterministic + sandboxed renderer (doc 7.6).
# Pin the tag consciously; a base-image bump is a renderer-version bump and
# must be recorded in every manifest (meta.chromium already captures it).
FROM mcr.microsoft.com/playwright/python:v1.47.0-jammy

# fonts bundled in-image: missing fonts shift element boxes (doc 7.6 确定性)
RUN apt-get update \
 && apt-get install -y --no-install-recommends fonts-noto-cjk fonts-noto-color-emoji \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app/harness
RUN pip install --no-cache-dir /app/harness

# Run with (suspenders on top of in-code route-abort belt):
#   docker run --rm --network none --read-only --tmpfs /tmp \
#     -v "$PWD/out:/out" r2r-renderer /out/page.html --out-prefix /out/page
ENTRYPOINT ["python", "-m", "r2r.render"]
