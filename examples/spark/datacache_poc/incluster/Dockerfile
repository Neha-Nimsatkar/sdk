# Benchmark runner: the SDK, pyspark-client and kubectl, so benchmark.py can run as a pod
# next to Spark and the cache. Build from the SDK repository root:
#   docker buildx build -f examples/spark/datacache_poc/incluster/Dockerfile -t <registry>/datacache-bench:poc --push .
FROM python:3.12-slim

ARG KUBECTL_VERSION=v1.35.2
ARG TARGETARCH
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && curl -fsSLo /usr/local/bin/kubectl \
       "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/${TARGETARCH}/kubectl" \
    && chmod +x /usr/local/bin/kubectl \
    && apt-get purge -y curl && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*

WORKDIR /sdk
COPY pyproject.toml README.md LICENSE ./
COPY kubeflow ./kubeflow
RUN pip install --no-cache-dir ".[spark]"

COPY examples/spark/datacache_poc ./examples/spark/datacache_poc
WORKDIR /sdk/examples/spark/datacache_poc
CMD ["sleep", "infinity"]
