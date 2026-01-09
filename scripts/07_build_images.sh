#!/usr/bin/env bash
set -euo pipefail
REG="${1:?container registry (e.g. repo.local/llm)}"
TAG="${2:-latest}"
docker build -f Dockerfile.vllm-cpu -t "${REG}/vllm-cpu:${TAG}" .
docker build -f services/gateway/Dockerfile -t "${REG}/mistral-gateway:${TAG}" .
echo "Push:"
echo "  docker push ${REG}/vllm-cpu:${TAG}"
echo "  docker push ${REG}/mistral-gateway:${TAG}"
