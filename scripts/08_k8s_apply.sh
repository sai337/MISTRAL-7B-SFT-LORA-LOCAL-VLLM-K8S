#!/usr/bin/env bash
set -euo pipefail
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/pvc.yaml
kubectl apply -f k8s/vllm-deployment.yaml
kubectl apply -f k8s/gateway-deployment.yaml
echo "Install Open WebUI via Helm (runbooks/RUNBOOK_OPENWEBUI.md)."
