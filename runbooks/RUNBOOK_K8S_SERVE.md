# Serve on Kubernetes (vLLM + Gateway)

vLLM CPU builds from source (per docs) and serves the merged model directory.

## 1) Put merged model on PVC
Copy `models/merged/mistral7b_local/` into the RWX PVC under `/models/mistral7b_local`.

## 2) Build+push images
```bash
bash scripts/07_build_images.sh <registry/llm> latest
docker push <registry/llm>/vllm-cpu:latest
docker push <registry/llm>/mistral-gateway:latest
```

## 3) Deploy manifests
Edit `REPLACE_ME` images in `k8s/*.yaml` then:
```bash
bash scripts/08_k8s_apply.sh
```

## 4) Test gateway
```bash
kubectl -n llm port-forward svc/gateway 9000:9000
curl -s http://localhost:9000/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"/models/mistral7b_local","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```
