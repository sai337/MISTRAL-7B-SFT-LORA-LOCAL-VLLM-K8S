# Open WebUI on Kubernetes

Open WebUI uses an OpenAI-compatible endpoint; we point it to the Gateway.

Helm repo: https://helm.openwebui.com/

```bash
helm repo add open-webui https://helm.openwebui.com/
helm repo update
helm upgrade --install open-webui open-webui/open-webui -n llm --create-namespace -f k8s/openwebui-values.yaml
```
