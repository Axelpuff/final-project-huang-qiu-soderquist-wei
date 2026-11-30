#!/usr/bin/env bash
# Serve one OLMo 2 32B checkpoint with vLLM on the GPU node (one checkpoint at a time).
#   scripts/serve_olmo.sh post    # instruct on :8000  (generation, prefix test)
#   scripts/serve_olmo.sh base    # base     on :8011  (M_base generation)
# Weights are read from the node's local disk if present, else from the persistent
# volume, else downloaded from Hugging Face.
set -euo pipefail
case "${1:-post}" in
  post) NAME=OLMo-2-0325-32B-Instruct; PORT=8000 ;;
  base) NAME=OLMo-2-0325-32B;          PORT=8011 ;;
  *) echo "usage: $0 post|base" >&2; exit 2 ;;
esac
MODEL=allenai/$NAME
for d in /root/models/$NAME /workspace/nar-persona/models/$NAME; do
  if [ -f "$d/config.json" ]; then MODEL=$d; break; fi
done
VLLM=${VLLM:-/root/venv-vllm/bin/vllm}
exec "$VLLM" serve "$MODEL" --served-model-name "allenai/$NAME" --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --max-model-len 2048 --gpu-memory-utilization 0.90
