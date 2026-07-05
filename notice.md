export HF_ENDPOINT=https://hf-mirror.com
export NO_PROXY=hf-mirror.com,.hf-mirror.com,localhost,127.0.0.1
export no_proxy=hf-mirror.com,.hf-mirror.com,localhost,127.0.0.1
export HF_HUB_ETAG_TIMEOUT=120
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_TOKEN=hf_xxx

python - <<'PY'
import os
from huggingface_hub import constants
print("HF_ENDPOINT env:", os.environ.get("HF_ENDPOINT"))
print("hub endpoint:", constants.ENDPOINT)
PY

curl -vI https://hf-mirror.com 2>&1 | egrep -i 'proxy|connected|uses proxy'

然后每个 terminal 都先：
conda activate r2r-vllm
cd ~/siton-data-620d2b6c6cf848f8b2c2bfbb645449fc/cxy/R2R
再起服务：
CUDA_VISIBLE_DEVICES=0 vllm serve data/hf/mwm-html \
  --served-model-name xwk123/MobileWorld-html-8B \
  --host 0.0.0.0 --port 8002 \
  --dtype bfloat16 --trust-remote-code \
  --gpu-memory-utilization 0.85
另一个 terminal：
CUDA_VISIBLE_DEVICES=1 vllm serve data/hf/qwen3-vl-8b \
  --served-model-name Qwen/Qwen3-VL-8B-Instruct \
  --host 0.0.0.0 --port 8001 \
  --dtype bfloat16 --trust-remote-code \
  --gpu-memory-utilization 0.85
验证：
curl http://127.0.0.1:8001/v1/models
curl http://127.0.0.1:8002/v1/models