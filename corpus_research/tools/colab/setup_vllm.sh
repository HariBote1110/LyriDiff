#!/bin/bash
# Install vLLM and fetch the FP8 teacher. Runs on the Colab VM.
set -euo pipefail
cd /content
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q vllm > /content/pip_vllm.log 2>&1
python3 -c "import vllm; print('vllm', vllm.__version__)"
pip install -q "huggingface_hub[cli]" >> /content/pip_vllm.log 2>&1 || true
hf download RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic --local-dir /content/models/gemma-fp8 > /content/hf_dl.log 2>&1 \
  || huggingface-cli download RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic --local-dir /content/models/gemma-fp8 >> /content/hf_dl.log 2>&1
du -sb /content/models/gemma-fp8 | cut -f1
