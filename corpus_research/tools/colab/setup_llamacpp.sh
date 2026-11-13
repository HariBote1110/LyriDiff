#!/bin/bash
# Build llama.cpp with CUDA and fetch the teacher GGUF. Runs on the Colab VM.
set -euo pipefail
cd /content
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ ! -x /content/llama.cpp/build/bin/llama-server ]; then
  rm -rf llama.cpp
  git clone --depth 1 --branch "${LLAMA_TAG:-b9700}" https://github.com/ggml-org/llama.cpp.git \
    || git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
  cd llama.cpp
  git log -1 --format='llama.cpp commit %H %cd'
  cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON > /content/cmake.log 2>&1
  cmake --build build --config Release -j "$(nproc)" --target llama-server > /content/build.log 2>&1
  cd /content
fi
/content/llama.cpp/build/bin/llama-server --version 2>&1 | head -2
mkdir -p /content/models
if [ "$(stat -c%s /content/models/gemma-4-26B_q4_0-it.gguf 2>/dev/null || echo 0)" != "14439363584" ]; then
  curl -L --fail --retry 5 -C - -s -o /content/models/gemma-4-26B_q4_0-it.gguf \
    "https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/main/gemma-4-26B_q4_0-it.gguf"
fi
stat -c%s /content/models/gemma-4-26B_q4_0-it.gguf
