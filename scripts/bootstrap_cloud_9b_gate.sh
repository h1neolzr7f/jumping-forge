#!/usr/bin/env bash
set -euo pipefail
export HF_XET_HIGH_PERFORMANCE=1

T0=$(date +%s)
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ')
echo "[$(date +%T)] GPU compute_cap=${CC}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

pip install -q -U huggingface_hub datasets transformers accelerate safetensors sentencepiece protobuf
pip install -q --no-build-isolation --no-deps -e /content/jumping-forge

if [ ! -x /content/llama.cpp/build/bin/llama-perplexity ]; then
  rm -rf /content/llama.cpp
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama.cpp
  cmake -S /content/llama.cpp -B /content/llama.cpp/build \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CC}" \
    -DGGML_CUDA_FA=OFF \
    -DGGML_CUDA_FA_ALL_QUANTS=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DGGML_NATIVE=OFF
  cmake --build /content/llama.cpp/build --config Release -j "$(nproc)" \
    --target llama-quantize llama-imatrix llama-perplexity
fi
echo "[$(date +%T)] llama.cpp built in $(( $(date +%s) - T0 ))s!"

python3 -u /content/jumping-forge/scripts/run_cloud_9b_gate.py
echo "[$(date +%T)] GATE 2 9B COMPLETE in $(( $(date +%s) - T0 ))s!"
