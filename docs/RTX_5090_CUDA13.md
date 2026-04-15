<!--
  SCAFFOLD — narrative prose below is intentionally skeletal and marked TODO.
  Fill in the TODO sections in your own words before merging. All fenced
  code blocks and tables below are verbatim commands / measured numbers.
-->

# RTX 5090 (SM 120) + CUDA 13.2 configuration

> **TODO (author):** one-paragraph intro — what this file is, who it's for, when to use it instead of the main README's RTX 3090 recipe.

> **TODO (author):** short AI-assistance disclosure paragraph, consistent with [CONTRIBUTING.md](../CONTRIBUTING.md) / [AGENTS.md](../AGENTS.md).

## Required patch

This fork's `feature/turboquant-kv-cache` branch predates upstream [ggml-org/llama.cpp#21406](https://github.com/ggml-org/llama.cpp/pull/21406) by ~12 hours. Without that fix, `llama-server` silently SIGSEGVs on Gemma 4 prompts above ~5,000 tokens with no embedded newlines. Apply `patches/21406-gemma4-tokenizer.patch` (included) before building. Tracked in issue [#3](https://github.com/test1111111111111112/llama-cpp-turboquant-gemma4/issues/3).

## Dockerfile

```dockerfile
FROM nvidia/cuda:13.2.0-cudnn-devel-ubuntu24.04 AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential cmake curl ca-certificates libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN git clone --branch feature/turboquant-kv-cache --depth 1 \
        https://github.com/test1111111111111112/llama-cpp-turboquant-gemma4.git . \
    && git config user.email ci@local && git config user.name ci

COPY patches/ /tmp/patches/
RUN git apply /tmp/patches/21406-gemma4-tokenizer.patch

RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/lib/x86_64-linux-gnu/libcuda.so \
    && ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/lib/x86_64-linux-gnu/libcuda.so.1 \
    && ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/lib/x86_64-linux-gnu/libcuda.so.3 \
    && ldconfig

RUN cmake -B build -S . \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=120 \
        -DLLAMA_CURL=ON \
        -DGGML_CUDA_FA_ALL_QUANTS=ON \
        -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build --config Release -j"$(nproc)" --target llama-server llama-cli

FROM nvidia/cuda:13.2.0-cudnn-runtime-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libcurl4 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/build/bin/ /usr/local/bin/
ENV LD_LIBRARY_PATH=/usr/local/bin:${LD_LIBRARY_PATH}

WORKDIR /models
EXPOSE 8080
ENTRYPOINT ["llama-server"]
```

Notes on non-obvious steps:

- `-DCMAKE_CUDA_ARCHITECTURES=120` — SM 120 (Blackwell, RTX 5090). CMake 3.28+ auto-promotes to `120a` for native FP4.
- The `libcuda.so.{1,3}` symlinks point at the CUDA stub because the CUDA 13.2 devel image ships only `libcuda.so`; llama.cpp's shared libs emit `DT_NEEDED libcuda.so.1` (and some consumers expect `.3`), and `ld` can't resolve them without these links. The stubs are link-time only; the real driver is provided by `nvidia-container-runtime` at container start.
- The runtime stage copies the full `build/bin/` directory (not just the two executables) because `llama-server` depends on `libmtmd.so.0`, `libllama.so`, `libggml-cuda.so.0.9.11`, etc., all produced as shared libs.

## docker-compose.yml

```yaml
services:
  gemma4-turboquant:
    build: .
    container_name: gemma4-turboquant-5090
    ports:
      - "8080:8080"
    volumes:
      - ./models:/models
    environment:
      - NVIDIA_VISIBLE_DEVICES=0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    command:
      - -m
      - /models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
      - --mmproj
      - /models/mmproj-F16.gguf
      - --cache-type-k
      - turbo4
      - --cache-type-v
      - turbo4
      - -c
      - "1048576"
      - --n-gpu-layers
      - "99"
      - --flash-attn
      - "on"
      - --host
      - 0.0.0.0
      - --port
      - "8080"
      - --parallel
      - "4"
      - --jinja
      - --no-mmap
    shm_size: 32g
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 30s
      timeout: 5s
      start_period: 300s
      retries: 3
```

## Model download (host-side, using `uv`)

```bash
mkdir -p ./models

uv tool run --from huggingface_hub hf download \
    unsloth/gemma-4-26B-A4B-it-GGUF \
    gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
    --local-dir ./models

uv tool run --from huggingface_hub hf download \
    unsloth/gemma-4-26B-A4B-it-GGUF \
    mmproj-F16.gguf \
    --local-dir ./models
```

## Start

```bash
docker compose up -d --build
docker compose logs -f gemma4-turboquant
```

OpenAI-compatible endpoint: `http://localhost:8080/v1/`.

## Verified configurations

All measurements on: RTX 5090 (32 GB, SM 120), CUDA 13.2.0, Ubuntu 24.04, Docker Compose v2, `unsloth/gemma-4-26B-A4B-it-GGUF UD-Q4_K_M.gguf` (16.9 GB), `mmproj-F16.gguf` (1.2 GB), `--cache-type-{k,v} turbo4`, `--flash-attn on`, patch applied.

| Config | `-c` | `--parallel` | Per-slot ctx | Idle VRAM | Verified |
|---|---|---|---|---|---|
| High-concurrency chat | 262144 | 12 | 22,016 tokens | 19.6 GB | 384 requests in 60 s, aggregate decode ~770 tok/s, 0 errors |
| Long-context concurrent | 1048576 | 4 | 262,144 tokens | 24.5 GB | 4-way parallel NIAH at ~61 K prompt tokens each, 4/4 needles recovered in 162 s wall time |
| Single long stream | 262144 | 1 | 262,144 tokens | ~20 GB | 190,587-token prompt processed end-to-end, 0 truncations |

Single-request baseline (small prompt): ~200 tok/s decode, ~1,640 tok/s prompt eval.

Multimodal: verified on a 1600×1598 JPEG via `image_url` (OpenAI schema) — model output matches image content.

## Cross-references

- Fork issue: [#3](https://github.com/test1111111111111112/llama-cpp-turboquant-gemma4/issues/3)
- Upstream bug: [ggml-org/llama.cpp#21336](https://github.com/ggml-org/llama.cpp/issues/21336)
- Upstream fix (merged, but not in this fork's tree): [ggml-org/llama.cpp#21406](https://github.com/ggml-org/llama.cpp/pull/21406), commit `5ed35b9b3c24b3c1131d2d61c56df34239ea8338`
