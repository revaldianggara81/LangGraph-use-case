# Use NVIDIA PyTorch base image with CUDA 11.8
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
    git python3 python3-pip && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip3 install --upgrade pip
RUN pip3 install vllm

# Pull sahabatai
CMD ["python3", "-m", "vllm.entrypoints.openai.api_server", \
     "--model", "GoToCompany/llama3-8b-cpt-sahabatai-v1-instruct", \
     "--port", "8000", \
     "--dtype", "auto", \
     "--max-model-len", "3000", \
     "--gpu-memory-utilization", "0.95", \
     "--max-num-seqs", "16"]