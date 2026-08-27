FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    python3-venv \
    git \
    ca-certificates \
    curl \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

WORKDIR /workspace

COPY requirements.txt /workspace/requirements.txt
RUN python -m pip install --upgrade pip setuptools wheel && \
    python -m pip install -r /workspace/requirements.txt

COPY . /workspace

# Install your local nnUNet codebase (contains custom GFCE trainer/architecture).
RUN python -m pip install -e /workspace/models/nnUNet-master

# nnUNet runtime variables (required by nnUNetv2 CLI/tooling).
ENV nnUNet_raw=/workspace/tmp/nnUNet_raw
ENV nnUNet_preprocessed=/workspace/tmp/nnUNet_preprocessed
ENV nnUNet_results=/workspace/tmp/nnUNet_results
ENV PYTHONPATH=/workspace/models/nnUNet-master

RUN mkdir -p /input /output \
    /workspace/models/baseline \
    /workspace/models/gfce \
    /workspace/tmp/nnUNet_raw \
    /workspace/tmp/nnUNet_preprocessed \
    /workspace/tmp/nnUNet_results

# BraTS-style container entrypoint: read from /input, write to /output.
ENTRYPOINT ["python", "/workspace/run_model.py", "/input", "/output"]
