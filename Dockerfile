FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# Use ARG to set DEBIAN_FRONTEND to noninteractive during the build
ARG DEBIAN_FRONTEND=noninteractive

# Set the timezone to UTC and create a symlink
RUN ln -snf /usr/share/zoneinfo/Etc/UTC /etc/localtime && echo Etc/UTC > /etc/timezone

# Install Python 3.12
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y python3.12 python3.12-venv \
    && rm -rf /var/lib/apt/lists/*

# Use the new Python 3.12 as the default and install pip
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 \
    && python3 -m ensurepip --upgrade

# Install uv for package management (recommended by vLLM)
RUN pip3 install uv

# Install vLLM GPT-OSS optimized version
RUN uv pip install --system --pre vllm==0.10.1+gptoss \
    --extra-index-url https://wheels.vllm.ai/gpt-oss/ \
    --extra-index-url https://download.pytorch.org/whl/nightly/cu128 \
    --index-strategy unsafe-best-match

# Copy application dependencies file
COPY requirements.txt .

# Install application dependencies
RUN uv pip install -r requirements.txt

# Set working directory
WORKDIR /app

# Expose port
EXPOSE 8000

# Use vLLM serve command (it auto-downloads the model)
ENTRYPOINT ["uv", "run", "vllm", "serve", "openai/gpt-oss-20b", \
            "--host", "0.0.0.0", \
            "--port", "8000"]