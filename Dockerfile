FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

LABEL maintainer="rl4co-scfo"
LABEL description="RL4CO with SCFO model - ready to train and evaluate"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

WORKDIR /workspace

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better layer caching
COPY requirements.lock.txt /workspace/requirements.lock.txt
RUN pip install --no-cache-dir -r requirements.lock.txt

# Copy project source
COPY . /workspace/

# Install rl4co in editable mode
RUN pip install --no-cache-dir -e .

# Default command: show help
CMD ["python", "run.py", "--help"]
