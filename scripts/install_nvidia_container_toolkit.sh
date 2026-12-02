#!/usr/bin/env bash
# One-time host prerequisite: let Docker containers use the NVIDIA GPU.
#
# The repo side is ready (infra/Dockerfile.pipeline is CUDA-based; api/worker
# reserve the GPU), but this machine currently fails with:
#   could not select device driver "" with capabilities: [[gpu]]
# because the NVIDIA container toolkit is not installed.
#
# Requires sudo. Run:  bash scripts/install_nvidia_container_toolkit.sh
set -euo pipefail

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found: the NVIDIA driver must be installed first." >&2
  exit 1
fi
if ! command -v docker >/dev/null 2>&1; then
  echo "docker not found." >&2
  exit 1
fi

if dpkg -s nvidia-container-toolkit >/dev/null 2>&1; then
  echo "nvidia-container-toolkit already installed."
else
  echo "Installing nvidia-container-toolkit from NVIDIA's apt repository..."
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update
  sudo apt-get install -y nvidia-container-toolkit
fi

echo "Configuring the Docker runtime..."
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

echo "Probing GPU access inside a container..."
docker run --rm --gpus all nvidia/cuda:13.2.1-cudnn-runtime-ubuntu24.04 nvidia-smi

echo "OK: Docker can see the GPU. Rebuild the pipeline image:"
echo "  docker compose -f infra/docker-compose.yml build api worker"
