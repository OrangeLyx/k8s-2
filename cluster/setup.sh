#!/usr/bin/env bash
# 创建 kind 集群 ml-serve（可重复执行），然后调用 setup-gpu.sh 设置假 GPU。
set -euo pipefail
cd "$(dirname "$0")"
docker info >/dev/null 2>&1 || { echo "Docker 没有运行（open -a Docker）"; exit 1; }

# Docker VM 内存有限，不要和 Part 1 的集群同时运行
if kind get clusters 2>/dev/null | grep -qx ml-lab; then
  echo "警告：Part 1 的集群 ml-lab 还在运行，两个集群同时开内存可能不够。"
  echo "      需要的话执行：kind delete cluster --name ml-lab"
fi

if kind get clusters 2>/dev/null | grep -qx ml-serve; then
  echo "集群 ml-serve 已存在"
else
  kind create cluster --config kind-config.yaml
fi
kubectl config use-context kind-ml-serve >/dev/null
kubectl wait --for=condition=Ready nodes --all --timeout=180s
./setup-gpu.sh
