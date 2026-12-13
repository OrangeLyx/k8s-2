"""全项目共用的配置，只在这里写一次。"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CLUSTER_SPEC = ROOT / "cluster" / "gpu-nodes.json"
MATRIX_DB = ROOT / ".cache" / "compat-matrix.db"

# 集群
CLUSTER = "ml-serve"
KUBE_CONTEXT = os.getenv("KUBE_CONTEXT", f"kind-{CLUSTER}")
NODE_PREFIX = f"{CLUSTER}-"

# 两个 API 服务
REGISTRY_PORT = 8700
CAPACITY_PORT = 8701
REGISTRY_URL = f"http://127.0.0.1:{REGISTRY_PORT}"
CAPACITY_URL = f"http://127.0.0.1:{CAPACITY_PORT}"

# K8s 资源名
GPU_RESOURCE = "nvidia.com/gpu"
GPU_PRODUCT_LABEL = "nvidia.com/gpu.product"
GPU_TOLERATION = {"key": GPU_RESOURCE, "operator": "Exists", "effect": "NoSchedule"}
SERVING_NS = "serving"
SMOKE_NS = "compat"
TRAINING_NS = "training"
