"""读取静态数据：模型、镜像（data/）和节点规格（cluster/gpu-nodes.json）。不需要集群和 API。"""
from __future__ import annotations

import json

from servelab.config import CLUSTER_SPEC, DATA_DIR, GPU_PRODUCT_LABEL

# 卡型的简称，用于显示
SHORT = {"Tesla-T4": "T4", "NVIDIA-A100-SXM4-80GB": "A100", "NVIDIA-H100-80GB-HBM3": "H100", "NVIDIA-GB300": "GB300"}


def load_images() -> list[dict]:
    return json.loads((DATA_DIR / "images.json").read_text())["images"]


def load_models() -> list[dict]:
    return json.loads((DATA_DIR / "models.json").read_text())["models"]


def load_nodes() -> dict[str, dict]:
    """{gpu_product: labels}，同一种卡的节点 label 都一样，取一份就行。"""
    spec = json.loads(CLUSTER_SPEC.read_text())["nodes"]
    return {n["labels"][GPU_PRODUCT_LABEL]: n["labels"] for n in spec.values()}


def image_ref(img: dict) -> str:
    return f"{img['repository']}:{img['tag']}"


def short_ref(img: dict) -> str:
    return f"{img['repository'].split('/')[-1]}:{img['tag']}"
