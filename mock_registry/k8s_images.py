"""从 K8s 读"哪些节点上已经有这个镜像"。

kubelet 会把节点上的镜像列表汇报到 node.status.images（每项有 names 和 sizeBytes），
这是 K8s 的真实字段，默认调度器的 ImageLocality 插件就是用它给"已缓存镜像的节点"加分。
"""
from __future__ import annotations

import os
import time

from kubernetes import client, config

CONTEXT = os.getenv("KUBE_CONTEXT", "kind-ml-serve")
TTL_SECONDS = 5

_api: client.CoreV1Api | None = None
_cache: tuple[float, dict[str, set[str]]] | None = None


def _core() -> client.CoreV1Api:
    global _api
    if _api is None:
        config.load_kube_config(context=CONTEXT)
        _api = client.CoreV1Api()
    return _api


def node_images() -> dict[str, set[str]]:
    """{节点名: {镜像名, ...}}，缓存 TTL_SECONDS 秒，避免每个请求都打 API server。"""
    global _cache
    if _cache and time.monotonic() - _cache[0] < TTL_SECONDS:
        return _cache[1]
    result = {}
    for node in _core().list_node(_request_timeout=3).items:
        names = set()
        for img in node.status.images or []:
            names.update(img.names or [])
        result[node.metadata.name] = names
    _cache = (time.monotonic(), result)
    return result


def nodes_with_image(ref: str) -> list[str]:
    return sorted(n for n, names in node_images().items() if ref in names)
