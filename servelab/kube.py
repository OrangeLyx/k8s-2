"""K8s 客户端：所有模块共用一份连接。"""
from __future__ import annotations

from functools import lru_cache

from kubernetes import client, config
from kubernetes.client.rest import ApiException

from servelab.config import KUBE_CONTEXT


@lru_cache(maxsize=1)
def _load() -> None:
    config.load_kube_config(context=KUBE_CONTEXT)


def core() -> client.CoreV1Api:
    _load()
    return client.CoreV1Api()


def apps() -> client.AppsV1Api:
    _load()
    return client.AppsV1Api()


def batch() -> client.BatchV1Api:
    _load()
    return client.BatchV1Api()


def ensure_namespace(name: str) -> None:
    try:
        core().create_namespace({"metadata": {"name": name}})
    except ApiException as e:
        if e.status != 409:
            raise
