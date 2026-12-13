"""两个 HTTP API：registry（模型/镜像仓库，mock）和 capacity（GPU 容量，读真实集群）。

running() 保证它们在运行：没在跑就在后台启动，用完关掉。
clients() 返回连接它们的客户端。
"""
from __future__ import annotations

import contextlib
import subprocess
import sys
import time

import httpx

from servelab.config import CAPACITY_PORT, CAPACITY_URL, REGISTRY_PORT, REGISTRY_URL
from servelab.httpclient import RegistryClient

APPS = {
    "registry": ("servelab.services.registry:app", REGISTRY_PORT),
    "capacity": ("servelab.services.capacity:app", CAPACITY_PORT),
}


def healthy(port: int) -> bool:
    try:
        return httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1).status_code == 200
    except httpx.HTTPError:
        return False


@contextlib.contextmanager
def running():
    started = []
    for name, (app, port) in APPS.items():
        if healthy(port):
            continue
        p = subprocess.Popen([sys.executable, "-m", "uvicorn", app, "--port", str(port), "--log-level", "warning"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        started.append(p)
        for _ in range(40):
            if healthy(port):
                break
            time.sleep(0.25)
        else:
            raise SystemExit(f"{name} API 启动失败")
    try:
        yield
    finally:
        for p in started:
            p.terminate()
            p.wait()


def clients(fail_rate: float = 0.0) -> tuple[RegistryClient, RegistryClient]:
    return RegistryClient(REGISTRY_URL, fail_rate=fail_rate), RegistryClient(CAPACITY_URL)
