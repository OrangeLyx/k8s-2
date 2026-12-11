"""Mock 模型仓库 + 镜像仓库。

  GET /models                      模型列表
  GET /models/{name}               模型需求 + 人定的 placement（用什么卡、几张、几个副本）
  GET /images?framework=&platform= 镜像列表（摘要）
  GET /images/{digest}?node=       镜像完整元数据 + 去哪能拿到（locations）

镜像元数据（labels）是假的，存在 data/images.json 里，模拟公司内部的镜像元数据库。
locations 里的 node_cache 是真的：从 K8s 的 node.status.images 读出来
（seed_cache.sh 事先把镜像 kind load 到了某些节点上）。

故障注入：每个接口都支持 ?fail_rate=0.3（30% 概率返回 503）和 ?latency_ms=500，
也可以用环境变量 MOCK_FAIL_RATE / MOCK_LATENCY_MS 设置默认值。用来练客户端重试。
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query

from mock_registry import k8s_images

DATA = Path(__file__).parent / "data"
MODELS = {m["name"]: m for m in json.loads((DATA / "models.json").read_text())["models"]}
IMAGES = {i["digest"]: i for i in json.loads((DATA / "images.json").read_text())["images"]}

# 拉取速度（MB/s），用来估算下载时间。区域镜像仓库在同机房，源仓库要跨地域。
MIRROR_MBPS = 500
ORIGIN_MBPS = 50
MIRROR_URL = "mirror.local.internal"

app = FastAPI(title="Mock Model & Image Registry")


def chaos(
    fail_rate: float = Query(float(os.getenv("MOCK_FAIL_RATE", 0)), ge=0, le=1),
    latency_ms: int = Query(int(os.getenv("MOCK_LATENCY_MS", 0)), ge=0),
) -> None:
    if latency_ms:
        time.sleep(latency_ms / 1000)
    if random.random() < fail_rate:
        raise HTTPException(503, "injected failure")


def image_ref(img: dict) -> str:
    return f"{img['repository']}:{img['tag']}"


def pull_seconds(size_gb: float, mbps: int) -> int:
    return round(size_gb * 1024 / mbps)


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/models", dependencies=[Depends(chaos)])
def list_models():
    return {"models": [
        {"name": m["name"], "framework": m["requirements"]["framework"],
         "gpu_product": m["placement"]["gpu_product"]}
        for m in MODELS.values()
    ]}


@app.get("/models/{name}", dependencies=[Depends(chaos)])
def get_model(name: str):
    if name not in MODELS:
        raise HTTPException(404, f"model {name!r} not found")
    return MODELS[name]


@app.get("/images", dependencies=[Depends(chaos)])
def list_images(framework: str | None = None, platform: str | None = None):
    out = []
    for img in IMAGES.values():
        if framework and img["labels"]["ai.lab.framework"] != framework:
            continue
        if platform and platform not in img["platforms"]:
            continue
        out.append({
            "ref": image_ref(img),
            "digest": img["digest"],
            "framework": img["labels"]["ai.lab.framework"],
            "framework_version": img["labels"]["ai.lab.framework.version"],
            "cuda": img["labels"]["ai.lab.cuda.version"],
            "platforms": img["platforms"],
            "size_gb": img["size_gb"],
        })
    return {"images": out}


@app.get("/images/{digest}", dependencies=[Depends(chaos)])
def get_image(digest: str, node: str | None = None):
    """返回镜像元数据和 locations（按拉取时间从快到慢排序）。

    带 ?node= 时只回答"这台节点最快从哪拿到镜像"：node_cache 只算这台节点自己的缓存。
    """
    img = IMAGES.get(digest)
    if img is None:
        raise HTTPException(404, f"image {digest!r} not found")

    warnings = []
    try:
        cached_on = k8s_images.nodes_with_image(image_ref(img))
    except Exception as e:  # 集群连不上时照样返回，只是没有节点缓存信息
        cached_on, warnings = [], [f"cannot read node cache from k8s: {e.__class__.__name__}"]
    if node:
        cached_on = [n for n in cached_on if n == node]

    locations = [{"type": "node_cache", "node": n, "pull_seconds": 0} for n in cached_on]
    if img["mirrored"]:
        locations.append({"type": "regional_mirror", "url": f"{MIRROR_URL}/{image_ref(img)}",
                          "pull_seconds": pull_seconds(img["size_gb"], MIRROR_MBPS)})
    locations.append({"type": "origin", "url": image_ref(img),
                      "pull_seconds": pull_seconds(img["size_gb"], ORIGIN_MBPS)})

    # "_" 开头的字段（比如 _truth）是模拟用的"真实情况"，真实的镜像仓库不可能知道，不返回
    public = {k: v for k, v in img.items() if not k.startswith("_")}
    return {**public, "ref": image_ref(img), "locations": locations, "warnings": warnings}
