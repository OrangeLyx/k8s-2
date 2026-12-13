"""GPU 容量 API（读真实集群，不是 mock）。端口 8701：python -m servelab serve capacity

  GET /capacity                                  每种卡的总数 / 已用 / 空闲 / 排队
  GET /capacity/{gpu_product}?gpus_per_replica=2 节点明细、谁占着、谁在排队、能放几个副本
                                &exclude=serving/llama   更新部署时排除它自己的旧 Pod
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query

from servelab.capacity import snapshot, summarize
from servelab.kube import core

app = FastAPI(title="GPU Capacity API")


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/capacity")
def all_capacity():
    snap = snapshot(core())
    return {"gpus": [summarize(p, e) for p, e in snap.items()]}


@app.get("/capacity/{gpu_product}")
def one_capacity(gpu_product: str, gpus_per_replica: int = Query(1, ge=1),
                 exclude: str | None = Query(None, description="namespace/app，不计入这个应用自己的 Pod")):
    snap = snapshot(core(), exclude)
    if gpu_product not in snap:
        raise HTTPException(404, f"no nodes with gpu {gpu_product!r}; have {sorted(snap)}")
    return summarize(gpu_product, snap[gpu_product], gpus_per_replica)
