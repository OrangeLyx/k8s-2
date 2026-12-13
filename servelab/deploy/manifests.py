"""生成 Deployment / Service（纯函数，不碰集群）。"""
from __future__ import annotations

import math
import re
import time

from servelab.config import GPU_PRODUCT_LABEL, GPU_RESOURCE, GPU_TOLERATION, SERVING_NS as NAMESPACE

TIME_SCALE = 0.1          # 模型加载时间缩短为 1/10，否则实验要等太久
PROBE_PERIOD = 2
LIVENESS = {"period": 5, "failures": 3}   # 连续 3 次（约 15 秒）失败就重启容器
EVICT_AFTER = 30          # 节点失联多少秒后驱逐 Pod（K8s 默认 300）


def k8s_name(model_name: str) -> str:
    """模型名不一定是合法的 K8s 名字：Service 名要求 DNS-1035（只能有小写字母、数字、-），
    qwen2.5-7b-instruct 里的点就不行。原始名字保存在 label lab/model 里。"""
    return re.sub(r"[^a-z0-9-]", "-", model_name.lower()).strip("-")[:63]


def manifests(model: dict, pl: dict, load_time: float, startup_probe: bool = True,
              max_surge: int = 0, fail_mode: str = "") -> tuple[dict, dict]:
    name, img = k8s_name(model["name"]), pl["image"]
    port, health = model["serving"]["port"], model["serving"]["health_path"]
    labels = {"app": name, "lab/model": model["name"]}
    container = {
        "name": "server",
        # 生产环境应该写 repo@sha256:digest 钉死内容；这里镜像只在本地，用 tag，digest 记在 annotation 里
        "image": img["ref"],
        "imagePullPolicy": "IfNotPresent",
        "ports": [{"containerPort": port, "name": "http"}],
        "env": [
            {"name": "MODEL_NAME", "value": model["name"]},
            {"name": "LOAD_TIME", "value": str(load_time)},
            {"name": "DTYPE", "value": img["dtype"] or ""},
            {"name": "VARIANT", "value": img["variant"] or ""},
            {"name": "FAIL_MODE", "value": fail_mode},
            {"name": "NODE_NAME", "valueFrom": {"fieldRef": {"fieldPath": "spec.nodeName"}}},
        ],
        "resources": {"limits": {GPU_RESOURCE: str(pl["gpus_per_replica"]), "cpu": "200m", "memory": "64Mi"},
                      "requests": {GPU_RESOURCE: str(pl["gpus_per_replica"]), "cpu": "50m", "memory": "32Mi"}},
        # Ready 之后才接流量
        "readinessProbe": {"httpGet": {"path": health, "port": port}, "periodSeconds": PROBE_PERIOD},
        # 进程卡死时重启。注意：如果没有 startupProbe，它从容器启动就开始检查，模型还在加载就会被杀
        "livenessProbe": {"httpGet": {"path": health, "port": port},
                          "periodSeconds": LIVENESS["period"], "failureThreshold": LIVENESS["failures"]},
    }
    if startup_probe:
        # startupProbe 成功之前，liveness / readiness 都不会开始检查。给加载时间留 1.5 倍余量
        container["startupProbe"] = {"httpGet": {"path": health, "port": port}, "periodSeconds": PROBE_PERIOD,
                                     "failureThreshold": math.ceil(load_time * 1.5 / PROBE_PERIOD) + 1}
    deployment = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": name, "namespace": NAMESPACE, "labels": labels, "annotations": {
            "lab/image-digest": img["digest"],
            "lab/compat-source": img["compat_source"],
            "lab/compat-verified": str(img["verified"]).lower(),
            "lab/plan-status": pl["status"],
        }},
        "spec": {
            "replicas": pl["replicas_planned"],
            "selector": {"matchLabels": {"app": name}},
            # 默认 maxSurge=25%：先多起一个新 Pod，再删旧的 → 需要多一张 GPU。
            # GPU 紧张时用 maxSurge=0：先删一个旧的再起新的，代价是更新期间少一个副本。
            "strategy": {"type": "RollingUpdate",
                         "rollingUpdate": {"maxSurge": max_surge, "maxUnavailable": 0 if max_surge else 1}},
            "progressDeadlineSeconds": 600,
            "template": {
                # 模板有变化才会触发滚动更新；每次部署写入时间，效果等同于 kubectl rollout restart
                "metadata": {"labels": labels,
                             "annotations": {"lab/deployed-at": time.strftime("%Y-%m-%dT%H:%M:%S")}},
                "spec": {
                    "terminationGracePeriodSeconds": 2,
                    "nodeSelector": {GPU_PRODUCT_LABEL: pl["gpu_product"]},
                    "tolerations": [
                        GPU_TOLERATION,
                        # 节点 NotReady / 失联时，K8s 默认等 300 秒才驱逐 Pod，在线服务等不起，改成 30 秒
                        {"key": "node.kubernetes.io/not-ready", "operator": "Exists", "effect": "NoExecute",
                         "tolerationSeconds": EVICT_AFTER},
                        {"key": "node.kubernetes.io/unreachable", "operator": "Exists", "effect": "NoExecute",
                         "tolerationSeconds": EVICT_AFTER},
                    ],
                    "containers": [container],
                },
            },
        },
    }
    service = {
        "apiVersion": "v1", "kind": "Service",
        "metadata": {"name": name, "namespace": NAMESPACE, "labels": labels},
        "spec": {"selector": {"app": name}, "ports": [{"port": port, "targetPort": "http", "name": "http"}]},
    }
    return deployment, service
