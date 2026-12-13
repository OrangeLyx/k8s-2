"""部署主流程：按 planner 的方案部署，监控到 Ready，失败就回滚。

planner 的检查只是"预估"：检查之后、部署之前，卡可能被别人抢走（TOCTOU）。
所以这里不重新检查，而是以调度器为准：部署后观察 Pod 状态，发现问题再按策略处理。

  ① planner 出方案（更新部署时，容量计算排除它自己的旧 Pod）
  ② 分发镜像：目标节点没有缓存的，用 kind load 模拟"从镜像仓库拉取"
  ③ 提交 Deployment + Service
  ④ 监控：Ready → 成功 / Pending(Insufficient GPU) → 卡被抢 / CrashLoop / 拉镜像失败 / 超时
  ⑤ 失败回滚：新部署 → 删除；更新部署 → 恢复成之前的版本

命令行：python -m servelab deploy <模型> [--no-startup-probe] [--race] [--max-surge 1] [--fail-mode crash]
"""
from __future__ import annotations

import json
import subprocess
import time

from kubernetes import client
from kubernetes.client.rest import ApiException

from servelab import kube as k8s
from servelab.compat.matrix import Matrix
from servelab.config import (CLUSTER, GPU_PRODUCT_LABEL, GPU_RESOURCE, GPU_TOLERATION,
                             SERVING_NS as NAMESPACE, TRAINING_NS)
from servelab.deploy.k8s import Kube
from servelab.deploy.manifests import LIVENESS, PROBE_PERIOD, TIME_SCALE, k8s_name, manifests
from servelab.deploy.watch import pod_brief, try_inference, watch
from servelab.httpclient import RegistryClient
from servelab.log import log
from servelab.planner import plan as make_plan


def snapshot_for_rollback(dep) -> dict | None:
    """更新前把旧版本的 spec 存下来，失败时用它恢复。"""
    if dep is None:
        return None
    d = client.ApiClient().sanitize_for_serialization(dep)
    meta = {k: d["metadata"][k] for k in ("name", "namespace", "labels", "annotations") if k in d["metadata"]}
    return {"apiVersion": "apps/v1", "kind": "Deployment", "metadata": meta, "spec": d["spec"]}


def distribute_image(ref: str, pull: dict[str, dict], nodes: list[str]) -> None:
    for node in nodes:
        loc = pull.get(node, {})
        if loc.get("action") == "USE_CACHE":
            log(f"镜像 {ref} 已缓存在 {node}，不用拉取")
            continue
        log(f"镜像 {ref} 不在 {node} 上 → {loc.get('action', 'PULL')}（真实环境约 {loc.get('pull_seconds', '?')}s，"
            f"这里用 kind load 模拟）")
        subprocess.run(["kind", "load", "docker-image", ref, "--name", CLUSTER, "--nodes", node],
                       check=True, capture_output=True)


def deploy(model_name: str, reg: RegistryClient, cap: RegistryClient, startup_probe: bool = True,
           max_surge: int = 0, fail_mode: str = "", race: bool = False, smoke: bool = True,
           distribute: bool = True) -> dict:
    kube = Kube()
    kube.ensure_namespace()
    name = k8s_name(model_name)
    existing = kube.get_deployment(name)
    is_update = existing is not None
    log(f"{'更新' if is_update else '新建'}部署 {model_name}（K8s 名字 {name}）")

    # ① 方案
    runner = None
    if smoke:
        from servelab.compat.smoke import JobRunner
        runner = JobRunner(log=lambda m: log(m.strip()))
    pl = make_plan(model_name, reg, cap, Matrix(), runner,
                   exclude=f"{NAMESPACE}/{name}" if is_update else None)
    for line in pl["decision_log"]:
        log(f"  plan · {line}")
    if pl["status"] not in ("OK", "PARTIAL", "WAIT"):
        log(f"方案为 {pl['status']}，不部署")
        return {"result": "NOT_DEPLOYED", "plan_status": pl["status"]}
    model = reg.get(f"/models/{model_name}")
    want = pl["replicas_planned"]

    # 模拟竞争：方案出来之后，别人占满了这种卡
    if race:
        occupy_all(kube, pl["gpu_product"], pl["capacity"]["free"])

    # ② 镜像分发（distribute=False：不帮忙分发，让节点自己去 registry.internal 拉，用于演练拉取失败）
    if distribute:
        distribute_image(pl["image"]["ref"], pl["image"]["pull"], list(pl["node_allocation"]) or
                         list(pl["image"]["pull"]))
    else:
        log("跳过镜像分发：节点要自己从 registry.internal 拉取")

    # ③ 提交
    load_time = round(model["serving"]["load_time_seconds"] * TIME_SCALE, 1)
    dep, svc = manifests(model, pl, load_time, startup_probe, max_surge, fail_mode)
    probe = (f"startupProbe 最多等 {dep['spec']['template']['spec']['containers'][0]['startupProbe']['failureThreshold'] * PROBE_PERIOD}s"
             if startup_probe else "没有 startupProbe")
    log(f"提交 Deployment: {want} 副本 × {pl['gpus_per_replica']} 张 {pl['gpu_product']}，镜像 {pl['image']['ref']}，"
        f"模型加载约 {load_time}s，{probe}，liveness 连续失败 {LIVENESS['failures']}×{LIVENESS['period']}s 就重启，"
        f"maxSurge={max_surge}")
    backup = snapshot_for_rollback(existing)
    try:
        kube.apply(dep, svc)
    except ApiException as e:
        result, detail = "APPLY_FAILED", f"{e.status} {e.reason}: {json.loads(e.body).get('message', '')[:200]}"
    else:
        # ④ 监控
        timeout = load_time * 2 + 60
        result, detail = watch(kube, name, want, timeout, pl["on_insufficient"], is_update)
    log(f"结果: {result} — {detail}")

    # ⑤ 成功就验证一次推理；失败就回滚
    if result == "READY":
        pod = next(p.metadata.name for p in kube.pods(name) if p.status.phase == "Running")
        log(f"推理验证: {try_inference(name, pod, model['serving']['port'])}")
        return {"result": "DEPLOYED", "plan_status": pl["status"], "replicas": want, "detail": detail}
    if backup:
        kube.apps.replace_namespaced_deployment(name, NAMESPACE, backup)
        log("回滚：恢复成更新前的版本")
        watch(kube, name, backup["spec"]["replicas"], 60, "wait", False)
    else:
        kube.delete(name)
        log("回滚：删除新建的 Deployment 和 Service")
    return {"result": "ROLLED_BACK", "reason": result, "detail": detail}


def occupy_all(kube: Kube, gpu: str, n: int) -> None:
    if n <= 0:
        return
    k8s.ensure_namespace(TRAINING_NS)
    pod = {"metadata": {"name": "race-blocker", "labels": {"app": "race-blocker"}},
           "spec": {"terminationGracePeriodSeconds": 0, "nodeSelector": {GPU_PRODUCT_LABEL: gpu},
                    "tolerations": [GPU_TOLERATION],
                    "containers": [{"name": "c", "image": "registry.k8s.io/pause:3.10",
                                    "resources": {"limits": {GPU_RESOURCE: str(n)}}}]}}
    kube.core.create_namespaced_pod(TRAINING_NS, pod)
    for _ in range(30):
        if kube.core.read_namespaced_pod("race-blocker", TRAINING_NS).spec.node_name:
            break
        time.sleep(1)
    log(f"⚡ 模拟竞争：training/race-blocker 抢走了 {n} 张 {gpu}（在 planner 检查之后）")


def status() -> None:
    kube = Kube()
    deps = kube.apps.list_namespaced_deployment(NAMESPACE).items
    if not deps:
        print("没有部署")
    for d in deps:
        c = d.spec.template.spec.containers[0]
        print(f"{d.metadata.name:<24} ready={d.status.ready_replicas or 0}/{d.spec.replicas} "
              f"gpu={d.spec.template.spec.node_selector.get(GPU_PRODUCT_LABEL)} image={c.image}")
        for p in kube.pods(d.metadata.name):
            print(f"    {pod_brief(p)}")
