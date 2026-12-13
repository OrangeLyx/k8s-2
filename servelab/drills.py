"""故障演练：python -m servelab drill <名字>

  registry     镜像仓库 API 30% 返回 503：靠重试扛过去
  image-pull   节点自己去拉镜像，但 registry.internal 不存在：识别并回滚
  node-down    停掉 H100 节点：多久发现？Pod 去哪？兼容性还满足吗？
"""
from __future__ import annotations

import subprocess
import time

from servelab import kube as k8s
from servelab.capacity import snapshot, summarize
from servelab.compat.static import check_image_node
from servelab.config import NODE_PREFIX, SERVING_NS
from servelab.data import SHORT, image_ref, load_images, load_nodes
from servelab.deploy.deployer import deploy
from servelab.deploy.k8s import Kube
from servelab.deploy.manifests import k8s_name
from servelab.deploy.watch import pod_brief
from servelab.log import log
from servelab.services import clients


# ---------------------------------------------------------------------------
# 演练 1：镜像仓库不稳定
# ---------------------------------------------------------------------------

def drill_registry() -> dict:
    model = "qwen2.5-7b-instruct"
    log(f"演练 registry：镜像仓库 API 30% 的请求返回 503，部署 {model}")
    Kube().delete(k8s_name(model))
    reg, cap = clients(fail_rate=0.3)
    res = deploy(model, reg, cap)
    log(f"registry 请求总数 {reg.attempts}（包括重试）")
    return res


# ---------------------------------------------------------------------------
# 演练 2：镜像拉不下来
# ---------------------------------------------------------------------------

def drill_image_pull() -> dict:
    model = "llama-3-8b-trtllm"
    ref = "registry.internal/serving/trtllm:0.10-a100-engine"
    log(f"演练 image-pull：{ref} 不在 A100 节点上，也不帮忙分发，让节点自己去 registry.internal 拉")
    subprocess.run(["docker", "exec", f"{NODE_PREFIX}worker2", "crictl", "rmi", ref], capture_output=True)
    reg, cap = clients()
    return deploy(model, reg, cap, distribute=False)


# ---------------------------------------------------------------------------
# 演练 3：节点挂掉
# ---------------------------------------------------------------------------

def drill_node_down() -> dict:
    model, node, gpu = "mistral-7b-instruct", f"{NODE_PREFIX}worker3", "NVIDIA-H100-80GB-HBM3"
    name = k8s_name(model)
    kube = Kube()
    if not kube.get_deployment(name):
        log(f"{model} 还没部署，先部署")
        reg, cap = clients()
        deploy(model, reg, cap)
    want = kube.get_deployment(name).spec.replicas

    timeline: list[str] = []
    t0 = time.time()

    def mark(msg: str) -> None:
        line = f"+{time.time() - t0:5.0f}s  {msg}"
        timeline.append(line)
        log(line)

    def node_ready() -> str:
        n = kube.core.read_node(node)
        return next((c.status for c in n.status.conditions if c.type == "Ready"), "?")

    def pods_brief() -> str:
        out = []
        for p in kube.core.list_namespaced_pod(SERVING_NS, label_selector=f"app={name}").items:
            state = "Terminating" if p.metadata.deletion_timestamp else pod_brief(p).split(":", 1)[1]
            out.append(f"{p.metadata.name.split('-')[-1]}:{state.split('@')[0]}@{(p.spec.node_name or '-').replace(NODE_PREFIX, '')}")
        return ", ".join(sorted(out))

    def cap_brief() -> str:
        s = summarize(gpu, snapshot(k8s.core())[gpu])
        bad = f" NotReady={s['not_ready_nodes']}" if s["not_ready_nodes"] else ""
        return f"H100 可用 {s['total']} 张，空闲 {s['free']}，排队 {s['pending_pods']}{bad}"

    def watch_until(cond, timeout: float) -> bool:
        last = None
        end = time.time() + timeout
        while time.time() < end:
            cur = (node_ready(), pods_brief(), cap_brief())
            if cur != last:
                mark(f"node={cur[0]:<7} | pods: {cur[1]} | {cur[2]}")
                last = cur
            if cond():
                return True
            time.sleep(2)
        return False

    log(f"演练 node-down：{model} 有 {want} 个副本在 {node}（H100）上，现在停掉这台节点")
    mark(f"docker stop {node}")
    subprocess.run(["docker", "stop", node], check=True, capture_output=True)

    def evicted() -> bool:
        pods = kube.core.list_namespaced_pod(SERVING_NS, label_selector=f"app={name}").items
        return any(p.metadata.deletion_timestamp for p in pods) and \
            any(not p.spec.node_name for p in pods if not p.metadata.deletion_timestamp)

    ok = watch_until(evicted, 240)
    mark("旧 Pod 已被驱逐，新 Pod 在排队" if ok else "等待驱逐超时")

    # 兼容性：Pod 被 nodeSelector 钉在 H100 上，不会漂到别的卡上；看看如果漂过去会怎样
    img = next(i for i in load_images() if image_ref(i) ==
               kube.get_deployment(name).spec.template.spec.containers[0].image)
    other = {SHORT[g]: check_image_node(img, labels).status for g, labels in load_nodes().items() if g != gpu}
    mark(f"兼容性：Pod 只会等 H100（nodeSelector），不会漂到别的卡。假如漂过去，静态检查结果: {other}")

    mark(f"docker start {node}")
    subprocess.run(["docker", "start", node], check=True, capture_output=True)

    def recovered() -> bool:
        st = kube.apps.read_namespaced_deployment_status(name, SERVING_NS).status
        pods = kube.core.list_namespaced_pod(SERVING_NS, label_selector=f"app={name}").items
        return (st.ready_replicas or 0) >= want and not any(p.metadata.deletion_timestamp for p in pods)

    ok = watch_until(recovered, 240)
    mark(f"恢复完成：{want}/{want} Ready" if ok else "恢复超时")
    print("\n时间线：\n" + "\n".join(timeline))
    return {"result": "RECOVERED" if ok else "NOT_RECOVERED"}


DRILLS = {"registry": drill_registry, "image-pull": drill_image_pull, "node-down": drill_node_down}
