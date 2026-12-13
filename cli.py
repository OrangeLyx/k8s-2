"""Phase 6：一条命令跑完全流程 + 故障演练。

registry API 和 capacity API 没在运行的话，自动在后台启动，命令结束后关掉。

  python cli.py deploy llama-3-8b-instruct [--no-startup-probe] [--max-surge 1] ...
  python cli.py status
  python cli.py drill registry     # 镜像仓库 API 30% 返回 503：靠重试扛过去
  python cli.py drill image-pull   # 节点自己去拉镜像，但 registry.internal 不存在：识别并回滚
  python cli.py drill node-down    # 停掉 H100 节点：多久发现？Pod 去哪？兼容性还满足吗？
"""
from __future__ import annotations

import argparse
import contextlib
import logging
import subprocess
import sys
import time

import httpx
from kubernetes import client, config

import deployer
from capacity.core import snapshot, summarize
from compat.static import SHORT, check_image_node, load_images, load_nodes
from resolver import RegistryClient

SERVICES = {"registry": ("mock_registry.app:app", 8700), "capacity": ("capacity.api:app", 8701)}
log = deployer.log


def _healthy(port: int) -> bool:
    try:
        return httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1).status_code == 200
    except httpx.HTTPError:
        return False


@contextlib.contextmanager
def services():
    started = []
    for name, (app, port) in SERVICES.items():
        if _healthy(port):
            continue
        p = subprocess.Popen([sys.executable, "-m", "uvicorn", app, "--port", str(port), "--log-level", "warning"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        started.append(p)
        for _ in range(40):
            if _healthy(port):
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
    return RegistryClient("http://127.0.0.1:8700", fail_rate=fail_rate), RegistryClient("http://127.0.0.1:8701")


# ---------------------------------------------------------------------------
# 演练 1：镜像仓库不稳定
# ---------------------------------------------------------------------------

def drill_registry() -> dict:
    model = "qwen2.5-7b-instruct"
    log(f"演练 registry：镜像仓库 API 30% 的请求返回 503，部署 {model}")
    deployer.Kube().delete(deployer.k8s_name(model))
    reg, cap = clients(fail_rate=0.3)
    res = deployer.deploy(model, reg, cap)
    log(f"registry 请求总数 {reg.attempts}（包括重试）")
    return res


# ---------------------------------------------------------------------------
# 演练 2：镜像拉不下来
# ---------------------------------------------------------------------------

def drill_image_pull() -> dict:
    model = "llama-3-8b-trtllm"
    ref = "registry.internal/serving/trtllm:0.10-a100-engine"
    log(f"演练 image-pull：{ref} 不在 A100 节点上，也不帮忙分发，让节点自己去 registry.internal 拉")
    subprocess.run(["docker", "exec", "ml-serve-worker2", "crictl", "rmi", ref], capture_output=True)
    reg, cap = clients()
    return deployer.deploy(model, reg, cap, distribute=False)


# ---------------------------------------------------------------------------
# 演练 3：节点挂掉
# ---------------------------------------------------------------------------

def drill_node_down() -> dict:
    model, node, gpu = "mistral-7b-instruct", "ml-serve-worker3", "NVIDIA-H100-80GB-HBM3"
    name = deployer.k8s_name(model)
    kube = deployer.Kube()
    if not kube.get_deployment(name):
        log(f"{model} 还没部署，先部署")
        reg, cap = clients()
        deployer.deploy(model, reg, cap)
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
        for p in kube.core.list_namespaced_pod(deployer.NAMESPACE, label_selector=f"app={name}").items:
            state = "Terminating" if p.metadata.deletion_timestamp else deployer._pod_brief(p).split(":", 1)[1]
            out.append(f"{p.metadata.name.split('-')[-1]}:{state.split('@')[0]}@{(p.spec.node_name or '-').replace('ml-serve-', '')}")
        return ", ".join(sorted(out))

    def cap_brief() -> str:
        s = summarize(gpu, snapshot(kube.core)[gpu])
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
        pods = kube.core.list_namespaced_pod(deployer.NAMESPACE, label_selector=f"app={name}").items
        return any(p.metadata.deletion_timestamp for p in pods) and \
            any(not p.spec.node_name for p in pods if not p.metadata.deletion_timestamp)

    ok = watch_until(evicted, 240)
    mark("旧 Pod 已被驱逐，新 Pod 在排队" if ok else "等待驱逐超时")

    # 兼容性：Pod 被 nodeSelector 钉在 H100 上，不会漂到别的卡上；看看如果漂过去会怎样
    img = next(i for i in load_images() if f"{i['repository']}:{i['tag']}" ==
               kube.get_deployment(name).spec.template.spec.containers[0].image)
    other = {SHORT[g]: check_image_node(img, labels).status for g, labels in load_nodes().items() if g != gpu}
    mark(f"兼容性：Pod 只会等 H100（nodeSelector），不会漂到别的卡。假如漂过去，静态检查结果: {other}")

    mark(f"docker start {node}")
    subprocess.run(["docker", "start", node], check=True, capture_output=True)

    def recovered() -> bool:
        st = kube.apps.read_namespaced_deployment_status(name, deployer.NAMESPACE).status
        pods = kube.core.list_namespaced_pod(deployer.NAMESPACE, label_selector=f"app={name}").items
        return (st.ready_replicas or 0) >= want and not any(p.metadata.deletion_timestamp for p in pods)

    ok = watch_until(recovered, 240)
    mark(f"恢复完成：{want}/{want} Ready" if ok else "恢复超时")
    print("\n时间线：\n" + "\n".join(timeline))
    return {"result": "RECOVERED" if ok else "NOT_RECOVERED"}


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("deploy")
    d.add_argument("model")
    d.add_argument("--no-startup-probe", action="store_true")
    d.add_argument("--max-surge", type=int, default=0)
    d.add_argument("--fail-mode", default="", choices=["", "crash"])
    d.add_argument("--race", action="store_true")
    sub.add_parser("status")
    dr = sub.add_parser("drill")
    dr.add_argument("name", choices=["registry", "image-pull", "node-down"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="           [retry] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    config.load_kube_config(context="kind-ml-serve")

    if args.cmd == "status":
        deployer.status()
        from capacity.__main__ import render
        print()
        print(render(client.CoreV1Api(), detail=False))
        return 0
    with services():
        if args.cmd == "deploy":
            reg, cap = clients()
            res = deployer.deploy(args.model, reg, cap, startup_probe=not args.no_startup_probe,
                                  max_surge=args.max_surge, fail_mode=args.fail_mode, race=args.race)
        else:
            res = {"registry": drill_registry, "image-pull": drill_image_pull,
                   "node-down": drill_node_down}[args.name]()
    print(res)
    return 0 if res.get("result") in ("DEPLOYED", "RECOVERED") else 2


if __name__ == "__main__":
    sys.exit(main())
