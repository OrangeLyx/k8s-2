"""④ Deployer：按 planner 的方案部署，监控到 Ready，失败就回滚。

planner 的检查只是"预估"：检查之后、部署之前，卡可能被别人抢走（TOCTOU）。
所以这里不重新检查，而是以调度器为准：部署后观察 Pod 状态，发现问题再按策略处理。

  ① planner 出方案（更新部署时，容量计算排除它自己的旧 Pod）
  ② 分发镜像：目标节点没有缓存的，用 kind load 模拟"从镜像仓库拉取"
  ③ 提交 Deployment + Service
  ④ 监控：Ready → 成功 / Pending(Insufficient GPU) → 卡被抢 / CrashLoop / 拉镜像失败 / 超时
  ⑤ 失败回滚：新部署 → 删除；更新部署 → 恢复成之前的版本

用法（需要 make registry 和 make capacity 在运行）：
  python deployer.py deploy llama-3-8b-instruct
  python deployer.py deploy llama-3-70b-instruct --no-startup-probe     # 观察 CrashLoop
  python deployer.py deploy llama-3-8b-instruct --race                  # 方案出来后，模拟卡被抢
  python deployer.py deploy llama-3-8b-instruct --max-surge 1           # 滚动更新需要多一张卡
  python deployer.py deploy llama-3-8b-instruct --fail-mode crash       # 加载后崩溃（模拟 OOM）
  python deployer.py status | delete <model>
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time

from kubernetes import client, config
from kubernetes.client.rest import ApiException

from compat.matrix import Matrix
from planner import plan as make_plan
from resolver import RegistryClient, RegistryError

NAMESPACE = "serving"
CLUSTER = "ml-serve"
TIME_SCALE = 0.1          # 模型加载时间缩短为 1/10，否则实验要等太久
PROBE_PERIOD = 2
LIVENESS = {"period": 5, "failures": 3}   # 连续 3 次（约 15 秒）失败就重启容器
GPU_TAKEN_GRACE = 6       # Pending(Insufficient) 持续这么久才判定为"卡被抢"
EVICT_AFTER = 30          # 节点失联多少秒后驱逐 Pod（K8s 默认 300）


def k8s_name(model_name: str) -> str:
    """模型名不一定是合法的 K8s 名字：Service 名要求 DNS-1035（只能有小写字母、数字、-），
    qwen2.5-7b-instruct 里的点就不行。原始名字保存在 label lab/model 里。"""
    return re.sub(r"[^a-z0-9-]", "-", model_name.lower()).strip("-")[:63]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 生成 Deployment / Service
# ---------------------------------------------------------------------------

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
        "resources": {"limits": {"nvidia.com/gpu": str(pl["gpus_per_replica"]), "cpu": "200m", "memory": "64Mi"},
                      "requests": {"nvidia.com/gpu": str(pl["gpus_per_replica"]), "cpu": "50m", "memory": "32Mi"}},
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
                    "nodeSelector": {"nvidia.com/gpu.product": pl["gpu_product"]},
                    "tolerations": [
                        {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"},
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


# ---------------------------------------------------------------------------
# K8s 操作
# ---------------------------------------------------------------------------

class Kube:
    def __init__(self, context: str = "kind-ml-serve"):
        config.load_kube_config(context=context)
        self.core, self.apps = client.CoreV1Api(), client.AppsV1Api()

    def ensure_namespace(self) -> None:
        try:
            self.core.create_namespace({"metadata": {"name": NAMESPACE}})
        except ApiException as e:
            if e.status != 409:
                raise

    def get_deployment(self, name: str):
        try:
            return self.apps.read_namespaced_deployment(name, NAMESPACE)
        except ApiException as e:
            if e.status == 404:
                return None
            raise

    def apply(self, deployment: dict, service: dict) -> None:
        # 先建 Service（不占资源，名字不合法之类的错误能先暴露），再建 Deployment
        name = deployment["metadata"]["name"]
        try:
            self.core.create_namespaced_service(NAMESPACE, service)
        except ApiException as e:
            if e.status != 409:
                raise
        if self.get_deployment(name):
            self.apps.replace_namespaced_deployment(name, NAMESPACE, deployment)
        else:
            self.apps.create_namespaced_deployment(NAMESPACE, deployment)

    def delete(self, name: str) -> None:
        for fn in (self.apps.delete_namespaced_deployment, self.core.delete_namespaced_service):
            try:
                fn(name, NAMESPACE)
            except ApiException as e:
                if e.status != 404:
                    raise

    def pods(self, name: str):
        return [p for p in self.core.list_namespaced_pod(NAMESPACE, label_selector=f"app={name}").items
                if not p.metadata.deletion_timestamp]

    def previous_log_tail(self, pod: str) -> str:
        """上一个容器（崩溃的那个）的最后一行日志，相当于 kubectl logs --previous。"""
        try:
            out = self.core.read_namespaced_pod_log(pod, NAMESPACE, previous=True, tail_lines=1)
            return out.strip()
        except ApiException:
            return ""

    def last_event(self, pod: str, contains: str = "") -> str:
        evs = self.core.list_namespaced_event(NAMESPACE, field_selector=f"involvedObject.name={pod}").items
        evs = [e for e in evs if contains in (e.message or "")]
        evs.sort(key=lambda e: e.last_timestamp or e.event_time or e.metadata.creation_timestamp)
        return f"{evs[-1].reason}: {evs[-1].message}" if evs else ""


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


# ---------------------------------------------------------------------------
# 监控
# ---------------------------------------------------------------------------

def watch(kube: Kube, name: str, want: int, timeout: float, policy: str, is_update: bool) -> tuple[str, str]:
    """返回 (结果, 说明)。结果 ∈ READY / GPU_TAKEN / CRASHLOOP / IMAGE_PULL / TIMEOUT"""
    start, last_line, pending_since = time.time(), "", None
    history: dict[str, list[str]] = {}   # 每次重启时记下退出码和日志：根因常常在第一次失败里
    while time.time() - start < timeout:
        dep = kube.apps.read_namespaced_deployment_status(name, NAMESPACE)
        st = dep.status
        pods = kube.pods(name)
        line = (f"replicas={st.replicas or 0} updated={st.updated_replicas or 0} ready={st.ready_replicas or 0}"
                f"/{want} | " + ", ".join(_pod_brief(p) for p in pods))
        if line != last_line:
            log(f"  {line}")
            last_line = line
        # 提交后的一瞬间，status 还是旧版本的（控制器还没处理新 spec）。
        # 和 kubectl rollout status 一样：observedGeneration 追上 generation 之后，status 才可信
        caught_up = (st.observed_generation or 0) >= dep.metadata.generation
        if caught_up and (st.ready_replicas or 0) >= want and (st.updated_replicas or 0) >= want \
                and (st.replicas or 0) == want:
            return "READY", f"{want}/{want} ready in {time.time() - start:.0f}s"

        insufficient = None
        for p in pods:
            for c in p.status.conditions or []:
                if c.type == "PodScheduled" and c.status == "False" and "Insufficient nvidia.com/gpu" in (c.message or ""):
                    insufficient = (p.metadata.name, c.message)
            for cs in p.status.container_statuses or []:
                seen = history.setdefault(p.metadata.name, [])
                if cs.restart_count > len(seen):
                    seen.append(_explain_crash(kube, p.metadata.name, cs))
                waiting = cs.state.waiting.reason if cs.state.waiting else ""
                if waiting == "CrashLoopBackOff":
                    return "CRASHLOOP", f"{p.metadata.name}\n" + "\n".join(
                        f"      第 {i} 次失败: {h}" for i, h in enumerate(seen, 1))
                if waiting in ("ErrImagePull", "ImagePullBackOff", "ErrImageNeverPull"):
                    return "IMAGE_PULL", f"{p.metadata.name}: {waiting} {cs.state.waiting.message or ''}"
        if insufficient and policy != "wait":
            pending_since = pending_since or time.time()
            if time.time() - pending_since >= GPU_TAKEN_GRACE:
                hint = (" | 这是滚动更新多出来的新 Pod：maxSurge>0 需要多一张 GPU，GPU 紧张时用 --max-surge 0"
                        if is_update else " | planner 检查之后、部署之前卡被占了（TOCTOU）")
                return "GPU_TAKEN", f"{insufficient[0]} Pending: {insufficient[1]}{hint}"
        else:
            pending_since = None
        time.sleep(PROBE_PERIOD)
    return "TIMEOUT", f"not ready after {timeout:.0f}s"


def _explain_crash(kube: Kube, pod: str, cs) -> str:
    """同一次失败可能有多个信号（程序自己退出、probe 杀掉），按退出码区分，再附上崩溃前最后一行日志。"""
    term = cs.last_state.terminated
    code = term.exit_code if term else None
    if code in (137, 143):
        who = "被 K8s 杀掉" + ("（OOMKilled，超过内存 limit）" if term.reason == "OOMKilled" else "")
        # 只看真正动手杀容器的 Killing 事件；readiness 失败只是不接流量，不会杀容器
        ev = kube.last_event(pod, "will be restarted")
        who += f"：{ev}" if ev else ""
    else:
        who = f"程序自己退出（exit={code}）"
    tail = kube.previous_log_tail(pod)
    return who + (f" | 崩溃前日志: {tail}" if tail else "")


def _pod_brief(p) -> str:
    phase = p.status.phase
    cs = (p.status.container_statuses or [None])[0]
    if cs:
        if cs.state.waiting:
            phase = cs.state.waiting.reason
        elif cs.state.running:
            phase = "Ready" if cs.ready else "Running(loading)"
        if cs.restart_count:
            phase += f",restarts={cs.restart_count}"
    return f"{p.metadata.name.split('-')[-1]}:{phase}@{(p.spec.node_name or '-').replace('ml-serve-', '')}"


def try_inference(name: str, pod: str, port: int) -> str:
    """在 Pod 里发一个推理请求，验证服务真的能用。"""
    out = subprocess.run(
        ["kubectl", "-n", NAMESPACE, "exec", pod, "--", "wget", "-qO-", "--header", "Content-Type: application/json",
         "--post-data", json.dumps({"prompt": "hello"}), f"http://127.0.0.1:{port}/v1/completions"],
        capture_output=True, text=True, timeout=20)
    return out.stdout.strip() or out.stderr.strip()


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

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
        from compat.smoke import JobRunner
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
        _occupy_all(kube, pl["gpu_product"], pl["capacity"]["free"])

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


def _occupy_all(kube: Kube, gpu: str, n: int) -> None:
    if n <= 0:
        return
    try:
        kube.core.create_namespace({"metadata": {"name": "training"}})
    except ApiException as e:
        if e.status != 409:
            raise
    pod = {"metadata": {"name": "race-blocker", "labels": {"app": "race-blocker"}},
           "spec": {"terminationGracePeriodSeconds": 0, "nodeSelector": {"nvidia.com/gpu.product": gpu},
                    "tolerations": [{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}],
                    "containers": [{"name": "c", "image": "registry.k8s.io/pause:3.10",
                                    "resources": {"limits": {"nvidia.com/gpu": str(n)}}}]}}
    kube.core.create_namespaced_pod("training", pod)
    for _ in range(30):
        if kube.core.read_namespaced_pod("race-blocker", "training").spec.node_name:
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
              f"gpu={d.spec.template.spec.node_selector.get('nvidia.com/gpu.product')} image={c.image}")
        for p in kube.pods(d.metadata.name):
            print(f"    {_pod_brief(p)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("deploy")
    d.add_argument("model")
    d.add_argument("--no-startup-probe", action="store_true")
    d.add_argument("--max-surge", type=int, default=0)
    d.add_argument("--fail-mode", default="", choices=["", "crash"])
    d.add_argument("--race", action="store_true", help="方案出来后，模拟卡被别人抢走")
    d.add_argument("--no-smoke", action="store_true")
    d.add_argument("--registry", default="http://127.0.0.1:8700")
    d.add_argument("--capacity", default="http://127.0.0.1:8701")
    x = sub.add_parser("delete")
    x.add_argument("model")
    sub.add_parser("status")
    args = ap.parse_args()

    if args.cmd == "status":
        status()
        return 0
    if args.cmd == "delete":
        Kube().delete(k8s_name(args.model))
        print(f"deleted {args.model}")
        return 0
    try:
        res = deploy(args.model, RegistryClient(args.registry), RegistryClient(args.capacity),
                     startup_probe=not args.no_startup_probe, max_surge=args.max_surge,
                     fail_mode=args.fail_mode, race=args.race, smoke=not args.no_smoke)
    except RegistryError as e:
        print(f"ERROR: {e}  （先启动 make registry 和 make capacity）", file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res["result"] == "DEPLOYED" else 2


if __name__ == "__main__":
    sys.exit(main())
