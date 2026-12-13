"""部署后的监控和诊断：等到 Ready，或者识别出失败的原因。"""
from __future__ import annotations

import json
import subprocess
import time

from servelab.config import NODE_PREFIX, SERVING_NS as NAMESPACE
from servelab.deploy.k8s import Kube
from servelab.deploy.manifests import PROBE_PERIOD
from servelab.log import log

GPU_TAKEN_GRACE = 6       # Pending(Insufficient) 持续这么久才判定为"卡被抢"


def watch(kube: Kube, name: str, want: int, timeout: float, policy: str, is_update: bool) -> tuple[str, str]:
    """返回 (结果, 说明)。结果 ∈ READY / GPU_TAKEN / CRASHLOOP / IMAGE_PULL / TIMEOUT"""
    start, last_line, pending_since = time.time(), "", None
    history: dict[str, list[str]] = {}   # 每次重启时记下退出码和日志：根因常常在第一次失败里
    while time.time() - start < timeout:
        dep = kube.apps.read_namespaced_deployment_status(name, NAMESPACE)
        st = dep.status
        pods = kube.pods(name)
        line = (f"replicas={st.replicas or 0} updated={st.updated_replicas or 0} ready={st.ready_replicas or 0}"
                f"/{want} | " + ", ".join(pod_brief(p) for p in pods))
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
                    seen.append(explain_crash(kube, p.metadata.name, cs))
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


def explain_crash(kube: Kube, pod: str, cs) -> str:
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


def pod_brief(p) -> str:
    phase = p.status.phase
    cs = (p.status.container_statuses or [None])[0]
    if cs:
        if cs.state.waiting:
            phase = cs.state.waiting.reason
        elif cs.state.running:
            phase = "Ready" if cs.ready else "Running(loading)"
        if cs.restart_count:
            phase += f",restarts={cs.restart_count}"
    return f"{p.metadata.name.split('-')[-1]}:{phase}@{(p.spec.node_name or '-').replace(NODE_PREFIX, '')}"


def try_inference(name: str, pod: str, port: int) -> str:
    """在 Pod 里发一个推理请求，验证服务真的能用。"""
    out = subprocess.run(
        ["kubectl", "-n", NAMESPACE, "exec", pod, "--", "wget", "-qO-", "--header", "Content-Type: application/json",
         "--post-data", json.dumps({"prompt": "hello"}), f"http://127.0.0.1:{port}/v1/completions"],
        capture_output=True, text=True, timeout=20)
    return out.stdout.strip() or out.stderr.strip()
