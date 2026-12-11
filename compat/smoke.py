"""Phase 3：冒烟测试 Job + 兼容性矩阵缓存。

  ensure(image, node_labels)  一个 (镜像, 卡型) 组合能不能跑：
      静态 FAIL → 直接返回（不浪费 GPU）
      缓存命中  → 直接返回
      否则      → 提交 K8s Job 真跑一次，确定性结果写入缓存

用法：
  python -m compat.smoke all            # 对所有静态检查没 FAIL 的组合跑冒烟测试（并行提交）
  python -m compat.smoke all --flake 0.5  # 注入基础设施故障，观察重试
  python -m compat.smoke show           # 静态结论 vs 冒烟测试结论 对比
  python -m compat.smoke run vllm:0.10.1-cu129 A100 [--force] [--no-cache]
  python -m compat.smoke clear          # 清空缓存
"""
from __future__ import annotations

import argparse
import json
import random
import string
import time
from dataclasses import dataclass
from pathlib import Path

from compat.matrix import Matrix
from compat.static import FAIL, PASS, SHORT, WARN, Result, check_image_node, load_images, load_nodes

NAMESPACE = "compat"
RUNNER_IMAGE = "python:3.12-alpine"
CONFIGMAP = "smoke-runtime"
DEADLINE_S = 180
RUNTIME_SRC = Path(__file__).with_name("fake_runtime.py")
UNKNOWN = "UNKNOWN"


@dataclass
class Verdict:
    status: str                 # PASS / FAIL / UNKNOWN（超时等，没有结论）
    source: str                 # static / cache / smoke / skipped
    reason: str
    static: Result | None = None
    job: str | None = None
    duration_s: float | None = None


def short_ref(image: dict) -> str:
    return f"{image['repository'].split('/')[-1]}:{image['tag']}"


def key_of(image: dict, node_labels: dict) -> tuple[str, str, int]:
    return image["digest"], node_labels["nvidia.com/gpu.product"], int(node_labels["nvidia.com/cuda.driver.major"])


# ---------------------------------------------------------------------------
# Job 定义
# ---------------------------------------------------------------------------

def job_name(image: dict, gpu: str) -> str:
    base = f"smoke-{short_ref(image)}-{SHORT.get(gpu, 'gpu')}".lower()
    base = "".join(c if c.isalnum() else "-" for c in base)[:50]
    return f"{base}-{''.join(random.choices(string.ascii_lowercase + string.digits, k=4))}"


def job_manifest(name: str, image: dict, node_labels: dict, flake_rate: float = 0.0) -> dict:
    gpu = node_labels["nvidia.com/gpu.product"]
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": NAMESPACE,
                     "labels": {"app": "smoke", "lab/gpu": SHORT.get(gpu, "gpu").lower()}},
        "spec": {
            # 基础设施抖动（退出码 1）最多重试 2 次；不兼容（退出码 2）由 podFailurePolicy 直接结束
            "backoffLimit": 2,
            # 排队 + 拉镜像 + 运行，总共超过这个时间就放弃（GPU 被占满时会一直 Pending）
            "activeDeadlineSeconds": DEADLINE_S,
            "ttlSecondsAfterFinished": 3600,
            "podFailurePolicy": {"rules": [
                {"action": "FailJob",
                 "onExitCodes": {"containerName": "smoke", "operator": "In", "values": [2]}},
                {"action": "Ignore", "onPodConditions": [{"type": "DisruptionTarget"}]},
            ]},
            "template": {
                "metadata": {"labels": {"app": "smoke"}},
                "spec": {
                    "restartPolicy": "Never",  # podFailurePolicy 要求 Never
                    "nodeSelector": {"nvidia.com/gpu.product": gpu},
                    "tolerations": [{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}],
                    "containers": [{
                        "name": "smoke",
                        "image": RUNNER_IMAGE,
                        "imagePullPolicy": "IfNotPresent",
                        "command": ["python", "/smoke/fake_runtime.py"],
                        "env": [
                            {"name": "IMAGE_META", "value": json.dumps(image)},
                            {"name": "NODE_LABELS", "value": json.dumps(node_labels)},
                            {"name": "FLAKE_RATE", "value": str(flake_rate)},
                            {"name": "NODE_NAME", "valueFrom": {"fieldRef": {"fieldPath": "spec.nodeName"}}},
                        ],
                        # 冒烟测试也要占一张 GPU：卡被占满时它也只能排队
                        "resources": {"limits": {"nvidia.com/gpu": "1", "cpu": "200m", "memory": "64Mi"},
                                      "requests": {"nvidia.com/gpu": "1", "cpu": "50m", "memory": "32Mi"}},
                        "volumeMounts": [{"name": "runtime", "mountPath": "/smoke"}],
                        "terminationMessagePolicy": "FallbackToLogsOnError",
                    }],
                    "volumes": [{"name": "runtime", "configMap": {"name": CONFIGMAP}}],
                },
            },
        },
    }


# ---------------------------------------------------------------------------
# 和 K8s 交互
# ---------------------------------------------------------------------------

class JobRunner:
    def __init__(self, context: str = "kind-ml-serve", flake_rate: float = 0.0, log=print):
        from kubernetes import client, config
        config.load_kube_config(context=context)
        self.core, self.batch = client.CoreV1Api(), client.BatchV1Api()
        self.flake_rate, self.log = flake_rate, log
        self._prepared = False

    def _prepare(self) -> None:
        """建 namespace 和装着 fake_runtime.py 的 ConfigMap（幂等）。"""
        from kubernetes.client.rest import ApiException
        if self._prepared:
            return
        try:
            self.core.create_namespace({"metadata": {"name": NAMESPACE}})
        except ApiException as e:
            if e.status != 409:
                raise
        cm = {"metadata": {"name": CONFIGMAP}, "data": {"fake_runtime.py": RUNTIME_SRC.read_text()}}
        try:
            self.core.create_namespaced_config_map(NAMESPACE, cm)
        except ApiException as e:
            if e.status != 409:
                raise
            self.core.replace_namespaced_config_map(CONFIGMAP, NAMESPACE, cm)
        self._prepared = True

    def submit(self, image: dict, node_labels: dict) -> str:
        self._prepare()
        name = job_name(image, node_labels["nvidia.com/gpu.product"])
        # 模拟"真实运行"：用 images.json 里的完整记录（含 _truth），而不是调用方给的（API 已去掉 _truth）
        real = next((i for i in load_images() if i["digest"] == image["digest"]), image)
        self.batch.create_namespaced_job(NAMESPACE, job_manifest(name, real, node_labels, self.flake_rate))
        self.log(f"  submit job {name}")
        return name

    def wait(self, name: str) -> tuple[str, str, float]:
        """等 Job 结束。返回 (outcome, message, 秒数)，outcome ∈ pass / incompatible / infra / timeout。"""
        start = time.time()
        while time.time() - start < DEADLINE_S + 30:
            job = self.batch.read_namespaced_job_status(name, NAMESPACE)
            conds = {c.type: c for c in (job.status.conditions or []) if c.status == "True"}
            done = conds.get("Complete") or conds.get("Failed")
            # 用 Job 自己记录的时间（创建 → 结束），包括排队等 GPU 的时间
            secs = ((done.last_transition_time - job.metadata.creation_timestamp).total_seconds()
                    if done else time.time() - start)
            if "Complete" in conds:
                return "pass", self._message(name), secs
            if "Failed" in conds:
                reason = conds["Failed"].reason
                outcome = {"PodFailurePolicy": "incompatible", "DeadlineExceeded": "timeout"}.get(reason, "infra")
                msg = self._message(name) or self._pending_reason(name) or reason
                if outcome == "infra":
                    msg = f"{reason} after {job.status.failed} failed pods: {msg}"
                return outcome, msg, secs
            time.sleep(2)
        return "timeout", "gave up waiting", time.time() - start

    def _pods(self, name: str):
        return sorted(self.core.list_namespaced_pod(NAMESPACE, label_selector=f"job-name={name}").items,
                      key=lambda p: p.metadata.creation_timestamp)

    def _message(self, name: str) -> str:
        for pod in reversed(self._pods(name)):
            for cs in pod.status.container_statuses or []:
                term = cs.state.terminated
                if term and term.message:
                    try:
                        return json.loads(term.message).get("message", term.message)
                    except ValueError:
                        return term.message.strip().splitlines()[-1]
        return ""

    def _pending_reason(self, name: str) -> str:
        for pod in reversed(self._pods(name)):
            for c in pod.status.conditions or []:
                if c.type == "PodScheduled" and c.status == "False":
                    return f"never scheduled: {c.message}"
        return ""

    def retry_count(self, name: str) -> int:
        return max(len(self._pods(name)) - 1, 0)


# ---------------------------------------------------------------------------
# 核心流程
# ---------------------------------------------------------------------------

def _record(matrix: Matrix, image: dict, node_labels: dict, outcome: str, msg: str,
            secs: float, job: str) -> Verdict:
    if outcome == "pass":
        matrix.put(*key_of(image, node_labels), short_ref(image), PASS, msg, round(secs, 1), job)
        return Verdict(PASS, "smoke", msg, job=job, duration_s=secs)
    if outcome == "incompatible":
        matrix.put(*key_of(image, node_labels), short_ref(image), FAIL, msg, round(secs, 1), job)
        return Verdict(FAIL, "smoke", msg, job=job, duration_s=secs)
    # infra / timeout：没有结论，不写缓存
    return Verdict(UNKNOWN, "smoke", f"{outcome}: {msg} (not cached)", job=job, duration_s=secs)


def ensure(image: dict, node_labels: dict, matrix: Matrix, runner: JobRunner | None,
           force: bool = False, use_cache: bool = True, allow_smoke: bool = True) -> Verdict:
    static = check_image_node(image, node_labels)
    if static.status == FAIL and not force:
        return Verdict(FAIL, "static", static.reasons(FAIL), static)
    if use_cache and (hit := matrix.get(*key_of(image, node_labels))):
        return Verdict(hit["status"], "cache", f"{hit['reason']} (checked {hit['checked_at']})", static, hit["job"])
    if not allow_smoke or runner is None:
        return Verdict(UNKNOWN, "skipped", "no cached result and smoke test not run", static)
    name = runner.submit(image, node_labels)
    v = _record(matrix, image, node_labels, *runner.wait(name), name)
    v.static = static
    return v


def ensure_many(pairs: list[tuple[dict, dict]], matrix: Matrix, runner: JobRunner,
                use_cache: bool = True) -> list[Verdict]:
    """先把需要跑的 Job 全部提交，再一个个等。同一种卡的 Job 会争抢 GPU，后面的要排队。"""
    verdicts: list[Verdict | None] = []
    pending = []
    for image, labels in pairs:
        v = ensure(image, labels, matrix, None, use_cache=use_cache, allow_smoke=False)
        if v.source == "skipped":
            pending.append((len(verdicts), image, labels, runner.submit(image, labels), v.static))
            verdicts.append(None)
        else:
            verdicts.append(v)
    for i, image, labels, name, static in pending:
        v = _record(matrix, image, labels, *runner.wait(name), name)
        v.static = static
        retries = runner.retry_count(name)
        runner.log(f"  done   {name}: {v.status}" + (f" (retried {retries}x)" if retries else ""))
        verdicts[i] = v
    return verdicts  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------

def _find_image(ref: str) -> dict:
    for img in load_images():
        if short_ref(img) == ref or f"{img['repository']}:{img['tag']}" == ref:
            return img
    raise SystemExit(f"unknown image {ref}")


def _find_gpu(name: str) -> dict:
    nodes = load_nodes()
    for gpu, labels in nodes.items():
        if name in (gpu, SHORT.get(gpu)):
            return labels
    raise SystemExit(f"unknown gpu {name}, choose from {', '.join(SHORT.values())}")


def cmd_show(matrix: Matrix) -> None:
    nodes = load_nodes()
    print(f"{'image':<26}" + "".join(f"{SHORT[g]:<20}" for g in nodes))
    print(f"{'':<26}" + "".join(f"{'静态 → 实测':<17}" for _ in nodes))
    for img in load_images():
        cells = []
        for labels in nodes.values():
            s = check_image_node(img, labels).status
            hit = matrix.get(*key_of(img, labels))
            real = hit["status"] if hit else ("-" if s == FAIL else "?")
            mark = " ✗" if real == FAIL and s != FAIL else (" ✓" if s == WARN and real == PASS else "")
            cells.append(f"{s} → {real}{mark}")
        print(f"{short_ref(img):<26}" + "".join(f"{c:<20}" for c in cells))
    print("\n- = 静态 FAIL，不做冒烟测试   ? = 还没测   ✗ = 静态没看出来，实测失败   ✓ = 静态有风险，实测没问题")
    for r in matrix.all():
        print(f"  {r['status']:<4} {r['image_ref']:<26} @ {SHORT.get(r['gpu_product'])} (driver {r['driver_major']}): "
              f"{r['reason']}  [{r['duration_s']}s, {r['job']}]")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_all = sub.add_parser("all")
    p_all.add_argument("--flake", type=float, default=0.0)
    p_all.add_argument("--no-cache", action="store_true")
    p_run = sub.add_parser("run")
    p_run.add_argument("image")
    p_run.add_argument("gpu")
    p_run.add_argument("--force", action="store_true", help="静态 FAIL 也跑，看真实报错")
    p_run.add_argument("--no-cache", action="store_true")
    p_run.add_argument("--flake", type=float, default=0.0)
    sub.add_parser("show")
    sub.add_parser("clear")
    args = ap.parse_args()
    matrix = Matrix()

    if args.cmd == "show":
        cmd_show(matrix)
    elif args.cmd == "clear":
        matrix.clear()
        print("cache cleared")
    elif args.cmd == "run":
        img, labels = _find_image(args.image), _find_gpu(args.gpu)
        runner = JobRunner(flake_rate=args.flake)
        t = time.time()
        v = ensure(img, labels, matrix, runner, force=args.force, use_cache=not args.no_cache)
        print(f"{v.status}  (source={v.source}, {time.time() - t:.1f}s)  {v.reason}")
    elif args.cmd == "all":
        runner = JobRunner(flake_rate=args.flake)
        pairs = [(img, labels) for img in load_images() for labels in load_nodes().values()
                 if check_image_node(img, labels).status != FAIL]
        print(f"{len(pairs)} 个组合静态检查没有 FAIL，需要冒烟测试确认：")
        t = time.time()
        verdicts = ensure_many(pairs, matrix, runner, use_cache=not args.no_cache)
        print()
        for (img, labels), v in zip(pairs, verdicts):
            gpu = SHORT[labels["nvidia.com/gpu.product"]]
            print(f"  {short_ref(img):<26} @ {gpu:<6} static={v.static.status if v.static else '-':<5} "
                  f"→ {v.status:<7} [{v.source}] {v.reason}")
        print(f"\n总耗时 {time.time() - t:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
