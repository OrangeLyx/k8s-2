"""GPU 容量计算：从 K8s 读真实状态，按调度器的算法算"每种卡还剩多少"。

调度器怎么算"已用"（Part 1 实验 2 的结论）：
  已用 = 已经绑定到这台节点（spec.nodeName 有值）、还没结束的 Pod 的 GPU requests 之和
  不看实际利用率；Pending 且没绑定节点的 Pod 不占卡，但它们是"排队"的需求。

这里每次请求都 list 一次（简单）。生产环境一般用 informer（list + watch）
在内存里维护一份实时视图，避免反复打 API server。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from servelab.config import GPU_PRODUCT_LABEL as PRODUCT, GPU_RESOURCE as GPU


@dataclass
class PodUse:
    namespace: str
    name: str
    gpus: int
    phase: str
    priority: int = 0
    app: str = ""

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class NodeCap:
    name: str
    total: int
    labels: dict = field(default_factory=dict)
    pods: list[PodUse] = field(default_factory=list)
    ready: bool = True          # NotReady 或被 cordon 的节点：卡还在，但不能用

    @property
    def used(self) -> int:
        return sum(p.gpus for p in self.pods)

    @property
    def free(self) -> int:
        return max(self.total - self.used, 0) if self.ready else 0


def gpu_request(pod) -> int:
    n = 0
    for c in pod.spec.containers:
        res = c.resources
        req = (res.requests or {}).get(GPU) or (res.limits or {}).get(GPU) if res else None
        n += int(req or 0)
    return n


def fit(nodes: list[NodeCap], per_replica: int) -> tuple[int, dict[str, int]]:
    """一个副本不能跨节点，所以按每台节点的空闲卡分别算能放几个副本。"""
    placement = {n.name: n.free // per_replica for n in nodes if per_replica > 0 and n.free >= per_replica}
    return sum(placement.values()), placement


def _usable(node) -> bool:
    """节点 Ready 且没有被 cordon（unschedulable）才算可用。"""
    for c in getattr(node.status, "conditions", None) or []:
        if c.type == "Ready" and c.status != "True":
            return False
    spec = getattr(node, "spec", None)
    return not (spec and getattr(spec, "unschedulable", False))


def snapshot(core, exclude: str | None = None) -> dict[str, dict]:
    """{gpu_product: {"nodes": [NodeCap], "pending": [PodUse]}}

    exclude="namespace/app"：不把这个应用自己的 Pod 算进去。
    更新一个已部署的模型时用：它的旧 Pod 会被替换掉，不该算作"别人占着的卡"。
    """
    by_node: dict[str, NodeCap] = {}
    product_of: dict[str, str] = {}
    for node in core.list_node(label_selector=PRODUCT).items:
        total = int((node.status.allocatable or {}).get(GPU, 0))
        ready = _usable(node)
        by_node[node.metadata.name] = NodeCap(node.metadata.name, total, dict(node.metadata.labels), ready=ready)
        product_of[node.metadata.name] = node.metadata.labels[PRODUCT]

    out = {p: {"nodes": [], "pending": []} for p in sorted(set(product_of.values()))}
    for name, cap in by_node.items():
        out[product_of[name]]["nodes"].append(cap)

    pods = core.list_pod_for_all_namespaces(field_selector="status.phase!=Succeeded,status.phase!=Failed").items
    for pod in pods:
        gpus = gpu_request(pod)
        if not gpus:
            continue
        if exclude and f"{pod.metadata.namespace}/{(getattr(pod.metadata, 'labels', None) or {}).get('app', '')}" == exclude:
            continue
        app = (getattr(pod.metadata, "labels", None) or {}).get("app", "")
        use = PodUse(pod.metadata.namespace, pod.metadata.name, gpus, pod.status.phase, pod.spec.priority or 0, app)
        if pod.spec.node_name in by_node:
            by_node[pod.spec.node_name].pods.append(use)
        elif not pod.spec.node_name:
            want = (pod.spec.node_selector or {}).get(PRODUCT)
            if want in out:
                out[want]["pending"].append(use)
    return out


def summarize(product: str, entry: dict, per_replica: int | None = None) -> dict:
    nodes: list[NodeCap] = entry["nodes"]
    d = {
        "gpu_product": product,
        "total": sum(n.total for n in nodes if n.ready),
        "not_ready_nodes": [n.name for n in nodes if not n.ready],
        "used": sum(n.used for n in nodes),
        "free": sum(n.free for n in nodes),
        "largest_free_on_one_node": max((n.free for n in nodes), default=0),
        "pending_pods": len(entry["pending"]),
        "pending_gpus": sum(p.gpus for p in entry["pending"]),
    }
    if per_replica is not None:
        d["nodes"] = [{"name": n.name, "ready": n.ready, "total": n.total, "used": n.used, "free": n.free,
                       "pods": [p.as_dict() for p in n.pods],
                       "labels": {k: v for k, v in n.labels.items() if k.startswith(("nvidia.com/", "lab/"))}}
                      for n in nodes]
        d["pending"] = [p.as_dict() for p in entry["pending"]]
        replicas, placement = fit(nodes, per_replica)
        d["fit"] = {"gpus_per_replica": per_replica, "replicas": replicas, "placement": placement}
    return d


def render(core, detail: bool = False) -> str:
    """终端表格：每种卡的总数 / 已用 / 空闲 / 排队。"""
    snap = snapshot(core)
    lines = [f"{datetime.now():%H:%M:%S}  {'GPU':<24}{'总数':>4}{'已用':>6}{'空闲':>6}{'单节点最大空闲':>14}{'排队Pod':>9}"]
    for product, entry in snap.items():
        s = summarize(product, entry)
        bad = f"   ⚠ NotReady: {', '.join(s['not_ready_nodes'])}" if s["not_ready_nodes"] else ""
        lines.append(f"          {product:<24}{s['total']:>5}{s['used']:>7}{s['free']:>7}"
                     f"{s['largest_free_on_one_node']:>16}{s['pending_pods']:>10}{bad}")
        if detail:
            for n in entry["nodes"]:
                for p in n.pods:
                    lines.append(f"              {n.name}: {p.namespace}/{p.name} 占 {p.gpus} 张 ({p.phase})")
            for p in entry["pending"]:
                lines.append(f"              排队: {p.namespace}/{p.name} 要 {p.gpus} 张")
    return "\n".join(lines)
