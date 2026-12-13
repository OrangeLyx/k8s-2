"""① Resolver：模型名 → 候选镜像 → 在目标节点上去哪拿镜像（缓存 / 镜像仓库 / 重新下载）。

只回答"镜像在哪、要不要下载"，不判断兼容性（那是 compat/static.py）。
"""
from __future__ import annotations

from packaging.version import Version

from servelab import kube
from servelab.config import GPU_PRODUCT_LABEL
from servelab.httpclient import RegistryClient

ACTION = {"node_cache": "USE_CACHE", "regional_mirror": "PULL_MIRROR", "origin": "PULL_ORIGIN"}


def gpu_nodes(gpu_product: str) -> list[str]:
    """人在 placement 里指定了卡型，这里找出这种卡在哪些节点上。"""
    nodes = kube.core().list_node(label_selector=f"{GPU_PRODUCT_LABEL}={gpu_product}")
    return sorted(n.metadata.name for n in nodes.items)


def resolve(reg: RegistryClient, model_name: str, nodes: list[str] | None = None) -> dict:
    model = reg.get(f"/models/{model_name}")
    req, placement = model["requirements"], model["placement"]
    if nodes is None:
        nodes = gpu_nodes(placement["gpu_product"])

    candidates = []
    for summary in reg.get("/images", framework=req["framework"])["images"]:
        if Version(summary["framework_version"]) < Version(req["min_framework_version"]):
            candidates.append({"ref": summary["ref"], "skipped":
                               f"framework {summary['framework_version']} < {req['min_framework_version']}"})
            continue
        per_node = {}
        for node in nodes:
            detail = reg.get(f"/images/{summary['digest']}", node=node)
            best = detail["locations"][0]  # API 已按拉取时间从快到慢排好
            per_node[node] = {"action": ACTION[best["type"]], "pull_seconds": best["pull_seconds"],
                              "source": best.get("url") or best.get("node")}
        candidates.append({"ref": summary["ref"], "digest": summary["digest"],
                           "platforms": summary["platforms"], "cuda": summary["cuda"],
                           "size_gb": summary["size_gb"], "per_node": per_node,
                           "warnings": detail.get("warnings", []) if nodes else []})
    return {"model": model["name"], "placement": placement, "nodes": nodes, "candidates": candidates}


def print_report(res: dict, attempts: int) -> None:
    p = res["placement"]
    print(f"模型: {res['model']}")
    print(f"placement（人定）: {p['gpu_product']} × {p['gpus_per_replica']} 卡 × {p['replicas']} 副本，"
          f"不足时 {p['on_insufficient']}")
    print(f"这种卡所在节点: {', '.join(res['nodes']) or '<无>'}")
    print()
    print(f"{'候选镜像':<52} {'平台':<24} {'节点':<18} {'动作':<12} 预计拉取")
    for c in res["candidates"]:
        if "skipped" in c:
            print(f"{c['ref']:<52} {'-':<24} {'-':<18} {'SKIP':<12} {c['skipped']}")
            continue
        for node, loc in c["per_node"].items() or [("-", None)]:
            if loc is None:
                print(f"{c['ref']:<52} {','.join(c['platforms']):<24} {'-':<18}")
                continue
            print(f"{c['ref']:<52} {','.join(c['platforms']):<24} {node:<18} {loc['action']:<12} {loc['pull_seconds']}s")
        for w in c.get("warnings", []):
            print(f"    warning: {w}")
    print()
    print(f"总请求次数: {attempts}（包括重试）")
    print("注意：这里只回答镜像在哪，不判断能不能跑。比如 amd64 镜像在 arm64 节点上，兼容检查见 compat。")
