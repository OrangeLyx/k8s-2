"""① Resolver：模型名 → 候选镜像 → 在目标节点上去哪拿镜像（缓存 / 镜像仓库 / 重新下载）。

只回答"镜像在哪、要不要下载"，不判断兼容性（那是 Phase 2 的 compat/static.py）。

用法：
  python resolver.py llama-3-8b-instruct
  python resolver.py llama-3-8b-instruct --fail-rate 0.5     # 注入故障，看重试
"""
from __future__ import annotations

import argparse
import logging
import random
import sys
import time

import httpx
from kubernetes import client as k8s, config as k8s_config
from packaging.version import Version

log = logging.getLogger("resolver")

ACTION = {"node_cache": "USE_CACHE", "regional_mirror": "PULL_MIRROR", "origin": "PULL_ORIGIN"}


class RegistryError(Exception):
    pass


class RegistryClient:
    """带重试的 registry 客户端。

    重试规则：5xx、超时、连接失败 → 重试（指数退避 + 随机抖动）；4xx → 不重试，直接报错。
    为什么 4xx 不重试：请求本身错了（比如模型不存在），重试多少次结果都一样。
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8700", retries: int = 4,
                 backoff: float = 0.2, timeout: float = 3.0, fail_rate: float = 0.0,
                 http: httpx.Client | None = None):
        self.http = http or httpx.Client(base_url=base_url, timeout=timeout)
        self.retries, self.backoff, self.fail_rate = retries, backoff, fail_rate
        self.attempts = 0  # 统计总请求次数，方便观察重试

    def get(self, path: str, **params) -> dict:
        if self.fail_rate:
            params["fail_rate"] = self.fail_rate
        for attempt in range(self.retries + 1):
            self.attempts += 1
            try:
                r = self.http.get(path, params=params)
                if r.status_code < 500:
                    if r.status_code >= 400:
                        raise RegistryError(f"GET {path} -> {r.status_code}: {r.json().get('detail')}")
                    return r.json()
                reason = f"HTTP {r.status_code}"
            except httpx.TransportError as e:
                reason = e.__class__.__name__
            if attempt == self.retries:
                raise RegistryError(f"GET {path} failed after {attempt + 1} attempts ({reason})")
            delay = self.backoff * 2 ** attempt * (0.5 + random.random())
            log.warning("GET %s: %s, retry %d/%d in %.2fs", path, reason, attempt + 1, self.retries, delay)
            time.sleep(delay)
        raise AssertionError("unreachable")


def gpu_nodes(gpu_product: str, context: str = "kind-ml-serve") -> list[str]:
    """人在 placement 里指定了卡型，这里找出这种卡在哪些节点上。"""
    k8s_config.load_kube_config(context=context)
    nodes = k8s.CoreV1Api().list_node(label_selector=f"nvidia.com/gpu.product={gpu_product}")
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
    print("注意：这里只回答镜像在哪，不判断能不能跑。比如 amd64 镜像在 arm64 节点上，兼容检查留给 Phase 2。")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--url", default="http://127.0.0.1:8700")
    ap.add_argument("--fail-rate", type=float, default=0.0)
    ap.add_argument("--retries", type=int, default=4)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="  [%(levelname)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    reg = RegistryClient(args.url, retries=args.retries, fail_rate=args.fail_rate)
    try:
        res = resolve(reg, args.model)
    except RegistryError as e:
        print(f"ERROR: {e}  （总请求次数 {reg.attempts}）", file=sys.stderr)
        return 1
    print_report(res, reg.attempts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
