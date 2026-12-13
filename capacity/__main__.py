"""实时查看 GPU 容量：python -m capacity [--watch] [--detail]"""
import argparse
import os
import time
from datetime import datetime

from kubernetes import client, config

from capacity.core import snapshot, summarize


def render(core, detail: bool) -> str:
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch", action="store_true", help="每 2 秒刷新")
    ap.add_argument("--detail", action="store_true", help="列出占卡和排队的 Pod")
    args = ap.parse_args()
    config.load_kube_config(context=os.getenv("KUBE_CONTEXT", "kind-ml-serve"))
    core = client.CoreV1Api()
    while True:
        out = render(core, args.detail)
        if not args.watch:
            print(out)
            return
        print("\033[2J\033[H" + out + "\n\nCtrl-C 退出", flush=True)
        time.sleep(2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
