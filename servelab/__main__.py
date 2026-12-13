"""唯一的命令行入口：python -m servelab <命令>

需要 registry / capacity API 的命令会自动在后台启动它们，用完关掉（已经在运行就直接用）。

  集群和数据（不需要 API）
    compat [模型]              静态兼容检查：不给模型就打印 镜像 × 卡型 矩阵
    smoke all|run|show|clear   冒烟测试 Job + 兼容矩阵缓存
    capacity [--watch]         实时 GPU 容量

  流水线（自动启动 API）
    resolve <模型>             镜像在哪、要不要下载
    plan <模型>                完整检查，输出部署方案（不部署）
    deploy <模型>              按方案部署，失败回滚
    drill <名字>               故障演练：registry | image-pull | node-down

  其他
    status | delete <模型>     查看 / 删除部署
    serve registry|capacity    前台运行某个 API
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time

from servelab import services
from servelab.httpclient import RegistryError


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m servelab", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="<命令>")

    p = sub.add_parser("compat", help="静态兼容检查")
    p.add_argument("model", nargs="?")

    p = sub.add_parser("smoke", help="冒烟测试 + 兼容矩阵")
    p.add_argument("action", choices=["all", "run", "show", "clear"])
    p.add_argument("image", nargs="?", help="run 用：镜像，比如 vllm:0.10.1-cu129")
    p.add_argument("gpu", nargs="?", help="run 用：卡型，比如 A100")
    p.add_argument("--force", action="store_true", help="静态 FAIL 也跑，看真实报错")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--flake", type=float, default=0.0, help="注入基础设施故障的概率")

    p = sub.add_parser("capacity", help="实时 GPU 容量")
    p.add_argument("--watch", action="store_true", help="每 2 秒刷新")
    p.add_argument("--detail", action="store_true", help="列出占卡和排队的 Pod")

    p = sub.add_parser("resolve", help="镜像在哪、要不要下载")
    p.add_argument("model")
    p.add_argument("--fail-rate", type=float, default=0.0, help="registry 返回 503 的概率")

    p = sub.add_parser("plan", help="输出部署方案")
    p.add_argument("model")
    p.add_argument("--no-smoke", action="store_true", help="只用缓存和静态检查")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("deploy", help="部署")
    p.add_argument("model")
    p.add_argument("--no-startup-probe", action="store_true")
    p.add_argument("--max-surge", type=int, default=0)
    p.add_argument("--fail-mode", default="", choices=["", "crash"])
    p.add_argument("--race", action="store_true", help="方案出来后，模拟卡被别人抢走")
    p.add_argument("--no-smoke", action="store_true")
    p.add_argument("--no-distribute", action="store_true", help="不帮忙分发镜像，让节点自己拉")
    p.add_argument("--fail-rate", type=float, default=0.0, help="registry 返回 503 的概率")

    p = sub.add_parser("drill", help="故障演练")
    p.add_argument("name", choices=["registry", "image-pull", "node-down"])

    sub.add_parser("status", help="查看部署")
    p = sub.add_parser("delete", help="删除部署")
    p.add_argument("model")

    p = sub.add_parser("serve", help="前台运行 API")
    p.add_argument("app", choices=["registry", "capacity"])
    return ap


def main() -> int:
    args = _parser().parse_args()
    logging.basicConfig(level=logging.WARNING, format="           [retry] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    # ---- 不需要 API 的命令 ----
    if args.cmd == "compat":
        from servelab.compat.static import print_matrix, print_model
        if args.model:
            return print_model(args.model)
        print_matrix()
        return 0

    if args.cmd == "smoke":
        from servelab.compat import smoke
        from servelab.compat.matrix import Matrix
        if args.action == "show":
            smoke.print_show(Matrix())
        elif args.action == "clear":
            Matrix().clear()
            print("cache cleared")
        elif args.action == "run":
            if not (args.image and args.gpu):
                raise SystemExit("用法：smoke run <镜像> <卡型>")
            smoke.run_one(args.image, args.gpu, args.force, not args.no_cache, args.flake)
        else:
            smoke.run_all(not args.no_cache, args.flake)
        return 0

    if args.cmd == "capacity":
        from servelab import kube
        from servelab.capacity import render
        try:
            while True:
                out = render(kube.core(), args.detail)
                if not args.watch:
                    print(out)
                    return 0
                print("\033[2J\033[H" + out + "\n\nCtrl-C 退出", flush=True)
                time.sleep(2)
        except KeyboardInterrupt:
            return 0

    if args.cmd == "status":
        from servelab import kube
        from servelab.capacity import render
        from servelab.deploy.deployer import status
        status()
        print()
        print(render(kube.core()))
        return 0

    if args.cmd == "delete":
        from servelab.deploy.k8s import Kube
        from servelab.deploy.manifests import k8s_name
        Kube().delete(k8s_name(args.model))
        print(f"deleted {args.model}")
        return 0

    if args.cmd == "serve":
        import uvicorn
        app, port = services.APPS[args.app]
        uvicorn.run(app, port=port)
        return 0

    # ---- 需要 API 的命令：自动启动 ----
    with services.running():
        reg, cap = services.clients(fail_rate=getattr(args, "fail_rate", 0.0))
        try:
            if args.cmd == "resolve":
                from servelab.resolver import print_report, resolve
                print_report(resolve(reg, args.model), reg.attempts)
                return 0

            if args.cmd == "plan":
                from servelab.compat.matrix import Matrix
                from servelab.planner import plan, print_plan
                runner = None
                if not args.no_smoke:
                    from servelab.compat.smoke import JobRunner
                    runner = JobRunner(log=lambda m: print(m, file=sys.stderr))
                pl = plan(args.model, reg, cap, Matrix(), runner)
                if args.json:
                    print(json.dumps(pl, indent=2, ensure_ascii=False))
                else:
                    print_plan(pl)
                return 0

            if args.cmd == "deploy":
                from servelab.deploy.deployer import deploy
                res = deploy(args.model, reg, cap, startup_probe=not args.no_startup_probe,
                             max_surge=args.max_surge, fail_mode=args.fail_mode, race=args.race,
                             smoke=not args.no_smoke, distribute=not args.no_distribute)
            else:
                from servelab.drills import DRILLS
                res = DRILLS[args.name]()
        except RegistryError as e:
            print(f"ERROR: {e}  （总请求次数 {reg.attempts}）", file=sys.stderr)
            return 1
    print(json.dumps(res, ensure_ascii=False))
    if args.cmd == "drill":
        return 0    # 演练的"预期结果"可能就是回滚，跑完就算成功
    return 0 if res.get("result") == "DEPLOYED" else 2


if __name__ == "__main__":
    sys.exit(main())
