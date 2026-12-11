"""③ Planner：把所有检查串起来，输出部署方案（Phase 5 的 Deployer 按方案执行）。

  1. 读模型和人定的 placement（卡型、每副本卡数、副本数、不足时的策略）   ← registry API
  2. 容量检查：这种卡现在能放几个副本                                       ← capacity API（实时）
     不够且策略是 reject → 直接返回，不浪费 GPU 做冒烟测试
  3. 找候选镜像 + 在目标节点上去哪拿                                        ← resolver
  4. 静态检查过滤 → 按（静态结论, 拉取时间）排序 → 依次冒烟测试/查缓存，第一个通过的胜出
  5. 输出方案 + decision log

不自动换卡：卡型由人决定，卡不够或者没有兼容镜像都如实报告。

用法：
  python planner.py llama-3-8b-instruct
  python planner.py llama-3-8b-instruct --json
  python planner.py mistral-7b-instruct --no-smoke     # 只用缓存和静态检查
"""
from __future__ import annotations

import argparse
import json
import sys

from compat.matrix import Matrix
from compat.smoke import UNKNOWN, ensure
from compat.static import _RANK, FAIL, PASS, check
from resolver import RegistryClient, RegistryError, resolve

MODEL_CHECKS = ("framework", "dtype", "memory")


def decide_replicas(fit: int, want: int, policy: str) -> tuple[str, int]:
    """容量决策（纯函数）：返回 (status, 计划副本数)。"""
    if fit >= want:
        return "OK", want
    if policy == "partial" and fit > 0:
        return "PARTIAL", fit
    if policy == "wait":
        return "WAIT", want
    return "INSUFFICIENT_GPU", 0


def plan(model_name: str, reg: RegistryClient, cap: RegistryClient, matrix: Matrix, runner,
         exclude: str | None = None) -> dict:
    log: list[str] = []
    model = reg.get(f"/models/{model_name}")
    p = model["placement"]
    gpu, per, want, policy = p["gpu_product"], p["gpus_per_replica"], p["replicas"], p["on_insufficient"]
    log.append(f"placement（人定）: {gpu} × {per} 卡 × {want} 副本，不足时 {policy}")
    out = {"model": model_name, "gpu_product": gpu, "gpus_per_replica": per,
           "replicas_requested": want, "on_insufficient": policy, "decision_log": log}

    # ---- 2. 容量 ----
    try:
        params = {"gpus_per_replica": per, **({"exclude": exclude} if exclude else {})}
        c = cap.get(f"/capacity/{gpu}", **params)
        if exclude:
            log.append(f"capacity: 排除 {exclude} 自己的 Pod（更新部署时它们会被替换）")
    except RegistryError as e:
        log.append(f"capacity: {e}")
        return {**out, "status": "NO_NODES", "replicas_planned": 0}
    fit, placement = c["fit"]["replicas"], c["fit"]["placement"]
    blocking = [{**pod, "node": n["name"]} for n in c["nodes"] for pod in n["pods"]]
    out["capacity"] = {"total": c["total"], "used": c["used"], "free": c["free"],
                       "largest_free_on_one_node": c["largest_free_on_one_node"],
                       "replicas_fit": fit, "placement": placement,
                       "blocking_pods": blocking, "pending": c["pending"]}
    log.append(f"capacity: {gpu} 共 {c['total']} 张，已用 {c['used']}，空闲 {c['free']}，"
               f"单节点最大空闲 {c['largest_free_on_one_node']} → 每副本 {per} 张可放 {fit} 个副本")
    status, planned = decide_replicas(fit, want, policy)
    out["replicas_planned"] = planned
    if status == "INSUFFICIENT_GPU":
        log.append(f"need {want * per} GPUs for {want} replicas, can fit {fit}; policy={policy} → 停止，"
                   f"跳过冒烟测试（不浪费 GPU）")
        if blocking:
            log.append("占卡的 Pod: " + ", ".join(f"{b['namespace']}/{b['name']}({b['gpus']}张@{b['node']})"
                                                  for b in blocking))
        return {**out, "status": status}
    if status != "OK":
        log.append(f"副本不够：{status}，计划 {planned}/{want} 个副本")

    # ---- 3. 候选镜像 + 位置 ----
    node_names = [n["name"] for n in c["nodes"]]
    labels = c["nodes"][0]["labels"]
    res = resolve(reg, model_name, nodes=node_names)
    candidates = [cand for cand in res["candidates"] if "skipped" not in cand]
    for cand in res["candidates"]:
        if "skipped" in cand:
            log.append(f"skip {cand['ref']}: {cand['skipped']}")

    # ---- 4. 静态检查 → 排序 → 冒烟测试/缓存 ----
    ranked = []
    for cand in candidates:
        image = reg.get(f"/images/{cand['digest']}")
        st = check(model, image, labels)
        if st.status == FAIL:
            log.append(f"static FAIL {cand['ref']}: {st.reasons(FAIL)}")
            continue
        pull = min(loc["pull_seconds"] for loc in cand["per_node"].values())
        ranked.append((_RANK[st.status], pull, cand, image, st))
    ranked.sort(key=lambda x: (x[0], x[1]))

    chosen, fallback = None, None
    smoke_ok = c["free"] >= 1
    if not smoke_ok:
        log.append("没有空闲 GPU，无法跑冒烟测试，只能用缓存")
    for _, pull, cand, image, st in ranked:
        v = ensure(image, labels, matrix, runner, allow_smoke=smoke_ok and runner is not None)
        log.append(f"compat {cand['ref']}: static={st.status} → {v.status} [{v.source}] {v.reason}")
        if v.status == PASS:
            chosen = (cand, image, st, v)
            break
        if v.status == UNKNOWN and fallback is None:
            fallback = (cand, image, st, v)
    verified = chosen is not None
    chosen = chosen or fallback
    if chosen is None:
        log.append(f"人选的 {gpu} 上没有可用镜像（不会自动换卡）")
        return {**out, "status": "NO_COMPATIBLE_IMAGE", "replicas_planned": 0}

    cand, image, st, v = chosen
    model_level = [ch for ch in st.checks if ch.name in MODEL_CHECKS]
    final = max([ch.status for ch in model_level] + [PASS], key=_RANK.__getitem__)
    if not verified:
        log.append(f"⚠ {cand['ref']} 未经冒烟测试验证（{v.reason}），只有静态结论")
    out["image"] = {
        "ref": cand["ref"], "digest": cand["digest"], "status": final if verified else st.status,
        "verified": verified, "compat_source": v.source, "dtype": st.dtype, "variant": st.variant,
        "warnings": [f"{ch.name}: {ch.reason}" for ch in model_level if ch.status != PASS],
        "pull": cand["per_node"],
    }
    # 把计划副本按节点分配
    alloc, left = {}, planned
    for node, k in sorted(placement.items(), key=lambda x: -x[1]):
        take = min(k, left)
        if take:
            alloc[node] = take
            left -= take
    out["node_allocation"] = alloc if status != "WAIT" else {}
    log.append(f"选中 {cand['ref']}（{out['image']['status']}，dtype={st.dtype}"
               f"{', variant=' + st.variant if st.variant else ''}）→ {status} {planned}/{want} 副本 {alloc or ''}")
    return {**out, "status": status}


def print_plan(pl: dict) -> None:
    print(f"模型: {pl['model']}")
    for line in pl["decision_log"]:
        print(f"  · {line}")
    print(f"\n结论: {pl['status']}  副本 {pl.get('replicas_planned', 0)}/{pl['replicas_requested']}")
    if img := pl.get("image"):
        print(f"镜像: {img['ref']}  ({img['status']}, verified={img['verified']}, source={img['compat_source']})")
        for node, loc in img["pull"].items():
            print(f"      {node}: {loc['action']} {loc['pull_seconds']}s")
        for w in img["warnings"]:
            print(f"      warning: {w}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--registry", default="http://127.0.0.1:8700")
    ap.add_argument("--capacity", default="http://127.0.0.1:8701")
    ap.add_argument("--no-smoke", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    runner = None
    if not args.no_smoke:
        from compat.smoke import JobRunner
        runner = JobRunner(log=lambda m: print(m, file=sys.stderr))
    try:
        pl = plan(args.model, RegistryClient(args.registry), RegistryClient(args.capacity), Matrix(), runner)
    except RegistryError as e:
        print(f"ERROR: {e}  （先启动 make registry 和 make capacity）", file=sys.stderr)
        return 1
    print(json.dumps(pl, indent=2, ensure_ascii=False) if args.json else "", end="")
    if not args.json:
        print_plan(pl)
    return 0


if __name__ == "__main__":
    sys.exit(main())
