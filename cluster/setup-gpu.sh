#!/usr/bin/env bash
# 按 gpu-nodes.json 把 kind worker 伪装成不同的 GPU 节点。幂等，可以反复执行。
#
# 真实集群里这两类信息由两个不同的组件写：
#   GPU 数量 status.capacity["nvidia.com/gpu"] ← NVIDIA device plugin   调度器用来"计数"
#   GPU 属性 metadata.labels["nvidia.com/..."]  ← GPU Feature Discovery  调度器用来"筛选"
# 这里用 kubectl 分别模拟。另外加上 GPU 节点常见的 taint，防止普通 Pod 占用 GPU 机器。
#
# 注意：实测重启 Docker / 整个集群后，label、GPU 数量、taint 都还在（存在 etcd 里）。
# 只有节点对象被删掉、重新注册时（比如重建集群）才会丢，那时重新执行本脚本即可。
set -euo pipefail
cd "$(dirname "$0")"
SPEC=gpu-nodes.json
command -v jq >/dev/null || { echo "需要 jq"; exit 1; }

taint_key=$(jq -r '.taint.key' "$SPEC")
taint_val=$(jq -r '.taint.value' "$SPEC")
taint_eff=$(jq -r '.taint.effect' "$SPEC")

for node in $(jq -r '.nodes | keys[]' "$SPEC"); do
  kubectl get node "$node" >/dev/null 2>&1 || { echo "节点 $node 不存在，请先执行 setup.sh"; exit 1; }

  # 1) GPU 数量：patch 节点的 status 子资源（JSON patch 的 add 在字段已存在时就是替换，所以幂等）
  #    JSON Pointer 里的 "/" 要写成 "~1"
  count=$(jq -r --arg n "$node" '.nodes[$n].gpu_count' "$SPEC")
  kubectl patch node "$node" --subresource=status --type=json \
    -p "[{\"op\":\"add\",\"path\":\"/status/capacity/nvidia.com~1gpu\",\"value\":\"$count\"}]" >/dev/null

  # 2) GPU 属性：--overwrite 保证重复执行不报错
  labels=$(jq -r --arg n "$node" '.nodes[$n].labels | to_entries[] | "\(.key)=\(.value)"' "$SPEC")
  # shellcheck disable=SC2086
  kubectl label node "$node" --overwrite $labels >/dev/null

  # 3) taint：--overwrite 保证重复执行不报错
  kubectl taint node "$node" "${taint_key}=${taint_val}:${taint_eff}" --overwrite >/dev/null

  echo "$node: nvidia.com/gpu=$count, $(jq -r --arg n "$node" '.nodes[$n].labels["nvidia.com/gpu.product"]' "$SPEC")"
done

# kubelet 会根据 capacity 自动更新 allocatable，等它同步完
echo "等待 allocatable 同步..."
for node in $(jq -r '.nodes | keys[]' "$SPEC"); do
  want=$(jq -r --arg n "$node" '.nodes[$n].gpu_count' "$SPEC")
  for _ in $(seq 1 30); do
    got=$(kubectl get node "$node" -o jsonpath='{.status.allocatable.nvidia\.com/gpu}')
    [ "$got" = "$want" ] && break
    sleep 1
  done
  [ "$got" = "$want" ] || { echo "$node: allocatable=$got，期望 $want"; exit 1; }
done

kubectl get nodes -L nvidia.com/gpu.product,nvidia.com/gpu.compute.major,nvidia.com/gpu.compute.minor,nvidia.com/cuda.driver.major,lab/arch
