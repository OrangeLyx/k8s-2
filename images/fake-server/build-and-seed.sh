#!/usr/bin/env bash
# 1) 在本机 Docker 里构建 images.json 里的所有镜像
# 2) 按 data/node-cache.json，把其中一部分"预先缓存"到指定节点，让 node.status.images 里有真实记录
#
# 真的 vllm 镜像十几 GB，这里不下载。每个镜像都是同一个"假推理服务"（本目录的 server.py），
# 名字和 images.json 完全一样，LABEL 就是 images.json 里的 labels
# （演示业界做法：依赖信息写进镜像 config，docker inspect 就能看到）。
# 没有预缓存的镜像，部署时由 deployer 用 kind load 模拟"从镜像仓库拉取"。可重复执行。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../.."     # 项目根目录
CLUSTER=ml-serve

echo "构建镜像..."
for ref in $(jq -r '.images[] | "\(.repository):\(.tag)"' data/images.json); do
  repo=${ref%:*}; tag=${ref##*:}
  args=()
  while IFS= read -r kv; do args+=(--label "$kv"); done < <(
    jq -r --arg r "$repo" --arg t "$tag" '.images[] | select(.repository==$r and .tag==$t) |
      .labels | to_entries[] | "\(.key)=\(.value)"' data/images.json)
  docker build -q -t "$ref" "${args[@]}" "$HERE" >/dev/null
  echo "  $ref"
done

echo "预缓存到节点..."
for ref in $(jq -r 'to_entries[] | select(.key|startswith("_")|not) | .key' data/node-cache.json); do
  nodes=$(jq -r --arg r "$ref" '.[$r] | join(",")' data/node-cache.json)
  kind load docker-image "$ref" --name "$CLUSTER" --nodes "$nodes" >/dev/null 2>&1
  echo "  $ref -> $nodes"
done

echo "等待 kubelet 把镜像汇报到 node.status.images..."
for _ in $(seq 1 30); do
  missing=0
  for ref in $(jq -r 'to_entries[] | select(.key|startswith("_")|not) | .key' data/node-cache.json); do
    for node in $(jq -r --arg r "$ref" '.[$r][]' data/node-cache.json); do
      kubectl get node "$node" -o json | jq -e --arg r "$ref" '[.status.images[].names[]] | index($r)' >/dev/null || missing=1
    done
  done
  [ "$missing" = 0 ] && { echo "全部就绪"; exit 0; }
  sleep 2
done
echo "超时：有镜像没出现在 node.status.images 里"; exit 1
