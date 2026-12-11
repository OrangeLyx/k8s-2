#!/usr/bin/env bash
# Phase 0 验证：label 有没有打上不算数，要证明调度器真的"看懂"了这些假 GPU。
#   1. label 与 gpu-nodes.json 一致
#   2. allocatable 里的 GPU 数量正确
#   3. 调度器按 GPU 数量计数：H100 申请 2 张能调度，再申请 3 张调度不了
#   4. taint 生效：不带 toleration 的 Pod 进不了 GPU 节点
#   5. setup-gpu.sh 幂等：再执行一次，节点状态不变
# 测试 Pod 只用来看调度结果，镜像是 pause，验证完就删掉。
set -uo pipefail
cd "$(dirname "$0")"
SPEC=gpu-nodes.json
NS=phase0-verify
PAUSE=registry.k8s.io/pause:3.10
PASS=0; FAIL=0
ok()  { echo "  PASS  $*"; PASS=$((PASS+1)); }
bad() { echo "  FAIL  $*"; FAIL=$((FAIL+1)); }

kubectl config current-context | grep -qx kind-ml-serve || { echo "当前 context 不是 kind-ml-serve"; exit 1; }
kubectl delete ns "$NS" --ignore-not-found --wait >/dev/null
kubectl create ns "$NS" >/dev/null
trap 'kubectl delete ns "$NS" --ignore-not-found --wait=false >/dev/null' EXIT

# 生成测试 Pod：$1 名字，$2 GPU 产品（空=不选节点），$3 GPU 数（0=不申请），$4 是否容忍 taint
make_pod() {
  local name=$1 product=$2 gpus=$3 tolerate=$4
  {
    echo "apiVersion: v1"
    echo "kind: Pod"
    echo "metadata: {name: $name, namespace: $NS}"
    echo "spec:"
    echo "  terminationGracePeriodSeconds: 0"
    [ -n "$product" ] && echo "  nodeSelector: {nvidia.com/gpu.product: $product}"
    [ "$tolerate" = yes ] && echo "  tolerations: [{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]"
    echo "  containers:"
    echo "  - name: c"
    echo "    image: $PAUSE"
    [ "$gpus" != 0 ] && echo "    resources: {limits: {nvidia.com/gpu: $gpus}}"
  } | kubectl apply -f - >/dev/null
}

# 等调度器给出结论，输出 "节点名" 或 "PENDING:<原因>"
sched_result() {
  local name=$1 node msg
  for _ in $(seq 1 30); do
    node=$(kubectl -n "$NS" get pod "$name" -o jsonpath='{.spec.nodeName}')
    [ -n "$node" ] && { echo "$node"; return; }
    msg=$(kubectl -n "$NS" get pod "$name" -o jsonpath='{.status.conditions[?(@.type=="PodScheduled")].message}')
    [ -n "$msg" ] && { echo "PENDING:$msg"; return; }
    sleep 1
  done
  echo "PENDING:timeout"
}

echo "[1] label 与 gpu-nodes.json 一致"
for node in $(jq -r '.nodes | keys[]' "$SPEC"); do
  diff=$(jq -r --arg n "$node" '.nodes[$n].labels | to_entries[] | "\(.key)=\(.value)"' "$SPEC" | while IFS='=' read -r k v; do
    got=$(kubectl get node "$node" -o json | jq -r --arg k "$k" '.metadata.labels[$k] // "<无>"')
    [ "$got" = "$v" ] || echo "$k 期望 $v 实际 $got"
  done)
  [ -z "$diff" ] && ok "$node" || bad "$node: $diff"
done

echo "[2] allocatable 里的 GPU 数量"
for node in $(jq -r '.nodes | keys[]' "$SPEC"); do
  want=$(jq -r --arg n "$node" '.nodes[$n].gpu_count' "$SPEC")
  got=$(kubectl get node "$node" -o jsonpath='{.status.allocatable.nvidia\.com/gpu}')
  [ "$got" = "$want" ] && ok "$node: nvidia.com/gpu=$got" || bad "$node: 期望 $want 实际 ${got:-<无>}"
done

echo "[3] 调度器按 GPU 数量计数（H100 一共 2 张）"
make_pod h100-two NVIDIA-H100-80GB-HBM3 2 yes
r=$(sched_result h100-two)
[ "$r" = ml-serve-worker3 ] && ok "申请 2 张 H100 → 调度到 $r" || bad "申请 2 张 H100 → $r"
make_pod h100-three NVIDIA-H100-80GB-HBM3 3 yes
r=$(sched_result h100-three)
case "$r" in
  PENDING:*Insufficient\ nvidia.com/gpu*) ok "再申请 3 张 H100 → Pending（Insufficient nvidia.com/gpu）" ;;
  *) bad "再申请 3 张 H100 → $r" ;;
esac
echo "        调度器的原话：${r#PENDING:}"

echo "[4] taint 生效"
make_pod a100-no-toleration NVIDIA-A100-SXM4-80GB 0 no
r=$(sched_result a100-no-toleration)
case "$r" in
  PENDING:*untolerated\ taint*) ok "选了 A100 但不带 toleration → Pending（untolerated taint）" ;;
  *) bad "选了 A100 但不带 toleration → $r" ;;
esac
make_pod plain "" 0 no
r=$(sched_result plain)
case "$r" in
  ml-serve-worker*) bad "普通 Pod 落到了 GPU 节点 $r" ;;
  *) ok "普通 Pod 没有落到任何 GPU 节点（${r%%:*}）" ;;
esac

echo "[5] setup-gpu.sh 幂等"
snapshot() {
  kubectl get nodes -o json | jq -S '[.items[] | select(.metadata.name|test("worker")) |
    {n: .metadata.name, l: .metadata.labels, gpu: .status.capacity["nvidia.com/gpu"], t: .spec.taints}]'
}
before=$(snapshot)
./setup-gpu.sh >/dev/null 2>&1 && after=$(snapshot) || after="setup-gpu.sh 执行失败"
[ "$before" = "$after" ] && ok "再执行一次后，节点 label / GPU 数量 / taint 都没变" || bad "两次执行结果不同"

echo
echo "结果：$PASS PASS, $FAIL FAIL"
[ "$FAIL" = 0 ]
