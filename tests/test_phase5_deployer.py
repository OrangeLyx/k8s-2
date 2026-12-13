"""Phase 5 测试：Deployment 定义。监控和回滚在真实集群上验证（experiments/05-deploy）。"""
import re

from servelab.data import load_models
from servelab.deploy.manifests import LIVENESS, PROBE_PERIOD, k8s_name, manifests

MODEL = next(m for m in load_models() if m["name"] == "llama-3-8b-instruct")
PLAN = {
    "status": "OK", "gpu_product": "NVIDIA-A100-SXM4-80GB", "gpus_per_replica": 1, "replicas_planned": 2,
    "image": {"ref": "registry.internal/serving/vllm:0.6.3-cu124", "digest": "sha256:abc", "dtype": "bf16",
              "variant": None, "compat_source": "cache", "verified": True},
}


def container(dep):
    return dep["spec"]["template"]["spec"]["containers"][0]


def test_basic_shape():
    dep, svc = manifests(MODEL, PLAN, load_time=9)
    pod = dep["spec"]["template"]["spec"]
    assert dep["spec"]["replicas"] == 2
    assert pod["nodeSelector"] == {"nvidia.com/gpu.product": "NVIDIA-A100-SXM4-80GB"}
    assert pod["tolerations"][0]["key"] == "nvidia.com/gpu"
    assert container(dep)["resources"]["limits"]["nvidia.com/gpu"] == "1"
    assert dep["metadata"]["annotations"]["lab/image-digest"] == "sha256:abc"
    assert svc["spec"]["selector"] == {"app": "llama-3-8b-instruct"}


def test_startup_probe_covers_load_time():
    c = container(manifests(MODEL, PLAN, load_time=30)[0])
    assert c["startupProbe"]["failureThreshold"] * PROBE_PERIOD >= 30 * 1.5


def test_without_startup_probe_liveness_kills_before_load_finishes():
    # 这就是 CrashLoop 的原因：liveness 约 15 秒就判定失败，模型却要加载 30 秒
    c = container(manifests(MODEL, PLAN, load_time=30, startup_probe=False)[0])
    assert "startupProbe" not in c
    assert LIVENESS["period"] * LIVENESS["failures"] < 30


def test_rolling_update_strategy():
    tight = manifests(MODEL, PLAN, 9, max_surge=0)[0]["spec"]["strategy"]["rollingUpdate"]
    assert tight == {"maxSurge": 0, "maxUnavailable": 1}     # 先删后起，不需要多余的 GPU
    surge = manifests(MODEL, PLAN, 9, max_surge=1)[0]["spec"]["strategy"]["rollingUpdate"]
    assert surge == {"maxSurge": 1, "maxUnavailable": 0}     # 先起后删，需要多一张 GPU


def test_names_are_valid_dns1035():
    # 真实踩过的坑：qwen2.5-7b-instruct 的点让 Service 创建失败
    qwen = next(m for m in load_models() if m["name"] == "qwen2.5-7b-instruct")
    dep, svc = manifests(qwen, PLAN, 9)
    assert k8s_name("qwen2.5-7b-instruct") == "qwen2-5-7b-instruct"
    for obj in (dep, svc):
        assert re.fullmatch(r"[a-z]([-a-z0-9]*[a-z0-9])?", obj["metadata"]["name"])
    assert dep["metadata"]["labels"]["lab/model"] == "qwen2.5-7b-instruct"


def test_fast_eviction_when_node_fails():
    tol = manifests(MODEL, PLAN, 9)[0]["spec"]["template"]["spec"]["tolerations"]
    evict = {t["key"]: t["tolerationSeconds"] for t in tol if t["effect"] == "NoExecute"}
    assert evict == {"node.kubernetes.io/not-ready": 30, "node.kubernetes.io/unreachable": 30}   # 默认 300
