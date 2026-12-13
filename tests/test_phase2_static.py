"""Phase 2 测试：静态兼容检查。

期望值是按 docs/DESIGN.md 第 0.2 节的规则手算的，没有参考实现代码。
规则（简化版）：
  platform : 节点的 lab/arch 必须在镜像的 platforms 里
  driver   : 节点驱动支持的最高 CUDA ≥ 镜像 CUDA → OK
             主版本相同但次版本更低 → WARN（minor version compatibility）
             主版本不同 → FAIL
  arch     : 镜像 arch_list 里有"同主版本、次版本 ≤ 节点"的 SASS → OK（同主版本内二进制兼容）
             否则有 PTX 且 PTX 版本 ≤ 节点 → WARN（JIT 编译；要求驱动 ≥ 镜像 CUDA，否则 FAIL）
             否则 → FAIL（no kernel image is available）
  engine   : 镜像绑定了 GPU 型号（TRT engine）且不等于节点型号 → FAIL
"""
import pytest

from servelab.compat.static import FAIL, PASS, WARN, check, check_image_node
from servelab.data import load_images, load_models, load_nodes

IMAGES = {i["tag"]: i for i in load_images()}
NODES = load_nodes()          # {gpu_product: labels}
MODELS = {m["name"]: m for m in load_models()}

T4, A100, H100, GB300 = ("Tesla-T4", "NVIDIA-A100-SXM4-80GB", "NVIDIA-H100-80GB-HBM3", "NVIDIA-GB300")

# ---------------------------------------------------------------------------
# 1. 镜像 × 节点 的硬件兼容矩阵（6 × 4 = 24 格，全部手算）
# ---------------------------------------------------------------------------
#                       T4    A100  H100  GB300
EXPECTED = {
    "0.6.3-cu124":       (FAIL, WARN, PASS, FAIL),
    "0.4.0-cu118":       (WARN, PASS, PASS, FAIL),
    "0.6.3-cu124-arm64": (FAIL, FAIL, FAIL, WARN),
    "0.10.1-cu129":      (FAIL, WARN, WARN, PASS),
    "0.10-a100-engine":  (FAIL, PASS, FAIL, FAIL),
    "0.3.0-cu124":       (FAIL, WARN, PASS, FAIL),
}
CELLS = [(tag, gpu, want) for tag, row in EXPECTED.items() for gpu, want in zip((T4, A100, H100, GB300), row)]


@pytest.mark.parametrize("tag,gpu,want", CELLS, ids=[f"{t}@{g}" for t, g, _ in CELLS])
def test_matrix(tag, gpu, want):
    assert check_image_node(IMAGES[tag], NODES[gpu]).status == want


# 几格重点：不仅结果要对，原因也要对
def failed(r):
    return {c.name for c in r.checks if c.status == FAIL}


def warned(r):
    return {c.name for c in r.checks if c.status == WARN}


def test_cu124_on_t4_fails_on_driver_and_arch():
    # 驱动 470 只支持 CUDA 11.4（主版本不同）；T4 是 7.5，镜像最低只编了 8.0
    assert failed(check_image_node(IMAGES["0.6.3-cu124"], NODES[T4])) == {"driver", "arch"}


def test_cu124_on_a100_is_minor_version_compat():
    # 驱动 535 支持 12.2，镜像 12.4：同主版本 → 能跑但有警告
    assert warned(check_image_node(IMAGES["0.6.3-cu124"], NODES[A100])) == {"driver"}


def test_amd64_image_on_gb300_fails_on_platform_and_arch():
    # GB300 驱动最新，驱动不是问题；卡在 CPU 架构（arm64）和 SM 架构（10.3）
    r = check_image_node(IMAGES["0.6.3-cu124"], NODES[GB300])
    assert failed(r) == {"platform", "arch"}


def test_arm64_image_on_gb300_runs_via_ptx_jit():
    # 没有 sm_10x 的 SASS，但带了 compute_90 的 PTX，驱动 13.0 ≥ 12.4，可以 JIT
    r = check_image_node(IMAGES["0.6.3-cu124-arm64"], NODES[GB300])
    assert warned(r) == {"arch"} and "PTX" in r.reasons()


def test_trt_engine_bound_to_a100():
    assert failed(check_image_node(IMAGES["0.10-a100-engine"], NODES[H100])) == {"arch", "engine"}


def test_sass_binary_compatible_within_major():
    # sm_80 的 SASS 可以在 8.6 / 8.9 上跑（同主版本、次版本更高）
    l40s = {**NODES[A100], "nvidia.com/gpu.compute.minor": "9"}
    img = {**IMAGES["0.10-a100-engine"], "labels": {**IMAGES["0.10-a100-engine"]["labels"],
                                                     "ai.lab.engine.gpu_product": ""}}
    assert check_image_node(img, l40s).status == PASS


def test_ptx_jit_needs_new_enough_driver():
    # PTX JIT 时驱动必须 ≥ 编出 PTX 的 CUDA 版本；minor version compatibility 不覆盖 JIT
    old_driver_gb300 = {**NODES[GB300], "nvidia.com/cuda.runtime.major": "12",
                        "nvidia.com/cuda.runtime.minor": "2"}
    r = check_image_node(IMAGES["0.6.3-cu124-arm64"], old_driver_gb300)
    assert "arch" in failed(r)


# ---------------------------------------------------------------------------
# 2. 加上模型需求：框架版本、数据类型、显存
# ---------------------------------------------------------------------------

def test_llama8b_on_a100_with_cu124():
    r = check(MODELS["llama-3-8b-instruct"], IMAGES["0.6.3-cu124"], NODES[A100])
    assert r.status == WARN and warned(r) == {"driver"}
    assert r.dtype == "bf16"


def test_qwen_on_t4_degrades_bf16_to_fp16():
    r = check(MODELS["qwen2.5-7b-instruct"], IMAGES["0.4.0-cu118"], NODES[T4])
    assert r.status == WARN and warned(r) == {"driver", "dtype"}
    assert r.dtype == "fp16"


def test_llama8b_on_t4_needs_quantized_variant():
    # 24GB 放不进 T4 的 15GB，但有 awq-int4（10GB）
    r = check(MODELS["llama-3-8b-instruct"], IMAGES["0.6.3-cu124"], NODES[T4])
    mem = next(c for c in r.checks if c.name == "memory")
    assert mem.status == WARN and r.variant == "awq-int4"


def test_70b_on_gb300():
    m = MODELS["llama-3-70b-instruct"]
    assert check(m, IMAGES["0.10.1-cu129"], NODES[GB300]).status == PASS
    assert check(m, IMAGES["0.6.3-cu124-arm64"], NODES[GB300]).status == WARN
    assert "platform" in failed(check(m, IMAGES["0.6.3-cu124"], NODES[GB300]))


def test_70b_does_not_fit_one_a100():
    r = check(MODELS["llama-3-70b-instruct"], IMAGES["0.6.3-cu124"], NODES[A100])
    assert "memory" in failed(r)   # 160GB > 80GB × 1 卡，而且没有量化版本


def test_more_gpus_per_replica_adds_memory():
    m = MODELS["llama-3-70b-instruct"]
    m2 = {**m, "placement": {**m["placement"], "gpus_per_replica": 2}}
    r = check(m2, IMAGES["0.6.3-cu124"], NODES[H100])
    assert "memory" not in failed(r)   # 80GB × 2 = 160GB ≥ 160GB


def test_sglang_model_on_gb300_has_no_usable_image():
    # 只有 amd64 的 sglang 镜像 → 人选了 GB300 就是不行，不换卡
    r = check(MODELS["qwen2.5-32b-instruct"], IMAGES["0.3.0-cu124"], NODES[GB300])
    assert failed(r) == {"platform", "arch"}


def test_trtllm_model_on_a100():
    assert check(MODELS["llama-3-8b-trtllm"], IMAGES["0.10-a100-engine"], NODES[A100]).status == PASS


def test_framework_mismatch_and_too_old():
    assert "framework" in failed(check(MODELS["llama-3-8b-instruct"], IMAGES["0.3.0-cu124"], NODES[H100]))
    assert "framework" in failed(check(MODELS["llama-3-8b-instruct"], IMAGES["0.4.0-cu118"], NODES[H100]))


def test_fp8_needs_hardware_and_image_support():
    m = {**MODELS["llama-3-8b-instruct"]}
    m["requirements"] = {**m["requirements"], "dtype_preference": ["fp8"]}
    assert "dtype" in failed(check(m, IMAGES["0.6.3-cu124"], NODES[A100]))   # 8.0 < 8.9
    assert check(m, IMAGES["0.6.3-cu124"], NODES[H100]).dtype == "fp8"


def test_all_checks_reported_not_short_circuit():
    # 第一个检查失败后也要跑完所有检查，方便人一次看清所有问题
    r = check(MODELS["llama-3-8b-instruct"], IMAGES["0.6.3-cu124"], NODES[GB300])
    assert [c.name for c in r.checks] == ["platform", "driver", "arch", "engine", "framework", "dtype", "memory"]
