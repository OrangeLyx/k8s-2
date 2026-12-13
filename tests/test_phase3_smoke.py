"""Phase 3 测试：模拟运行时、Job 定义、缓存规则、ensure 流程。不需要集群。"""
import pytest
from fastapi.testclient import TestClient

from servelab.compat import fake_runtime
from servelab.compat.matrix import Matrix
from servelab.compat.smoke import UNKNOWN, ensure, job_manifest, key_of
from servelab.compat.static import FAIL, PASS, WARN, check_image_node
from servelab.data import load_images, load_nodes
from servelab.services import registry as app_module

IMAGES = {i["tag"]: i for i in load_images()}
NODES = load_nodes()
T4, A100, H100, GB300 = ("Tesla-T4", "NVIDIA-A100-SXM4-80GB", "NVIDIA-H100-80GB-HBM3", "NVIDIA-GB300")


# ---------- 模拟运行时：静态检查看不到的"真实情况" ----------

@pytest.mark.parametrize("tag,gpu,static,real", [
    ("0.6.3-cu124", A100, WARN, 0),           # 有风险，但实测没问题
    ("0.6.3-cu124", H100, PASS, 0),
    ("0.10.1-cu129", A100, WARN, 2),          # 隐藏缺陷：Triton 运行时生成 PTX，旧驱动 JIT 失败
    ("0.10.1-cu129", H100, WARN, 2),
    ("0.10.1-cu129", GB300, PASS, 0),
    ("0.3.0-cu124", H100, PASS, 2),           # 隐藏缺陷：LABEL 写了 9.0，自定义算子只编了 sm_80
    ("0.3.0-cu124", A100, WARN, 0),
    ("0.6.3-cu124-arm64", GB300, WARN, 0),    # PTX JIT，能跑但慢
    ("0.4.0-cu118", T4, WARN, 0),
])
def test_static_vs_real(tag, gpu, static, real):
    assert check_image_node(IMAGES[tag], NODES[gpu]).status == static
    code, _, _ = fake_runtime.simulate(IMAGES[tag], NODES[gpu])
    assert code == real


def test_real_error_messages():
    assert "exec format error" in fake_runtime.simulate(IMAGES["0.6.3-cu124"], NODES[GB300])[1]
    assert "driver version is insufficient" in fake_runtime.simulate(IMAGES["0.6.3-cu124"], NODES[T4])[1]
    assert "unsupported toolchain" in fake_runtime.simulate(IMAGES["0.10.1-cu129"], NODES[A100])[1]
    assert fake_runtime.simulate(IMAGES["0.6.3-cu124-arm64"], NODES[GB300])[2] > 0   # JIT 秒数


def test_api_hides_truth(monkeypatch):
    from servelab.services import node_images as k8s_images
    monkeypatch.setattr(k8s_images, "nodes_with_image", lambda ref: [])
    body = TestClient(app_module.app).get(f"/images/{IMAGES['0.10.1-cu129']['digest']}").json()
    assert "_truth" not in body


# ---------- Job 定义 ----------

def test_job_manifest():
    job = job_manifest("smoke-x", IMAGES["0.6.3-cu124"], NODES[H100])
    spec, pod = job["spec"], job["spec"]["template"]["spec"]
    assert pod["restartPolicy"] == "Never"                       # podFailurePolicy 要求
    rule = spec["podFailurePolicy"]["rules"][0]
    assert rule["action"] == "FailJob" and rule["onExitCodes"]["values"] == [2]
    assert spec["backoffLimit"] == 2 and spec["activeDeadlineSeconds"] > 0
    assert pod["nodeSelector"] == {"nvidia.com/gpu.product": H100}
    assert pod["tolerations"][0]["key"] == "nvidia.com/gpu"
    assert pod["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == "1"


# ---------- 缓存 + ensure 流程 ----------

class FakeRunner:
    def __init__(self, outcome="pass", msg="ok"):
        self.outcome, self.msg, self.submitted = outcome, msg, []

    def submit(self, image, labels):
        self.submitted.append((image["tag"], labels["nvidia.com/gpu.product"]))
        return f"job-{len(self.submitted)}"

    def wait(self, name):
        return self.outcome, self.msg, 1.0


@pytest.fixture
def matrix(tmp_path):
    return Matrix(tmp_path / "m.db")


def test_static_fail_never_runs_job(matrix):
    r = FakeRunner()
    v = ensure(IMAGES["0.6.3-cu124"], NODES[T4], matrix, r)
    assert v.status == FAIL and v.source == "static" and r.submitted == []


def test_miss_runs_job_then_hit_uses_cache(matrix):
    r = FakeRunner("incompatible", "unsupported toolchain")
    v1 = ensure(IMAGES["0.10.1-cu129"], NODES[A100], matrix, r)
    v2 = ensure(IMAGES["0.10.1-cu129"], NODES[A100], matrix, r)
    assert (v1.status, v1.source) == (FAIL, "smoke")
    assert (v2.status, v2.source) == (FAIL, "cache")
    assert len(r.submitted) == 1


@pytest.mark.parametrize("outcome", ["timeout", "infra"])
def test_nondeterministic_results_not_cached(matrix, outcome):
    r = FakeRunner(outcome, "x")
    assert ensure(IMAGES["0.6.3-cu124"], NODES[H100], matrix, r).status == UNKNOWN
    assert matrix.get(*key_of(IMAGES["0.6.3-cu124"], NODES[H100])) is None


def test_driver_upgrade_invalidates_cache(matrix):
    r = FakeRunner("pass")
    ensure(IMAGES["0.6.3-cu124"], NODES[A100], matrix, r)
    upgraded = {**NODES[A100], "nvidia.com/cuda.driver.major": "550"}
    ensure(IMAGES["0.6.3-cu124"], upgraded, matrix, r)
    assert len(r.submitted) == 2


def test_no_smoke_allowed_gives_unknown(matrix):
    v = ensure(IMAGES["0.6.3-cu124"], NODES[H100], matrix, FakeRunner(), allow_smoke=False)
    assert v.status == UNKNOWN and v.source == "skipped"
