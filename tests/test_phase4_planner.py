"""Phase 4 测试：容量计算（含碎片化）、副本决策、完整 plan 流程（假集群）。"""
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from servelab.capacity import NodeCap, PodUse, fit, snapshot, summarize
from servelab.compat.matrix import Matrix
from servelab.data import load_nodes
from servelab.httpclient import RegistryClient, RegistryError
from servelab.planner import decide_replicas, plan
from servelab.services import node_images as k8s_images
from servelab.services import registry as app_module

NODES = load_nodes()
A100, H100 = "NVIDIA-A100-SXM4-80GB", "NVIDIA-H100-80GB-HBM3"


# ---------- 容量 ----------

def node(name, total, used):
    return NodeCap(name, total, pods=[PodUse("ns", f"p-{name}", used, "Running")] if used else [])


def test_fragmentation():
    # 两台各空 1 张：总空闲 2，但一个要 2 张卡的副本放不下（Pod 不能跨节点）
    nodes = [node("a", 4, 3), node("b", 4, 3)]
    assert sum(n.free for n in nodes) == 2
    assert fit(nodes, 2) == (0, {})
    assert fit(nodes, 1) == (2, {"a": 1, "b": 1})


def test_fit_counts_per_node():
    assert fit([node("a", 4, 0), node("b", 4, 1)], 2) == (3, {"a": 2, "b": 1})


def fake_core(nodes, pods):
    def k8s_node(name, product, gpus):
        return NS(metadata=NS(name=name, labels={"nvidia.com/gpu.product": product}),
                  status=NS(allocatable={"nvidia.com/gpu": str(gpus)}))

    def k8s_pod(name, gpus, node_name=None, selector=None, phase="Running"):
        res = NS(requests={"nvidia.com/gpu": str(gpus)}, limits=None)
        return NS(metadata=NS(namespace="default", name=name),
                  spec=NS(containers=[NS(resources=res)], node_name=node_name,
                          node_selector=selector, priority=0),
                  status=NS(phase=phase))
    return NS(list_node=lambda **kw: NS(items=[k8s_node(*n) for n in nodes]),
              list_pod_for_all_namespaces=lambda **kw: NS(items=[k8s_pod(**p) for p in pods]))


def test_snapshot_counts_bound_pods_and_queue():
    core = fake_core(
        [("w3", H100, 2)],
        [{"name": "running", "gpus": 2, "node_name": "w3"},
         {"name": "queued", "gpus": 1, "selector": {"nvidia.com/gpu.product": H100}, "phase": "Pending"}])
    s = summarize(H100, snapshot(core)[H100], per_replica=1)
    assert (s["total"], s["used"], s["free"], s["pending_pods"]) == (2, 2, 0, 1)
    assert s["fit"]["replicas"] == 0


# ---------- 副本决策 ----------

@pytest.mark.parametrize("fit_n,want,policy,expected", [
    (4, 2, "reject", ("OK", 2)),
    (2, 3, "reject", ("INSUFFICIENT_GPU", 0)),
    (2, 3, "partial", ("PARTIAL", 2)),
    (0, 3, "partial", ("INSUFFICIENT_GPU", 0)),
    (0, 3, "wait", ("WAIT", 3)),
])
def test_decide_replicas(fit_n, want, policy, expected):
    assert decide_replicas(fit_n, want, policy) == expected


# ---------- 完整 plan（假集群：registry 用 TestClient，capacity 用假数据） ----------

class FakeCapacity:
    def __init__(self, free_by_product):
        self.free = free_by_product

    def get(self, path, **params):
        product = path.split("/")[-1]
        if product not in self.free:
            raise RegistryError("404")
        labels = NODES[product]
        nodes = [node(f"{product}-node", total, total - free) for total, free in self.free[product]]
        entry = {"nodes": nodes, "pending": []}
        for n in nodes:
            n.labels = labels
        return summarize(product, entry, params["gpus_per_replica"])


class FakeRunner:
    def __init__(self, results):
        self.results, self.submitted = results, []   # {(tag, product): outcome}

    def submit(self, image, labels):
        self.submitted.append(image["tag"])
        self._last = (image["tag"], labels["nvidia.com/gpu.product"])
        return "job"

    def wait(self, name):
        return self.results.get(self._last, "pass"), "x", 1.0


@pytest.fixture
def reg(monkeypatch):
    monkeypatch.setattr(k8s_images, "nodes_with_image", lambda ref: [])
    return RegistryClient(http=TestClient(app_module.app))


@pytest.fixture
def matrix(tmp_path):
    return Matrix(tmp_path / "m.db")


def test_plan_ok_on_a100(reg, matrix):
    pl = plan("llama-3-8b-instruct", reg, FakeCapacity({A100: [(4, 4)]}), matrix, FakeRunner({}))
    assert pl["status"] == "OK" and pl["replicas_planned"] == 2
    assert pl["image"]["verified"] and pl["image"]["dtype"] == "bf16"


def test_plan_skips_image_that_fails_smoke(reg, matrix):
    # 第一个候选冒烟测试失败 → 换下一个镜像（卡不换）
    runner = FakeRunner({("0.6.3-cu124", A100): "incompatible"})
    pl = plan("llama-3-8b-instruct", reg, FakeCapacity({A100: [(4, 4)]}), matrix, runner)
    assert runner.submitted[0] == "0.6.3-cu124"
    assert pl["image"]["ref"].endswith("0.10.1-cu129")


def test_plan_reject_skips_smoke(reg, matrix):
    runner = FakeRunner({})
    pl = plan("llama-3-8b-instruct", reg, FakeCapacity({A100: [(4, 1)]}), matrix, runner)
    assert pl["status"] == "INSUFFICIENT_GPU" and runner.submitted == []


def test_plan_partial(reg, matrix):
    # mistral 要 3 个 H100 副本，策略 partial，只空 2 张
    pl = plan("mistral-7b-instruct", reg, FakeCapacity({H100: [(2, 2)]}), matrix, FakeRunner({}))
    assert pl["status"] == "PARTIAL" and pl["replicas_planned"] == 2


def test_plan_no_compatible_image(reg, matrix):
    pl = plan("qwen2.5-32b-instruct", reg, FakeCapacity({"NVIDIA-GB300": [(4, 4)]}), matrix, FakeRunner({}))
    assert pl["status"] == "NO_COMPATIBLE_IMAGE"


def test_not_ready_node_has_no_free_gpus():
    # 节点挂了：卡还在 allocatable 里，但不能算空闲（Phase 6 演练 node-down 时发现的问题）
    core = fake_core([("w3", H100, 2)], [])
    core_nodes = core.list_node().items
    core_nodes[0].status.conditions = [NS(type="Ready", status="Unknown")]
    core.list_node = lambda **kw: NS(items=core_nodes)
    s = summarize(H100, snapshot(core)[H100], per_replica=1)
    assert (s["total"], s["free"], s["not_ready_nodes"], s["fit"]["replicas"]) == (0, 0, ["w3"], 0)
