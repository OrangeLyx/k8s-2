"""Phase 1 测试：mock API 和 Resolver。不依赖集群（节点缓存用 monkeypatch 假装）。"""
import httpx
import pytest
from fastapi.testclient import TestClient

from servelab.httpclient import RegistryClient, RegistryError
from servelab.resolver import resolve
from servelab.services import node_images as k8s_images
from servelab.services import registry as app_module

VLLM_063 = "registry.internal/serving/vllm:0.6.3-cu124"


@pytest.fixture
def api(monkeypatch):
    # 假装 vllm:0.6.3-cu124 缓存在 A100 节点上
    monkeypatch.setattr(k8s_images, "nodes_with_image",
                        lambda ref: ["ml-serve-worker2"] if ref == VLLM_063 else [])
    return TestClient(app_module.app)


def digest_of(api, ref):
    return next(i["digest"] for i in api.get("/images").json()["images"] if i["ref"] == ref)


# ---------- API ----------

def test_model_has_human_placement(api):
    m = api.get("/models/llama-3-8b-instruct").json()
    assert m["placement"]["gpu_product"] == "NVIDIA-A100-SXM4-80GB"
    assert m["placement"]["decided_by"] == "human"


def test_unknown_model_is_404(api):
    assert api.get("/models/nope").status_code == 404


def test_filter_images(api):
    vllm = api.get("/images", params={"framework": "vllm"}).json()["images"]
    assert len(vllm) == 4 and all(i["framework"] == "vllm" for i in vllm)
    arm = api.get("/images", params={"platform": "linux/arm64"}).json()["images"]
    assert {i["ref"].split(":")[-1] for i in arm} == {"0.6.3-cu124-arm64", "0.10.1-cu129"}


def test_locations_sorted_fastest_first(api):
    d = digest_of(api, VLLM_063)
    locs = api.get(f"/images/{d}").json()["locations"]
    assert [l["type"] for l in locs] == ["node_cache", "regional_mirror", "origin"]
    assert locs[0]["node"] == "ml-serve-worker2"
    assert locs[1]["pull_seconds"] < locs[2]["pull_seconds"]


def test_node_param_only_counts_that_nodes_cache(api):
    d = digest_of(api, VLLM_063)
    on_a100 = api.get(f"/images/{d}", params={"node": "ml-serve-worker2"}).json()["locations"]
    on_h100 = api.get(f"/images/{d}", params={"node": "ml-serve-worker3"}).json()["locations"]
    assert on_a100[0]["type"] == "node_cache"
    assert on_h100[0]["type"] == "regional_mirror"


def test_unmirrored_image_must_come_from_origin(api):
    d = digest_of(api, "registry.internal/serving/trtllm:0.10-a100-engine")
    assert [l["type"] for l in api.get(f"/images/{d}").json()["locations"]] == ["origin"]


def test_k8s_down_still_answers_with_warning(api, monkeypatch):
    def boom(ref):
        raise ConnectionError("no cluster")
    monkeypatch.setattr(k8s_images, "nodes_with_image", boom)
    body = api.get(f"/images/{digest_of(api, VLLM_063)}").json()
    assert body["warnings"] and body["locations"][0]["type"] == "regional_mirror"


def test_fail_rate_1_always_503(api):
    assert api.get("/models", params={"fail_rate": 1}).status_code == 503


# ---------- Resolver 重试 ----------

def flaky_transport(fail_times, status=503):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] <= fail_times:
            return httpx.Response(status, json={"detail": "x"})
        return httpx.Response(200, json={"ok": True})
    return httpx.Client(base_url="http://t", transport=httpx.MockTransport(handler)), calls


def test_retries_5xx_then_succeeds():
    http, calls = flaky_transport(2)
    reg = RegistryClient(http=http, retries=3, backoff=0)
    assert reg.get("/x") == {"ok": True} and calls["n"] == 3


def test_gives_up_after_retries():
    http, calls = flaky_transport(99)
    with pytest.raises(RegistryError, match="after 3 attempts"):
        RegistryClient(http=http, retries=2, backoff=0).get("/x")
    assert calls["n"] == 3


def test_does_not_retry_4xx():
    http, calls = flaky_transport(99, status=404)
    with pytest.raises(RegistryError, match="404"):
        RegistryClient(http=http, retries=3, backoff=0).get("/x")
    assert calls["n"] == 1


# ---------- Resolver 结果 ----------

def test_resolve_picks_cache_on_a100(api):
    res = resolve(RegistryClient(http=api), "llama-3-8b-instruct", nodes=["ml-serve-worker2"])
    by_ref = {c["ref"]: c for c in res["candidates"]}
    assert "skipped" in by_ref["registry.internal/serving/vllm:0.4.0-cu118"]   # 0.4.0 < 要求的 0.5.0
    assert by_ref[VLLM_063]["per_node"]["ml-serve-worker2"]["action"] == "USE_CACHE"
    assert by_ref["registry.internal/serving/vllm:0.10.1-cu129"]["per_node"]["ml-serve-worker2"]["action"] == "PULL_MIRROR"
