"""② 静态兼容检查：只看元数据（镜像 labels × 节点 labels × 模型需求），不运行任何东西。

  check_image_node(image, node)  硬件层：platform / driver / arch / engine
  check(model, image, node)      再加模型层：framework / dtype / memory

结果三种：PASS（放心用）、WARN（能跑，但有代价或风险）、FAIL（跑不了）。
所有检查都会跑完，不会遇到第一个 FAIL 就停，方便人一次看清全部问题。

用法：
  python -m compat.static llama-3-8b-instruct    # 人选的卡上，每个镜像能不能用
  python -m compat.static --matrix               # 镜像 × 卡型 的硬件兼容矩阵
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

from packaging.version import Version

ROOT = Path(__file__).resolve().parent.parent
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
_RANK = {PASS: 0, WARN: 1, FAIL: 2}

# 每种数据类型需要的最低 compute capability，以及镜像要声明支持的 feature（None = 不需要）
DTYPE_RULES = {
    "fp32": ((0, 0), None),
    "fp16": ((5, 3), None),
    "bf16": ((8, 0), None),
    "fp8":  ((8, 9), "fp8"),
    "fp4":  ((10, 0), "fp4"),
}


# ---------------------------------------------------------------------------
# 结果结构
# ---------------------------------------------------------------------------

@dataclass
class Check:
    name: str
    status: str
    reason: str


@dataclass
class Result:
    checks: list[Check] = field(default_factory=list)
    dtype: str | None = None      # 最终用的数据类型（可能被降级）
    variant: str | None = None    # 用了哪个量化版本（None = 原版）

    @property
    def status(self) -> str:
        return max((c.status for c in self.checks), key=_RANK.__getitem__, default=PASS)

    def reasons(self, at_least: str = WARN) -> str:
        return "; ".join(f"{c.name}: {c.reason}" for c in self.checks
                         if _RANK[c.status] >= _RANK[at_least])


# ---------------------------------------------------------------------------
# 解析 label
# ---------------------------------------------------------------------------

def _ver(s: str) -> tuple[int, int]:
    major, minor = s.split(".")[:2]
    return int(major), int(minor)


def _fmt(v: tuple[int, int]) -> str:
    return f"{v[0]}.{v[1]}"


@dataclass
class NodeInfo:
    product: str
    arch: str
    cuda: tuple[int, int]      # 驱动支持的最高 CUDA
    driver: str
    cc: tuple[int, int]        # compute capability
    memory_mib: int

    @classmethod
    def from_labels(cls, l: dict) -> NodeInfo:
        return cls(
            product=l["nvidia.com/gpu.product"],
            arch=l["lab/arch"],
            cuda=(int(l["nvidia.com/cuda.runtime.major"]), int(l["nvidia.com/cuda.runtime.minor"])),
            driver=l["nvidia.com/cuda.driver.major"],
            cc=(int(l["nvidia.com/gpu.compute.major"]), int(l["nvidia.com/gpu.compute.minor"])),
            memory_mib=int(l["nvidia.com/gpu.memory"]),
        )


@dataclass
class ImageInfo:
    ref: str
    platforms: list[str]
    cuda: tuple[int, int]
    sass: list[tuple[int, int]]        # 编译进去的 SASS（机器码）架构
    ptx: tuple[int, int] | None        # 带的 PTX（中间码）架构
    features: set[str]
    engine_gpu: str                    # TRT engine 绑定的 GPU 型号，空 = 不绑定
    framework: str
    framework_version: str

    @classmethod
    def from_image(cls, img: dict) -> ImageInfo:
        l = img["labels"]
        return cls(
            ref=f"{img['repository']}:{img['tag']}",
            platforms=img["platforms"],
            cuda=_ver(l["ai.lab.cuda.version"]),
            sass=[_ver(a) for a in l["ai.lab.cuda.arch_list"].split(";") if a],
            ptx=_ver(l["ai.lab.cuda.ptx"]) if l.get("ai.lab.cuda.ptx") else None,
            features={f for f in l.get("ai.lab.features", "").split(",") if f},
            engine_gpu=l.get("ai.lab.engine.gpu_product", ""),
            framework=l["ai.lab.framework"],
            framework_version=l["ai.lab.framework.version"],
        )


# ---------------------------------------------------------------------------
# 硬件层检查
# ---------------------------------------------------------------------------

def _check_platform(img: ImageInfo, node: NodeInfo) -> Check:
    want = f"linux/{node.arch}"
    if want in img.platforms:
        return Check("platform", PASS, f"{want} in image")
    return Check("platform", FAIL, f"node is {want}, image only has {','.join(img.platforms)} (exec format error)")


def _check_driver(img: ImageInfo, node: NodeInfo) -> Check:
    if node.cuda >= img.cuda:
        return Check("driver", PASS, f"driver {node.driver} supports CUDA {_fmt(node.cuda)} ≥ image {_fmt(img.cuda)}")
    if node.cuda[0] == img.cuda[0]:
        return Check("driver", WARN, f"driver {node.driver} supports CUDA {_fmt(node.cuda)} < image {_fmt(img.cuda)}, "
                                     f"same major → minor version compatibility (no PTX JIT, newer APIs may fail)")
    return Check("driver", FAIL, f"driver {node.driver} supports CUDA {_fmt(node.cuda)}, image needs {_fmt(img.cuda)} "
                                 f"(different major)")


def _check_arch(img: ImageInfo, node: NodeInfo) -> Check:
    sm = f"sm_{node.cc[0]}{node.cc[1]}"
    # SASS：同主版本内，低次版本的机器码可以在高次版本上运行（sm_80 → 8.6 / 8.9）
    compatible = [a for a in img.sass if a[0] == node.cc[0] and a[1] <= node.cc[1]]
    if compatible:
        best = max(compatible)
        note = "exact" if best == node.cc else f"binary compatible from {_fmt(best)}"
        return Check("arch", PASS, f"SASS for {sm} ({note})")
    # PTX：中间码，驱动可以 JIT 编译到更新的架构
    if img.ptx and img.ptx <= node.cc:
        if node.cuda < img.cuda:
            return Check("arch", FAIL, f"no SASS for {sm}; PTX {_fmt(img.ptx)} needs JIT, but driver CUDA "
                                       f"{_fmt(node.cuda)} < image {_fmt(img.cuda)} cannot JIT it")
        return Check("arch", WARN, f"no SASS for {sm}; PTX {_fmt(img.ptx)} will be JIT-compiled (slow first start)")
    built = ",".join(_fmt(a) for a in img.sass) + (f" +PTX {_fmt(img.ptx)}" if img.ptx else "")
    return Check("arch", FAIL, f"no kernel image for {sm} (built for {built})")


def _check_engine(img: ImageInfo, node: NodeInfo) -> Check:
    if not img.engine_gpu:
        return Check("engine", PASS, "not bound to a GPU model")
    if img.engine_gpu == node.product:
        return Check("engine", PASS, f"engine built for {img.engine_gpu}")
    return Check("engine", FAIL, f"engine built for {img.engine_gpu}, not portable to {node.product}")


def check_image_node(image: dict, node_labels: dict) -> Result:
    img, node = ImageInfo.from_image(image), NodeInfo.from_labels(node_labels)
    return Result([f(img, node) for f in (_check_platform, _check_driver, _check_arch, _check_engine)])


# ---------------------------------------------------------------------------
# 模型层检查
# ---------------------------------------------------------------------------

def _check_framework(req: dict, img: ImageInfo) -> Check:
    if img.framework != req["framework"]:
        return Check("framework", FAIL, f"model needs {req['framework']}, image is {img.framework}")
    if Version(img.framework_version) < Version(req["min_framework_version"]):
        return Check("framework", FAIL, f"{img.framework} {img.framework_version} < required {req['min_framework_version']}")
    return Check("framework", PASS, f"{img.framework} {img.framework_version}")


def _check_dtype(req: dict, img: ImageInfo, node: NodeInfo) -> tuple[Check, str | None]:
    prefs = req["dtype_preference"]
    for i, dt in enumerate(prefs):
        min_cc, feature = DTYPE_RULES[dt]
        if node.cc >= min_cc and (feature is None or feature in img.features):
            if i == 0:
                return Check("dtype", PASS, dt), dt
            return Check("dtype", WARN, f"{prefs[0]} not supported on {_fmt(node.cc)}, degrade to {dt}"), dt
    return Check("dtype", FAIL, f"none of {prefs} supported (compute {_fmt(node.cc)}, image features "
                                f"{sorted(img.features) or '[]'})"), None


def _check_memory(model: dict, node: NodeInfo) -> tuple[Check, str | None]:
    gpus = model["placement"]["gpus_per_replica"]
    have = node.memory_mib * gpus
    need = model["requirements"]["min_gpu_memory_gb"] * 1024
    if have >= need:
        return Check("memory", PASS, f"{have} MiB ({gpus} GPU) ≥ {need} MiB"), None
    for v in model["requirements"].get("quantized_variants", []):
        if have >= v["min_gpu_memory_gb"] * 1024:
            return Check("memory", WARN, f"{have} MiB < {need} MiB, use quantized variant {v['name']}"), v["name"]
    return Check("memory", FAIL, f"{have} MiB ({gpus} GPU) < {need} MiB and no quantized variant fits"), None


def check(model: dict, image: dict, node_labels: dict) -> Result:
    r = check_image_node(image, node_labels)
    img, node, req = ImageInfo.from_image(image), NodeInfo.from_labels(node_labels), model["requirements"]
    r.checks.append(_check_framework(req, img))
    dtype_check, r.dtype = _check_dtype(req, img, node)
    mem_check, r.variant = _check_memory(model, node)
    r.checks += [dtype_check, mem_check]
    return r


def rank_images(model: dict, images: list[dict], node_labels: dict) -> list[tuple[dict, Result]]:
    """人选的卡上，可用镜像按 PASS > WARN 排序（FAIL 排在最后，保留下来用于解释原因）。"""
    results = [(img, check(model, img, node_labels)) for img in images]
    return sorted(results, key=lambda x: (_RANK[x[1].status], len(x[1].reasons())))


# ---------------------------------------------------------------------------
# 数据加载（直接读 JSON，不需要集群和 API）
# ---------------------------------------------------------------------------

def load_images() -> list[dict]:
    return json.loads((ROOT / "mock_registry/data/images.json").read_text())["images"]


def load_models() -> list[dict]:
    return json.loads((ROOT / "mock_registry/data/models.json").read_text())["models"]


def load_nodes() -> dict[str, dict]:
    """{gpu_product: labels}，同一种卡的节点 label 都一样，取一份就行。"""
    spec = json.loads((ROOT / "cluster/gpu-nodes.json").read_text())["nodes"]
    return {n["labels"]["nvidia.com/gpu.product"]: n["labels"] for n in spec.values()}


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------

SHORT = {"Tesla-T4": "T4", "NVIDIA-A100-SXM4-80GB": "A100", "NVIDIA-H100-80GB-HBM3": "H100", "NVIDIA-GB300": "GB300"}


def print_matrix() -> None:
    nodes = load_nodes()
    print(f"{'image':<36}" + "".join(f"{SHORT.get(g, g):<8}" for g in nodes))
    for img in load_images():
        cells = [check_image_node(img, labels).status for labels in nodes.values()]
        print(f"{img['repository'].split('/')[-1] + ':' + img['tag']:<36}" + "".join(f"{c:<8}" for c in cells))


def print_model(name: str) -> int:
    model = next((m for m in load_models() if m["name"] == name), None)
    if model is None:
        print(f"unknown model {name}")
        return 1
    gpu = model["placement"]["gpu_product"]
    print(f"model {name}  →  人选的卡: {gpu}")
    ranked = rank_images(model, load_images(), load_nodes()[gpu])
    for img, r in ranked:
        tag = f"{img['repository'].split('/')[-1]}:{img['tag']}"
        extra = "".join([f"  dtype={r.dtype}" if r.dtype else "", f"  variant={r.variant}" if r.variant else ""])
        print(f"\n  [{r.status}] {tag}{extra if r.status != FAIL else ''}")
        for c in r.checks:
            if c.status != PASS:
                print(f"      {c.status:<4} {c.name:<9} {c.reason}")
    best = next(((img, r) for img, r in ranked if r.status != FAIL), None)
    print()
    if best:
        print(f"推荐: {best[0]['repository']}:{best[0]['tag']} ({best[1].status})")
    else:
        print(f"没有可用镜像：人选的 {gpu} 上所有镜像都不兼容（不会自动换卡）")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?")
    ap.add_argument("--matrix", action="store_true")
    args = ap.parse_args()
    if args.matrix or not args.model:
        print_matrix()
        return 0
    return print_model(args.model)


if __name__ == "__main__":
    raise SystemExit(main())
