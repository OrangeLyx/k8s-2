"""模拟 CUDA 运行时：冒烟测试 Job 里实际运行的脚本（只用标准库，在 python:3.12-alpine 里跑）。

真实的冒烟测试会用候选镜像本身运行类似这样的命令：
    python -c "import torch; assert torch.cuda.is_available(); torch.ones(1).cuda() * 2"
我们的标记镜像是空的，跑不起来，所以用这个脚本代替：输入"候选镜像的元数据"和"这台节点的硬件"，
按现实中会发生的情况给出结果，错误信息尽量和真实报错一致。

和静态检查的区别：这里能看到 _truth（现实中的隐藏缺陷），静态检查看不到。

退出码约定（Job 的 podFailurePolicy 依赖它）：
  0 = 兼容，能跑
  1 = 基础设施问题（网络抖动等），值得重试
  2 = 不兼容，确定性失败，重试没用
"""
import json
import os
import random
import sys
import time

OK, INFRA, INCOMPATIBLE = 0, 1, 2


def _v(s):
    major, minor = s.split(".")[:2]
    return int(major), int(minor)


def simulate(meta, node):
    """返回 (退出码, 信息, JIT 秒数)。"""
    labels = meta["labels"]
    product = node["nvidia.com/gpu.product"]
    arch = node["lab/arch"]
    if f"linux/{arch}" not in meta["platforms"]:
        return INCOMPATIBLE, "exec /usr/bin/python3: exec format error", 0

    node_cuda = (int(node["nvidia.com/cuda.runtime.major"]), int(node["nvidia.com/cuda.runtime.minor"]))
    img_cuda = _v(labels["ai.lab.cuda.version"])
    if node_cuda[0] < img_cuda[0]:
        return (INCOMPATIBLE, f"CUDA driver version is insufficient for CUDA runtime version "
                f"(driver supports {node_cuda[0]}.{node_cuda[1]}, runtime is {img_cuda[0]}.{img_cuda[1]})", 0)

    cc = (int(node["nvidia.com/gpu.compute.major"]), int(node["nvidia.com/gpu.compute.minor"]))
    sass = [_v(a) for a in labels["ai.lab.cuda.arch_list"].split(";") if a]
    ptx = _v(labels["ai.lab.cuda.ptx"]) if labels.get("ai.lab.cuda.ptx") else None
    jit = 0
    if not any(a[0] == cc[0] and a[1] <= cc[1] for a in sass):
        if ptx and ptx <= cc:
            if node_cuda < img_cuda:
                return INCOMPATIBLE, "CUDA error: the provided PTX was compiled with an unsupported toolchain", 0
            jit = 3
        else:
            return INCOMPATIBLE, "CUDA error: no kernel image is available for execution on the device", 0

    engine = labels.get("ai.lab.engine.gpu_product", "")
    if engine and engine != product:
        return INCOMPATIBLE, f"[TensorRT] engine plan was built for {engine}, cannot deserialize on {product}", 0

    truth = meta.get("_truth", {})
    if product in truth.get("broken_on", []):
        return INCOMPATIBLE, truth["error"], 0
    if "broken_when_driver_cuda_below" in truth and node_cuda < _v(truth["broken_when_driver_cuda_below"]):
        return INCOMPATIBLE, truth["error"], 0
    return OK, "ok: model loaded, 1 test inference succeeded", jit


def main():
    meta = json.loads(os.environ["IMAGE_META"])
    node = json.loads(os.environ["NODE_LABELS"])
    print(f"[smoke] node={os.getenv('NODE_NAME')} gpu={node['nvidia.com/gpu.product']} "
          f"cc={node['nvidia.com/gpu.compute.major']}.{node['nvidia.com/gpu.compute.minor']} "
          f"driver={node['nvidia.com/cuda.driver.major']} arch={node['lab/arch']}")
    print(f"[smoke] image={meta['repository']}:{meta['tag']} cuda={meta['labels']['ai.lab.cuda.version']}")

    start = time.time()
    if random.random() < float(os.getenv("FLAKE_RATE", "0")):
        code, msg, jit = INFRA, "simulated infra flake: timeout talking to model storage", 0
    else:
        code, msg, jit = simulate(meta, node)
    if jit:
        print(f"[smoke] no SASS for this GPU, JIT-compiling PTX ({jit}s)...")
        time.sleep(jit)
    if code == OK:
        time.sleep(1)  # 模拟加载模型 + 跑一次推理
    result = {"exit": code, "message": msg, "jit_seconds": jit, "seconds": round(time.time() - start, 1)}
    print(f"[smoke] {json.dumps(result)}")
    # termination message：K8s 会把它放进 pod.status.containerStatuses[].state.terminated.message
    try:
        with open("/dev/termination-log", "w") as f:
            json.dump(result, f)
    except OSError:
        pass
    sys.exit(code)


if __name__ == "__main__":
    main()
