# Part 2：模型镜像调度 + Serving 实验（设计文档）

> 目标：模拟一个"把模型部署成在线服务"的平台。给定一个模型，平台要做四件事：
> **找镜像 → 判断兼容 → 选节点 → 部署**。资源不够时要有降级策略。
> 不考虑数据集，只做 serve。复用 Part 1 的 kind 集群和假 GPU。

---

## 0. 先回答你最好奇的问题：工业界怎么记录"镜像里装了什么"

一个深度学习镜像的依赖可以分三层，每层的存储方式不同：

| 层 | 例子 | 和硬件有没有关系 | 业界一般存在哪 |
|---|---|---|---|
| **CPU 架构/操作系统** | amd64 / arm64，glibc 2.35 | 有（CPU） | OCI **manifest index** 的 `platform` 字段（多架构镜像） |
| **GPU 软件栈** | CUDA 12.4、cuDNN 9、NCCL 2.21、PyTorch 2.5+cu124 | **强相关** | 镜像 **labels / env**（如 `NVIDIA_REQUIRE_CUDA`）＋平台自己的元数据库 |
| **Python 包** | vllm==0.6.3, transformers==4.46 | 间接（有的包带编译好的 CUDA kernel） | **SBOM**（SPDX / CycloneDX），作为 OCI artifact 挂在镜像旁边 |

### 0.1 几个真实存在的机制（面试可以讲）

1. **OCI 镜像的 labels / annotations**：构建时用 `LABEL` 写进镜像的 config。有标准键（`org.opencontainers.image.source`、`.revision`、`.created`），公司内部再加自定义键，例如 `ai.company.cuda.version=12.4`。
   - NVIDIA 官方 `nvidia/cuda` 镜像就带了环境变量 `CUDA_VERSION`，还有
     `NVIDIA_REQUIRE_CUDA="cuda>=12.4 brand=tesla,driver>=470,driver<471 ..."`。
     **NVIDIA Container Toolkit 在容器启动时会拿它和宿主机驱动比较**，不满足就拒绝启动。这就是"运行时兼容检查"的真实例子。
2. **SBOM + OCI Referrers**：用 `syft` 之类的工具扫出镜像里所有的包，生成 SBOM，再用 OCI 1.1 的 `subject` 字段把它作为 artifact 挂到镜像 digest 上，通过 referrers API 查询。通常再用 `cosign` 签名，加上 SLSA provenance（谁、从哪份代码、怎么构建的）。
3. **节点那一侧的硬件信息**：靠 **NVIDIA GPU Feature Discovery / Node Feature Discovery** 自动给节点打 label，例如：
   ```
   nvidia.com/gpu.product=NVIDIA-A100-SXM4-80GB
   nvidia.com/gpu.memory=81920
   nvidia.com/gpu.compute.major=8   nvidia.com/gpu.compute.minor=0
   nvidia.com/cuda.driver.major=550
   nvidia.com/gpu.family=ampere
   ```
   （label 的具体名字随版本有变化，以集群实际情况为准）
   所以**兼容性匹配 = 镜像的需求元数据 × 节点 label**，匹配的结果最后翻译成 `nodeAffinity`。
4. **平台自建的"兼容性矩阵"数据库**：只看静态元数据不够（有些问题只有真跑才暴露），大公司通常会对 `(镜像 digest, GPU 型号, 驱动版本)` 跑冒烟测试，把结果存进数据库缓存起来，下次直接查。

### 0.2 和硬件相关、最容易出问题的检查项

| 检查项 | 规则 | 典型坑 |
|---|---|---|
| **驱动 vs CUDA** | 新驱动能跑旧 CUDA（向后兼容）；CUDA 11+ 有 minor version compatibility（12.x 的程序在 ≥ 12.0 基线驱动上基本能跑）；数据中心卡可以装 `cuda-compat` 包，在旧驱动上跑新 CUDA | 镜像 CUDA 12.4，节点驱动 470（CUDA 11.4），起不来 |
| **Compute Capability (SM)** | T4=7.5，A100=8.0，L4/L40S=8.9，H100=9.0，B200/GB200=10.0，B300/GB300=10.3（需要 CUDA ≥ 12.9）。镜像里带了 PTX 的话，驱动可以 JIT 编译到更新的 SM（向前兼容，但第一次启动慢） | PyTorch/vLLM 编译时 `TORCH_CUDA_ARCH_LIST` 里没有 sm_90，又没带 PTX，H100 上报 `no kernel image is available` |
| **数据类型** | bf16 需要 ≥ 8.0；FP8 需要 ≥ 8.9；FP4（NVFP4）需要 Blackwell（≥ 10.0） | 在 T4 上跑 bf16 模型 → 只能换 fp16 |
| **算子库** | FlashAttention-2 需要 Ampere（8.0）以上 | 在 T4 上要回退到其他 attention 实现 |
| **编译好的引擎** | TensorRT / TRT-LLM engine **绑定 GPU 型号和 TRT 版本** | A100 上 build 的 engine 拿到 L40S 上不能用 |
| **显存** | 权重 + KV cache + 激活 ≤ 显存 × 利用率 | 7B fp16 权重约 14GB，16GB 的 T4 放不下 KV cache |
| **CPU 架构** | 镜像必须有对应 platform | GB200/GB300 的 CPU 是 Grace（**arm64**），拉到 amd64-only 镜像会报 `exec format error` |
| **多卡通信** | 张量并行需要 NCCL，最好有 NVLink | 跨 PCIe 做 TP=8，性能差得离谱 |

### 0.3 模型和镜像通常是分开的

- **镜像** = 运行环境（推理框架 + CUDA），十几 GB，变化少。
- **模型权重** = 数据，几 GB 到几百 GB，变化多。放在对象存储、模型仓库里，或者打包成 OCI artifact（KServe 的 *modelcar*；K8s 的 **ImageVolume** 特性可以把 OCI artifact 直接挂成卷）。
- 所以平台要做的是**"模型需求 → 选镜像"**，而不是每个模型做一个镜像。

---

## 1. 系统架构

```text
                ┌──────────────────────────────────────────────┐
  用户请求       │               Serving Controller              │
  "部署 llama-   │                                              │
   3-8b, 2副本" ─▶│ ① Resolver   ② CompatChecker  ③ Planner  ④ Deployer │
                └────┬─────────────┬─────────────┬───────────┬─┘
                     │             │             │           │
          ┌──────────▼───┐  ┌──────▼──────┐ ┌────▼─────┐ ┌───▼──────────┐
          │ Mock Model   │  │ Compat 矩阵  │ │ K8s API  │ │ K8s API      │
          │ Registry API │  │ (SQLite 缓存)│ │ 读节点/GPU│ │ 建 Deployment │
          │ Mock Image   │  │ 冒烟测试 Job │ │ 剩余量    │ │ 等 Ready/回滚  │
          │ Registry API │  └─────────────┘ └──────────┘ └──────────────┘
          └──────────────┘
```

| 模块 | 输入 | 输出 | 练习的知识点 |
|---|---|---|---|
| ① **Resolver** | 模型名 | 候选镜像列表 + 每个镜像**在哪**（节点本地缓存 / 区域镜像仓库 / 远端，需要重新下载） | OCI digest、tag 和 digest 的区别、镜像分发 |
| ② **CompatChecker** | 镜像元数据 + 节点 label | 每个 (镜像, 节点) 是否兼容 + 原因 | 第 0 节的所有规则；静态检查 + 动态冒烟测试 |
| ③ **Planner** | response 里**人指定的卡型**和数量 + 集群剩余资源 | 够：放到哪些节点；不够：清楚说明缺多少 | nodeSelector、requests 计数、Pending 原因 |
| ④ **Deployer** | 方案 | Deployment + Service，等 Ready | startupProbe、滚动更新、回滚 |

> **简化原则：卡由人选，系统不自动选卡。** 用什么 GPU、每个副本几张卡、几个副本，都写在 response 的 `placement` 里。系统只负责：给这张卡**找合适的镜像**、**检查兼容**、**检查数量够不够**，然后部署。

**实现建议**：Python + FastAPI（mock API）+ `kubernetes` Python 客户端 + SQLite。先做命令行，不要写前端。

---

## 2. 模拟环境：异构的假 GPU 集群

Part 1 里三台 worker 都一样，这次要让它们**不一样**，兼容性检查才有意义：

| 节点 | 假装的 GPU | gpu 数 | 显存 | compute | 驱动 | 架构 |
|---|---|---|---|---|---|---|
| worker  | Tesla-T4 | 4 | 16GB | 7.5 | 470（CUDA 11.4） | amd64 |
| worker2 | A100-SXM4-80GB | 4 | 80GB | 8.0 | 535（CUDA 12.2） | amd64 |
| worker3 | H100-80GB-HBM3 | 2 | 80GB | 9.0 | 550（CUDA 12.4） | amd64 |
| worker4 | GB300（Blackwell Ultra） | 4 | 288GB | 10.3 | 580（CUDA 13.0） | **arm64** |

做法：沿用 `../ml-scheduling-lab/volcano/fake-gpu.sh` 去 patch `nvidia.com/gpu` 的数量，再用 `kubectl label` 打上第 0.1 节那些 GFD 风格的 label。
（Mac 上 kind 节点其实都是 arm64，所以"架构"这一列用自定义 label 模拟，比如 `lab/arch=amd64`。worker4 的 arm64 正好和真实情况一致。）

**GB300 节点的设计说明**：
- 一个 GB300 NVL72 机柜有 18 个计算托盘，每个托盘 2 颗 Grace CPU + 4 颗 Blackwell Ultra GPU，K8s 里**一个托盘 = 一个节点**，所以是 4 卡
- 整个机柜的 72 张卡在**同一个 NVLink 域**里，可以跨节点走 NVLink（真实集群里 GFD 会打 `nvidia.com/gpu.clique` label，NVIDIA DRA driver 用 ComputeDomain 管理）。我们只用一个 label `lab/nvlink-domain=nvl72-a` 记录一下，先不模拟跨节点通信
- 驱动最新，所以**驱动不会是瓶颈**，卡住的是 **CPU 架构和 SM 架构**。和 T4 正好相反：T4 卡在驱动太旧
- 单卡 288GB：70B fp16（约 140GB 权重）一张卡就放得下

---

## 3. Mock API 设计

### 3.1 Model Registry：`GET /models/{name}`

```json
{
  "name": "llama-3-8b-instruct",
  "version": "v3",
  "artifact": {"uri": "s3://models/llama-3-8b-instruct/v3", "size_gb": 16.1, "format": "safetensors"},
  "requirements": {
    "framework": "vllm",
    "min_framework_version": "0.5.0",
    "dtype_preference": ["bf16", "fp16"],
    "min_gpu_memory_gb": 24,
    "tensor_parallel": 1,
    "quantized_variants": [
      {"name": "awq-int4", "uri": "s3://models/llama-3-8b-instruct/v3-awq", "min_gpu_memory_gb": 10}
    ]
  },
  "serving": {"port": 8000, "health_path": "/health", "load_time_seconds": 90},
  "placement": {
    "gpu_product": "NVIDIA-A100-SXM4-80GB",
    "gpus_per_replica": 1,
    "replicas": 2,
    "decided_by": "human"
  }
}
```

`placement` 是**人定的**，系统不改。系统读到它之后：
1. 用 `gpu_product` 匹配节点 label `nvidia.com/gpu.product`，找出这类卡的节点
2. 在镜像列表里挑一个**和这类卡兼容**的镜像（卡固定，镜像可以换）
3. 检查这类节点上剩余 GPU 够不够 `gpus_per_replica × replicas`
4. 只要有一步不满足，就返回清楚的原因，**不会自动换卡**

### 3.2 Image Registry：`GET /images?framework=vllm`，`GET /images/{digest}`

```json
{
  "repository": "registry.internal/serving/vllm",
  "tag": "0.6.3-cu124",
  "digest": "sha256:9f2c...e1",
  "size_gb": 12.4,
  "platforms": ["linux/amd64"],
  "labels": {
    "org.opencontainers.image.revision": "a1b2c3d",
    "ai.lab.framework": "vllm",
    "ai.lab.framework.version": "0.6.3",
    "ai.lab.cuda.version": "12.4",
    "ai.lab.torch.version": "2.4.0+cu124",
    "ai.lab.cuda.arch_list": "8.0;8.6;8.9;9.0",
    "ai.lab.features": "flash-attn-2,fp8"
  },
  "env": {
    "NVIDIA_REQUIRE_CUDA": "cuda>=12.4"
  },
  "sbom_ref": "sha256:77ab...sbom",
  "signed": true,
  "locations": [
    {"type": "node_cache",      "node": "worker2",                    "pull_seconds": 0},
    {"type": "regional_mirror", "url": "mirror.zone-a.internal/...",  "pull_seconds": 40},
    {"type": "origin",          "url": "registry.internal/...",       "pull_seconds": 300}
  ]
}
```

至少准备 5 个镜像，覆盖不同的分支：

| 镜像 | CUDA | arch_list | 用来测试 |
|---|---|---|---|
| vllm:0.6.3-cu124（amd64） | 12.4 | 8.0–9.0 | T4 不兼容（驱动太旧，并且没有 sm_75）；GB300 不兼容（platform） |
| vllm:0.4.0-cu118 | 11.8 | 7.0–9.0 | 可以在 T4 上跑，但不支持 bf16 → 降级为 fp16 |
| trtllm:0.10-a100-engine | 12.2 | **只有 8.0** | 编译好的引擎绑定了 A100 |
| vllm:0.6.3-cu124-arm64（只有 arm64） | 12.4 | 8.0–9.0 **+PTX** | x86 节点 platform 不匹配；GB300 上没有 sm_103，但能靠 PTX JIT 跑 → PASS_WITH_WARNING |
| vllm:0.10-cu129（amd64 + arm64 多架构） | 12.9 | 8.0;9.0;10.0;10.3 | GB300 首选；在 H100 驱动 550 上要靠 minor version compatibility，判断要不要放行 |

**位置（locations）的模拟**：`node_cache` 由集群实际状态决定（可以读 `node.status.images`，**这是 K8s 真实字段**），其余两种是假的。"重新下载"就是选 origin，并在计划里算上拉取时间。
可以加一个参数 `?fail_rate=0.2`，模拟镜像仓库超时和 5xx，用来练重试。

### 3.3 兼容性矩阵（SQLite）

```sql
CREATE TABLE compat_result (
  image_digest TEXT, gpu_product TEXT, driver_major INT,
  status TEXT,          -- pass / fail / unknown
  reason TEXT, checked_at TIMESTAMP,
  PRIMARY KEY (image_digest, gpu_product, driver_major)
);
```

---

## 4. 兼容性检查：两段式

**① 静态检查**（毫秒级，纯函数，最适合写单元测试）
```
for 每个 (镜像, 节点组):
    platform 匹配？
    驱动支持镜像的 CUDA？   (可以考虑 cuda-compat 例外)
    节点的 compute capability 在 arch_list 里？
    模型 dtype 被 GPU 支持？不支持能否降级？
    显存 ≥ 需求？不够的话有没有量化版本？
    → 输出 PASS / FAIL(reason) / PASS_WITH_DEGRADE(reason)
```

**② 动态检查（冒烟测试）**：静态检查通过，但矩阵里查不到这个组合时，提交一个 K8s **Job**：
- 用这个镜像，调度到这类节点上（nodeSelector）
- 命令模拟 `python -c "import torch; assert torch.cuda.is_available(); ..."`。没有真 GPU，就用一个脚本读 env 和 label，按规则 `exit 0/1`
- 设置 `activeDeadlineSeconds` 和 `backoffLimit`
- 把结果写回矩阵。**下次同样的组合直接查缓存**

> 面试亮点：为什么静态检查不够？因为 PTX JIT、驱动 bug、库之间的 ABI 冲突只有跑起来才会暴露。为什么不全都跑动态？因为太慢太贵，所以用缓存。

---

## 5. 调度决策（本实验的重点）

### 5.1 正常路径（卡型已经由人定好）

```
输入：placement = {gpu_product: A100, gpus_per_replica: 1, replicas: 2}

1. 找节点：label nvidia.com/gpu.product == A100 的节点      → [worker2]
2. 选镜像：在候选镜像里，挑一个和 worker2 兼容的             → vllm:0.6.3-cu124
           （多个都兼容时，优先选已经缓存在节点上的，少下载）
3. 算数量：worker2 剩余 GPU = allocatable − 已有 Pod 的 requests = 4
           需要 1 × 2 = 2 ≤ 4                               → 够
4. 输出：nodeSelector + 镜像 digest，交给 Deployer
```

真正决定 Pod 落在哪台节点的是 kube-scheduler。我们只通过 `nodeSelector` 把范围限定在"人选的那类卡"上。

### 5.2 GPU 不够怎么办（简单版）

**不换卡**。只做两件事：

1. **说清楚缺多少**：返回结构化的结果，比如
   ```json
   {"status": "INSUFFICIENT_GPU", "gpu_product": "H100",
    "need": 3, "free": 2, "nodes": {"worker3": {"total": 2, "used": 0}},
    "blocking_pods": []}
   ```
   GPU 被别的 Pod 占着的话，把这些 Pod 列在 `blocking_pods` 里，人能直接看到是谁占的。
2. **按请求里的策略处理**（同样由人选，默认 `reject`）：

| 策略 | 行为 |
|---|---|
| `reject`（默认） | 直接返回上面的结果，什么都不部署 |
| `partial` | 能起几个副本就先起几个（要 3 个先起 2 个），状态标记为 Degraded |
| `wait` | 照样创建 Deployment，让 Pod 处于 Pending，超时（比如 10 分钟）后报告 |

> 进阶，现在先不做：自动换卡型、换量化版本、抢占低优先级任务、模拟扩容。这些是"平台自动决策"，等简单版跑通再加。

### 5.3 容器/Pod 资源不够（不是 GPU）

| 场景 | 现象 | 应对 |
|---|---|---|
| 节点 CPU/内存不够 | Pending，`Insufficient memory` | requests 设得合理；推理服务内存要算上模型加载时的峰值 |
| **磁盘不够放镜像**（大模型镜像特有） | 拉镜像失败或 `DiskPressure` 驱逐 | 申请 `ephemeral-storage`；kubelet 镜像 GC；镜像瘦身 |
| 每个节点的 Pod 数上限（max-pods） | Pending | 很少碰到，但要知道 |
| 镜像拉取太慢 | 一直卡在 `ContainerCreating` | 预拉取 DaemonSet、镜像懒加载（eStargz / Nydus / SOCI）、P2P 分发（Dragonfly） |
| 滚动更新时没有多余的 GPU | 新 Pod 一直 Pending，更新卡住 | GPU 紧张时用 `maxSurge: 0, maxUnavailable: 1` |

### 5.4 部署阶段

- **startupProbe**：模型加载要 90 秒，不加的话 liveness 会在加载完成前把容器杀掉，变成 CrashLoop（这是经典面试题）
- readinessProbe 打 `/health`，Ready 之后才接流量
- 超时没有 Ready → 回滚，并把这个组合在矩阵里标记为 `fail`
- 模拟服务：用一个小 Python HTTP server，`sleep(LOAD_TIME)` 之后 `/health` 才返回 200，还可以通过 env 让它"加载失败"

---

## 6. 分阶段实施（vibe coding 路线）

每个阶段：**① 你先自己想 5 分钟 → ② 把 prompt 给 AI → ③ 自己验证 → ④ 回答检查题**。
不要一次让 AI 生成整个系统。每个阶段都用 git commit 留个记录。

### Phase 0：异构集群
> Prompt 示例："基于 `../ml-scheduling-lab/volcano/fake-gpu.sh`，写 `cluster/hetero-gpu.sh`：按第 2 节的表给三个 worker 设置不同的 `nvidia.com/gpu` 数量，并打上 GFD 风格的 label。脚本要幂等。"

验证：`kubectl get nodes -L nvidia.com/gpu.product,nvidia.com/gpu.compute.major`
检查题：extended resource 为什么不能超卖？node label 和 node status capacity 有什么区别？

### Phase 1：Mock Registry API
> Prompt："用 FastAPI 写 `mock_registry/`，提供第 3.1、3.2 节的接口，数据从 JSON 文件读，支持 `fail_rate` 和 `latency_ms` 参数。node_cache 位置通过 K8s API 读 `node.status.images` 得到。"

验证：curl 一下每个接口；把 fail_rate 设成 0.5，看客户端会不会重试。
检查题：tag 和 digest 的区别？为什么生产部署要钉死 digest？

### Phase 2：静态兼容检查（★ 先写测试）
> Prompt："写 `compat/static.py`，纯函数 `check(model, image, node) -> Result`，实现第 4 节的规则。**先写 pytest 用例**覆盖第 3.2 节表里 4 个镜像 × 3 个节点的所有组合，再写实现。"

验证：12 个组合的结果要和你自己手算的一致。**这一步一定要自己先算出期望值**，不要让 AI 同时写测试和期望结果。
检查题：驱动 535 能不能跑 CUDA 12.4 的镜像？（提示：minor version compatibility，但要注意 PTX 的限制）

### Phase 3：动态冒烟测试 + 矩阵缓存
> Prompt："写 `compat/smoke.py`：对矩阵里没有记录的组合，生成并提交 K8s Job，等待完成，结果写进 SQLite。Job 的超时、失败重试、清理都要处理。"

验证：第一次跑会建 Job，第二次跑直接命中缓存（打日志证明）。
检查题：Job 的 `backoffLimit` 和 `activeDeadlineSeconds` 哪个先生效？

### Phase 4：Planner（★ 核心）
> Prompt："写 `planner.py`：读 model response 里的 `placement`（卡型、每副本卡数、副本数、不足时的策略），按 nodeSelector 找到这类卡的节点，从 K8s API 实时计算剩余 GPU（allocatable 减去已有 Pod 的 requests），从候选镜像里挑一个兼容的。不够时按第 5.2 节返回结构化结果。**不要自动换卡。**"

验证：设计下面这些场景，**每个场景都先写下你期望的结果**，再运行：
1. placement = A100 × 1 卡 × 2 副本，空集群 → 部署到 worker2
2. placement = T4，候选镜像有 cu124 和 cu118 → 自动挑 cu118（cu124 驱动不满足），并提示 bf16 → fp16
3. placement = GB300，只有 amd64 镜像 → FAIL，原因是 platform，**不会换成别的卡**
4. placement = H100 × 1 卡 × 3 副本（H100 只有 2 张）→ `reject` 返回 need=3/free=2；`partial` 先起 2 个
5. 先用一个普通 Pod 占满 A100，再部署到 A100 → `blocking_pods` 里能看到那个 Pod

检查题："剩余 GPU" 为什么要按 requests 算，而不是按实际用量算？（Part 1 实验 2 的结论）

### Phase 5：Deployer
> Prompt："写 `deployer.py`：根据方案生成 Deployment（nodeAffinity、`nvidia.com/gpu` 资源、startupProbe、readinessProbe）和 Service，apply 之后等待 Ready，超时就回滚，并把失败写回矩阵。附上一个模拟的推理服务镜像。"

验证：故意设置 `LOAD_TIME=120`，去掉 startupProbe，观察 CrashLoop；加上之后恢复正常。
检查题：rolling update 时 `maxSurge` 需要多余的 GPU，GPU 不够时怎么办？

### Phase 6：端到端 + 故障演练
`cli.py deploy llama-3-8b-instruct --replicas 2`，跑通全流程，然后：
- 镜像仓库返回 5xx → 换镜像位置
- 拉取时间超过阈值 → 预拉取
- 部署中途节点 NotReady（复用 Part 1 实验 7 的方法）→ Pod 重新调度到哪？兼容性还满足吗？

每个场景的真实输出像 Part 1 一样保存到 `experiments/*/output.txt`。

### 进阶（可选）
- 把 Planner 改成 **kube-scheduler 的 Scheduler Extender** 或 scheduling framework 插件
- HPA 按自定义指标（排队请求数、KV cache 使用率）扩缩容
- 写成 CRD + Operator（`ModelDeployment` 资源），用 reconcile 循环代替一次性脚本

---

## 7. 目录

第 6 节的 prompt 是当时的写法，代码整理后的位置如下（同 README）：

```text
servelab/                    所有 Python 代码，唯一入口：python -m servelab <命令>
  __main__.py                命令行
  config.py                  集群名、端口、namespace 等配置，只写一处
  data.py                    读 data/*.json 和 cluster/gpu-nodes.json
  kube.py                    K8s 客户端（共用一份连接）
  httpclient.py              带重试的 HTTP 客户端
  log.py                     带时间戳的输出
  services/                  两个 HTTP API
    registry.py              mock 模型 / 镜像仓库（:8700）
    node_images.py           从 node.status.images 读节点镜像缓存
    capacity.py              GPU 容量 API（:8701）
    __init__.py              自动启动 / 关闭 API
  resolver.py                ① 镜像在哪、要不要下载
  compat/                    ② 兼容检查
    static.py                静态检查（只看 label）
    smoke.py                 冒烟测试 Job
    matrix.py                兼容矩阵（SQLite 缓存）
    fake_runtime.py          模拟的 CUDA 运行时（在冒烟测试 Pod 里运行）
  capacity.py                ③ 容量计算（按调度器的算法）
  planner.py                 把 ①②③ 串起来，输出部署方案
  deploy/                    ④ 部署
    manifests.py             生成 Deployment / Service（纯函数）
    k8s.py                   提交、删除、查 Pod / 日志 / 事件
    watch.py                 监控到 Ready，或者诊断失败原因
    deployer.py              主流程：方案 → 分发镜像 → 提交 → 监控 → 回滚
  drills.py                  故障演练
data/                        模型 / 镜像元数据 / 节点预缓存（模拟公司的元数据库）
images/fake-server/          假推理服务镜像 + 构建和预缓存脚本
cluster/                     kind 集群 + 假 GPU 脚本，gpu-nodes.json 是节点的唯一定义
tests/                       pytest，不需要集群
experiments/                 每个阶段在真实集群上的原始输出
docs/                        设计文档、面试手册
.cache/                      运行时生成的兼容矩阵（不进 git）
```

**依赖方向**（只能从上往下 import）：`__main__` / `drills` → `deploy` → `planner` → `resolver` / `compat` / `capacity` → `data` / `kube` / `httpclient` / `config`。
`services/` 是独立运行的 API 进程，流水线只通过 HTTP 访问它们（和生产环境一样）。
