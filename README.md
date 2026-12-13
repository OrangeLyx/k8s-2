# ML Serving Lab：模型镜像调度与部署实验

在本地的 kind 集群上模拟一个**模型在线服务平台**。给定一个模型，平台自动完成：

1. **找镜像**：通过 (mock) API 查出能跑这个模型的镜像，以及镜像存在哪：节点本地缓存、区域镜像仓库，或者需要从源仓库重新下载
2. **兼容性检查**：镜像的 CUDA / 编译架构 / 框架版本 × 节点的 GPU 型号 / 驱动 / 显存，先静态检查，再跑冒烟测试，结果缓存起来
3. **调度检查**：**用什么卡由人决定**，写在 response 的 `placement` 里。系统只检查这类卡的节点上 GPU 够不够；不够就说清楚缺多少、被谁占着，再按人选的策略处理（拒绝 / 部分部署 / 等待），**不自动换卡**
4. **部署**：生成 Deployment，配置 startupProbe/readinessProbe，等待 Ready，失败就回滚

> 范围：只做 serve，不涉及数据集和训练。
> 这是 [`../ml-scheduling-lab`](../ml-scheduling-lab)（训练任务调度：Volcano、gang、抢占）的第二部分，复用那边的 kind 集群和假 GPU 的做法。

## 为什么做这个

- 熟悉 K8s 调度：Filter/Score、nodeAffinity、extended resource、PriorityClass 抢占、ImageLocality
- 搞清楚业界**怎么记录镜像里的依赖**（OCI labels、SBOM、`NVIDIA_REQUIRE_CUDA`、GPU Feature Discovery 节点 label），尤其是和硬件相关的部分
- 练习 vibe coding：自己拆任务、写 prompt、验证 AI 写的代码
- 准备面试

## 模拟环境

没有真 GPU。四台 kind worker 通过 patch `nvidia.com/gpu` 和打 label，**假装成四种不同的 GPU 节点**：

| 节点 | GPU | 数量 | 显存 | Compute Capability | 驱动 |
|---|---|---|---|---|---|
| worker  | T4   | 4 | 16GB | 7.5 | 470（CUDA 11.4） |
| worker2 | A100 | 4 | 80GB | 8.0 | 535（CUDA 12.2） |
| worker3 | H100 | 2 | 80GB | 9.0 | 550（CUDA 12.4） |
| worker4 | GB300 | 4 | 288GB | 10.3 | 580（CUDA 13.0），**arm64**（Grace CPU） |

调度器会像对待真 GPU 一样计数和分配；CUDA 能不能真正运行用规则模拟。

## 快速开始

```bash
make setup    # 建 kind 集群 ml-serve（1 控制节点 + 4 worker），设置假 GPU
make verify   # Phase 0 的 5 类检查，共 13 项
make nodes    # 查看每个节点的 GPU 型号、显存、compute capability、驱动、架构
make gpu      # 改了 gpu-nodes.json 之后，重新设置假 GPU
make clean    # 删除集群

# Python 部分需要 venv。所有命令都是 python -m servelab <命令> 的简写；
# 需要 registry / capacity API 的命令会自动在后台启动它们，不用再开多个终端
make venv                              # 建 .venv 并安装 requirements.txt
make seed                              # 构建假推理服务镜像，缓存到指定节点
make test

# Phase 1
make resolve MODEL=llama-3-8b-instruct

# Phase 2
make matrix                            # 镜像 × 卡型 的硬件兼容矩阵
make compat MODEL=qwen2.5-7b-instruct  # 人选的卡上，每个镜像能不能用、为什么

# Phase 3 / 4
make smoke                             # 冒烟测试（提交 K8s Job，结果存进 .cache/compat-matrix.db）
make smoke-show                        # 静态结论 vs 实测结论
make watch                             # 实时查看 GPU 容量
make plan MODEL=llama-3-8b-instruct    # 完整决策，不部署

# Phase 5
make deploy MODEL=llama-3-8b-instruct
make deploy MODEL=llama-3-70b-instruct ARGS=--no-startup-probe   # 观察 CrashLoop
make deploy MODEL=qwen2.5-7b-instruct ARGS=--race                # 检查之后卡被抢
make status
make undeploy MODEL=llama-3-8b-instruct

# Phase 6
make drill NAME=registry               # 镜像仓库 30% 返回 503
make drill NAME=image-pull             # 镜像拉不下来
make drill NAME=node-down              # 停掉 H100 节点（约 90 秒）
```

> `experiments/*/output.txt` 是当时的原始输出，里面的命令是整理代码之前的旧写法（比如 `python deployer.py`），对应关系见下面的“目录”一节。

节点信息只在 [`cluster/gpu-nodes.json`](cluster/gpu-nodes.json) 一个地方定义，`setup-gpu.sh` 和后面阶段的代码都读这个文件。
用 JSON 而不是 YAML，是因为 bash 里可以直接用 `jq`、Python 用标准库就能读，不需要额外安装依赖。

## Phase 0 结果

每台 GPU 节点上有三样东西，分别模拟真实集群里的三个来源（原始输出见 [experiments/00-cluster/output.txt](experiments/00-cluster/output.txt)）：

| 模拟的内容 | 写在哪 | 真实集群里谁写 | 调度器怎么用 |
|---|---|---|---|
| GPU 数量 | `status.capacity["nvidia.com/gpu"]` | NVIDIA device plugin | 计数，不能超卖 |
| GPU 属性 | `labels["nvidia.com/gpu.*"]` 等 | GPU Feature Discovery | nodeSelector 筛选 |
| 不让普通 Pod 进来 | taint `nvidia.com/gpu=present:NoSchedule` | 运维 / GPU Operator | 没有 toleration 的 Pod 进不来 |

| 检查 | 结果 |
|---|---|
| label 与规格文件一致 | 4/4 节点 |
| allocatable GPU 数量 | T4=4、A100=4、H100=2、GB300=4 |
| 在 H100 上申请 2 张卡，再申请 3 张 | 第一个调度到 worker3；第二个 Pending：`Insufficient nvidia.com/gpu` |
| 选 A100 但不带 toleration | Pending：`untolerated taint` |
| 普通 Pod | 没有落到任何 GPU 节点（控制节点本身也有 taint，所以 Pending） |
| setup-gpu.sh 执行两次 | 节点状态完全一样（幂等） |

**重启实验**：放一个占着 2 张 H100 的 Pod 和一个排队的 Pod，然后 `docker restart` 整个集群。结果 label、GPU 数量、taint **都还在**；运行中的 Pod 还在原节点上（重启次数 +1），排队的 Pod 还在 Pending。原因是所有状态都存在 etcd 里，组件本身不存状态。只有节点对象被删掉、重新注册时（比如重建集群），这些设置才会丢。

调度器对"申请 3 张 H100"的原话很值得读懂：
```
0/5 nodes are available: 1 Insufficient nvidia.com/gpu,          ← worker3：是 H100，但卡被占了
  1 node(s) had untolerated taint(s),                            ← 控制节点：有 control-plane taint
  3 node(s) didn't match Pod's node affinity/selector.           ← 另外 3 台：不是 H100
preemption: 0/5 nodes are available: 5 Preemption is not helpful ← 占卡的 Pod 优先级不比它低，抢占也没用
```
调度器把 5 台节点**逐台**过一遍过滤器，每台都说明了被排除的原因。Phase 4 里返回的 INSUFFICIENT_GPU，就应该做到这么清楚。

## Phase 1 结果

**Mock API**（`servelab/services/registry.py`，端口 8700）：

| 接口 | 返回 |
|---|---|
| `GET /models/{name}` | 模型需求 + **人定的 placement**（卡型、每副本几张卡、几个副本、不足时的策略） |
| `GET /images?framework=&platform=` | 镜像摘要列表 |
| `GET /images/{digest}?node=` | 镜像的完整元数据（OCI labels、`NVIDIA_REQUIRE_CUDA`、SBOM 引用）+ **locations**，按拉取时间从快到慢排序 |

所有接口都支持 `?fail_rate=0.5&latency_ms=200` 注入故障。

**哪些是真的，哪些是假的：**

| 信息 | 真假 | 来源 |
|---|---|---|
| 镜像元数据（CUDA、arch_list、框架版本） | 假 | `data/images.json`，模拟公司内部的镜像元数据库 |
| 镜像的 OCI LABEL | **真** | `images/fake-server/build-and-seed.sh` 造的标记镜像（`FROM scratch` + LABEL），`docker inspect` 能看到 |
| 节点缓存（node_cache） | **真** | `kind load --nodes` 加载到指定节点，K8s 在 `node.status.images` 里如实汇报 |
| 镜像仓库 / 源仓库的拉取时间 | 假 | 按镜像大小估算：区域镜像仓库 500MB/s，源仓库 50MB/s |

**Resolver 的结果**（原始输出见 [experiments/01-registry/output.txt](experiments/01-registry/output.txt)）：

| 模型 | 人定的卡 → 节点 | 结果 |
|---|---|---|
| llama-3-8b-instruct | A100 → worker2 | `vllm:0.6.3-cu124` 已缓存，**USE_CACHE 0s**；`vllm:0.4.0` 版本太低被跳过；其他要从镜像仓库拉 |
| qwen2.5-7b-instruct | T4 → worker | `vllm:0.4.0-cu118` 已缓存；其余要拉 |
| llama-3-70b-instruct | GB300 → worker4 | `vllm:0.6.3-cu124-arm64` 已缓存；amd64 镜像也列出来了，**能不能跑留给 Phase 2 判断** |
| `--fail-rate 0.5` | — | 遇到 503 自动重试，共 9 次请求，最后成功 |
| `--fail-rate 0.9` | — | 同一个请求连续失败 5 次后放弃，返回清楚的错误 |

**重试规则**：5xx、超时、连接失败才重试，使用指数退避 + 随机抖动；4xx 不重试（请求本身错了，重试也没用）。

## Phase 2 结果

7 项检查，分两层（原始输出见 [experiments/02-static-compat/output.txt](experiments/02-static-compat/output.txt)）：

| 层 | 检查 | 规则 |
|---|---|---|
| 硬件 | platform | 节点的 CPU 架构必须在镜像的 platforms 里 |
| 硬件 | driver | 驱动支持的 CUDA ≥ 镜像 CUDA → PASS；主版本相同 → WARN（minor version compatibility）；主版本不同 → FAIL |
| 硬件 | arch | 有同主版本、次版本 ≤ 节点的 SASS → PASS；只有 PTX → WARN（JIT，要求驱动 ≥ 镜像 CUDA）；都没有 → FAIL |
| 硬件 | engine | TRT engine 绑定了 GPU 型号，必须一致 |
| 模型 | framework | 框架一致，版本 ≥ 要求 |
| 模型 | dtype | 按偏好顺序选：bf16 要 ≥ 8.0，fp8 要 ≥ 8.9 且镜像支持；降级 → WARN |
| 模型 | memory | 单卡显存 × 每副本卡数 ≥ 需求；不够但有量化版本 → WARN |

**镜像 × 卡型的硬件兼容矩阵**（24 格，测试里的期望值是手算的）：

| 镜像 | T4 | A100 | H100 | GB300 |
|---|---|---|---|---|
| vllm:0.6.3-cu124 | FAIL 驱动 + 架构 | WARN 驱动次版本 | **PASS** | FAIL 平台 + 架构 |
| vllm:0.4.0-cu118 | WARN 驱动次版本 | **PASS** | **PASS** | FAIL 平台 + 架构 |
| vllm:0.6.3-cu124-arm64 | FAIL | FAIL 平台 | FAIL 平台 | WARN PTX JIT |
| vllm:0.10.1-cu129 | FAIL 驱动 + 架构 | WARN | WARN | **PASS** |
| trtllm:0.10-a100-engine | FAIL | **PASS** | FAIL 架构 + engine | FAIL |
| sglang:0.3.0-cu124 | FAIL | WARN | **PASS** | FAIL |

**按人选的卡推荐镜像：**

| 模型 | 人选的卡 | 推荐 | 说明 |
|---|---|---|---|
| llama-3-8b-instruct | A100 | vllm:0.6.3-cu124（WARN） | 驱动 535 只支持 12.2，靠 minor version compatibility |
| qwen2.5-7b-instruct | T4 | vllm:0.4.0-cu118（WARN） | T4 只有它能跑；bf16 降级为 fp16 |
| llama-3-70b-instruct | GB300 | vllm:0.10.1-cu129（PASS） | arm64 老镜像也能跑（PTX JIT），排第二 |
| qwen2.5-32b-instruct | GB300 | **无** | sglang 只有 amd64 镜像 → 明确失败，不换卡 |

## Phase 3 结果：冒烟测试

静态检查只和 label 一样可靠，所以要真的跑一下。在 `images.json` 里埋了"隐藏缺陷"（`_truth` 字段，静态检查和 API 都看不到），模拟现实中 label 和真实情况不一致的情况。
原始输出见 [experiments/03-smoke/output.txt](experiments/03-smoke/output.txt)。

| 镜像 | T4 | A100 | H100 | GB300 |
|---|---|---|---|---|
| vllm:0.6.3-cu124 | FAIL → - | WARN → **PASS ✓** | PASS → PASS | FAIL → - |
| vllm:0.4.0-cu118 | WARN → **PASS ✓** | PASS → PASS | PASS → PASS | FAIL → - |
| vllm:0.6.3-cu124-arm64 | FAIL → - | FAIL → - | FAIL → - | WARN → **PASS ✓**（JIT 多花约 3 秒） |
| vllm:0.10.1-cu129 | FAIL → - | WARN → **FAIL ✗** | WARN → **FAIL ✗** | PASS → PASS |
| trtllm:0.10-a100-engine | FAIL → - | PASS → PASS | FAIL → - | FAIL → - |
| sglang:0.3.0-cu124 | FAIL → - | WARN → **PASS ✓** | PASS → **FAIL ✗** | FAIL → - |

（静态 → 实测。`-` = 静态 FAIL，不浪费 GPU 去测；✗ = 静态没看出来，实测失败；✓ = 静态有风险，实测没问题）

**3 个 ✗ 是静态检查看不到的：**
- vllm:0.10.1-cu129 @ A100/H100：`the provided PTX was compiled with an unsupported toolchain`。vLLM 用 Triton 在运行时生成 PTX，旧驱动 JIT 不了。这是 minor version compatibility 的经典坑
- sglang @ H100：`no kernel image is available`。LABEL 写了 9.0，但自带的一个算子只编了 sm_80，**LABEL 是错的**

**K8s Job 的几个设计，实测都生效了：**

| 设计 | 实测 |
|---|---|
| `podFailurePolicy`：退出码 2（不兼容）直接结束 | 3 个失败的 Job 都只有 1 个失败 Pod，原因是 `PodFailurePolicy`，没有浪费时间重试 |
| `backoffLimit: 2`：退出码 1（基础设施抖动）重试 | `--flake 1.0`：一共 3 个 Pod，以 `BackoffLimitExceeded` 结束，结论 UNKNOWN |
| 冒烟测试也占 1 张 GPU | H100 只有 2 张卡、4 个 Job：两个立刻开始，两个排队 9 秒 |
| 只缓存确定性结果 | UNKNOWN **没有覆盖**缓存里原来的 PASS |
| 缓存 key = (digest, GPU 型号, 驱动主版本) | 第二次运行 12/12 命中缓存，0 个 Job |

## Phase 4 结果：容量 API + Planner

**容量 API**（`servelab/services/capacity.py`，端口 8701）读真实集群，按调度器的算法算：已用 = 已绑定到节点、还没结束的 Pod 的 GPU requests 之和。
除了总空闲数，还会给出**单节点最大空闲**，因为一个副本不能跨节点（碎片化：两台各空 1 张，放不下一个要 2 张卡的副本）。

**Planner 的顺序**：容量（便宜，毫秒级）→ 冒烟测试（贵，占 GPU、花几秒到几十秒）。卡不够且策略是 reject 时，直接停止，不做冒烟测试。
原始输出见 [experiments/04-planner/output.txt](experiments/04-planner/output.txt)。

| 模型 | 人定的卡 | 结论 | 镜像 / 原因 |
|---|---|---|---|
| llama-3-8b-instruct | A100 × 2 | **OK** 2/2 | vllm:0.6.3-cu124，静态 WARN 但缓存里实测 PASS；节点上已缓存，拉取 0s |
| qwen2.5-7b-instruct | T4 × 2 | **OK** 2/2 | vllm:0.4.0-cu118，bf16 → fp16 |
| llama-3-70b-instruct | GB300 × 1 | **OK** 1/1 | vllm:0.10.1-cu129，从镜像仓库拉 31s |
| mistral-7b-instruct | H100 × 3，partial | **PARTIAL** 2/3 | H100 只有 2 张 |
| qwen2.5-32b-instruct | GB300 × 1 | **NO_COMPATIBLE_IMAGE** | sglang 只有 amd64 镜像，不换卡 |
| llama-3-8b-instruct（A100 被训练任务占满） | A100 × 2 | **INSUFFICIENT_GPU** | 空闲 0，列出了 3 个占卡的 Pod；跳过冒烟测试 |

**一个意外的发现**：同时提交"3 个各要 1 张卡的训练 Pod"和"1 个要 2 张卡的 Pod"，结果是要 2 张卡的那个先被调度，训练 Deployment 的第 3 个副本反而在排队。默认调度器**不保证先来先服务**，这也是 Part 1 里 gang 调度要解决的问题。

## Phase 5 结果：部署

6 个镜像都换成了**能运行的假推理服务**（`images/fake-server/`）：名字和 LABEL 不变，启动后先"加载模型" `LOAD_TIME` 秒，这期间端口不监听，和 vLLM 一样。模型加载时间按 0.1 倍缩短。

**Deployer 不重新检查容量**（检查和执行之间总有时间差），而是**以调度器为准**：部署后观察 Pod 状态，有问题就回滚。新建的部署失败就删除，更新失败就恢复成之前的版本。
原始输出见 [experiments/05-deploy/output.txt](experiments/05-deploy/output.txt)。

| 场景 | 结果 |
|---|---|
| 1. llama-3-8b @ A100（镜像已缓存） | **READY** 2/2，14s，推理请求成功 |
| 2. mistral-7b @ H100 × 3（partial） | **READY** 2/2：镜像不在节点上，先模拟从镜像仓库拉取 |
| 3a. llama-70b @ GB300，加载 30s，**没有 startupProbe** | **CRASHLOOP → 回滚**：每次都在加载中被 liveness 杀掉（约 15s），重启 3 次 |
| 3b. 同上，**加上 startupProbe**（最多等 48s） | **READY** 1/1，34s |
| 4. qwen-7b @ T4，planner 检查之后卡被抢（`--race`） | **GPU_TAKEN → 回滚**：Pod Pending(Insufficient nvidia.com/gpu) 6 秒后判定 |
| 5a. 更新 llama-8b，A100 已满，**maxSurge=1** | **GPU_TAKEN → 恢复旧版本**：新 Pod 要多一张卡；旧的 2 个副本全程在服务 |
| 5b. 同上，**maxSurge=0** | **READY**，30s：逐个替换，代价是更新期间只有 1 个副本 |
| 6. qwen-7b，加载后 OOM 崩溃（`--fail-mode crash`） | **CRASHLOOP → 回滚**，报告第 1 次失败：exit=1，日志 `CUDA out of memory` |

**做实验时修掉的 3 个真实 bug（都是常见的坑）：**

| bug | 现象 | 修法 |
|---|---|---|
| 名字不合法 | `qwen2.5-7b-instruct` 的点：Deployment 允许，Service 不允许（DNS-1035）。Deployment 建好了、Service 失败，留下半成品 | 名字转换成 `qwen2-5-7b-instruct`，原名放进 label；先建 Service 再建 Deployment；提交失败也回滚 |
| 更新后立刻报 READY | 提交更新的一瞬间，status 还是旧版本的 2/2 | 和 `kubectl rollout status` 一样，等 `observedGeneration ≥ generation` 才相信 status |
| 根因被掩盖 | 第 1 个容器 OOM 退出（exit 1），第 2 个容器在加载中被 startup probe 杀掉（137）。只看最后一次失败，只能看到 probe | 每次重启都立刻记下退出码和崩溃前日志（相当于 `kubectl logs --previous`），报告完整的失败历史；只看 Killing 事件，不看 readiness 失败 |

## Phase 6 结果：故障演练

原始输出见 [experiments/06-drills/output.txt](experiments/06-drills/output.txt)。

| 演练 | 结果 |
|---|---|
| `registry`：镜像仓库 API 30% 返回 503 | **部署成功**：17 次请求里 5 次 503，全靠重试扛过去 |
| `image-pull`：节点自己去拉镜像，`registry.internal` 不存在 | **2 秒识别 ErrImagePull → 回滚**。报错里能看到 OCI 协议的请求：`HEAD /v2/serving/trtllm/manifests/0.10-a100-engine` |
| `node-down`：停掉 H100 节点 | **88 秒恢复**，时间线见下表 |

**node-down 时间线：**

| 时间 | 事件 |
|---|---|
| 0s | `docker stop` H100 节点 |
| 0–42s | **盲区**：节点已经死了，K8s 还不知道，Pod 还显示 Ready |
| 42s | 节点 NotReady；容量 API 显示 H100 可用 0 张 |
| 73s | 42s + 30s 容忍期 → 驱逐。旧 Pod 卡在 Terminating（节点失联，没法确认它们真的停了），新 Pod 排队 |
| 73s | 新 Pod 被 nodeSelector 钉在 H100 上，**不会漂到不兼容的卡**（T4 / GB300 都是 FAIL） |
| 76s → 88s | 节点恢复 → 新 Pod 调度、加载 → 2/2 Ready |

**演练暴露并修掉的 2 个问题：**
- **容量 API 没看节点是否健康**：节点挂了，它的卡还被算成空闲。改成只统计 Ready、没被 cordon 的节点
- **默认 300 秒才驱逐**：K8s 默认给 Pod 加上 300 秒的 `not-ready` / `unreachable` 容忍，在线服务等不起，改成 30 秒

**演练揭示的设计问题（没改，记录下来）**：2 个副本都在同一台 H100 节点上，节点一挂服务就**完全中断**。副本数再多，放在同一台机器上也是单点故障。真实环境里同一种卡至少要有 2 台节点，再用 `topologySpreadConstraints` 把副本分散开。

## 架构

```text
deploy 请求 ─▶ ① Resolver ─▶ ② CompatChecker ─▶ ③ Planner ─▶ ④ Deployer
                  │                │                │             │
           Mock Model/Image   兼容性矩阵(SQLite)   K8s API        K8s API
           Registry API       + 冒烟测试 Job       读剩余 GPU     建 Deployment
```

详细设计见 [docs/DESIGN.md](docs/DESIGN.md)：业界知识、mock API 格式、兼容规则、GPU 不够时的处理、每个阶段的 prompt 和检查题。

## 进度

- [x] Phase 0：异构假 GPU 集群（`cluster/`），13/13 项检查通过
- [x] Phase 1：Mock Model / Image Registry API（`services/registry.py`）+ Resolver（`resolver.py`），12 个测试通过
- [x] Phase 2：静态兼容检查 + 单元测试（`compat/static.py`），42 个测试通过，其中 24 格矩阵是手算的期望值
- [x] Phase 3：冒烟测试 Job + 兼容性矩阵缓存（`compat/smoke.py`），抓出 3 个静态检查看不到的隐藏缺陷
- [x] Phase 4：容量 API（`services/capacity.py`，实时读集群）+ Planner（`planner.py`），6 个场景全部符合预期
- [x] Phase 5：Deployer（`deploy/`）+ 假推理服务（`images/fake-server/`），7 个场景全部符合预期，修了 3 个真实 bug
- [x] Phase 6：端到端 CLI + 3 个故障演练（`drills.py`），修了 2 个只有节点故障才会暴露的问题
- [x] 整理代码结构：所有代码收进 `servelab/` 包，一个命令行入口，配置只写一处
- [x] 面试手册（[`docs/interview.md`](docs/interview.md)）：13 个主题 + 12 道追问，数字全部来自真实实验
- [x] 模拟面试 #1：SRE 视角（[`docs/mock-interview-2026-12-12.md`](docs/mock-interview-2026-12-12.md)），6.5/12

## 关键实验场景（Phase 4–6 要验证的）

| 场景（卡型都由 placement 指定） | 期望结果 |
|---|---|
| A100 × 2 副本，空集群 | 部署到 worker2 |
| T4，镜像有 cu124 和 cu118 | 自动挑 cu118（驱动 470 跑不了 cu124），提示 bf16 → fp16 |
| GB300，只有 amd64 镜像 | FAIL：platform 不匹配，不换卡 |
| H100 × 3 副本（只有 2 张） | `reject`：need=3 free=2；`partial`：先起 2 个 |
| A100 已被别的 Pod 占满 | 返回 INSUFFICIENT_GPU，并列出占用的 Pod |
| 模型加载 120s，但没有 startupProbe | CrashLoop → 加上 probe 后恢复 |
| 滚动更新时没有空闲 GPU | `maxSurge: 0` 才能完成更新 |

结果填在这里，原始输出放在 `experiments/*/output.txt`。

## 环境

| 组件 | 版本 |
|---|---|
| Host | Apple Silicon arm64 |
| kind / K8s | 沿用 ml-scheduling-lab（K8s v1.35.8） |
| Python | 3.11（FastAPI、kubernetes client、pytest） |

## 目录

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
