# 面试手册：模型镜像调度与部署（ML Serving Lab）

> 所有数字都来自真实实验（`experiments/*/output.txt`）。
> 实验环境：本地 kind 集群，4 台工作节点假装成 4 种 GPU 机器：T4、A100、H100、GB300。
> 这是 Part 1（训练任务调度，`../ml-scheduling-lab`）的续篇。

**怎么用这份手册**
1. 先看"名词小词典"；
2. 每一节先记**一句话**，再看**面试这样说**，用自己的话讲出来；
3. 最后的"追问题库"用来自测，先自己答，再看参考答案。

---

## 名词小词典

| 名词 | 大白话 |
|---|---|
| **镜像（image）** | 打包好的运行环境：推理框架 + CUDA + Python 包。十几 GB |
| **tag / digest** | tag 是名字（`vllm:0.6.3-cu124`），可以被改指向别的镜像；digest 是内容的指纹（`sha256:...`），内容变了它就变 |
| **LABEL** | 写在镜像里的键值对，用来记录"里面装了什么"（CUDA 版本、编译了哪些 GPU 架构） |
| **SBOM** | 镜像里所有软件包的清单，像食品的配料表 |
| **Compute Capability（SM）** | GPU 架构的版本号。T4=7.5，A100=8.0，H100=9.0，GB300=10.3 |
| **SASS / PTX** | SASS 是针对某种 GPU 编译好的机器码；PTX 是中间码，驱动可以现场编译（JIT）成新架构的机器码 |
| **minor version compatibility** | CUDA 11 以后，同一个主版本内，旧驱动基本也能跑新一点的 CUDA 程序（12.2 驱动跑 12.4 程序），但有例外 |
| **GFD** | GPU Feature Discovery，自动给节点打上 GPU 型号、驱动版本等 label |
| **device plugin** | 向 K8s 汇报"这台机器有几张 GPU"，并把 GPU 挂进容器 |
| **taint / toleration** | 节点上挂"闲人免进"的牌子 / Pod 手里的通行证 |
| **冒烟测试** | 真的跑一下，看能不能用。我们用 K8s Job 来做 |
| **兼容矩阵** | 冒烟测试结果的记录本：哪个镜像在哪种卡 + 驱动上实测能不能跑 |
| **startupProbe / readinessProbe / livenessProbe** | 启动检查 / 能不能接流量 / 还活着吗 |
| **TOCTOU** | 检查时和使用时状态不一样：检查时有空卡，部署时卡被抢了 |

---

## 0. 项目开场（60 秒）

> "大模型推理服务部署有两个难点。第一是**兼容性**：深度学习镜像和硬件强相关，CUDA 版本、驱动、GPU 架构、CPU 架构，任何一个对不上都跑不起来。第二是**资源**：GPU 贵又少，经常不够用。
>
> 我在本地用 kind 搭了一个异构的假 GPU 集群，4 台节点分别假装成 T4、A100、H100、GB300，然后做了一个完整的部署流水线：**找镜像 → 检查兼容 → 检查容量 → 部署 → 监控和回滚**。用什么卡由人决定，系统负责找到能在这种卡上跑的镜像，确认卡够不够，再部署上去。
>
> 兼容性检查分两层：先用镜像和节点的 label 做**静态检查**，再用 K8s Job 做**冒烟测试**，结果缓存进 SQLite。实验里冒烟测试抓出了 3 个静态检查看不到的问题。部署这一层，我实测了 startupProbe、GPU 满了时的滚动更新、节点宕机这些场景，修掉了 5 个只有在真实集群上才会暴露的 bug。"

---

## 1. 镜像里的依赖信息，业界怎么存？

**一句话**：三层信息存在三个地方：CPU 架构在 manifest 里，GPU 软件栈在 LABEL 里，Python 包在 SBOM 里。节点那一侧由 GFD 自动打 label，两边对比就是兼容性检查。

| 层 | 例子 | 存在哪 |
|---|---|---|
| CPU 架构 | amd64 / arm64 | OCI manifest index 的 `platform` 字段（多架构镜像） |
| GPU 软件栈 | CUDA 12.4、编译了 sm_80/sm_90 | 镜像 LABEL / 环境变量，比如 NVIDIA 官方镜像的 `NVIDIA_REQUIRE_CUDA`（容器启动时 NVIDIA Container Toolkit 会拿它和驱动比较） |
| Python 包 | vllm==0.6.3 | SBOM，作为 OCI artifact 挂在镜像 digest 旁边，通常还会签名 |

**面试这样说**
> "镜像的依赖信息在 CI 构建时写进 LABEL，最好是自动抽取，比如构建完运行 `torch.cuda.get_arch_list()`，而不是靠人手写。push 到镜像仓库时触发 webhook，把 LABEL 抽进元数据库，方便按条件搜索。节点那一侧，GFD 会自动打上 GPU 型号、compute capability、驱动版本这些 label。我的项目里，镜像元数据库用 JSON 模拟，但镜像里的 LABEL 是真的写进去了，`docker inspect` 能看到；节点上的镜像缓存也是真的，读的是 K8s 的 `node.status.images`。"

**加分点**：拉镜像失败的报错里能看到 OCI 协议：`HEAD https://registry.internal/v2/serving/trtllm/manifests/0.10-a100-engine`。拉镜像的第一步就是请求这个 manifest。

---

## 2. 兼容性检查：有哪些规则？

**一句话**：7 项检查，分硬件层和模型层。驱动和 GPU 架构的规则最容易出错。

| 检查 | 规则 | 实验里的例子 |
|---|---|---|
| platform | CPU 架构要在镜像的 platforms 里 | amd64 镜像放到 GB300（Grace CPU 是 arm64）→ `exec format error` |
| driver | 驱动支持的 CUDA ≥ 镜像 CUDA → 通过；主版本相同 → 警告；主版本不同 → 失败 | T4 驱动 470（CUDA 11.4）跑 CUDA 12.4 镜像 → 失败 |
| arch | 有同主版本、次版本 ≤ 节点的 SASS → 通过；只有 PTX → 警告（JIT，第一次启动慢）；都没有 → 失败 | 只编了 sm_90 + PTX 的镜像，在 GB300（10.3）上能跑，JIT 多花约 3 秒 |
| engine | TensorRT engine 绑定 GPU 型号 | A100 上 build 的 engine 不能在 H100 上用 |
| framework | 框架一致、版本够新 | |
| dtype | bf16 要 ≥ 8.0，fp8 要 ≥ 8.9 | T4 不支持 bf16 → 降级为 fp16 |
| memory | 单卡显存 × 每副本卡数 ≥ 需求；不够就找量化版本 | |

**面试这样说**
> "我把结果分成三种：PASS、WARN、FAIL。WARN 是能跑但有风险或代价，比如靠 minor version compatibility 跑，或者 PTX 要 JIT。所有检查都跑完再返回，不在第一个失败就停，方便人一次看清全部问题。一个有意思的对比：T4 卡在**驱动太旧**，GB300 驱动最新，卡在 **CPU 架构和 SM 架构**，正好是两个方向的问题。"

---

## 3. 为什么静态检查不够？为什么不直接用 K8s 的 nodeAffinity？

**一句话**：静态检查只和 label 一样可靠；nodeAffinity 只能做简单匹配，表达不了版本规则。

**实验结果**：冒烟测试抓出了 3 个静态检查看不到的问题：

| 组合 | 静态 | 实测 | 原因 |
|---|---|---|---|
| vllm cu129 @ A100 / H100 | WARN | **FAIL** | `the provided PTX was compiled with an unsupported toolchain`：Triton 在运行时生成 PTX，旧驱动 JIT 不了。minor version compatibility 不覆盖 JIT |
| sglang @ H100 | PASS | **FAIL** | LABEL 写了 9.0，但自带的一个算子只编了 sm_80。**LABEL 是错的** |

**为什么不让 K8s 直接检查**：nodeAffinity 只支持 `In / NotIn / Exists / Gt / Lt`，而且 `Gt/Lt` 只能比较整数。`12.2 ≥ 12.4` 这种版本比较、"同主版本给警告"、"用 PTX 时驱动要够新"这种跨字段的规则都写不出来。

**面试这样说**
> "复杂的判断放在平台层用代码做，最后翻译成简单的 `nodeSelector: gpu.product=A100` 交给 K8s。静态检查快、便宜，但 label 可能是错的，所以再用冒烟测试校验，结果缓存下来。两者配合：静态检查判定 FAIL 的组合直接跳过，不浪费 GPU 去测。"

---

## 4. 冒烟测试为什么用 K8s Job？Job 怎么配置？

**一句话**：Job 天然适合"跑一次、看结果"。关键是区分"不兼容"和"基础设施抖动"。

| 配置 | 为什么 | 实测 |
|---|---|---|
| 退出码约定：0 = 兼容，1 = 基础设施问题，2 = 不兼容 | 两种失败的处理方式不同 | |
| `podFailurePolicy`：退出码 2 → 直接结束 Job | 不兼容是确定性的，重试没用 | 3 个不兼容的 Job 都只有 1 个失败 Pod，原因 `PodFailurePolicy` |
| `backoffLimit: 2` | 退出码 1 才重试 | 注入 100% 故障：3 个 Pod，`BackoffLimitExceeded` |
| `restartPolicy: Never` | podFailurePolicy 要求的；用 OnFailure 的话容器在 Pod 内重启，Job 看不到"Pod 失败" | |
| 申请 1 张 GPU | 不申请的话 device plugin 不会把 GPU 挂进容器，测试结果没意义 | H100 只有 2 张卡、4 个 Job：两个立刻开始，两个排队 9 秒 |
| termination message | 结果写进 `/dev/termination-log`，K8s 放进 Pod 状态，不用翻日志 | |

---

## 5. 兼容矩阵（缓存）怎么设计？

**一句话**：把"跑过才知道"的结果记下来，下次不用再跑。

- **key = (镜像 digest, GPU 型号, 驱动主版本)**：三样任何一样变了，结论都可能变
  - 用 digest 不用 tag：tag 可以被改指向别的镜像
  - 驱动放进 key：节点升级驱动后旧结果自动失效，不需要手动清理
- **只缓存确定性结果**：超时、网络抖动不缓存。实测注入 100% 故障后，结论是 UNKNOWN，**没有覆盖**缓存里原来的 PASS
- 实测：第二次跑 12/12 命中缓存，0 个 Job

**面试这样说**
> "业界叫镜像认证（qualification）：新镜像在每种卡上过一遍测试，结果进数据库，只有认证过的组合才允许上生产。NVIDIA 官网的 Support Matrix 本质上是同一种东西。"

---

## 6. 容量：怎么算"还剩几张卡"？

**一句话**：按 requests 算，不按实际用量；只看健康的节点；一个副本不能跨节点。

- **已用 = 已经绑定到节点、还没结束的 Pod 的 GPU requests 之和**（Part 1 实验 2 的结论：调度器只看 requests）
- **碎片化**：两台节点各空 1 张，总空闲是 2，但一个要 2 张卡的副本**放不下**。所以容量 API 除了总空闲数，还返回"单节点最大空闲"
- **节点健康**：node-down 演练发现，节点挂了它的卡还被算成空闲。改成只统计 Ready、没被 cordon 的节点
- **更新部署时排除自己**：模型已经占着 2 张卡，更新时这 2 张卡会被替换，不能算成"别人占着"

**检查的顺序**：先查容量（毫秒级），再做冒烟测试（几秒、占一张卡）。卡不够、策略是 reject 时直接停止，不浪费 GPU。

**意外发现**：同时提交"3 个各要 1 张卡的 Pod"和"1 个要 2 张卡的 Pod"，结果要 2 张卡的先被调度。**默认调度器不保证先来先服务**，这也是 Part 1 里 gang 调度要解决的问题。

---

## 7. 检查通过了，部署时卡被抢了怎么办？（TOCTOU）

**一句话**：检查之后再检查也消除不了时间差。以调度器为准，部署后观察结果。

**实验**：planner 检查时 T4 空闲 4 张；检查之后模拟别人抢走全部 4 张；部署后 Pod Pending(`Insufficient nvidia.com/gpu`)，**6 秒后判定 GPU_TAKEN 并回滚**。

**面试这样说**
> "planner 的检查只是预估。真正的分配由调度器原子性地完成，部署后监控 Pod 的 Pending 原因来发现竞争，再按策略处理：reject 就回滚，partial 就保留已经起来的副本。要强保证的话，用 Kueue 这类准入系统先预留配额，或者 Volcano 的资源预留。"

---

## 8. 部署：probe 怎么配？

**一句话**：大模型加载慢，必须有 startupProbe，否则 liveness 会在加载完之前把容器杀掉。

| 实验 | 结果 |
|---|---|
| 70B 模型加载 30s，**没有 startupProbe**（liveness 约 15s 判定失败） | 每次都在加载中被杀，重启 3 次 → CrashLoopBackOff → 回滚 |
| 加上 startupProbe（最多等 48s = 加载时间 × 1.5） | 34s Ready |

| probe | 失败后果 |
|---|---|
| startupProbe | 成功之前，另外两个 probe 不会开始检查；超过阈值就杀容器 |
| readinessProbe | **摘掉流量**，容器继续运行 |
| livenessProbe | **杀掉容器重启** |

注意：K8s 做的是**重启容器**（同一个版本反复试），**回滚版本**是平台（我们的 deployer）做的。

---

## 9. GPU 满了，怎么滚动更新？

**一句话**：GPU 满的时候，"不中断服务"和"能完成更新"只能二选一。

| 设置 | 行为 | 实测（A100 已满） |
|---|---|---|
| `maxSurge: 1, maxUnavailable: 0` | 先起新的再删旧的，**一个都不能少** | 新 Pod 要多一张卡 → Pending → 更新卡住 → 回滚；**旧的 2 个副本全程在服务** |
| `maxSurge: 0, maxUnavailable: 1` | 先删旧的再起新的 | 30s 完成更新，代价是更新期间只有 1 个副本（`ready=1/2`） |

**面试这样说**
> "默认的 maxSurge 是 25%，向上取整，至少会多起 1 个 Pod，所以需要多一张 GPU。GPU 紧张时改成 maxSurge=0，代价是更新期间容量下降。两个都要的话，就要预留一张空卡。"

---

## 10. 怎么排查 CrashLoop？退出码说明什么？

**一句话**：先看退出码判断是谁干的，再看日志或事件。根因常常在第一次失败里。

| 退出码 | 含义 | 去看哪里 |
|---|---|---|
| 1 | 程序自己出错退出 | **日志**（`kubectl logs --previous`） |
| 137 = 128 + 9（SIGKILL） | 被强制杀掉：probe 失败，或者内存超 limit（reason=`OOMKilled`） | **事件** |
| 143 = 128 + 15（SIGTERM） | 被礼貌地请求退出：删除 Pod、滚动更新 | |

**常考细节**：**GPU 显存不够**是 PyTorch 抛异常，程序自己退出，exit 1，日志里有 `CUDA out of memory`；**内存超 limit** 是内核直接杀进程，exit 137 + `OOMKilled`，日志往往什么都来不及打印。前者要换卡或者用量化版本，后者要调大 `limits.memory`。

**实验里踩的坑**：第 1 个容器 OOM 退出（exit 1），第 2 个容器还在加载中，就被 startup probe 杀了（137）。`kubectl logs --previous` 只能看到上一个容器，**根因被掩盖了**。修法：每次重启都立刻记下退出码和日志，报告完整的失败历史。

---

## 11. 节点挂了会怎样？

**一句话**：约 40 秒发现，再等容忍期后驱逐；所有副本在同一台节点上 = 单点故障。

| 时间 | 事件 |
|---|---|
| 0s | 停掉 H100 节点 |
| 0–42s | **盲区**：节点死了，K8s 还不知道 |
| 42s | 节点 NotReady |
| 73s | 42s + 30s 容忍期 → 驱逐；旧 Pod 卡在 Terminating，新 Pod 排队 |
| 88s | 节点恢复 15 秒后 2/2 Ready |

**要点**
- K8s **默认等 300 秒**才驱逐（自动给 Pod 加的 `not-ready` / `unreachable` 容忍）。在线服务改成 30 秒
- 旧 Pod 卡在 Terminating：节点失联，没人能确认容器真的停了，K8s 不敢直接删
- **兼容性**：新 Pod 被 nodeSelector 钉在 H100 上，只会等 H100。如果只申请 GPU 数量、不限定型号，它可能漂到 T4 或 GB300 上，两个都不兼容
- **单点故障**：2 个副本都在同一台 H100 节点上，节点一挂服务完全中断。同一种卡至少要 2 台节点，再用 `topologySpreadConstraints` 分散副本

---

## 12. 集群重启会丢数据吗？

**一句话**：不会。所有状态存在 etcd 里，组件本身不存状态。

**实验**：放一个占 2 张 H100 的 Pod 和一个排队的 Pod，然后 `docker restart` 整个集群。结果 label、GPU 数量、taint 都在；运行中的 Pod 回到原节点（重启次数 +1）；排队的 Pod 还在排队。

---

## 13. 我修过的 bug（展示工程能力）

| bug | 现象 | 修法 |
|---|---|---|
| 名字不合法 | `qwen2.5` 的点：Deployment 允许，Service（DNS-1035）不允许，留下半成品 | 名字转换；先建 Service；提交失败也回滚 |
| 更新后立刻报 READY | 提交更新的瞬间，status 还是旧版本的 | 等 `observedGeneration ≥ generation`，和 `kubectl rollout status` 一样 |
| 根因被掩盖 | 只看最后一次失败，看到的是 probe，看不到 OOM | 记录每次重启的退出码和日志 |
| 容量没看节点健康 | 节点挂了，卡还算空闲 | 只统计 Ready、没被 cordon 的节点 |
| 驱逐太慢 | 默认 300 秒 | 容忍时间改成 30 秒 |

---

## 追问题库（先自己答，再看参考答案）

**Q1. 为什么生产环境部署要用 digest 而不是 tag？**
> tag 可以被重新指向别的镜像，同一个 tag 今天和明天拉到的可能不一样。digest 是内容的哈希，内容不变它就不变，能保证每个节点、每次部署用的是同一份东西。我们的兼容矩阵 key 也用 digest。

**Q2. 驱动 535 能跑 CUDA 12.4 的镜像吗？**
> 一般能，靠 minor version compatibility：同主版本 12，驱动满足 12.x 的最低要求即可。但有例外：需要 PTX JIT 的情况不行。比如 Triton 运行时生成的 PTX，旧驱动编译不了，报 `unsupported toolchain`。我的实验里 vllm cu129 在驱动 535 和 550 上就是这么失败的。

**Q3. 镜像只编译了 sm_80，能在 A100、L40S、H100 上跑吗？**
> A100（8.0）能。L40S（8.9）能，同主版本内，低次版本的机器码可以在高次版本上运行。H100（9.0）不行，主版本不同；除非镜像里带了 PTX，驱动可以现场编译，但第一次启动会慢。

**Q4. 冒烟测试的 Job 不申请 GPU 会怎样？**
> device plugin 只在申请了 `nvidia.com/gpu` 的情况下才把 GPU 挂进容器。不申请的话容器里根本没有 GPU，测试会因为"没有 GPU"而失败，结果没意义。而且如果它偷偷用了 GPU，调度器的账就对不上了。

**Q5. readiness 和 liveness 失败有什么区别？**
> readiness 失败只是摘掉流量，容器继续运行；liveness 失败会杀掉容器重启，次数多了进入 CrashLoopBackOff。

**Q6. 为什么不在 planner 里多检查几次容量，来避免卡被抢？**
> 检查和执行之间总有时间差，检查多少次都消除不了。以调度器为准：部署后观察 Pending 原因。要强保证就用 Kueue 这类准入系统先预留配额。

**Q7. 节点挂了，Pod 多久会被重新调度？怎么加快？**
> 节点控制器约 40 秒标记 NotReady，再等 Pod 的 `not-ready` / `unreachable` 容忍时间（默认 300 秒）后驱逐。在线服务可以把容忍时间调短，我用的是 30 秒，实测 73 秒驱逐。调得太短的话，网络抖一下就会误驱逐，这是要权衡的。

**Q8. GPU 满了，滚动更新怎么做？**
> 默认 maxSurge 至少会多起 1 个 Pod，需要多一张卡，会卡住。改成 maxSurge=0、maxUnavailable=1，先删后起，代价是更新期间少一个副本。

**Q9. 退出码 137 一定是 OOM 吗？**
> 不一定。137 只说明进程被 SIGKILL 杀掉了，可能是 probe 失败，也可能是内存超 limit。要看 reason：`OOMKilled` 才是内存问题。另外 GPU 显存不够是 exit 1，不是 137。

**Q10. 静态检查和冒烟测试，为什么不只做其中一个？**
> 只做静态检查：label 错了也查不出来，我的实验里有 3 个组合静态检查说能跑、实测跑不了。只做冒烟测试：每个组合都要占一张 GPU、花几秒到几十秒，太贵。所以静态检查先过滤，冒烟测试确认，结果缓存。

**Q11. 为什么卡型由人选，而不是系统自动选？**
> 选卡涉及成本、配额、业务优先级，这些是人的决策。系统负责在人选定的卡上找兼容的镜像、检查容量、部署，不够就把原因说清楚，不偷偷换卡。自动选卡（换卡型、换量化版本、抢占低优先级任务）可以作为下一步，但要有明确的策略和审计。

**Q12. 这个项目有哪些局限？**
> 见下一节。主动讲局限，比被问出来好。

---

## 局限与下一步（主动讲）

**局限**
- 没有真 GPU：GPU 数量是假的扩展资源，CUDA 能不能跑是用规则模拟的（`servelab/compat/fake_runtime.py`）
- 冒烟测试运行的是模拟脚本，不是候选镜像本身
- 镜像元数据库用 JSON 模拟；没有真的镜像仓库
- 每种卡只有一台节点，没法演示跨节点的高可用

**下一步**
- 本地起一个 `registry:2`，Mock API 改成通过 OCI 协议读 manifest → config → LABEL
- 用 informer（list + watch）代替每次请求都 list 一遍
- 把 planner 做成 kube-scheduler 的插件或者 Scheduler Extender
- 用 Kueue 做配额和准入，解决 TOCTOU
- 写成 CRD + Operator（`ModelDeployment`），用 reconcile 循环代替一次性脚本
- 模型权重和镜像分开：KServe 的 modelcar，或者 K8s 的 ImageVolume
- 按推理指标（排队请求数、KV cache 使用率）做 HPA
