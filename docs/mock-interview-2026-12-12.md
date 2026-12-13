# 模拟面试记录：SRE 视角（2026-12-12）

- **形式**：英文，3 个大问题，每题追问 2～3 层
- **面试官视角**：SRE（可靠性、故障处理、变更管理、可观测性）
- **素材**：本项目的真实实验（`experiments/05-deploy`、`experiments/06-drills`）

## 总评

| 问题 | 主题 | 得分（满分 4） |
|---|---|---|
| Q1 | 节点宕机的故障处理 | 2 |
| Q2 | GPU 驱动升级的变更管理 | 2.5 |
| Q3 | SLI / SLO 和告警 | 2 |
| **合计** | | **6.5 / 12** |

**结论**：方向感是对的，几个关键概念答出来了（cordon / drain、minAvailable、p99 延迟、降级服务），但**回答太短、停在"应该做什么"，没讲到"具体怎么做"**。面试官问"how exactly"的时候，需要说出机制的名字、命令、数字。

**做得好的地方**
- 被提示后能马上调整方向：从看 Pod 日志转到看节点
- cordon / drain 的区别和先后顺序答得准确
- 想到了**降级服务**（限流、换小模型），这是真正的 SRE 思维
- 不知道就直接说不知道，没有乱编

**最需要改进的 3 点**
1. **用这套顺序回答故障题：影响 → 止血 → 定位 → 预防**（Impact → Mitigate → Diagnose → Prevent）。第一句先讲用户受到了什么影响
2. **用自己项目里的数字**：42s、73s、88s、A100 上 PASS、2 张空闲卡……面试官最想听的就是这些
3. **指标要从用户视角出发**：SLI 衡量的是用户的体验，不是节点健不健康

---

## Q1：节点宕机（H100 节点挂了，两个副本都在上面）

### 主问题
> Walk me through what the user actually experienced during those first 73 seconds, and what you would do in the first few minutes after you got paged.

**你的回答**：认为时间线有问题；先看 Pod 日志，然后在节点上手动重启，再把 Pod 重新分配出去，最后把整个过程写成文档。

### 追问 1a：节点已经挂了，`kubectl logs` 还能用吗？用户在前 40 秒看到的是什么？
**你的回答**：首先要看的信号应该是节点，所以去看节点的日志；用户会收到服务报错。

### 追问 1b：止血（没有备用的 H100）和预防
**你的回答**：(1) 把 H100 的硬件迁移到其他还活着的节点上；(2) 不要把所有副本放在同一台节点上。

### 追问 1c：要不要临时切到 A100？具体用什么机制分散副本？
**你的回答**：(1) 检查模型和 GPU 的兼容性，风险是服务会有延迟；(2) 第二个副本应该自动变成主副本。具体的机制想不起来了。

### 点评
| 要点 | 情况 |
|---|---|
| 从 Pod 转向节点 | ✅ 被提示后转了 |
| `kubectl logs` 在节点挂掉时不能用 | ❌ 没有说出来 |
| 前 40 秒用户看到的是**超时**，不是报错 | ❌ 只说了"报错" |
| 止血：由人决定临时切到 A100 | ⚠️ 说了要检查兼容性，但没有用上项目里已有的数据 |
| 分散副本的机制 | ❌ 没想起来 |
| "第二个副本自动变成主副本" | ❌ **概念错误**：两个副本是同时在服务的（都是 active），Service 把流量分给它们，没有主备之分 |

### 参考答案
> **Impact.** For the first ~40 seconds Kubernetes still thought the pods were Ready, so the Service kept sending traffic to dead pod IPs. Users saw **connection timeouts**, the slow and painful kind of failure, not fast errors. Around 42s the node was marked NotReady, the pods were removed from the Service endpoints, and there were **zero endpoints**, so users got immediate 503s. Because both replicas were on the same node, this was a **full outage** of mistral until recovery at 88s.
>
> **Diagnose.** `kubectl logs` goes through the kubelet on that node, so it fails or times out. Instead I'd look at `kubectl describe node` (conditions, last heartbeat), node events, and the cloud or BMC console to see whether the machine is down, rebooting, or network-partitioned.
>
> **Mitigate.** There is no other H100, so I'd consider a human-approved temporary move to A100. My compat matrix already shows `vllm:0.6.3-cu124` **PASSED** on A100 with driver 535, 80 GB of memory fits a 7B model, bf16 is supported, and the A100 node had 2 free GPUs. The risks I'd accept: different performance and cost, and taking capacity that other teams might need. I'd also post on the status page and escalate to the hardware team.
>
> **Prevent.** Spread the replicas with `topologySpreadConstraints` (or `podAntiAffinity`) on `kubernetes.io/hostname`. With only **one** H100 node, a hard rule (`whenUnsatisfiable: DoNotSchedule`) leaves the second replica **Pending forever**. So either use the soft rule (`ScheduleAnyway`), or, better, fix capacity: **N+1**, at least two nodes for each GPU type that serves production traffic. Add a PDB and an alert for "service has 0 ready endpoints".

---

## Q2：A100 节点的驱动从 535 升级到 570

### 主问题
> How would you plan and roll out this driver upgrade safely?

**你的回答**：先用一个副本做实验，验证这次版本升级，直到稳定为止。

### 追问 2a：驱动装在节点上，不是装在容器里。升级前怎么处理正在运行的 Pod？用户会受到什么影响？
**你的回答**：kubectl 有一种机制，可以一步步让节点上线、下线；用户只能等。

### 追问 2b：cordon 和 drain 的区别、防止 drain 一次赶走所有副本的对象、怎样做到零停机
**你的回答**：cordon 是不让调度器再往这台节点上放新 Pod；drain 也会这样做，同时把节点上已有的 Pod 全部赶走。顺序是先 cordon 再驱逐。可以设置 `minAvailable: N`。另外可以降级服务：换小模型，或者用限流减少请求。

### 追问 2c：升级后兼容矩阵会怎样？planner 会不会悄悄换了镜像？
**你的回答**：(1) 下次运行时矩阵会更新。这是坏事，应该更新版本的时间戳；(2) 部署前先做测试。

### 点评
| 要点 | 情况 |
|---|---|
| 金丝雀思路 | ✅ 方向对，但驱动是**节点级**的，金丝雀要按节点做，不能按副本做 |
| cordon 和 drain 的区别和顺序 | ✅ 准确 |
| PodDisruptionBudget / `minAvailable` | ✅ 说出了字段名，对象名是被提示的 |
| 降级服务 | ✅ 好答案 |
| 零停机需要**先在别处准备好容量** | ❌ 没有说 |
| 只有一台节点时，PDB 会让 drain **一直卡住** | ❌ 没有说 |
| 矩阵的 key 包含 `driver_major` → **自动失效** | ❌ **理解反了**：这是好事，而且正是当初设计这个 key 的目的 |
| 镜像会悄悄变化：要把 digest 钉死，换镜像必须走审批 | ⚠️ 只说了"先测试" |

### 参考答案
> **Plan.** The driver is node-level, so the canary is a **node**, not a replica. I'd upgrade one node of the pool first. With a single A100 node, that node *is* the whole pool, so I'd ask for a second node before I start.
>
> **Before draining.** Add capacity first: scale `llama-3-8b-instruct` up on other compatible GPUs, or bring up a temporary A100, so traffic has somewhere to go. A PDB with `minAvailable: 1` keeps `drain` from evicting both replicas at once. But note that if the evicted pod can't be scheduled anywhere, `drain` **blocks**, and that's the PDB working as designed. If there's truly no spare capacity, plan a maintenance window and degrade gracefully (rate limit, smaller model).
>
> **Steps.** `cordon` → `drain --ignore-daemonsets` → upgrade the driver and reboot → check the node's labels (`cuda.driver.major=570`) → run smoke tests on the new driver → `uncordon` → watch the SLOs → continue to the next node.
>
> **Compat matrix.** The key includes `driver_major`, so every A100 result becomes a **cache miss**, and that's **by design**: results proven on 535 are not trusted on 570. The cost is that smoke tests have to run again (each needs a free GPU), so I'd run them right after the upgrade instead of during the next deploy.
>
> **Image drift.** If `vllm:0.10.1-cu129` now passes, the planner might pick it on the next routine deploy, which would be an unreviewed image change hiding inside a driver change. **One change at a time:** pin the image digest per model, show a diff when the planner wants a different image, and require approval plus a canary for that.

---

## Q3：SLI / SLO 和告警

### 主问题
> What SLIs would you define for an LLM inference service, and what would your SLO look like?

**你的回答**：做一个定时检查所有节点的任务；节点挂了就通知 SRE，告诉他是哪个节点。SLI 用集群的可用性，SLO 是整个节点系统 1% 的出错时间。

### 追问 3a：SLI 应该衡量谁的体验？在哪里测量？LLM 有哪些延迟类的信号？
**你的回答**：(1) SLI 应该放在 Pod 上，不能只放在节点上；(2) 信号是 p99 可用性，或者对用户的响应时间和延迟。

### 追问 3b：错误预算怎么变成告警？怎样在几秒内发现"用户拿不到响应"？
**你的回答**：(1) 根据 SLO 对错误率告警，不用 1 分钟，可以用 1 天；(2) 用 watchdog 检查服务器的健康状态。

### 点评
| 要点 | 情况 |
|---|---|
| 指标从用户视角出发 | ❌ 一开始从节点出发；追问后改成 Pod，还差一步：应该在**入口**（网关或 ingress）测量 |
| p99 延迟 | ✅ |
| LLM 特有的指标：TTFT、每个 token 的生成时间 | ❌ 没有说 |
| 按错误率告警，不能用 1 分钟 | ✅ 方向对 |
| 用 1 天的窗口 | ❌ **太慢**：完全宕机的话，3.6 小时就能耗尽整个月的预算 |
| 燃烧率（burn rate）告警 | ❌ 没有说 |
| 黑盒探测（synthetic probe） | ⚠️ watchdog 的方向对，但要说清楚：**从外部发真实请求** |

### 参考答案
> **SLIs: measure the user's experience where the request enters**, at the gateway or ingress (or with a client-side or synthetic probe), not on the node. Node health is a *cause*. It's useful for diagnosis and tickets, but it shouldn't page anyone on its own.
> - **Availability:** good requests / all requests (non-5xx, not timed out, non-empty output)
> - **Latency for LLMs:** **TTFT** (time to first token, what users feel in chat), **TPOT / inter-token latency** (streaming speed), plus end-to-end latency and queue time
>
> **SLO:** 99.5% of requests succeed **and** TTFT < 2s, over 30 days. That gives an error budget of 0.5%, which is about **3.6 hours of full outage per month**.
>
> **Alerting: multi-window burn-rate alerts** (from the Google SRE Workbook), not raw thresholds:
> - page if the budget burns at **14.4×** over 1h (confirmed over 5m), meaning 2% of the monthly budget is gone in 1 hour
> - page if it burns at **6×** over 6h
> - open a ticket if it burns at **1×** over 3 days
> A one-minute threshold is too noisy. A one-day window is far too slow, because a full outage would burn through the month's budget in 3.6 hours.
>
> **Closing the 42s blind spot:** a **blackbox / synthetic probe** that sends a real tiny completion request through the ingress every ~10s and alerts after 2–3 failures. It catches "users can't get answers" without waiting for Kubernetes. Also alert immediately when **ready endpoints = 0** for a serving model.

---

## 要背下来的词汇

| 词 | 一句话 |
|---|---|
| cordon / drain / uncordon | 不再往节点上放新 Pod / 赶走节点上的 Pod / 恢复调度 |
| PodDisruptionBudget (PDB) | 主动驱逐（drain）时，保证至少留 N 个副本 |
| topologySpreadConstraints / podAntiAffinity | 把副本分散到不同节点或不同可用区 |
| N+1 | 坏掉一台机器之后，容量仍然够用 |
| endpoints | Service 背后"当前 Ready 的 Pod"列表 |
| TTFT / TPOT | 首个 token 的等待时间 / 每个 token 的生成时间 |
| error budget / burn rate | 允许出错的额度 / 额度消耗的速度 |
| blackbox (synthetic) probe | 从外部模拟真实用户发请求 |
| canary | 先在一小部分上验证（升级驱动时按**节点**做） |

## 英文表达小提示

- 开头先给结论，再展开：*"First, the user impact: ... Then I'd mitigate by ... Root cause ... To prevent it ..."*
- 不确定的时候：*"I don't remember the exact name, but the idea is to spread replicas across hostnames so that one node failure can't take out all of them."* 说出原理，也能拿到大部分分数
- 用项目数字给自己加分：*"In my drill, it took 42 seconds for the node to go NotReady, and 73 for eviction."*

## 下次练习建议

1. 重新用英文口述上面 3 题的参考答案，每题控制在 2 分钟内
2. 重点补上 `interview.md` 里没有的内容：PDB、topologySpread、burn-rate 告警、TTFT
3. 下次模拟面试换一个视角，比如 **ML 平台工程师**（偏调度和兼容性设计），或者换成**系统设计题**

---

# 口语版参考答案（面试时可以直接这样说）

> 上面的参考答案偏书面，这里是**讲出来的版本**：句子短，用 "I'd"、"so"、"honestly" 这类口语词，每一层追问对应一段，每段 30 秒左右。
> 用法：先读英文，再看中文核对意思，然后**不看稿大声讲一遍**。

## Q1：节点宕机

**主问题：用户受到什么影响？你接到告警后做什么？**

> OK, so first, the user impact. Both replicas were on that one node, so this was a full outage for mistral. For the first 40 seconds or so, Kubernetes didn't even know the node was dead, so traffic kept going to those pods, and users were just hanging. They got timeouts. Once the node went NotReady, the pods were taken out of the Service, and after that users got fast errors, like 503s.
>
> When I get paged, I don't start with the root cause. First I confirm the impact and stop the bleeding. Then I figure out what happened to the node. Once things are stable, I write the postmortem.

好，先说用户受到的影响。两个副本都在那一台节点上，所以 mistral 是完全中断。前 40 秒左右，K8s 甚至还不知道节点已经挂了，流量照样发到那些 Pod 上，用户就一直卡着等，也就是超时。节点变成 NotReady 之后，Pod 被从 Service 里摘掉，之后用户收到的是很快返回的错误，比如 503。

接到告警后，我不会先查根因。先确认影响范围、先止血，然后再查节点出了什么事，等稳定下来再写复盘。

**追问 1a：节点挂了，`kubectl logs` 还能用吗？**

> Right, `kubectl logs` actually goes through the kubelet on that node, so if the node is dead, it'll just hang or fail. So I'd look at the node itself: `kubectl describe node` to see the conditions and the last heartbeat, then the events, and then the cloud console, to see whether the machine is down or just lost its network.

对，`kubectl logs` 其实要经过那台节点上的 kubelet，节点挂了，这个命令只会卡住或者报错。所以我会去看节点本身：用 `kubectl describe node` 看状态和最后一次心跳，再看事件，然后去云控制台确认机器是宕机了，还是只是断网了。

**追问 1b / 1c：没有备用 H100，怎么止血？**

> There's no other H100, so waiting isn't really an option. I'd make the call to temporarily run it on A100. And I actually have data for that: my compat matrix says this exact image passed the smoke test on A100, and there were two free A100 GPUs at the time. Memory is fine for a 7B model, and bf16 works on A100.
>
> The trade-off is that performance might be a bit different, and I'm borrowing capacity from someone else. But a slightly different setup beats a full outage. I'd post on the status page, and switch back once the H100 is back.

没有别的 H100，干等不是办法。我会做决定，临时把它跑在 A100 上。而且我手上有数据：兼容矩阵显示这个镜像在 A100 上冒烟测试通过了，当时 A100 还有两张空闲卡。7B 模型的显存够用，A100 也支持 bf16。

代价是性能可能有点不一样，而且占用了别人的容量。但配置有点差别，总比完全中断好。我会在状态页上发通知，等 H100 恢复了再切回来。

**追问 1c：怎么预防？**

> Long term, the real problem is putting all our eggs in one basket. I'd use topology spread constraints, or pod anti-affinity, to spread the replicas across different nodes.
>
> But here's the catch: with only one H100 node, a hard rule just leaves the second replica pending forever. So the real fix is capacity, N plus one. Any GPU type that serves production needs at least two nodes. And I'd add an alert for when a model has zero ready endpoints.

长期来看，真正的问题是把鸡蛋都放在一个篮子里。我会用 topology spread constraints 或者 pod anti-affinity，把副本分散到不同节点上。

但有个坑：只有一台 H100 节点的时候，如果设成硬性规则，第二个副本就会一直 Pending。所以真正的解法是容量，也就是 N+1：凡是跑生产流量的卡型，至少要有两台节点。另外再加一个告警：某个模型的就绪 endpoint 数变成 0 时立刻报警。

## Q2：驱动升级

**主问题：怎么安全地升级驱动？**

> The tricky part is that the driver lives on the node, not in the container. So the canary has to be a node, not a replica. I'd upgrade one node first, watch it, and then do the rest. And honestly, with just one A100 node, I'd push back and ask for a second node first. Otherwise there's nothing to canary against.

难点在于驱动装在节点上，不在容器里。所以金丝雀得按节点来做，不能按副本来做。我会先升级一台节点，观察一段时间，再升级其余的。说实话，现在只有一台 A100 节点，我会先提出来，要求再加一台，不然根本没法做金丝雀。

**追问 2a / 2b：具体步骤？怎样保证不中断？**

> The sequence is cordon, drain, upgrade, uncordon. Cordon just means no new pods land on this node. Drain actually moves the pods off. Then I upgrade the driver, reboot, check that the node labels show the new version, run the smoke tests, and uncordon.
>
> To make sure drain doesn't kill both replicas at once, I'd have a PodDisruptionBudget with `minAvailable: 1`.
>
> But a PDB only helps if the pods have somewhere to go. So before I start, I'd add capacity somewhere else first, for example scaling up on another GPU type I know works. If there's really no spare capacity, then it's a maintenance window plus graceful degradation: rate limiting, maybe a smaller model.

顺序是 cordon、drain、升级、uncordon。cordon 只是不让新 Pod 再放到这台节点上；drain 是真的把 Pod 赶走。然后升级驱动、重启，检查节点 label 显示的是新版本，跑一遍冒烟测试，最后 uncordon。

为了防止 drain 一次把两个副本都赶走，我会配一个 PodDisruptionBudget，设 `minAvailable: 1`。

但 PDB 只有在 Pod 有地方可去的时候才有用。所以开始之前，我会先在别处准备好容量，比如在另一种确定能跑的卡上多起几个副本。如果真的没有多余的卡，那就安排维护窗口，再加上降级服务：限流，或者换一个小模型。

**追问 2c：升级后兼容矩阵会怎样？镜像被悄悄换掉怎么办？**

> Actually, that's on purpose. I put the driver version in the cache key exactly for this. After the upgrade, all the A100 results are cache misses, so nothing that was tested on the old driver gets trusted on the new one. The cost is just re-running the smoke tests, so I'd do that right after the upgrade, not during the next deploy.
>
> As for the image switching, yeah, I don't like that. That's two changes sneaking in as one. So I'd pin the image digest per model, and if the planner wants a different image, it shows a diff and somebody has to approve it. One change at a time.

其实这是故意的。我把驱动版本放进缓存的 key，就是为了这种情况。升级之后，A100 的所有结果都查不到缓存，所以在旧驱动上测过的结论，不会被直接拿到新驱动上用。代价只是要重跑冒烟测试，所以我会在升级完马上跑，而不是等到下次部署时才跑。

至于镜像被悄悄换掉，对，我不喜欢这样，这等于两个变更混成了一个。所以我会给每个模型钉死镜像的 digest。如果 planner 想换镜像，就先列出差异，必须有人批准。一次只做一个变更。

## Q3：SLI / SLO

**主问题：你会定义什么 SLI 和 SLO？**

> I'd start from the user, not the nodes. A node can die and users might not notice at all, or every node can be healthy while users get garbage. So I'd measure at the gateway, where the requests come in.
>
> Two SLIs. One is availability: the fraction of requests that succeed, meaning no 5xx, no timeout, and not an empty response. Two is latency, and for LLMs that's mainly time to first token, because that's what people feel in a chat. Plus how fast the tokens stream after that.
>
> So an SLO might be: 99.5% of requests succeed, with the first token in under 2 seconds, over 30 days. Node health is still useful, but for debugging, not for paging.

我会从用户出发，而不是从节点出发。节点挂了，用户可能完全没感觉；反过来，所有节点都健康，用户也可能拿到一堆垃圾结果。所以我会在网关测量，也就是请求进来的地方。

两个 SLI。第一个是可用性：成功请求的比例，也就是没有 5xx、没有超时、返回的不是空结果。第二个是延迟，对大模型来说主要是首个 token 的等待时间（TTFT），因为聊天的时候用户最能感觉到的就是这个。另外还有之后 token 输出的速度。

所以 SLO 可以定成：30 天内，99.5% 的请求成功，并且首个 token 在 2 秒内返回。节点健康状态还是有用的，但它用来排查问题，不用来叫人起床。

**追问 3b：怎么告警？怎么消除 42 秒的盲区？**

> I wouldn't page on a raw threshold, because one minute is too noisy. But one day is way too slow. 0.5% of a month is only about three and a half hours of full outage, so a total outage could burn the whole budget before a daily alert even fires. So I'd use burn-rate alerts: page if we're burning the budget about 14 times faster than normal over the last hour, and open a ticket if it's burning slowly over a few days.
>
> For the 42-second blind spot, I'd add a synthetic probe. It's basically a fake user that sends a tiny real request through the gateway every 10 seconds. If it fails two or three times in a row, we page. That catches the problem from the outside, so I don't have to wait for Kubernetes to notice. I'd also alert when a model has zero ready endpoints.

我不会按固定阈值叫人，因为 1 分钟的窗口太容易误报。但 1 天又太慢了：一个月 0.5% 的预算，换算下来只有大约 3.5 小时的完全宕机，服务全挂的话，等不到按天的告警触发，预算就已经烧光了。所以我会用燃烧率告警：过去 1 小时预算消耗速度是正常的 14 倍左右，就叫人；如果是在几天里慢慢消耗，就开一个工单。

对于那 42 秒的盲区，我会加一个合成探测，相当于一个假用户，每 10 秒通过网关发一个很小的真实请求，连续失败两三次就叫人。这样是从外部发现问题，不用等 K8s 自己察觉。另外，某个模型的就绪 endpoint 数变成 0 时，也要立刻告警。

## 救场用的几句话

| 场景 | 英文 | 中文 |
|---|---|---|
| 需要想一下 | *"Good question, let me think about that for a second."* | 好问题，让我想一下。 |
| 先给结论 | *"Short answer: ... Let me explain why."* | 简单说就是……我解释一下原因。 |
| 忘了名字 | *"I don't remember the exact name, but the idea is ..."* | 具体名字我想不起来了，但思路是…… |
| 拉回自己的项目 | *"Actually, I ran into this in my project. ..."* | 其实我在项目里正好遇到过…… |
| 讲取舍 | *"The trade-off is ..."* | 代价是…… |
| 确认题意 | *"Just to make sure I understand, are you asking about ...?"* | 我确认一下，你问的是……吗？ |
