.PHONY: help setup gpu verify nodes clean venv seed test registry capacity resolve matrix compat smoke smoke-show watch plan deploy status undeploy e2e drill
SHELL := /bin/bash
VENV  := source .venv/bin/activate &&
RUN   := $(VENV) python -m servelab
.DEFAULT_GOAL := help

help:   ; @awk -F'#' '/^[a-z-]+ *:/ && NF>1 && !/^help/ {split($$1,a,":"); printf "  make %-11s%s\n", a[1], $$2}' Makefile

# ---- 环境 ----
setup:  ; ./cluster/setup.sh                      # 建集群 + 假 GPU
gpu:    ; ./cluster/setup-gpu.sh                  # 只重新设置假 GPU（改了 gpu-nodes.json 之后用）
verify: ; ./cluster/verify.sh                     # Phase 0 的 5 类检查
nodes:
	kubectl get nodes -L nvidia.com/gpu.product,nvidia.com/gpu.memory,nvidia.com/gpu.compute.major,nvidia.com/gpu.compute.minor,nvidia.com/cuda.driver.major,lab/arch
clean:  ; kind delete cluster --name ml-serve
venv:   ; python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
seed:   ; ./images/fake-server/build-and-seed.sh  # 构建假推理服务镜像，并预缓存到指定节点
test:   ; $(VENV) pytest -q

# ---- 两个 API（前台运行，Ctrl-C 停止；其他命令会自动启动它们，一般不用手动跑）----
registry: ; $(RUN) serve registry                 # 前台运行 mock 仓库 API :8700
capacity: ; $(RUN) serve capacity                 # 前台运行容量 API :8701

# ---- 兼容检查 ----
matrix:     ; $(RUN) compat                       # 镜像 × 卡型 硬件兼容矩阵
compat:     ; $(RUN) compat $(MODEL)              # make compat MODEL=qwen2.5-7b-instruct
smoke:      ; $(RUN) smoke all                    # 所有静态没 FAIL 的组合跑冒烟测试（有缓存就跳过）
smoke-show: ; $(RUN) smoke show                   # 静态结论 vs 实测结论

# ---- 容量 / 方案 / 部署 ----
watch:    ; $(RUN) capacity --watch --detail      # 实时盯着 GPU 容量
resolve:  ; $(RUN) resolve $(MODEL)               # make resolve MODEL=llama-3-8b-instruct
plan:     ; $(RUN) plan $(MODEL)                  # make plan MODEL=llama-3-8b-instruct
deploy:   ; $(RUN) deploy $(MODEL) $(ARGS)        # make deploy MODEL=llama-3-8b-instruct ARGS=--no-startup-probe
e2e:      ; $(RUN) deploy $(MODEL) $(ARGS)        # 同 deploy（保留旧名字）
status:   ; $(RUN) status
undeploy: ; $(RUN) delete $(MODEL)
drill:    ; $(RUN) drill $(NAME)                  # make drill NAME=registry|image-pull|node-down
