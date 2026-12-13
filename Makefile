.PHONY: setup gpu verify nodes clean venv seed registry resolve test matrix compat capacity watch smoke smoke-show plan deploy status undeploy e2e drill
VENV := source .venv/bin/activate &&
SHELL := /bin/bash

# ---- Phase 0：集群 ----
setup:  ; ./cluster/setup.sh        # 建集群 + 假 GPU
gpu:    ; ./cluster/setup-gpu.sh    # 只重新设置假 GPU（改了 gpu-nodes.json 之后用）
verify: ; ./cluster/verify.sh       # Phase 0 的 5 项检查
nodes:
	kubectl get nodes -L nvidia.com/gpu.product,nvidia.com/gpu.memory,nvidia.com/gpu.compute.major,nvidia.com/gpu.compute.minor,nvidia.com/cuda.driver.major,lab/arch
clean:  ; kind delete cluster --name ml-serve

# ---- Phase 1：mock registry ----
venv:     ; python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
seed:     ; ./mock_registry/seed_cache.sh                       # 构建镜像（假推理服务）并预缓存到指定节点
registry: ; $(VENV) uvicorn mock_registry.app:app --port 8700   # 前台运行 API，Ctrl-C 停止
resolve:  ; $(VENV) python resolver.py $(MODEL)                 # make resolve MODEL=llama-3-8b-instruct
test:     ; $(VENV) pytest -q

# ---- Phase 2：静态兼容检查 ----
matrix: ; $(VENV) python -m compat.static --matrix             # 镜像 × 卡型 硬件兼容矩阵
compat: ; $(VENV) python -m compat.static $(MODEL)             # make compat MODEL=qwen2.5-7b-instruct

# ---- Phase 3：冒烟测试 + 缓存 ----
smoke:      ; $(VENV) python -m compat.smoke all              # 所有静态没 FAIL 的组合跑冒烟测试（有缓存就跳过）
smoke-show: ; $(VENV) python -m compat.smoke show             # 静态结论 vs 实测结论

# ---- Phase 4：容量 + planner ----
capacity: ; $(VENV) uvicorn capacity.api:app --port 8701       # 前台运行容量 API
watch:    ; $(VENV) python -m capacity --watch --detail        # 实时盯着 GPU 容量
plan:     ; $(VENV) python planner.py $(MODEL)                 # make plan MODEL=llama-3-8b-instruct（需要 registry 和 capacity 在运行）

# ---- Phase 5：部署 ----
deploy:   ; $(VENV) python deployer.py deploy $(MODEL) $(ARGS)  # make deploy MODEL=llama-3-8b-instruct ARGS=--no-startup-probe
status:   ; $(VENV) python deployer.py status
undeploy: ; $(VENV) python deployer.py delete $(MODEL)

# ---- Phase 6：一条命令 + 故障演练（自动启动/关闭两个 API）----
e2e:   ; $(VENV) python cli.py deploy $(MODEL) $(ARGS)        # make e2e MODEL=llama-3-8b-instruct
drill: ; $(VENV) python cli.py drill $(NAME)                  # make drill NAME=registry|image-pull|node-down
