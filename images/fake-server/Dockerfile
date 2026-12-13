# 假推理服务镜像。build-and-seed.sh 用它构建 images.json 里的每个镜像：
# 名字一样（registry.internal/serving/vllm:0.6.3-cu124 等），LABEL 通过 --label 写入。
FROM python:3.12-alpine
COPY server.py /app/server.py
EXPOSE 8000
CMD ["python", "-u", "/app/server.py"]
