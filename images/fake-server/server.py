"""假的推理服务：行为模仿 vLLM 这类模型服务（只用标准库）。

  启动后先"加载模型" LOAD_TIME 秒，这期间端口不监听（连接被拒绝），和 vLLM 一样
  加载完成后：
    GET  /health          200
    POST /v1/completions  返回一个假的推理结果，带上节点名，方便看请求打到了哪个副本

环境变量：
  MODEL_NAME, LOAD_TIME, DTYPE, VARIANT, NODE_NAME, PORT
  FAIL_MODE=crash   加载完成后立刻崩溃（模拟 CUDA out of memory）
"""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

MODEL = os.getenv("MODEL_NAME", "unknown")
LOAD_TIME = float(os.getenv("LOAD_TIME", "5"))
PORT = int(os.getenv("PORT", "8000"))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/v1/completions":
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        self._send(200, {
            "model": MODEL, "dtype": os.getenv("DTYPE"), "variant": os.getenv("VARIANT") or None,
            "served_by": os.getenv("NODE_NAME"), "pod": os.getenv("HOSTNAME"),
            "choices": [{"text": f"(fake completion for: {req.get('prompt', '')!r})"}],
        })

    def log_message(self, *args):
        pass


def main():
    log(f"loading {MODEL} (dtype={os.getenv('DTYPE')}, variant={os.getenv('VARIANT') or '-'}) "
        f"on {os.getenv('NODE_NAME')}, takes {LOAD_TIME:.0f}s ...")
    time.sleep(LOAD_TIME)
    if os.getenv("FAIL_MODE") == "crash":
        log("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
        sys.exit(1)
    log(f"model loaded, serving on :{PORT}")
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
