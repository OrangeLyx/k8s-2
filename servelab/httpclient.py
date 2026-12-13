"""带重试的 HTTP 客户端，registry API 和 capacity API 都用它。

重试规则：5xx、超时、连接失败 → 重试（指数退避 + 随机抖动）；4xx → 不重试，直接报错。
为什么 4xx 不重试：请求本身错了（比如模型不存在），重试多少次结果都一样。
"""
from __future__ import annotations

import logging
import random
import time

import httpx

log = logging.getLogger("servelab.http")


class RegistryError(Exception):
    pass


class RegistryClient:
    def __init__(self, base_url: str = "", retries: int = 4, backoff: float = 0.2, timeout: float = 3.0,
                 fail_rate: float = 0.0, http: httpx.Client | None = None):
        self.http = http or httpx.Client(base_url=base_url, timeout=timeout)
        self.retries, self.backoff, self.fail_rate = retries, backoff, fail_rate
        self.attempts = 0  # 统计总请求次数，方便观察重试

    def get(self, path: str, **params) -> dict:
        if self.fail_rate:
            params["fail_rate"] = self.fail_rate
        for attempt in range(self.retries + 1):
            self.attempts += 1
            try:
                r = self.http.get(path, params=params)
                if r.status_code < 500:
                    if r.status_code >= 400:
                        raise RegistryError(f"GET {path} -> {r.status_code}: {r.json().get('detail')}")
                    return r.json()
                reason = f"HTTP {r.status_code}"
            except httpx.TransportError as e:
                reason = e.__class__.__name__
            if attempt == self.retries:
                raise RegistryError(f"GET {path} failed after {attempt + 1} attempts ({reason})")
            delay = self.backoff * 2 ** attempt * (0.5 + random.random())
            log.warning("GET %s: %s, retry %d/%d in %.2fs", path, reason, attempt + 1, self.retries, delay)
            time.sleep(delay)
        raise AssertionError("unreachable")
