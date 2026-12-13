"""兼容性矩阵缓存（SQLite）：冒烟测试的结果存在这里，下次同样的组合直接查。

key = (镜像 digest, GPU 型号, 驱动主版本)
  - 用 digest 不用 tag：digest 对应的内容不会变，tag 可能被重新指向别的镜像
  - 驱动放进 key：节点升级驱动后 key 变了，旧结果自然失效，不需要手动清理
只存确定性的结果（PASS / FAIL）。超时、基础设施错误不存，
否则一次网络抖动就会把一个好镜像永久标记成坏的。
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from servelab.config import MATRIX_DB

SCHEMA = """
CREATE TABLE IF NOT EXISTS compat_result (
  image_digest TEXT NOT NULL,
  gpu_product  TEXT NOT NULL,
  driver_major INTEGER NOT NULL,
  image_ref    TEXT NOT NULL,
  status       TEXT NOT NULL CHECK (status IN ('PASS', 'FAIL')),
  reason       TEXT NOT NULL,
  duration_s   REAL,
  job          TEXT,
  checked_at   TEXT NOT NULL,
  PRIMARY KEY (image_digest, gpu_product, driver_major)
)"""


class Matrix:
    def __init__(self, path: Path | str = MATRIX_DB):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.execute(SCHEMA)

    def get(self, digest: str, gpu: str, driver: int) -> dict | None:
        row = self.db.execute(
            "SELECT * FROM compat_result WHERE image_digest=? AND gpu_product=? AND driver_major=?",
            (digest, gpu, int(driver))).fetchone()
        return dict(row) if row else None

    def put(self, digest: str, gpu: str, driver: int, image_ref: str, status: str, reason: str,
            duration_s: float | None = None, job: str | None = None) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO compat_result VALUES (?,?,?,?,?,?,?,?,?)",
            (digest, gpu, int(driver), image_ref, status, reason, duration_s, job,
             datetime.now(timezone.utc).isoformat(timespec="seconds")))
        self.db.commit()

    def all(self) -> list[dict]:
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM compat_result ORDER BY image_ref, gpu_product")]

    def clear(self) -> None:
        self.db.execute("DELETE FROM compat_result")
        self.db.commit()
