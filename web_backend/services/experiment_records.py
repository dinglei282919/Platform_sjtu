"""Read-only views of browser-selected CSTR exports, independent of live sessions."""
from threading import Lock
from time import monotonic
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from platform_core.risk_control.offline_record import OfflineRecord


Module = Literal["dnn", "healing", "fdi_measurement", "fdi_execution", "replay", "integrated"]


class RecordStore:
    """A browser holds a random handle until its viewer closes or is abandoned."""

    def __init__(self):
        self._records = {}
        self._lock = Lock()

    def _prune(self, now):
        expired = [key for key, (_, _, seen) in self._records.items() if now - seen >= 3600]
        for key in expired:
            del self._records[key]

    def open(self, module, content):
        record = OfflineRecord.load(content, expected_module=module)
        metadata = record.metadata()
        handle = uuid4().hex
        with self._lock:
            now = monotonic()
            self._prune(now)
            self._records[handle] = (module, record, now)
        return dict(metadata, id=handle)

    def get(self, module, handle, *, release=False):
        with self._lock:
            now = monotonic()
            self._prune(now)
            entry = self._records.get(handle)
            if entry is None or entry[0] != module:
                raise HTTPException(404, "文件回看已关闭，请重新打开实验记录。")
            if release:
                del self._records[handle]
            else:
                self._records[handle] = (module, entry[1], now)
            return entry[1]

    def clear(self):
        with self._lock:
            self._records.clear()


def routes(store):
    router = APIRouter(prefix="/api/cstr/records")

    @router.post("/{module}")
    async def open_record(module: Module, request: Request):
        content = await request.body()
        try:
            return await run_in_threadpool(store.open, module, content)
        except (ValueError, TypeError, RecursionError) as exc:
            raise HTTPException(400, str(exc) or "无法读取实验记录 JSON。") from exc

    @router.get("/{module}/{handle}/frame")
    def frame(module: Module, handle: str, at: int | None = None, group: str | None = None,
              span: int | None = None):
        record = store.get(module, handle)
        try:
            kwargs = {} if span is None else {"span": span}
            return record.frame(at=at, branch=group, **kwargs)
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            raise HTTPException(400, f"无法读取所选采样：{exc}") from exc

    @router.delete("/{module}/{handle}", status_code=204)
    def close_record(module: Module, handle: str):
        store.get(module, handle, release=True)
        return Response(status_code=204)

    return router
