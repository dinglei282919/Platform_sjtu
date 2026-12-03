"""One tab-level connection for the owner's active CSTR leases."""
from typing import Literal

from anyio import CancelScope, to_thread
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, model_validator


class Subscription(BaseModel):
    module: Literal["dnn", "integrated", "healing", "healing_ccsc", "fdi_measurement", "fdi_execution", "replay"]
    id: str = Field(min_length=1, max_length=128)
    owner: str = Field(min_length=1, max_length=128, repr=False)


class Subscriptions(BaseModel):
    revision: int = Field(ge=0, strict=True)
    sessions: list[Subscription] = Field(max_length=7)

    @model_validator(mode="after")
    def unique_modules(self):
        if len({s.module for s in self.sessions}) != len(self.sessions):
            raise ValueError("Duplicate CSTR subscription")
        return self


class TabLeases:
    def __init__(self):
        self.held = {}

    def update(self, service, subscriptions):
        invalid = []
        wanted = set()
        for item in subscriptions:
            registry = service
            if item.module != "dnn":
                registry = getattr(service, item.module.split("_")[0])
            try:
                session = registry.session(item.id, item.owner, control=True)
            except (KeyError, PermissionError):
                session = None
            if session is not None and item.module.startswith("fdi_") and item.module != "fdi_" + session.config.side:
                session = None
            if session is not None and any(self.held[module] is session for module in wanted):
                session = None
            if session is not None and self.held.get(item.module) is not session:
                try:
                    session.owner_connected()
                except (KeyError, ValueError):
                    if not session.closed:
                        raise
                    session = None
                else:
                    self.release(item.module)
                    self.held[item.module] = session
            if session is None:
                invalid.append({"module": item.module, "id": item.id})
            else:
                wanted.add(item.module)
        for module in self.held.keys() - wanted:
            self.release(module)
        return invalid

    def release(self, module):
        session = self.held.pop(module, None)
        if session is not None:
            session.owner_disconnected()

    def close(self):
        for module in tuple(self.held):
            self.release(module)


def routes(service):
    router = APIRouter(prefix="/api/cstr")

    @router.websocket("/presence")
    async def presence(socket: WebSocket):
        await socket.accept()
        leases = TabLeases()
        try:
            while True:
                try:
                    update = Subscriptions.model_validate(await socket.receive_json())
                except (KeyError, TypeError, ValueError):
                    await socket.close(code=1008)
                    return
                invalid = await to_thread.run_sync(leases.update, service(), update.sessions)
                await socket.send_json({"revision": update.revision, "invalid": invalid})
        except WebSocketDisconnect:
            pass
        finally:
            with CancelScope(shield=True):
                await to_thread.run_sync(leases.close)

    return router
