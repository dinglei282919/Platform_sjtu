"""Read-only plant diagnostics and scenario commands for the Stage 3 interface."""
from typing import Literal

from platform_core.risk_control.integrated_session import options
from .comparison import SessionCommand, comparison_router, dispatch_command
from .control_http import Owner, call


class Command(SessionCommand):
    kind: Literal["events", "scenario", "pause", "resume", "step", "end", "reset"]


def routes(service):
    router = comparison_router("/api/cstr/integrated", service)

    @router.get("/config")
    def config():
        return options()

    @router.get("/sessions/{identifier}")
    def frame(identifier: str, run: str | None = None, at: int | None = None, owner: Owner = None):
        session = call(service().session, identifier)
        return call(session.frame, run, at, owner)

    @router.post("/sessions/{identifier}/commands")
    def command(identifier: str, body: Command, owner: Owner = None):
        return dispatch_command(service(), identifier, owner, body)

    @router.get("/sessions/{identifier}/export")
    def export(identifier: str, run: str | None = None):
        return call(call(service().session, identifier).export, run)

    return router
