"""Exercise the tab-wide lease over its published WebSocket route."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from platform_core.risk_control.service import ControlService
from platform_core.task_manager import TaskManager
from web_backend.app import app


class CstrPresenceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        tasks = TaskManager(root / "tasks")
        self.addCleanup(tasks.shutdown)
        self.service = ControlService(tasks, root / "cstr")
        self.addCleanup(self.service.close)
        replacement = patch("web_backend.app.cstr_service", self.service)
        replacement.start()
        self.addCleanup(replacement.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def handle(self, module):
        side = module.removeprefix("fdi_") if module.startswith("fdi_") else None
        registry = self.service.fdi if side else getattr(self.service, module)
        session = registry.create({"side": side} if side else {}, lease=True, auto_start=False)
        return session, {"module": module, "id": session.id, "owner": session.owner}

    def update(self, socket, revision, *handles):
        socket.send_json({"revision": revision, "sessions": handles})
        reply = socket.receive_json()
        self.assertEqual(reply["revision"], revision)
        return reply["invalid"]

    def test_repeated_lists_replacement_and_overlapping_connections(self):
        self.assertEqual(self.client.get("/api/health").json()["cstr_presence"], "multiplex-v1")
        old, old_handle = self.handle("healing")
        new, new_handle = self.handle("healing")
        new.command("pause", "manual-pause", new.run)
        replay, replay_handle = self.handle("replay")
        with self.client.websocket_connect("/api/cstr/presence") as tab:
            self.assertEqual(self.update(tab, 1, old_handle, replay_handle), [])
            self.assertEqual(self.update(tab, 1, old_handle, replay_handle), [])
            self.assertEqual((old.connections, replay.connections), (1, 1))
            with self.client.websocket_connect("/api/cstr/presence") as other:
                self.assertEqual(self.update(other, 0, replay_handle), [])
                self.assertEqual(replay.connections, 2)
                self.assertEqual(self.update(tab, 2, new_handle), [])
                self.assertEqual((old.connections, new.connections, replay.connections), (0, 1, 1))
            self.assertEqual(replay.connections, 0)
            self.assertEqual(new.status, "paused")
        self.assertEqual(new.connections, 0)

    def test_two_healing_leases_release_independently_and_reject_shared_handle(self):
        scsc, first = self.handle("healing")
        ccsc, second = self.handle("healing")
        second["module"] = "healing_ccsc"
        with self.client.websocket_connect("/api/cstr/presence") as tab:
            self.assertEqual(self.update(tab, 0, first, second), [])
            self.assertEqual((scsc.connections, ccsc.connections), (1, 1))
            self.assertEqual(self.update(tab, 1, second), [])
            self.assertEqual((scsc.connections, ccsc.connections), (0, 1))
            duplicate = {**first, "module": "healing_ccsc"}
            self.assertEqual(self.update(tab, 2, first, duplicate), [{"module": "healing_ccsc", "id": first["id"]}])
            self.assertEqual((scsc.connections, ccsc.connections), (1, 0))
        self.assertEqual((scsc.connections, ccsc.connections), (0, 0))

    def test_invalid_credentials_and_closed_or_cross_channel_handles(self):
        measurement, handle = self.handle("fdi_measurement")
        replay, replay_handle = self.handle("replay")
        with self.client.websocket_connect("/api/cstr/presence") as tab:
            self.assertEqual(self.update(tab, 0, handle, replay_handle), [])
            wrong_owner = {**handle, "owner": "different"}
            self.service.replay.release(replay)
            invalid = self.update(tab, 1, wrong_owner, replay_handle)
            self.assertEqual(invalid, [{"module": h["module"], "id": h["id"]} for h in (handle, replay_handle)])
            self.assertEqual((measurement.connections, replay.connections), (0, 0))
            cross_channel = {**handle, "module": "fdi_execution"}
            self.assertEqual(self.update(tab, 2, cross_channel), [{"module": "fdi_execution", "id": handle["id"]}])
            self.assertEqual(self.update(tab, 3, handle), [])
            self.assertEqual(measurement.connections, 1)
            self.assertEqual(self.update(tab, 4), [])
            self.assertEqual(measurement.connections, 0)

    def test_bad_message_drops_lease_and_sync_operations_stay_off_event_loop(self):
        session, handle = self.handle("healing")
        connect = session.owner_connected
        disconnect = session.owner_disconnected

        def off_event_loop(method):
            def checked():
                with self.assertRaises(RuntimeError):
                    asyncio.get_running_loop()
                method()
            return checked

        with (patch.object(session, "owner_connected", off_event_loop(connect)),
              patch.object(session, "owner_disconnected", off_event_loop(disconnect))):
            with self.client.websocket_connect("/api/cstr/presence") as tab:
                self.assertEqual(self.update(tab, 1, handle), [])
                tab.send_json({"revision": 2, "sessions": [{**handle, "module": "unknown"}]})
                with self.assertRaises(WebSocketDisconnect) as closed:
                    tab.receive_json()
                self.assertEqual(closed.exception.code, 1008)
            self.assertEqual(session.connections, 0)
