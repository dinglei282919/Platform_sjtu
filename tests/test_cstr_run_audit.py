import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import sqlite3
from threading import Event
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from platform_core.risk_control import integrated_session as integrated
from platform_core.risk_control import replay_session as replay
from platform_core.risk_control.journal import Journal, JournalReader


def wait_for(test):
    deadline = time.monotonic() + 30
    while not test():
        if time.monotonic() > deadline:
            raise AssertionError("Timed out waiting for live simulation")
        time.sleep(.01)


class RunAuditTests(unittest.TestCase):
    def test_failed_reset_keeps_recording_and_same_key_can_retry(self):
        for module, session_type, ready_seq in (
            (integrated, integrated.IntegratedSession, 0),
            (replay, replay.ReplaySession, replay.START - 1),
        ):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as root:
                session = session_type(root, module.Config(), auto_start=False)
                try:
                    wait_for(lambda: session.last_published == ready_seq)
                    old, log = session.run, session.log
                    files = set(log.path.parent.iterdir())
                    # Fail both before the archive insert and after it, on the creation event.
                    for table in ("archives", "events"):
                        with closing(session.audit.connect()) as db:
                            db.execute(f"""CREATE TRIGGER fail_reset BEFORE INSERT ON {table}
                                           BEGIN SELECT RAISE(ABORT,'archive unavailable'); END""")
                        with self.assertRaisesRegex(OSError, "archive unavailable"):
                            session.command("reset", "retry-reset", old)
                        with closing(session.audit.connect()) as db:
                            db.execute("DROP TRIGGER fail_reset")
                        self.assertEqual(session.run, old)
                        self.assertTrue(log.thread.is_alive())
                        self.assertEqual(set(log.path.parent.iterdir()), files)
                        self.assertEqual(session.audit.archive_list(), [])

                    session.command("resume", "continue", old)
                    wait_for(lambda: session.last_published > ready_seq)
                    session.command("pause", "pause", old)
                    report = session.export(old)
                    self.assertEqual(report["records"][-1]["seq"], session.last_published)
                    self.assertEqual(report["seq"], session.last_published)
                    receipt = session.command("reset", "retry-reset", old)
                    self.assertNotEqual(receipt["run"], old)
                    self.assertFalse(log.thread.is_alive())
                    self.assertEqual(session.command("reset", "retry-reset", old), receipt)
                    self.assertEqual([a["run"] for a in session.audit.archive_list()], [old])
                    self.assertEqual(session.export(old), report)
                finally:
                    session.close()

    def test_transient_receipt_write_does_not_repeat_a_reset(self):
        from platform_core.risk_control.dnn_mpc import model
        from platform_core.risk_control.dnn_mpc.mpc import Settings
        from platform_core.risk_control.session import Session

        with tempfile.TemporaryDirectory() as root:
            for factory in (lambda: Session(Path(root), model.load(), Settings()),
                            lambda: integrated.IntegratedSession(root, integrated.Config(), auto_start=False)):
                session = factory()
                try:
                    run = session.run
                    args = ("reset", "once", run) if isinstance(session, integrated.IntegratedSession) else ("reset", "once")
                    with closing(session.audit.connect()) as db:
                        for action in ("UPDATE","INSERT"):
                            db.execute(f"""CREATE TRIGGER fail_{action} BEFORE {action} ON commands
                                           WHEN NEW.reply IS NOT NULL BEGIN SELECT RAISE(ABORT,'test receipt failure'); END""")
                    with self.assertRaisesRegex(sqlite3.Error,"test receipt failure"):
                        session.command(*args)
                    changed_run = session.run
                    self.assertNotEqual(run, changed_run)
                    with closing(session.audit.connect()) as db:
                        db.execute("DROP TRIGGER fail_UPDATE")
                        db.execute("DROP TRIGGER fail_INSERT")
                    receipt = session.command(*args)
                    self.assertEqual(receipt["run"], changed_run)
                    self.assertEqual(session.run, changed_run)
                    self.assertEqual(session.command(*args), receipt)
                    if isinstance(session, integrated.IntegratedSession):
                        events = session.export()["audit_events"]
                        self.assertEqual(sum(e.get("key") == "once" for e in events), 1)
                finally:
                    session.close()

    def test_end_freezes_the_run_and_reset_preserves_its_export(self):
        with tempfile.TemporaryDirectory() as root:
            for session_type, config in ((replay.ReplaySession, replay.Config()),
                                         (integrated.IntegratedSession, integrated.Config())):
                with self.subTest(session=session_type.__name__):
                    session = session_type(root, config, auto_start=False)
                    try:
                        run = session.run
                        wait_for(lambda: session.last_published >= 0)
                        if isinstance(session, replay.ReplaySession):
                            session.command("begin", "queued", run)
                        ended = session.command("end", "finish-run", run)
                        last = session.last_published
                        self.assertEqual(ended["status"], "ended")
                        self.assertEqual(session.command("end", "finish-run", run), ended)
                        with self.assertRaises(ValueError):
                            session.command("resume", "invalid", run)
                        session.owner_connected()
                        self.assertEqual(session.frame()["status"], "ended")
                        session.owner_disconnected()
                        self.assertEqual(session.export()["seq"], last)
                        reply = session.command("reset", "restart", run)
                        self.assertNotEqual(reply["run"], run)
                        self.assertEqual(reply["status"], "running")
                        report = session.export(run)
                        self.assertEqual((report["seq"], report["status"]), (last, "ended"))
                        self.assertTrue(any(e.get("command") == "end" for e in report["audit_events"]))
                    finally:
                        session.close()

    def test_end_during_integrated_step_keeps_last_published_sample(self):
        with tempfile.TemporaryDirectory() as root:
            session = integrated.IntegratedSession(root, integrated.Config(), auto_start=False)
            entered, release = Event(), Event()
            try:
                wait_for(lambda: session.last_published == 0)
                step = session.engine.step

                def delayed(events):
                    entered.set()
                    if not release.wait(10):
                        raise RuntimeError("test timed out")
                    return step(events)

                with patch.object(session.engine, "step", delayed):
                    session.command("step", "single", session.run)
                    self.assertTrue(entered.wait(10))
                    session.command("end", "finish", session.run)
                    run = session.run
                    session.command("reset", "restart", run)
                    release.set()
                    wait_for(lambda: session.last_published >= 1)
                self.assertEqual(session.export(run)["seq"], 0)
            finally:
                release.set()
                session.close()

    def test_export_boundary_survives_later_command_sample_failure_and_reset(self):
        with tempfile.TemporaryDirectory() as root:
            factories = (lambda: replay.ReplaySession(root, replay.Config(), auto_start=False),
                         lambda: integrated.IntegratedSession(root, integrated.Config(), auto_start=False))
            for factory in factories:
                session = factory()
                try:
                    is_replay = isinstance(session, replay.ReplaySession)
                    wait_for(lambda: session.last_published >= (replay.START-1 if is_replay else 0))
                    run, last, log = session.run, session.last_published, session.log
                    reached, release = Event(), Event()
                    original = log.sample_prefix
                    def read_after_new_events(barrier, seq):
                        self.assertTrue(barrier.wait(5))
                        reached.set()
                        self.assertTrue(release.wait(15))
                        return original(barrier, seq)

                    with ThreadPoolExecutor(max_workers=1) as executor, patch.object(log, "sample_prefix", read_after_new_events):
                        pending = executor.submit(session.export)
                        try:
                            self.assertTrue(reached.wait(5))
                            session.command("pause", "after-cutoff", run)
                            if is_replay:
                                with session.lock:
                                    session._tick()
                            else:
                                session.command("step", "next", run)
                                wait_for(lambda: session.last_published > last)
                            log.append("sample", {"seq":session.last_published+1, "bad":float("nan")})
                            self.assertTrue(log.barrier().wait(3))
                            session.command("reset", "archive", run)
                        finally:
                            release.set()
                        report = pending.result(timeout=10)
                    self.assertEqual((report["run"],report["seq"],report["error"]), (run,last,""))
                    self.assertEqual([r["seq"] for r in report["records"]], list(range(last+1)))
                    self.assertFalse(any(e.get("key") in ("after-cutoff","next","archive") for e in report["audit_events"]))
                    self.assertTrue(session.export(run)["error"])
                finally:
                    session.close()

    def test_initializing_empty_run_can_be_exported_and_archived(self):
        hold = Event()
        def wait_then_fail():
            hold.wait(10)
            raise RuntimeError("initialization failed")

        with tempfile.TemporaryDirectory() as root, patch.object(integrated, "IntegratedDisplayLoop", wait_then_fail):
            session = integrated.IntegratedSession(root, integrated.Config(), auto_start=False)
            try:
                old = session.run
                initial = session.export()
                self.assertEqual((initial["seq"], initial["records"], initial["error"]), (-1, [], ""))
                self.assertEqual(initial["audit_events"][0]["last_published_seq"], -1)
                session.command("reset", "init-reset", old)
                hold.set()
                wait_for(lambda: session.error)
                self.assertEqual(session.export(old), initial)
                failed = session.export()
                self.assertEqual((failed["seq"], failed["error"]), (-1,"initialization failed"))
                self.assertEqual(failed["audit_events"][-1]["event"], "failed")
            finally:
                hold.set()
                session.close()

    def test_integrated_command_effect_archive_and_late_retry(self):
        with tempfile.TemporaryDirectory() as root:
            session = integrated.IntegratedSession(root, integrated.Config(), auto_start=False)
            try:
                wait_for(lambda: session.last >= 0)
                run = session.run
                settings = {"active":["heat"]}
                receipt = session.command("events", "external", run, settings)
                session.command("step", "single", run)
                wait_for(lambda: session.last == receipt["first_sample_seq"])
                for i in range(20):
                    session.command("pause", str(i), run)
                self.assertEqual(session.command("events", "external", run, settings), receipt)
                with self.assertRaisesRegex(ValueError, "其他操作"):
                    session.command("resume", "external", run)
                before = session.export()
                events = before["audit_events"]
                self.assertEqual([e["event"] for e in events if e.get("key")=="external"],
                                 ["command_applied", "effective", "command_rejected"])
                actual = next(e for e in events if e["event"]=="effective")
                self.assertEqual((actual["decision_seq"], actual["seq"]), (0, 1))
                self.assertEqual(before["records"][actual["seq"]]["events"], ["heat"])
                self.assertTrue(all(e["wall_time_utc"].endswith("+00:00") for e in events))
                for i in range(4):
                    session.command("reset", f"archive-{i}", session.run)
                self.assertEqual(session.command("events", "external", run, settings), receipt)
                self.assertEqual(session.export(run), before)
                self.assertEqual(session.frame(run, 1)["active"], ["heat"])
                self.assertFalse(hasattr(session, "archives"))
                self.assertFalse(hasattr(session, "receipts"))
            finally:
                session.close()

    def test_replay_cancel_failure_and_read_only_archive(self):
        with tempfile.TemporaryDirectory() as root:
            session = replay.ReplaySession(root, replay.Config(), auto_start=False)
            try:
                wait_for(lambda: session.last_published >= replay.START-1)
                run = session.run
                with session.lock:
                    session.command("begin", "cancelled", run)
                    session.command("cancel", "cancel", run)
                    receipt = session.command("begin", "start", run)
                    session._tick()
                    self.assertEqual(receipt["first_sample_seq"], session.last_published)
                with patch.object(session.log, "append", side_effect=OSError("sample write failed")):
                    session.command("resume", "play", run)
                    wait_for(lambda: session.error)
                before = session.export()
                logs = before["audit_events"]
                applied = [e for e in logs if e["event"]=="effective"]
                self.assertEqual([(e["key"], e["seq"]) for e in applied], [("start", replay.START)])
                self.assertEqual(logs[-1]["reason"], "sample write failed")
                self.assertEqual(before["records"][-1]["seq"], replay.START)
                session.command("reset", "recover", run)
                self.assertEqual(session.export(run), before)
                self.assertEqual(session.frame(run, replay.START)["error"], "sample write failed")
                with self.assertRaisesRegex(ValueError, "复位"):
                    session.command("pause", "stale", run)
            finally:
                session.close()

    def test_writer_failure_keeps_durable_prefix_and_legacy_unindexed_read(self):
        with tempfile.TemporaryDirectory() as root:
            log = Journal(root,"record")
            try:
                for i in range(385):
                    log.append("sample", {"seq":i})
                log.append("sample", {"seq":385,"bad":float("nan")})
                rows = log.sample_prefix(log.barrier(),385)
                self.assertEqual([r["seq"] for r in rows], list(range(385)))
                self.assertTrue(log.error)
                self.assertFalse(hasattr(log,"sample_offsets"))
            finally:
                log.close()
            archived = JournalReader(root,"record")
            self.assertEqual([r["seq"] for r in archived.samples_between(archived.barrier(),256,258)],
                             [256,257,258])
            archived.index_path.unlink()
            self.assertEqual([r["seq"] for r in archived.samples_between(archived.barrier(),256,258)],
                             [256,257,258])

    def test_dnn_and_healing_disk_receipts_reject_conflicts(self):
        from platform_core.risk_control.dnn_mpc import model
        from platform_core.risk_control.dnn_mpc.mpc import Settings
        from platform_core.risk_control.healing_session import HealingService
        from platform_core.risk_control.session import Session

        with tempfile.TemporaryDirectory() as root:
            session = Session(Path(root), model.load(), Settings())
            service = HealingService(Path(root))
            try:
                held = session.command("pause", "hold")
                for i in range(16):
                    session.command("pause", str(i))
                self.assertEqual(session.command("pause", "hold"), held)
                with self.assertRaisesRegex(ValueError, "其他操作"):
                    session.command("resume", "hold")
                self.assertFalse(hasattr(session, "seen"))
                healing = service.create(auto_start=False)
                old = healing.run
                receipt = healing.command("reset", "restart", old, {"speed":1})
                self.assertEqual(healing.command("reset", "restart", old), receipt)
                with self.assertRaisesRegex(ValueError, "其他操作"):
                    healing.command("reset", "restart", old, {"speed":2})
                self.assertFalse(hasattr(healing, "commands"))
            finally:
                service.close()
                session.close()

    def test_fdi_archives_and_receipts_are_read_back_from_disk(self):
        from platform_core.risk_control.fdi_session import FdiService

        with tempfile.TemporaryDirectory() as root:
            service = FdiService(Path(root))
            try:
                session = service.create(auto_start=False)
                wait_for(lambda: session.seq >= 0)
                run = session.run
                held = session.command("pause", "hold", run)
                states = session.samples[0]["groups"]
                for i in range(4):
                    session.command("reset", str(i), session.run)
                self.assertEqual(session.command("pause", "hold", run), held)
                self.assertEqual(session.window(run, 0, 1)["latest"]["groups"], states)
                self.assertEqual(session.snapshot()["archives"][0]["run"], run)
                self.assertEqual(session.export(run)["status"], "ended")
                with self.assertRaisesRegex(ValueError, "其他操作"):
                    session.command("resume", "hold", run)
                self.assertFalse(any(hasattr(session, key) for key in ("receipts","archives","past_segments")))
            finally:
                service.close()
