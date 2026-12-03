"""Exercise the Stage 3 user contract through the same Qt service and HTTP routes."""
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
from fastapi.testclient import TestClient

from platform_core.risk_control import cstr, presentation
from platform_core.risk_control.integrated import IntegratedDisplayLoop, IntegratedLoop
from platform_core.risk_control.integrated_session import COMBINATIONS, SCENARIOS, IntegratedService, options
from platform_core.risk_control.service import ControlService
from platform_core.task_manager import TaskManager
from web_backend.app import app


def wait_for(read, seq):
    end = time.monotonic()+50.
    while time.monotonic() < end:
        frame = read()
        if frame["error"]:
            raise AssertionError(frame["error"])
        if frame["last"] >= seq:
            return frame
        time.sleep(.02)
    raise AssertionError(f"Stage 3 did not publish sample {seq}")


class IntegratedTests(unittest.TestCase):
    def test_each_process_degradation_and_signal_condition_runs_both_comparisons(self):
        offered = {frozenset(group) for group in options()["combinations"]}
        self.assertEqual(sum(len(group) == 2 for group in offered), 12)
        self.assertNotIn(frozenset(("catalyst", "exchanger")), offered)
        self.assertTrue(all(len(group) <= 2 for group in offered))
        for degradation in ("catalyst", "exchanger"):
            for signal in ("measurement", "delivery", "replay"):
                with self.subTest(degradation=degradation, signal=signal):
                    conditions = frozenset((degradation, signal))
                    self.assertIn(conditions, offered)
                    loop = IntegratedDisplayLoop()
                    loop.step(conditions)
                    active = loop.step(conditions)
                    self.assertLess(active["activity" if degradation == "catalyst" else "exchange"], 1.)
                    for phase, row in (("exposure", active), ("recovery", loop.step(set()))):
                        held, trust = row["comparison"], row["trust_comparison"]
                        self.assertEqual((held["start_seq"], trust["start_seq"], trust["episode"]), (0, 0, 1))
                        self.assertEqual((trust["conditions"], trust["phase"]), ([signal], phase))
                        self.assertEqual(held["baseline"]["events"], row["events"])
                        self.assertEqual(trust["baseline"]["events"], row["events"])
                        self.assertEqual(held["baseline"]["seq"], trust["baseline"]["seq"])

    def test_combined_signal_conditions_disable_only_their_two_protections(self):
        for second in ("measurement", "delivery"):
            with self.subTest(second=second):
                conditions = frozenset(("replay", second))
                loop = IntegratedDisplayLoop()
                for _ in range(3):
                    loop.step(set())
                for _ in range(5):
                    row = loop.step(conditions)
                pair = row["trust_comparison"]
                other = pair["baseline"]
                self.assertEqual((pair["start_seq"], pair["phase"], set(pair["conditions"])), (3, "exposure", conditions))
                self.assertEqual(other["events"], row["events"])
                self.assertEqual(other["seq"], row["seq"])
                self.assertIs(loop.signal_reference.model, loop.full.model)
                self.assertIs(loop.signal_reference._inlet.__func__, loop.full._inlet.__func__)
                self.assertEqual(other["observer"], "按收到的测温更新")
                self.assertNotEqual(row["observer"], other["observer"])
                if second == "measurement":
                    self.assertEqual((other["source"], other["T_fb"]), ("主釜温直通", other["T_raw"]))
                    self.assertNotEqual(row["T_fb"], row["T_raw"])
                    self.assertEqual(other["delivery_est"], row["delivery_est"])
                else:
                    self.assertEqual(loop.signal_reference.gate.mode, loop.full.gate.mode)
                    self.assertEqual(other["delivery_est"], 0.)
                    self.assertNotEqual(row["delivery_est"], 0.)
                self.assertAlmostEqual(row["q_actual"] - row["q_cmd"], other["q_actual"] - other["q_cmd"])
                self.assertTrue(np.isfinite([row["T"], other["T"], row["q_actual"], other["q_actual"]]).all())

    def test_signal_references_disable_only_the_selected_processing(self):
        loop = IntegratedDisplayLoop()
        self.assertIsNone(loop.initial()["trust_comparison"])
        self.assertIsNone(loop.step({"heat"})["trust_comparison"])
        for _ in range(3):
            row = loop.step({"measurement"})
        pair = row["trust_comparison"]
        other = pair["baseline"]
        self.assertEqual((pair["episode"], pair["conditions"], pair["phase"]),
                         (1, ["measurement"], "exposure"))
        self.assertEqual(other["source"], "主釜温直通")
        self.assertEqual(other["T_fb"], other["T_raw"])
        self.assertNotEqual(row["T_fb"], row["T_raw"])
        self.assertEqual(loop.signal_reference.observer.policy, "candidate")

        for _ in range(2):
            row = loop.step({"delivery"})
        pair = row["trust_comparison"]
        other = pair["baseline"]
        self.assertEqual((pair["episode"], pair["start_seq"], pair["conditions"]), (2, 4, ["delivery"]))
        self.assertEqual(loop.signal_reference.gate.mode, "guard")
        self.assertEqual(loop.signal_reference.observer.policy, "candidate")
        self.assertAlmostEqual(row["delivery_est"], -2.)
        self.assertEqual(other["delivery_est"], 0.)
        self.assertAlmostEqual(row["q_actual"]-row["q_cmd"], other["q_actual"]-other["q_cmd"])

        for _ in range(2):
            row = loop.step({"delivery", "measurement"})
        pair = row["trust_comparison"]
        self.assertEqual((pair["episode"], pair["conditions"]), (3, ["delivery", "measurement"]))
        self.assertEqual(pair["baseline"]["T_raw"], pair["baseline"]["T_fb"])
        self.assertEqual(pair["baseline"]["delivery_est"], 0.)
        row = loop.step({"replay"})
        pair = row["trust_comparison"]
        self.assertEqual((pair["episode"], pair["conditions"]), (4, ["replay"]))
        self.assertEqual(loop.signal_reference.gate.mode, "guard")
        self.assertEqual(pair["baseline"]["observer"], "按收到的测温更新")
        self.assertNotEqual(row["observer"], pair["baseline"]["observer"])
        self.assertEqual(pair["baseline"]["delivery_est"], row["delivery_est"])
        self.assertEqual((row["events"], row["seq"]), (pair["baseline"]["events"], pair["baseline"]["seq"]))
        self.assertIsNone(row["comparison"])
        self.assertIsNone(row["trust_comparison_error"])

    def test_signal_recovery_reexposure_and_matched_self_healing(self):
        loop = IntegratedDisplayLoop()
        loop.step(set())
        # Seed a measured concentration outside the SCSC band before forking:
        # both signal branches must apply the same upper-layer policy.
        loop.full.state[0] += .002
        first = loop.step({"catalyst", "measurement"})
        pair, held = first["trust_comparison"], first["comparison"]
        other = pair["baseline"]
        self.assertEqual(first["healing"], "SCSC 更新入口设定")
        self.assertEqual(other["healing"], first["healing"])
        self.assertEqual(first["Ci"], other["Ci"])
        self.assertNotEqual(first["Ci"], held["baseline"]["Ci"])
        self.assertIs(loop.signal_reference.model, loop.full.model)
        np.testing.assert_array_equal(loop.signal_reference.mapping, loop.full.mapping)
        previous = pair["full_iae"].copy()
        recovery = loop.step({"catalyst"})
        recovered = recovery["trust_comparison"]
        self.assertEqual((recovered["episode"], recovered["start_seq"], recovered["phase"]),
                         (pair["episode"], pair["start_seq"], "recovery"))
        self.assertEqual(recovered["baseline"]["events"], ["catalyst"])
        self.assertAlmostEqual(recovered["full_iae"]["C"], previous["C"]+
                               abs(recovery["C"]-cstr.NOMINAL[0])*cstr.SAMPLE_MIN)
        for group, expected in (("baseline_iae", recovered["baseline"]), ("full_iae", recovery)):
            self.assertAlmostEqual(recovered[group]["T"], pair[group]["T"]+
                                   abs(expected["T"]-first["T_ref"])*cstr.SAMPLE_MIN)

        again = loop.step({"catalyst", "measurement"})
        new = again["trust_comparison"]
        self.assertEqual((new["episode"], new["start_seq"], new["phase"]), (2, 3, "exposure"))
        self.assertEqual(again["comparison"]["start_seq"], held["start_seq"])
        self.assertAlmostEqual(new["full_iae"]["T"], abs(again["T"]-again["T_ref"])*cstr.SAMPLE_MIN)
        # Degradation can stop while the signal condition persists.
        self.assertEqual(loop.step({"measurement"})["trust_comparison"]["episode"], 2)

    def test_failure_of_one_reference_does_not_stop_the_other(self):
        loop = IntegratedDisplayLoop()
        loop.step({"catalyst", "measurement"})
        with patch.object(loop.signal_reference, "step", side_effect=RuntimeError("信号对照测试故障")):
            row = loop.step({"catalyst", "measurement"})
            self.assertIsNone(row["trust_comparison"])
            self.assertIn("信号对照测试故障", row["trust_comparison_error"])
            self.assertIsNotNone(row["comparison"])
            self.assertEqual(row["command_count"], 1)
        self.assertIsNone(loop.step(set())["trust_comparison"])
        with patch.object(loop.baseline, "_interval", side_effect=RuntimeError("入口保持测试故障")):
            row = loop.step({"measurement"})
            self.assertIsNone(row["comparison"])
            self.assertIsNotNone(row["trust_comparison"])
            self.assertIsNone(row["trust_comparison_error"])
            self.assertEqual(row["trust_comparison"]["episode"], 2)

    def test_signal_pairs_persist_across_disk_history_and_reset(self):
        with tempfile.TemporaryDirectory() as folder, patch("platform_core.risk_control.integrated_session.HISTORY", 2):
            service = IntegratedService(Path(folder))
            try:
                session = service.create(auto_start=False)
                run = wait_for(session.frame, 0)["run"]
                def advance(k, active):
                    session.command("events", f"select-{k}", run, {"active": active})
                    session.command("step", f"step-{k}", run)
                    return wait_for(session.frame, k)["point"]
                first = advance(1, ["measurement", "replay"])
                recovery = advance(2, [])
                second = advance(3, ["delivery", "replay"])
                third = advance(4, ["measurement", "replay"])
                self.assertEqual((first["trust_comparison"]["episode"], recovery["trust_comparison"]["phase"],
                                  second["trust_comparison"]["episode"]), (1, "recovery", 2))
                self.assertEqual(third["trust_comparison"]["episode"], 3)
                archived = session.frame(run, 1)
                self.assertEqual(archived["point"]["trust_comparison"], first["trust_comparison"])
                self.assertEqual(archived["process"]["labels"]["MEASUREMARK"], "1")
                self.assertEqual(archived["process"]["labels"]["OBSACTIVE"], "1")
                session.command("reset", "new", run)
                self.assertIsNone(wait_for(session.frame, 0)["point"]["trust_comparison"])
                self.assertEqual(session.frame(run, 2)["point"]["trust_comparison"], recovery["trust_comparison"])
                self.assertEqual(session.frame(run, 1)["process"], archived["process"])
                self.assertEqual(session.frame(run, 3)["process"]["labels"]["EXECMARK"], "1")
                self.assertEqual(session.frame(run, 3)["process"]["labels"]["OBSACTIVE"], "1")
                self.assertTrue(options()["trust_comparison"])
            finally:
                service.close()

    def test_degradation_comparison_forks_current_state_and_holds_actual_inlet(self):
        loop = IntegratedDisplayLoop()
        self.assertIsNone(loop.initial()["comparison"])
        # A prior inlet change belongs to both branches, even when degradation
        # is applied later in the same run. The controller and observer are warm.
        inlet = cstr.INLET + [0.015, 0.4, -0.3]
        with patch.object(loop.full, "_inlet", return_value=(inlet.copy(), "既有入口设定")):
            for events in ({"heat"}, {"measurement"}, set()):
                self.assertIsNone(loop.step(events)["comparison"])
        first = loop.full.seq
        totals = {"full_iae": {"C": 0., "T": 0.}, "baseline_iae": {"C": 0., "T": 0.}}
        fork = loop._fork
        def check_fork():
            fork()
            full, other = loop.full, loop.baseline
            for name in ("state", "inlet", "warm"):
                np.testing.assert_array_equal(getattr(full, name), getattr(other, name))
            for name in ("seq", "last_command", "flow_read", "integral", "last_healing", "fallback", "ages"):
                self.assertEqual(getattr(full, name), getattr(other, name))
            self.assertIs(full.model, other.model)
            self.assertIsNot(full.gate, other.gate)
            np.testing.assert_array_equal(full.gate.cov, other.gate.cov)
            self.assertIsNot(full.observer, other.observer)
            np.testing.assert_array_equal(full.observer.state, other.observer.state)
        for k, events in enumerate(({"catalyst"}, {"catalyst", "measurement"},
                                    {"exchanger"}, {"heat", "replay"}, set())):
            with patch.object(loop, "_fork", side_effect=check_fork) as spawn:
                row = loop.step(events)
            self.assertEqual(spawn.call_count, int(k == 0))
            pair = row["comparison"]
            other = pair["baseline"]
            self.assertEqual((pair["start_seq"], pair["start_t"]), (first, first*cstr.SAMPLE_MIN))
            self.assertEqual((row["seq"], row["events"]), (other["seq"], other["events"]))
            np.testing.assert_array_equal([other[name] for name in ("Ci", "Ti", "Tci")], inlet)
            self.assertEqual(loop.full.ages, loop.baseline.ages)
            self.assertIsNone(row["comparison_error"])
            if k == 0:
                first_totals = pair["baseline_iae"]
            for label, values in (("full_iae", row), ("baseline_iae", other)):
                for name, reference in (("C", pair["C_ref"]), ("T", row["T_ref"])):
                    totals[label][name] += abs(values[name]-reference)*cstr.SAMPLE_MIN
                    self.assertAlmostEqual(pair[label][name], totals[label][name])
        self.assertLess(first_totals["C"], pair["baseline_iae"]["C"])

    def test_failed_comparison_never_stops_the_main_controller(self):
        loop = IntegratedDisplayLoop()
        first = loop.step({"exchanger"})
        self.assertIsNotNone(first["comparison"])
        with patch.object(loop.baseline, "_interval", side_effect=ValueError("独立对照故障")) as attempt:
            for seq in (2, 3):
                row = loop.step(set())
                self.assertEqual((row["seq"], row["command_count"], row["plant_steps"]), (seq, 1, 1))
                self.assertIsNone(row["comparison"])
                self.assertIn("独立对照故障", row["comparison_error"])
            attempt.assert_called_once()

    def test_reference_compute_time_is_outside_each_main_solver_budget(self):
        loop = IntegratedDisplayLoop()
        now = [100.]
        budgets = []
        def solve(model, state, previous, ref, settings, warm, inlet, *, deadline, **corrections):
            budgets.append(deadline-now[0])
            # Advance only a synthetic clock, including a long auxiliary solve.
            now[0] += 4. if len(budgets) % 2 == 0 else .05
            return np.full(settings.horizon, previous), {}
        with patch("platform_core.risk_control.integrated.time") as clock, \
                patch("platform_core.risk_control.integrated.mpc.solve", side_effect=solve):
            clock.perf_counter.side_effect = lambda: now[0]
            for events in ({"exchanger"}, set()):
                row = loop.step(events)
                self.assertEqual(row["controller"], "DNN-MPC")
                self.assertEqual(row["comparison"]["baseline"]["controller"], "DNN-MPC")
        self.assertEqual(len(budgets), 4)
        self.assertGreater(budgets[0], 0.)
        np.testing.assert_allclose(budgets, budgets[0])

    def test_paired_samples_survive_history_withdrawal_and_reset(self):
        with tempfile.TemporaryDirectory() as folder, patch("platform_core.risk_control.integrated_session.HISTORY", 3):
            service = IntegratedService(Path(folder))
            try:
                session = service.create(auto_start=False)
                run = wait_for(session.frame, 0)["run"]
                def command(kind, key, settings=None):
                    return session.command(kind, key, run, settings)
                command("events", "planned", {"active": ["exchanger"]})
                command("events", "cleared-before-first-step", {"active": []})
                command("step", "step-1")
                self.assertIsNone(wait_for(session.frame, 1)["point"]["comparison"])
                command("events", "apply", {"active": ["exchanger"]})
                for seq in range(2, 8):
                    command("step", f"step-{seq}")
                    point = wait_for(session.frame, seq)["point"]
                    if seq == 2:
                        first = point
                        command("events", "withdraw", {"active": []})
                    self.assertEqual(point["comparison"]["start_seq"], 1)
                self.assertEqual(point["events"], [])
                self.assertEqual(session.frame(run, 2)["point"]["comparison"], first["comparison"])
                command("reset", "new-run")
                self.assertIsNone(wait_for(session.frame, 0)["point"]["comparison"])
                self.assertEqual(session.frame(run, 7)["point"]["comparison"], point["comparison"])
                self.assertTrue(options()["healing_comparison"])
            finally:
                service.close()

    def test_live_entry_and_preset_reset_preserve_playback(self):
        with tempfile.TemporaryDirectory() as folder:
            service = IntegratedService(Path(folder))
            try:
                session = service.create()
                live = wait_for(session.frame, 2)
                self.assertEqual(live["status"], "running")
                self.assertEqual(live["scenario"], "nominal")
                self.assertEqual(SCENARIOS[live["scenario"]][1], ())
                self.assertTrue(all(not row["events"] for row in live["samples"]))
                reset = session.command("reset", "running-reset", live["run"], {"scenario": "nominal"})
                self.assertNotEqual(reset["run"], live["run"])
                self.assertEqual(reset["status"], "running")
                self.assertEqual(wait_for(session.frame, 2)["scenario"], "nominal")
                session.command("pause", "pause", reset["run"])
                paused = session.command("reset", "paused-reset", reset["run"])
                self.assertEqual(paused["status"], "paused")
                self.assertEqual(wait_for(session.frame, 0)["last"], 0)
                session.command("step", "step", paused["run"])
                self.assertEqual(wait_for(session.frame, 1)["status"], "paused")
            finally:
                service.close()

    def test_apply_to_next_available_decision_and_keep_the_old_sample(self):
        entered, release = Event(), Event()
        original_step = IntegratedLoop.step

        def blocked_step(engine, events):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("step was not released")
            return original_step(engine, events)

        with tempfile.TemporaryDirectory() as folder, patch.object(IntegratedLoop, "step", blocked_step):
            service = IntegratedService(Path(folder))
            try:
                session = service.create()
                self.assertTrue(entered.wait(20))
                run = session.run
                command = lambda kind, key, settings=None: session.command(kind, key, run, settings)
                receipt = command("scenario", "apply", {"scenario": "withdrawal"})
                self.assertEqual((receipt["run"], receipt["status"], receipt["decision_seq"]), (run, "running", 1))
                command("pause", "pause")
                release.set()
                old = wait_for(session.frame, 1)
                self.assertEqual((old["point"]["scenario"], old["active"], old["upcoming"]),
                                 ("nominal", [], ["heat"]))
                self.assertEqual(old["archives"], [])
                for seq in range(2, 43):
                    command("step", f"step-{seq}")
                    frame = wait_for(session.frame, seq)
                    elapsed = frame["point"]["decision_seq"] - receipt["decision_seq"]
                    expected = (["heat"] if elapsed < 33 else []) + (["replay"] if 30 <= elapsed < 40 else [])
                    self.assertEqual(frame["active"], expected)
                    self.assertEqual((frame["run"], frame["scenario"], frame["point"]["plan_start"]),
                                     (run, "withdrawal", 1))
                    self.assertAlmostEqual(frame["samples"][-2]["T"], frame["point"]["T_start"])
                    self.assertEqual(command("scenario", "apply", {"scenario": "withdrawal"}), receipt)
                command("events", "overlay", {"active": ["delivery"]})
                self.assertEqual(session.frame()["upcoming"], ["delivery"])
                command("scenario", "again", {"scenario": "withdrawal"})
                self.assertEqual(session.frame()["upcoming"], ["heat"])
                clear = command("scenario", "clear", {"scenario": "nominal"})
                self.assertEqual((clear["decision_seq"], clear["status"]), (42, "paused"))
                command("step", "clear-step")
                cleared = wait_for(session.frame, 43)
                self.assertEqual((cleared["active"], cleared["point"]["scenario"], cleared["archives"]),
                                 ([], "nominal", []))
                command("reset", "new")
                for seq, scenario in ((1, "nominal"), (2, "withdrawal"), (42, "withdrawal"), (43, "nominal")):
                    self.assertEqual(session.frame(run, seq)["scenario"], scenario)
            finally:
                release.set()
                service.close()

    def test_all_presets_obey_the_exposed_combinations(self):
        self.assertEqual({frozenset(group) for group in options()["combinations"]}, COMBINATIONS)
        for title, windows in SCENARIOS.values():
            for boundary in {0, *(v for _, start, end in windows for v in (start, end) if v is not None)}:
                events = frozenset(key for key, lo, hi in windows if lo <= boundary and (hi is None or boundary < hi))
                self.assertIn(events, COMBINATIONS, title)

    def test_feedback_and_flow_compensation_use_observations(self):
        system = IntegratedLoop()
        first = system.step({"delivery", "measurement"})
        second = system.step({"delivery", "measurement"})
        self.assertEqual((first["command_count"], first["plant_steps"]), (1, 1))
        self.assertEqual(first["delivery_est"], 0.)
        self.assertLess(first["q_actual"], first["q_cmd"])
        self.assertAlmostEqual(second["delivery_est"], first["q_actual"]-first["q_cmd"])
        self.assertLess(second["primary_weight"], first["primary_weight"])
        self.assertAlmostEqual(second["T_start"], first["T"])
        stale = system.step({"heat", "replay"})
        self.assertEqual(stale["copy_quality"], "历史记录")
        self.assertNotEqual(stale["source_run"], "current")
        self.assertNotEqual(stale["observer"], "当前测温更新")
        self.assertTrue(stale["model_version"])

    def test_transport_parity_scenario_only_controls_and_history(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tasks = TaskManager(root/"tasks")
            service = ControlService(tasks, root/"web")
            desktop = IntegratedService(root/"desktop")
            try:
                client = TestClient(app)
                self.addCleanup(client.close)
                with patch("web_backend.app.cstr_service", service):
                    prefix = "/api/cstr/integrated"
                    catalog = client.get(prefix+"/config").json()
                    self.assertEqual(catalog, options())
                    self.assertTrue(catalog["live_scenarios"])
                    self.assertEqual(catalog["defaults"], {"scenario": "nominal"})
                    self.assertEqual(client.post(prefix+"/sessions", json={"settings": {"gain": 10}}).status_code, 400)
                    session = desktop.create({"scenario": "nominal"}, auto_start=False)
                    created = client.post(prefix+"/sessions", json={"settings": {"scenario": "nominal"},
                                                                  "auto_start": False}).json()
                    url = prefix+"/sessions/"+created["id"]
                    owner = {"X-Control-Owner": created["owner"]}
                    run = created["run"]
                    def submit(kind, key, settings=None, headers=owner):
                        return client.post(url+"/commands", headers=headers,
                                           json=dict(kind=kind, key=key, run=run, settings=settings))
                    read = lambda: client.get(url, headers=owner).json()
                    wait_for(read, 0)
                    wait_for(session.frame, 0)
                    self.assertEqual(submit("events", "unauthorized", {"active": []}, {}).status_code, 403)
                    self.assertEqual(submit("events", "invalid", {"active": ["catalyst", "exchanger"]}).status_code, 400)
                    self.assertEqual(submit("events", "three", {"active": ["measurement", "replay", "delivery"]}).status_code, 400)
                    self.assertEqual(submit("events", "extra", {"active": [], "compensation": False}).status_code, 400)
                    for k, events in enumerate((["heat"], ["heat", "replay"], [], ["delivery", "measurement"],
                                                ["measurement", "replay"], ["delivery", "replay"]), 1):
                        settings = {"active": events}
                        session.command("events", f"e{k}", session.run, settings)
                        self.assertEqual(submit("events", f"e{k}", settings).status_code, 200)
                        session.command("step", f"s{k}", session.run)
                        response = submit("step", f"s{k}")
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(submit("step", f"s{k}").json(), response.json())
                        a, b = wait_for(session.frame, k), wait_for(read, k)
                        self.assertEqual(a["point"], b["point"])
                        self.assertEqual(a["process"], b["process"])
                        self.assertEqual(set(b["active"]), set(events))
                        self.assertEqual(b["process"]["labels"]["METERREAD"], f"{b['point']['q_previous']:.2f}")
                        labels = b["process"]["labels"]
                        svg = ElementTree.fromstring(presentation.render_tokens(labels))
                        for event, flag, caption in (("measurement", "MEASUREMARK", "MEASURELABEL"),
                                                     ("delivery", "EXECMARK", "EXECLABEL"),
                                                     ("replay", "OBSACTIVE", "OBSLABEL")):
                            self.assertEqual(labels[flag], "1" if event in events else "0")
                            self.assertEqual(labels[caption], catalog["events"][event] if event in events else "")
                        for link, event in (("measurement-marker", "measurement"), ("execution-marker", "delivery"),
                                            ("replay-observer-branch", "replay")):
                            group = svg.find(f".//*[@id='{link}']")
                            self.assertEqual(group.get("opacity"), "1" if event in events else "0")
                            if event in events:
                                self.assertIn(catalog["events"][event], [node.text for node in group.findall("{*}text")])
                        if len(set(events) & {"delivery", "measurement", "replay"}) == 2:
                            self.assertEqual(labels["SIGNALLABEL"], "同时受扰")
                        if set(events) == {"delivery", "measurement"}:
                            old = {key: value for key, value in labels.items()
                                   if key not in ("MEASURELABEL", "EXECLABEL", "OBSLABEL")}
                            legacy_svg = presentation.render_tokens(old)
                            self.assertNotIn("@@", legacy_svg)
                            for link in ("execution-marker", "measurement-marker"):
                                element = ElementTree.fromstring(legacy_svg).find(f".//*[@id='{link}']/{{*}}text")
                                self.assertEqual(element.text, "同时受扰")
                    archived = read()["point"]
                    self.assertEqual(submit("scenario", "invalid-preset", {}).status_code, 400)
                    self.assertEqual(submit("scenario", "unknown-preset", {"scenario": "unknown"}).status_code, 400)
                    applied = submit("scenario", "apply-preset", {"scenario": "dual_fdi"}).json()
                    self.assertEqual((applied["run"], applied["decision_seq"], applied["status"]), (run, k, "paused"))
                    self.assertEqual(read()["last"], k)
                    self.assertEqual(submit("step", "preset-step").status_code, 200)
                    self.assertEqual(wait_for(read, k+1)["point"]["scenario"], "dual_fdi")
                    report = client.get(url+"/export", params={"run": run}).json()
                    self.assertEqual([r["seq"] for r in report["records"]], list(range(k+2)))
                    self.assertEqual(report["records"][k]["trust_comparison"], archived["trust_comparison"])
                    reset = submit("reset", "reset", {"scenario": "feedback"}).json()
                    self.assertEqual(client.get(url+"/export", params={"run": run}).json(), report)
                    self.assertEqual(client.get(url+"/export", params={"run": "unknown"}).status_code, 404)
                    self.assertNotEqual(reset["run"], run)
                    old = client.get(url, params={"run": run, "at": k}).json()
                    self.assertEqual(old["point"], archived)
                    self.assertEqual(submit("resume", "stale").status_code, 400)
                    self.assertEqual(client.delete(url, headers=owner).status_code, 200)
                    self.assertEqual(client.get(url).status_code, 404)
            finally:
                desktop.close()
                service.close()
                tasks.shutdown()
