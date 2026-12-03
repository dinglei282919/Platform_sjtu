"""Check the desktop states that mirror the two CSTR workflow pages."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QHBoxLayout, QPushButton, QRadioButton

from desktop.risk_control.workspace import RiskWorkspace
from platform_core.risk_control import DNN_CONTROL_TITLE, DNN_TRAINING_TITLE, NAVIGATION


class CstrWorkspaceLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.task = {"status": "running", "progress": {"percent": 50, "history": [(1, .3, .4)]}}
        service = SimpleNamespace(models=lambda: [], tasks={"job": self.task}, train=lambda *_: "job")
        self.workspace = RiskWorkspace(service)
        self.page = self.workspace.dnn_mpc_page
        self.addCleanup(self.workspace.close)
        self.page.timer.stop()
        self.workspace.setAttribute(Qt.WA_DontShowOnScreen)
        self.workspace.resize(1440, 900)
        self.workspace.select_page(DNN_TRAINING_TITLE)
        self.workspace.show()
        QTest.qWait(20)

    def test_fields_and_cards_reflow_when_the_workspace_is_resized(self):
        w = self.page
        stage = w.currentWidget()
        left, right = stage.panels
        self.assertEqual(left.y(), right.y())
        self.assertGreater(right.width(), left.width()*2)
        self.assertEqual(w.training_grid.columns, 2)
        self.workspace.resize(1030, 760)
        QTest.qWait(20)
        self.assertEqual(left.y(), right.y())
        self.assertEqual(w.training_grid.columns, 1)
        self.workspace.resize(700, 640)
        QTest.qWait(20)
        self.assertGreaterEqual(right.y(), left.y()+left.height())
        self.assertEqual(left.width(), right.width())
        self.workspace.resize(1440, 900)
        QTest.qWait(20)
        self.assertEqual(left.y(), right.y())
        self.assertEqual(w.training_grid.columns, 2)

    def test_simulation_pages_end_with_the_same_three_run_actions(self):
        from desktop.risk_control.fdi_page import FdiTrialPage
        from desktop.risk_control.healing_page import HealingPage
        from desktop.risk_control.replay_page import ReplayPage

        pages = [self.page.simulation_page, self.workspace.integrated_page]
        for page in (HealingPage(None, "scsc"), HealingPage(None, "ccsc"), FdiTrialPage("measurement", None),
                     FdiTrialPage("execution", None), ReplayPage(None)):
            self.addCleanup(page.close)
            pages.append(page)
        for page in pages:
            with self.subTest(page=type(page).__name__):
                panel = page.parameters
                footer = panel.itemAt(panel.count()-1).layout()
                self.assertIsInstance(footer, QHBoxLayout)
                buttons = [footer.itemAt(i).widget() for i in range(footer.count())]
                self.assertEqual([b.text() for b in buttons], ["结束", "复位", "导出记录"])
                self.assertTrue(all(b.property("role") == "secondary" for b in buttons))
                self.assertEqual(panel.itemAt(panel.count()-2).widget().text(), "导入历史记录")
                for button in buttons:
                    self.assertEqual(sum(b.text() == button.text() for b in page.findChildren(QPushButton)), 1)

    def test_mpc_export_suggests_filename_for_the_running_experiment(self):
        session = Mock(run="01abc")
        with patch.object(self.page, "_ensure_session", return_value=session), patch.object(self.page, "_save_json") as save:
            self.page._export()
        save.assert_called_once_with("导出记录", "cstr-mpc-run-01abc.json", session.export)

    def test_empty_archive_can_be_selected_exported_and_reopened(self):
        from desktop.risk_control.integrated_page import IntegratedPage
        from desktop.risk_control.record_browser import RecordBrowser
        from desktop.risk_control.replay_page import ReplayPage
        from platform_core.risk_control import integrated_session, replay_session

        for module, session_type, page_type, initializer in (
            (integrated_session, integrated_session.IntegratedSession, IntegratedPage, "IntegratedDisplayLoop"),
            (replay_session, replay_session.ReplaySession, ReplayPage, "ReplaySession._tick"),
        ):
            with self.subTest(page=page_type.__name__), tempfile.TemporaryDirectory() as root:
                with patch(f"{module.__name__}.{initializer}", side_effect=RuntimeError("initialization failed")):
                    session = session_type(root, module.Config(), auto_start=False)
                    page = page_type(Mock())
                    try:
                        page.session = session
                        with session.lock:
                            self.assertTrue(session.lock.wait_for(lambda: bool(session.error), 5))
                        old = session.run
                        session.command("reset", "new-run", old)
                        page.refresh()
                        index = page.records.findData(old)
                        self.assertGreater(index, 0)
                        self.assertTrue(page.records.model().item(index).isEnabled())
                        page.records.setCurrentIndex(index)
                        self.assertFalse(page.position.isEnabled())
                        self.assertTrue(page.save.isEnabled())
                        self.assertEqual(page.message.text(), "initialization failed")
                        path = Path(root) / "export.json"
                        with patch("desktop.risk_control.run_export.QFileDialog.getSaveFileName", return_value=(str(path), "")):
                            page.save.click()
                        report = json.loads(path.read_bytes())
                        self.assertEqual((report["run"], report["records"]), (old, []))
                        opener = next(b for b in page.findChildren(QPushButton) if b.text() == "导入历史记录")
                        with patch("desktop.risk_control.run_export.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                            opener.click()
                        viewer = page.findChild(RecordBrowser)
                        self.assertIsNotNone(viewer)
                        for _ in range(250):
                            if viewer.at_time.text() == "首个样本前":
                                break
                            QTest.qWait(20)
                        self.assertEqual(viewer.at_time.text(), "首个样本前")
                        self.assertEqual(viewer.info["run"], old)
                        self.assertIn("initialization failed", viewer.events.text())
                        viewer.reject()
                        page.follow.click()
                        self.assertFalse(page.records.currentData())
                    finally:
                        page.close()
                        session.close()

    def test_integrated_event_picker_can_hold_a_legacy_condition_and_inspect_history(self):
        page = self.workspace.integrated_page
        self.assertFalse(page.findChildren(QRadioButton))
        page.session = Mock()
        page.refresh = Mock()
        page.frame = dict(error="", status="paused", live_run="test", live_scenario="constant",
                          manual=False, active=["replay"], upcoming=["heat"], allowed=list(page.events))
        page._event_controls()
        self.assertTrue(page.checks["heat"].isChecked())
        page.checks["heat"].click()
        page.checks["heat"].click()
        self.assertTrue(page.apply.isEnabled())
        page.apply.click()
        args = page.session.command.call_args.args
        self.assertEqual((args[0], args[2:]), ("events", ("test", {"active": ["heat"]})))
        page.clear_events.click()
        self.assertEqual(page.session.command.call_args.args[3], {"active": []})
        page.at = 3
        page._event_controls()
        self.assertTrue(page.checks["replay"].isChecked())
        self.assertFalse(page.checks["heat"].isChecked())
        self.assertFalse(page.clear_events.isEnabled())

    def test_integrated_readings_show_each_channel_with_its_own_symbol_and_value(self):
        page = self.workspace.integrated_page
        page.show_readings(dict(source="夹套独立估计", healing="入口保持", observer="保持可信估计", controller="DNN-MPC",
                                decision_t=.2, T_start=430.91, T_raw=431.44, T_fb=430.88, delivery_est=-2.,
                                Ci=1.002, Ti=350., Tci=349., source_seq=8, source_run="archive",
                                heat_est=.2, heat_used=.1, q_cmd=151., q_actual=149.))
        feedback, inlet, observer, flow = page.readings
        self.assertTrue(all(reading.textFormat() == Qt.RichText for reading in page.readings))
        for part in ("430.91", "<sub>m</sub>(k) 431.44", "<sub>fb</sub>(k) 430.88"):
            self.assertIn(part, feedback.text())
        self.assertIn("<sub>i</sub> 1.002", inlet.text())
        self.assertIn("<sub>ci</sub> 349.00", inlet.text())
        self.assertIn("历史 #8", observer.text())
        self.assertIn("有效估计 0.100", observer.text())
        self.assertIn("<sub>c,cmd</sub> 151.00", flow.text())
        self.assertIn("<sub>c</sub> 149.00", flow.text())
        temperature = page.charts["temperature"]
        concentration = page.charts["healing_concentration"]
        feedback_trend = page.charts["feedback"]
        flow_trend = page.charts["command"]
        self.assertIn("T<sub>ref</sub>", temperature.heading.text())
        self.assertIn("C<sub>ref</sub>", concentration.lines[2].name())
        self.assertIn("T<sub>fb</sub>", feedback_trend.lines[2].name())
        self.assertEqual(flow_trend.sample_tip.textFormat(), Qt.RichText)
        marker = flow_trend.chart().legend().markers(flow_trend.lines[1])[0]
        self.assertIn("Q<sub>c,cmd</sub>", marker.label())

    def test_integrated_primary_plots_compare_temperature_and_delivered_flow(self):
        page = self.workspace.integrated_page
        self.workspace.pages.setCurrentWidget(page)
        row = dict(seq=1, decision_seq=0, decision_t=0., t=.1, T_start=430., T=431., T_ref=430.,
                   T_raw=430., T_fb=430., q_actual=147., q_cmd=149., C=.101, events=["delivery", "replay"])
        pair = dict(episode=1, start_seq=0, start_t=0., conditions=row["events"], phase="exposure",
                    baseline=dict(T=432., q_actual=145., q_cmd=147.), full_iae=dict(T=.1), baseline_iae=dict(T=.2))
        row["trust_comparison"] = pair
        data = dict(run="test", point=row, samples=[row])
        page.draw_trends(data, (0., 1.))
        visible = {key for key, chart in page.charts.items() if chart.isVisible()}
        self.assertEqual(visible, {"temperature", "flow"})
        self.assertEqual(page.charts["flow"].sample_rows, [[0., 147.]])
        self.assertEqual(page.charts["flow"].sample_groups, [[(0., 145.)]])
        self.assertNotIn("阀指令", page.trust_summary.text())
        page.diagnostics_toggle.click()
        page.draw_trends(data, (0., 1.))
        self.assertTrue(page.charts["concentration"].isVisible())
        self.assertEqual(page.charts["command"].sample_rows, [[0., 147., 149.]])
        self.assertIn("区间阀指令", page.trust_diagnostics.text())
        self.assertIn("本段温度绝对误差积分", page.trust_diagnostics.text())
        row["comparison"] = dict(start_seq=0, start_t=0., C_ref=.1, baseline=dict(T=433., C=.099),
                                 full_iae=dict(T=.1, C=.001), baseline_iae=dict(T=.3, C=.002))
        page.diagnostics_toggle.click()
        page.draw_trends(data, (0., 1.))
        visible = {key for key, chart in page.charts.items() if chart.isVisible()}
        self.assertEqual(visible, {"temperature", "flow", "healing_temperature", "healing_concentration"})
        self.assertEqual(page.charts["healing_temperature"].sample_rows, [[.1, 431., 433., 430.]])
        self.assertEqual(page.charts["healing_concentration"].sample_rows, [[.1, .101, .099, .1]])
        for width in (1440, 940):
            self.workspace.resize(width, 760)
            QTest.qWait(20)
            for upper, lower in (("temperature", "flow"), ("healing_temperature", "healing_concentration")):
                first, second = page.charts[upper], page.charts[lower]
                self.assertGreaterEqual(second.y(), first.y()+first.height())
                self.assertEqual(first.width(), second.width())
        page.frame = data
        flow = page.charts["flow"]
        bar = page.verticalScrollBar()
        bar.setValue(bar.value()+flow.mapTo(page.viewport(), flow.rect().center()).y()-page.viewport().height()//2)
        before = flow.mapToGlobal(QPoint()).y()
        def select_normal(seq):
            page.at = seq
            normal = dict(row, events=[], comparison=None, trust_comparison=None)
            page.frame = dict(run="test", point=normal, samples=[normal])
            page.draw_trends(page.frame, (0., 1.))
        page._pin = select_normal
        flow.pan_started.emit()
        page._queue_pan(0)
        flow.pan_finished.emit()
        QTest.qWait(30)
        self.assertEqual(flow.mapToGlobal(QPoint()).y(), before)
        self.assertFalse(page.charts["healing_temperature"].isVisible())

    def test_integrated_drag_previews_cached_curves_then_commits_once(self):
        page = self.workspace.integrated_page
        self.workspace.pages.setCurrentWidget(page)
        rows = [dict(seq=k, t=k*.1, decision_t=(k-1)*.1, decision_seq=k-1, events=[],
                     T=430.+k*.0001, T_ref=430., T_start=430., q_actual=148., C=.1) for k in range(401)]
        selected = rows[340]
        selected["comparison"] = dict(start_seq=331, start_t=33.1, C_ref=.1, baseline=dict(T=431., C=.102),
                                      full_iae=dict(T=.1, C=.001), baseline_iae=dict(T=.3, C=.002))
        page.frame = dict(run="archive", last=400, point=selected, samples=rows[181:341])
        domain = page.window.update("archive", 340, 400, False)
        page.draw_trends(page.frame, domain)
        page.session = Mock()
        page.session.frame.side_effect = lambda run, end: {"samples": rows[max(0,end-159):end+1]}
        page._pin = Mock()
        chart = page.charts["healing_temperature"]
        chart.pan_started.emit()
        for first in (154, 153, 150):
            chart.pan_to.emit(first*.1)
        self.assertEqual(page.session.frame.call_count, 0)
        page._preview_pan()
        self.assertTrue(chart.isVisible())
        self.assertEqual(chart.domain, (15., 27.))
        self.assertEqual(chart.sample_rows[-1][1], rows[269]["T"])
        self.assertEqual(page.frame["point"]["seq"], 340)
        page._pin.assert_not_called()
        self.assertEqual(page.session.frame.call_count, 1)
        chart.pan_to.emit(151*.1)
        page._preview_pan()
        self.assertEqual(page.session.frame.call_count, 1)
        chart.pan_finished.emit()
        page._pin.assert_called_once_with(270)
        self.assertFalse(page.pan_timer.isActive())
        page.draw = Mock()
        chart.pan_started.emit()
        chart.pan_to.emit(13.)
        self.app.sendEvent(self.workspace, QEvent(QEvent.WindowDeactivate))
        self.assertFalse(page.panning)
        self.assertFalse(page.pan_timer.isActive())
        self.assertEqual(page.window.first, 151)
        self.assertEqual(page._pin.call_count, 1)
        page.draw.assert_called_once_with(page.frame)

    def test_csv_toggle_hides_only_generated_trajectory_fields(self):
        w = self.page
        w._set_csv(Path("external.csv"))
        self.assertEqual(w.file_name.text(), "external.csv")
        self.assertEqual(w.submit_train.text(), "使用外部数据训练")
        self.assertTrue(w.clear_csv.isVisible())
        for name, field in w.train_fields.items():
            self.assertEqual(field.isVisible(), name not in ("trajectories", "length"))
        w.clear_csv.click()
        self.assertTrue(all(field.isVisible() for field in w.train_fields.values()))
        self.assertEqual(w.submit_train.text(), "生成轨迹并训练")

    def test_hidden_training_is_polled_and_cancelled_on_workspace_shutdown(self):
        w = self.page
        w.submit_train.click()
        with patch.object(w, "_ensure_session"):
            self.workspace.select_page(DNN_CONTROL_TITLE)
        self.assertEqual(w.currentWidget().accessibleName(), DNN_CONTROL_TITLE)
        self.workspace.select_page(DNN_TRAINING_TITLE)
        self.assertEqual(w.currentWidget().accessibleName(), DNN_TRAINING_TITLE)
        self.assertEqual(w.training_id, "job")
        self.workspace.select_page(NAVIGATION[0])
        self.assertFalse(w.isVisible())
        w.timer.start(10)
        QTest.qWait(60)
        self.assertEqual(w.progress.value(), 50)
        service = self.workspace.service
        service.cancel = Mock()
        service.close = Mock()
        self.workspace.shutdown()
        self.assertFalse(w.timer.isActive())
        service.cancel.assert_called_once_with("job")
        service.close.assert_called_once_with()

    def test_training_results_and_report_follow_the_current_task(self):
        w = self.page
        self.assertTrue(w.empty_loss.isVisible())
        self.assertFalse(w.loss.isVisible())
        self.assertFalse(w.export_train.isVisible())
        w.submit_train.click()
        w.refresh()
        self.assertTrue(w.loss.isVisible())
        self.assertFalse(w.empty_loss.isVisible())
        self.task.update(status="succeeded", result={"test": {"one_rmse": [.2]*3, "rollout_rmse": [.3]*3},
                                                     "model": None, "validation": {"reasons": ["验证误差过高"]}})
        w.refresh()
        self.assertTrue(w.export_train.isVisible())
        self.assertIn("验证误差过高", w.metrics.text())
        w.submit_train.click()
        self.assertFalse(w.metrics.isVisible())
        self.assertFalse(w.export_train.isVisible())
        self.assertTrue(w.empty_loss.isVisible())
        self.assertFalse(w.loss.isVisible())

