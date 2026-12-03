"""Exercise the native spin-button hit regions used by all control pages."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton, QStyle, QStyleOptionSpinBox, QVBoxLayout, QWidget

from desktop.risk_control.controls import (
    ControlDoubleSpinBox, ControlSpinBox, control_page_style,
)
from desktop.risk_control.layout import FieldGrid, RunningValue


class ControlParameterWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyle("Fusion")
        cls.app.setQuitOnLastWindowClosed(False)

    def test_native_buttons_step_both_number_types_and_stop_at_bounds(self):
        for factory, limit, step in ((ControlSpinBox, 2, 1), (ControlDoubleSpinBox, .2, .05)):
            with self.subTest(widget=factory.__name__):
                panel = QWidget()
                panel.setObjectName("parameterTest")
                panel.setStyleSheet(control_page_style("parameterTest"))
                layout = QVBoxLayout(panel)
                box = factory()
                box.setRange(-limit, limit)
                box.setSingleStep(step)
                layout.addWidget(box)
                panel.resize(300, 80)
                panel.show()
                self.app.processEvents()
                try:
                    option = QStyleOptionSpinBox()
                    box.initStyleOption(option)
                    up = box.style().subControlRect(QStyle.CC_SpinBox, option, QStyle.SC_SpinBoxUp, box)
                    down = box.style().subControlRect(QStyle.CC_SpinBox, option, QStyle.SC_SpinBoxDown, box)
                    self.assertGreaterEqual(up.width(), 24)
                    self.assertGreaterEqual(down.width(), 24)
                    self.assertFalse(up.intersects(down))
                    self.assertFalse(up.intersects(box.lineEdit().geometry()))
                    self.assertFalse(down.intersects(box.lineEdit().geometry()))
                    box.setValue(0)
                    QTest.mouseClick(box, Qt.LeftButton, pos=up.center())
                    self.assertAlmostEqual(box.value(), step)
                    QTest.mouseClick(box, Qt.LeftButton, pos=down.center())
                    self.assertAlmostEqual(box.value(), 0)
                    box.setValue(limit)
                    QTest.mouseClick(box, Qt.LeftButton, pos=up.center())
                    self.assertAlmostEqual(box.value(), limit)
                    QTest.mouseClick(box, Qt.LeftButton, pos=down.center())
                    self.assertAlmostEqual(box.value(), limit - step)
                    box.setValue(-limit)
                    QTest.mouseClick(box, Qt.LeftButton, pos=down.center())
                    self.assertAlmostEqual(box.value(), -limit)
                    QTest.mouseClick(box, Qt.LeftButton, pos=up.center())
                    self.assertAlmostEqual(box.value(), -limit + step)
                finally:
                    panel.close()
                    self.app.processEvents()

    def test_two_line_limits_and_pending_value_fit_in_a_compressed_field(self):
        panel = QWidget()
        form = FieldGrid(QVBoxLayout(panel))
        box = ControlDoubleSpinBox()
        box.setDecimals(6)
        form.add_field("T 半宽 (K)", box)
        bounds = form.add_hint(box, "下限 431.25 K\n上限 431.75 K")
        running = RunningValue(form, box)
        running.sync(2.154413)
        cell = form.fields[box]
        panel.show()
        try:
            box.setValue(.25)
            for width in (180, 360):
                with self.subTest(width=width):
                    panel.resize(width, 120)
                    self.app.processEvents()
                    cell.resize(cell.width(), 1)
                    self.app.processEvents()
                    self.assertTrue(running.isVisible())
                    self.assertGreaterEqual(bounds.height(), bounds.heightForWidth(bounds.width()))
                    self.assertGreaterEqual(running.height(), running.heightForWidth(running.width()))
                    self.assertLess(box.geometry().bottom(), bounds.geometry().top())
                    self.assertLess(bounds.geometry().bottom(), running.geometry().top())
                    self.assertLess(running.geometry().bottom(), cell.height())
        finally:
            panel.close()

    def test_invalid_edits_restore_the_last_committed_value_on_enter_and_focus_loss(self):
        for factory, valid, drafts in (
            (ControlSpinBox, "20", ["1", "41", "4.2", "", "3x", "NaN"]),
            (ControlDoubleSpinBox, "20.25", ["1", "41.5", "4.234", "", "3x", "inf"]),
        ):
            panel = QWidget()
            layout = QVBoxLayout(panel)
            box, other = factory(), QPushButton()
            box.setRange(3, 40)
            box.setValue(30)
            box.setAccessibleName("测试设定值")
            clicks = []
            other.clicked.connect(lambda: clicks.append(True))
            layout.addWidget(box)
            layout.addWidget(other)
            panel.show()
            try:
                self.app.processEvents()
                box.setFocus()
                box.selectAll()
                QTest.keyClicks(box, valid)
                QTest.keyClick(box, Qt.Key_Return)
                self.assertIsNone(self.app.activeModalWidget())
                for key in (Qt.Key_Return, Qt.Key_Tab, Qt.LeftButton):
                    for draft in drafts:
                        with self.subTest(factory=factory, key=key, draft=draft):
                            box.setFocus()
                            box.selectAll()
                            QTest.keyClick(box, Qt.Key_Backspace)
                            QTest.keyClicks(box, draft)
                            self.assertEqual(box.value(), float(valid))
                            self.assertIsNone(self.app.activeModalWidget())
                            if key == Qt.LeftButton:
                                point = other.mapTo(panel, other.rect().center())
                                QTest.mouseClick(panel.windowHandle(), Qt.LeftButton, pos=point)
                            else:
                                QTest.keyClick(box, key)
                            self.app.processEvents()
                            self.assertEqual(box.value(), float(valid))
                            self.assertEqual(box.cleanText(), valid)
                            dialog = self.app.activeModalWidget()
                            self.assertIsInstance(dialog, QMessageBox)
                            self.assertEqual(dialog.windowTitle(), "参数输入无效")
                            self.assertIn("测试设定值", dialog.text())
                            self.assertIn("允许范围", dialog.text())
                            self.assertIn(valid, dialog.text())
                            self.assertEqual(clicks, [])
                            QTest.mouseClick(dialog.button(QMessageBox.Ok), Qt.LeftButton)
                            self.app.processEvents()
                            self.assertIsNone(self.app.activeModalWidget())
                box.setFocus()
                box.selectAll()
                QTest.keyClicks(box, "40")
                QTest.keyClick(box, Qt.Key_Return)
                self.assertIsNone(self.app.activeModalWidget())
                self.assertEqual(box.value(), 40)
            finally:
                panel.close()

    def test_replay_speed_edit_is_pending_until_applied(self):
        from desktop.risk_control.replay_page import ReplayPage
        from platform_core.risk_control.replay_session import ReplayService

        with TemporaryDirectory() as directory:
            service = ReplayService(Path(directory))
            page = ReplayPage(service)
            try:
                page.refresh()
                old_run = page.session.run
                self.assertTrue(page.running_speed.isHidden())
                page.speed.setValue(75)
                page.refresh()
                self.assertEqual(page.speed.value(), 75)
                self.assertEqual(page.session.config.speed, 30)
                self.assertFalse(page.running_speed.isHidden())
                self.assertIn("30", page.running_speed.text())
                page.reset.click()
                self.assertNotEqual(page.session.run, old_run)
                self.assertEqual(page.session.config.speed, 75)
                self.assertTrue(page.running_speed.isHidden())
            finally:
                page.close()
                service.close()

    def test_warning_on_each_running_control_page(self):
        from desktop.risk_control.workspace import RiskWorkspace
        from platform_core.risk_control import (CCSC_TITLE, DNN_CONTROL_TITLE, DNN_TRAINING_TITLE,
                                                FDI_TITLE, NAVIGATION, REPLAY_TITLE, SCSC_TITLE)
        from platform_core.risk_control.service import ControlService
        from platform_core.task_manager import TaskManager

        with TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = TaskManager(root / "tasks")
            workspace = RiskWorkspace(ControlService(tasks, root / "cstr"))
            workspace.resize(1100, 760)
            workspace.show()
            try:
                for module, side in ((DNN_CONTROL_TITLE, 0), (SCSC_TITLE, 0), (CCSC_TITLE, 0),
                                     (FDI_TITLE, 0), (FDI_TITLE, 1), (REPLAY_TITLE, 0)):
                    with self.subTest(module=module, side=side):
                        workspace.select_page(module)
                        if module == DNN_CONTROL_TITLE:
                            page = workspace.dnn_mpc_page
                            box = page.controls["reference"]
                        elif module in (SCSC_TITLE, CCSC_TITLE):
                            page = workspace.pages.currentWidget()
                            method = "scsc" if module == SCSC_TITLE else "ccsc"
                            other = "ccsc" if method == "scsc" else "scsc"
                            self.assertEqual(page.method, method)
                            self.assertEqual(page.group.currentData(), method)
                            self.assertEqual([page.group.itemData(i) for i in range(page.group.count())],
                                             ["normal", "fault", method])
                            self.assertTrue(page.fields[method+"_interval"].isVisible())
                            self.assertFalse(page.fields[other+"_gain"].isVisible())
                            box = page.fields["speed"]
                        elif module == FDI_TITLE:
                            workspace.fdi_page.setCurrentIndex(side)
                            page = workspace.fdi_page.widget(side)
                            box = page.speed
                        else:
                            page = workspace.replay_page
                            box = page.speed
                        self.app.processEvents()
                        run, value = page.session.run, box.value()
                        self.assertTrue(box.isVisible() and box.isEnabled())
                        box.setFocus()
                        box.selectAll()
                        QTest.keyClicks(box, "9999")
                        QTest.keyClick(box, Qt.Key_Return)
                        self.app.processEvents()
                        dialog = self.app.activeModalWidget()
                        self.assertIsInstance(dialog, QMessageBox)
                        self.assertIn(box.accessibleName(), dialog.text())
                        QTest.keyClick(dialog, Qt.Key_Escape)
                        self.app.processEvents()
                        self.assertTrue(box.hasFocus())
                        self.assertEqual(box.value(), value)
                        self.assertEqual(page.session.run, run)
                page = workspace.dnn_mpc_page
                first_run = page.session.run
                workspace.select_page(DNN_CONTROL_TITLE)
                self.assertIs(workspace.pages.currentWidget(), page)
                self.assertEqual(page.currentIndex(), 1)
                self.assertEqual(page.session.run, first_run)
                workspace.select_page(DNN_TRAINING_TITLE)
                workspace.select_page(NAVIGATION[0])
                workspace.select_page(DNN_CONTROL_TITLE)
                self.assertEqual(page.currentIndex(), 1)
                self.assertEqual(page.session.run, first_run)
                page.command_buttons["reset"].click()
                self.assertNotEqual(page.session.run, first_run)
            finally:
                workspace.shutdown()
                workspace.close()
                tasks.shutdown()

    def test_healing_pages_keep_independent_scenarios_runs_and_commands(self):
        from desktop.risk_control.workspace import RiskWorkspace
        from platform_core.risk_control import SCSC_TITLE, CCSC_TITLE
        from platform_core.risk_control.service import ControlService
        from platform_core.task_manager import TaskManager

        def wait_three_samples(session):
            target = session.snapshot()["seq"] + 3
            deadline = monotonic() + 60
            while session.snapshot()["seq"] < target and monotonic() < deadline:
                self.app.processEvents()
                sleep(.02)
            snap = session.snapshot()
            self.assertGreaterEqual(snap["seq"], target, (snap["status"], snap["error"]))

        with TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = TaskManager(root / "tasks")
            workspace = RiskWorkspace(ControlService(tasks, root / "cstr"))
            workspace.show()
            try:
                self.assertFalse(workspace.healing_pages)
                workspace.select_page(SCSC_TITLE)
                scsc = workspace.pages.currentWidget()
                self.assertEqual(set(workspace.healing_pages), {"scsc"})
                scsc.degrade.click()
                wait_three_samples(scsc.session)
                scsc.simulation_button.click()
                self.assertEqual(scsc.session.status, "paused")
                scsc_report = scsc.session.export()
                scsc.fields["scsc_interval"].setValue(3.5)

                workspace.select_page(CCSC_TITLE)
                ccsc = workspace.pages.currentWidget()
                self.assertIsNot(ccsc.session, scsc.session)
                self.assertIsNot(ccsc.session.engine, scsc.session.engine)
                self.assertIsNone(ccsc.session.export()["fault_min"])
                ccsc.scenario.setCurrentIndex(ccsc.scenario.findData("htc"))
                ccsc.buttons["reset"].click()
                ccsc.degrade.click()
                ccsc_run = ccsc.session.run
                self.assertNotEqual(ccsc_run, scsc_report["run"])

                workspace.select_page(SCSC_TITLE)
                self.assertIs(workspace.pages.currentWidget(), scsc)
                self.assertEqual(scsc.settings()["scsc_interval"], 3.5)
                self.assertFalse(ccsc.timer.isActive())
                wait_three_samples(ccsc.session)
                self.assertEqual(scsc.session.export(), scsc_report)

                for page, title, scenario, factor in (
                    (scsc, SCSC_TITLE, "catalyst", "a"),
                    (ccsc, CCSC_TITLE, "htc", "b"),
                ):
                    workspace.select_page(title)
                    path = root / f"{page.method}.json"
                    with patch("desktop.risk_control.healing_page.QFileDialog.getSaveFileName",
                               return_value=(str(path), "")) as select_file:
                        page.buttons["export"].click()
                    self.assertIn(page.method, select_file.call_args.args[2])
                    report = json.loads(path.read_text(encoding="utf-8"))
                    self.assertEqual(report["session"], page.session.id)
                    self.assertEqual(report["run"], page.session.run)
                    self.assertEqual(report["config"]["scenario"], scenario)
                    self.assertEqual(report["fault"]["factor"], factor)
                    self.assertIsNotNone(report["fault_min"])
                    samples = [record for record in report["records"] if record["kind"] == "sample"]
                    group = samples[-1]["groups"][page.method]
                    self.assertLess(group[factor], 1.)
                    self.assertEqual(group["b" if factor == "a" else "a"], 1.)

                workspace.select_page(SCSC_TITLE)
                scsc.buttons["reset"].click()
                scsc.buttons["end"].click()
                self.assertNotEqual(scsc.session.run, scsc_report["run"])
                self.assertEqual(scsc.session.status, "ended")
                self.assertIsNone(scsc.session.export()["fault_min"])
                workspace.select_page(CCSC_TITLE)
                self.assertIs(workspace.pages.currentWidget(), ccsc)
                self.assertEqual(ccsc.session.run, ccsc_run)
                self.assertEqual(ccsc.session.status, "running")
                self.assertEqual(ccsc.scenario.currentData(), "htc")
                self.assertIsNotNone(ccsc.session.export()["fault_min"])
            finally:
                workspace.shutdown()
                workspace.close()
                tasks.shutdown()
            for page in workspace.healing_pages.values():
                self.assertFalse(page.session.worker.is_alive())
                self.assertFalse(page.timer.isActive())


if __name__ == "__main__":
    unittest.main()
