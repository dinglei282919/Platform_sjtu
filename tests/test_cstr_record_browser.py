import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from desktop.risk_control.record_browser import RecordBrowser, RecordTrend
from desktop.risk_control.run_export import open_record_button


class LocalRecordWidgetsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_history_gaps_and_healing_triggers_are_plotted_at_the_recorded_times(self):
        spec = dict(title="温度 T", unit="K", lines=[dict(key="signal", label="T")],
                    rows=[[0, 429], [0.1, 430], [0.2, None], [0.3, 432]], marks=[[0.1, 430]])
        chart = RecordTrend(spec)
        try:
            chart.draw_frame(spec, (0, 0.4), "a")
            self.assertEqual([p.x() for p in chart.lines[0].points()], [0, 0.1])
            self.assertEqual([p.x() for p in chart.continuations[0].points()], [0.3])
            self.assertEqual([(p.x(), p.y()) for p in chart.marks.points()], [(0.1, 430)])
            chart.draw_frame({**spec, "rows": [], "marks": []}, (0, 0.4), "a")
            self.assertEqual(chart.lines[0].count(), 0)
            self.assertEqual(chart.continuations[0].count(), 0)
            self.assertFalse(chart.marks.isVisible())
        finally:
            chart.heading.close()
            chart.close()

    def test_healing_effect_keeps_its_own_scale_and_milestones_above_the_process_diagram(self):
        parent = QWidget()
        viewer = RecordBrowser(parent)
        self.addCleanup(parent.close)
        self.addCleanup(viewer.close)
        viewer.info = dict(run="sample", count=2, sample_min=0.1)
        effect = dict(id="effect", title="SCSC 自愈效果对照 · ΔC", unit="mol/L",
                      lines=[dict(label="正常参考"), dict(label="仅 PI"), dict(label="SCSC")],
                      rows=[[2, 0, .00004, .00001]], domain=[2, 12], limits=[-.0001, .0001],
                      tick=.00005, digits=6, markers=[dict(at=2, label="退化开始", color="#f5bd73")],
                      note="仅 PI +0.000040 mol/L")
        output = dict(id="T", title="釜温", unit="K", lines=[dict(label="SCSC")], rows=[[1.9, 430], [2, 431]])
        viewer.draw(dict(branch="scsc", t=2, seq=1, process=None, events=[], details=[], charts=[effect, output]))
        chart, temperature = viewer.charts["effect"], viewer.charts["T"]
        self.assertEqual(viewer.content.indexOf(chart.heading), 0)
        self.assertLess(viewer.content.indexOf(viewer.effect_note), viewer.content.indexOf(viewer.diagram))
        self.assertEqual(viewer.effect_note.text(), effect["note"])
        self.assertEqual(chart.milestones, [(2, "退化开始", "#f5bd73")])
        self.assertEqual([p.x() for p in chart.lines[0].points()], [2, 12])
        self.assertEqual(list(chart.auto_y_range), effect["limits"])
        self.assertEqual(chart.sample_digits, 6)
        self.assertGreater(temperature.axes[1].max(), 430)
        self.assertEqual(temperature.axes[0].min(), 1.9)

    def test_invalid_file_and_cancel_leave_the_original_page_available(self):
        parent = QWidget()
        layout = QVBoxLayout(parent)
        opener = open_record_button(parent, "integrated")
        self.assertEqual(opener.text(), "导入历史记录")
        layout.addWidget(opener)
        parent.show()
        try:
            with patch("desktop.risk_control.run_export.QFileDialog.getOpenFileName", return_value=("", "")):
                QTest.mouseClick(opener, Qt.LeftButton)
            self.assertIsNone(parent.findChild(RecordBrowser))
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "broken.json"
                path.write_text("{", encoding="utf-8")
                with patch("desktop.risk_control.run_export.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                    QTest.mouseClick(opener, Qt.LeftButton)
                viewer = parent.findChild(RecordBrowser)
                self.assertIsNotNone(viewer)
                self.assertTrue(viewer.isModal())
                for _ in range(250):
                    if "无法显示实验记录" in viewer.message.text():
                        break
                    QTest.qWait(20)
                self.assertIn("无法显示实验记录", viewer.message.text())
                self.assertFalse(viewer.scroll.isVisible())
                viewer.reject()
                QTest.qWait(20)
                self.assertIsNone(parent.findChild(RecordBrowser))
            self.assertTrue(opener.isEnabled())
        finally:
            parent.close()


if __name__ == "__main__":
    unittest.main()
