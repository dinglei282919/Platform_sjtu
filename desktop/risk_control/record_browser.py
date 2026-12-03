"""Read-only local experiment viewer. It has no reference to a simulation service."""
from pathlib import Path

from PySide6.QtCharts import QLineSeries, QScatterSeries
from PySide6.QtCore import QByteArray, QObject, QPointF, QRunnable, QSignalBlocker, Qt, QThreadPool, Signal, Slot
from PySide6.QtGui import QColor, QPen
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import QCheckBox, QDialog, QScrollArea, QSlider, QVBoxLayout, QWidget

from .controls import ControlComboBox, ControlSpinBox, control_page_style
from .layout import FlowRow, action_button, label
from .process_diagram import ProcessDiagram
from .trends import MarkedTrend, variable_label


class LoadSignals(QObject):
    loaded = Signal(object)
    failed = Signal(str)


class LoadRecord(QRunnable):
    def __init__(self, path, module):
        super().__init__()
        self.path, self.module = Path(path), module
        self.signals = LoadSignals()

    def run(self):
        try:
            from platform_core.risk_control.offline_record import OfflineRecord
            record = OfflineRecord.load(self.path.read_bytes(), expected_module=self.module)
        except Exception as exc:
            self.signals.failed.emit(str(exc))
        else:
            self.signals.loaded.emit(record)


class RecordTrend(MarkedTrend):
    """Plot separated runs of a recorded signal without joining across missing samples."""
    def __init__(self, spec):
        title = f"{spec['title']} ({spec['unit']})" if spec["unit"] else spec["title"]
        super().__init__(title, [line["label"] for line in spec["lines"]],
                         "仿真时间 (min)", spec["unit"], rich_labels=variable_label)
        self.setMinimumHeight(250)
        palette = ("#69baff", "#f4bd73", "#8edbaa", "#df9ee8", "#c6a6ff", "#8fddd8")
        for i, (line, series) in enumerate(zip(spec["lines"], self.lines)):
            color = QColor(line.get("color") or palette[i % len(palette)])
            series.setPen(QPen(color, 2, Qt.DashLine if line.get("dashed") else Qt.SolidLine))
        self.continuations = []
        self.marks = None
        self.drag_seq = None
        self.pan_finished.connect(self.end_pan)
        self.pan_cancelled.connect(self.end_pan)

    def end_pan(self):
        self.drag_seq = None

    def draw_frame(self, spec, domain, context):
        rows = spec["rows"]
        domain = spec.get("domain", domain)
        self.milestones = [(mark["at"], mark["label"], mark["color"]) for mark in spec.get("markers", ())]
        self.draw(rows, domain, bands=spec.get("bands", ()), context=context, preserve_y_range="limits" in spec)
        if "limits" in spec:
            self.set_effect_axes(domain, spec["limits"], spec["tick"], spec["digits"])
        marks = spec.get("marks", ())
        if marks and self.marks is None:
            self.marks = QScatterSeries()
            self.marks.setName("所选组触发")
            self.marks.setMarkerSize(8)
            self.marks.setColor(QColor("#ff8f79"))
            self.chart().addSeries(self.marks)
            for axis in self.axes:
                self.marks.attachAxis(axis)
        if self.marks is not None:
            self.marks.replace([QPointF(t, value) for t, value in marks])
            self.marks.setVisible(bool(marks))
        used = 0
        for column, line in enumerate(self.lines, 1):
            if not rows:
                line.clear()
                continue
            if all(row[column] is not None for row in rows):
                continue
            segments, points = [], []
            for row in rows:
                if row[column] is None:
                    if points:
                        segments.append(points)
                        points = []
                else:
                    points.append(QPointF(row[0], row[column]))
            if points:
                segments.append(points)
            first = segments[0] if segments else []
            line.replace(first)
            line.setPointsVisible(len(first) == 1)
            for segment in segments[1:]:
                if used == len(self.continuations):
                    extra = QLineSeries()
                    self.chart().addSeries(extra)
                    for axis in self.axes:
                        extra.attachAxis(axis)
                    self.chart().legend().markers(extra)[0].setVisible(False)
                    self.continuations.append(extra)
                extra = self.continuations[used]
                extra.setPen(line.pen())
                extra.setPointsVisible(len(segment) == 1)
                extra.replace(segment)
                used += 1
        for extra in self.continuations[used:]:
            extra.clear()


class RecordBrowser(QDialog):
    def __init__(self, parent, *, initial_branch=None):
        super().__init__(parent)
        self.initial_branch = initial_branch
        self.setObjectName("cstrRecordBrowser")
        self.setStyleSheet(control_page_style(self.objectName()))
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowModality(Qt.WindowModal)
        self.setWindowTitle("本地实验记录")
        screen = parent.screen().availableGeometry()
        self.resize(min(980, screen.width() - 36), min(800, screen.height() - 60))
        self.record = self.info = self.frame = None
        self.charts = {}
        self.chart_specs = {}
        self.span = 120
        layout = QVBoxLayout(self)
        self.summary = label("", "guide")
        layout.addLayout(FlowRow(self.summary, action_button("返回在线仿真", self.reject), grow=self.summary))
        self.message = label("", "statusStrip")
        layout.addWidget(self.message)

        self.navigation = QWidget()
        nav = QVBoxLayout(self.navigation)
        nav.setContentsMargins(0, 0, 0, 0)
        self.branch = ControlComboBox()
        self.branch.setAccessibleName("记录分支")
        self.branch.currentIndexChanged.connect(self.refresh)
        self.branch_label = label("查看分支", "fieldLabel")
        self.branch_label.setBuddy(self.branch)
        self.index = ControlSpinBox()
        self.index.setAccessibleName("采样序号")
        self.index.valueChanged.connect(self.show_sample)
        self.cursor = QSlider(Qt.Horizontal)
        self.cursor.setAccessibleName("浏览记录采样点")
        self.cursor.valueChanged.connect(self.show_sample)
        self.at_time = label("", "guide")
        nav.addLayout(FlowRow(self.branch_label, self.branch, label("采样点", "fieldLabel"), self.index, self.at_time))
        nav.addWidget(self.cursor)
        layout.addWidget(self.navigation)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        body = QWidget()
        self.content = QVBoxLayout(body)
        self.content.setAlignment(Qt.AlignTop)
        self.effect_note = label("", "guide")
        self.content.addWidget(self.effect_note)
        self.effect_note.hide()
        self.diagram = ProcessDiagram()
        self.content.addWidget(self.diagram)
        self.loop_toggle = QCheckBox("展开控制框图")
        self.loop = QSvgWidget()
        self.loop.setMinimumHeight(240)
        self.loop_toggle.toggled.connect(self.loop.setVisible)
        self.content.addWidget(self.loop_toggle)
        self.content.addWidget(self.loop)
        self.events = label("", "guide")
        self.events.setTextFormat(Qt.PlainText)
        self.content.addWidget(self.events)
        self.details = label("", "guide")
        self.details.setTextFormat(Qt.PlainText)
        self.content.addWidget(self.details)
        self.scroll.setWidget(body)
        layout.addWidget(self.scroll, 1)
        self.navigation.hide()
        self.scroll.hide()

    def open_file(self, path, module):
        self.summary.setText(f"本地只读 · {Path(path).name}")
        self.message.setText("正在读取实验记录…")
        self.open()
        job = LoadRecord(path, module)
        job.signals.loaded.connect(self.set_record)
        job.signals.failed.connect(self.show_error)
        QThreadPool.globalInstance().start(job)

    @Slot(str)
    def show_error(self, message):
        self.message.setText(f"无法显示实验记录。{message}")
        self.message.show()
        self.scroll.hide()

    @Slot(object)
    def set_record(self, record):
        self.record = record
        self.info = record.metadata()
        self.setWindowTitle(f"{self.info['title']} · 本地实验记录")
        self.summary.setText(f"{self.summary.text()}　轮次 {self.info['run']}　共 {self.info['count']} 个采样点")
        if not self.info["count"]:
            self.draw(record.frame())
            return
        first, last = self.info["first"], self.info["last"]
        with QSignalBlocker(self.branch), QSignalBlocker(self.index), QSignalBlocker(self.cursor):
            for item in self.info["branches"]:
                self.branch.addItem(item["label"], item["id"])
            initial = self.branch.findData(self.initial_branch) if self.initial_branch else -1
            default = self.branch.findData(self.info["default_branch"])
            self.branch.setCurrentIndex(initial if initial >= 0 else max(0, default))
            for widget in (self.cursor, self.index):
                widget.setRange(first, last)
                widget.setValue(last)
        multiple = self.branch.count() > 1
        self.branch_label.setVisible(multiple)
        self.branch.setVisible(multiple)
        self.navigation.show()
        self.refresh()

    def show_sample(self, seq):
        with QSignalBlocker(self.index), QSignalBlocker(self.cursor):
            self.index.setValue(seq)
            self.cursor.setValue(seq)
        self.refresh()

    def refresh(self):
        if self.record is None:
            return
        try:
            frame = self.record.frame(at=self.index.value(), branch=self.branch.currentData(), span=self.span)
            self.draw(frame)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            self.show_error(str(exc))

    def draw(self, frame):
        self.frame = frame
        self.at_time.setText(f"{frame['t']:g} min" if self.info["count"] else "首个样本前")
        process = frame["process"]
        self.diagram.setVisible(process is not None)
        context = self.info["run"], frame["branch"]
        if process is not None:
            sample = dict(seq=frame["seq"], T=process["T"], Tc=process["Tc"], Qc=process["flow"])
            self.diagram.set_sample(sample, context, False, labels=process["labels"])
        loop = frame.get("loop")
        self.loop_toggle.setVisible(bool(loop))
        self.loop.setVisible(bool(loop) and self.loop_toggle.isChecked())
        if loop:
            self.loop.load(QByteArray(loop["svg"].encode("utf-8")))
            self.loop.renderer().setAspectRatioMode(Qt.KeepAspectRatio)
            self.loop.setAccessibleName(loop["label"])
        self.events.setText("\n".join(frame["events"]))
        self.events.setVisible(bool(frame["events"]))
        self.details.setText("\n".join(f"{item['label']}　{item['value']}" for item in frame["details"]))
        self.details.setVisible(bool(frame["details"]))
        series_ids = []
        ordinary_charts = 0
        self.effect_note.hide()
        for spec in frame["charts"]:
            key = spec["id"]
            series_ids.append(key)
            signature = (spec["title"], spec["unit"], spec["lines"])
            chart = self.charts.get(key)
            if chart is None or self.chart_specs[key] != signature:
                if chart is not None:
                    chart.heading.hide()
                    chart.hide()
                    chart.heading.deleteLater()
                    chart.deleteLater()
                chart = RecordTrend(spec)
                chart.pan_to.connect(lambda start, c=chart: self.pan(c, start))
                chart.restore_live.connect(lambda: self.show_sample(self.info["last"]))
                self.charts[key], self.chart_specs[key] = chart, signature
            # Preserve the module's chart order when conditional comparison plots reappear.
            if key == "effect":
                place = 0
                self.effect_note.setText(spec.get("note", ""))
                self.effect_note.setVisible(bool(self.effect_note.text()))
            else:
                place = self.content.indexOf(self.details) + 1 + 2 * ordinary_charts
                ordinary_charts += 1
            if self.content.indexOf(chart.heading) != place:
                self.content.insertWidget(place, chart.heading)
                self.content.insertWidget(place + 1, chart)
            rows = spec["rows"]
            period = self.info["sample_min"]
            left = rows[0][0] if rows else frame["t"]
            right = max(left + period, rows[-1][0]) if rows else left + period
            chart.draw_frame(spec, (left, right), context)
            chart.heading.show()
            chart.show()
        for key, chart in self.charts.items():
            if key not in series_ids:
                chart.heading.hide()
                chart.hide()
        self.message.hide()
        self.scroll.show()

    def pan(self, chart, start):
        if chart.pan_origin is None:
            return
        left, _ = chart.pan_origin[1]
        # The drag signal always refers to the axis at mouse-down.
        if chart.drag_seq is None:
            chart.drag_seq = self.index.value()
        target = chart.drag_seq + round((start - left) / self.info["sample_min"])
        self.index.setValue(max(self.info["first"], min(self.info["last"], target)))
