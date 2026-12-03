"""Fixed-system CSTR scenario display for the desktop workspace."""
from html import escape
from uuid import uuid4

from PySide6.QtCore import QEvent, QPoint, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import QCheckBox, QSlider, QToolButton, QVBoxLayout, QWidget

from platform_core.risk_control.cstr import SAMPLE_MIN, TREND_INTERVALS
from platform_core.risk_control.integrated_session import options

from .comparison_trends import ComparisonTrendWindow
from .controls import ControlComboBox
from .run_export import add_record_actions, save_selected_run
from .layout import FieldGrid, FlowRow, StagePage, action_button, label
from .process_diagram import ProcessDiagram
from .trends import Trend, variable_label


# The plant state is published at the interval end. Feedback and flow are
# associated with the boundary at which the command was computed.
CHARTS = {
    "temperature": ("釜温 T 与设定值 T_ref", "K", "t", (("T", "实际釜温 T"), ("T_ref", "设定值 T_ref"))),
    "flow": ("阀后实际冷却流量 Q_c", "L/min", "decision_t", (("q_actual", "阀后实际流量 Q_c"),)),
    "healing_temperature": ("釜温 T 自愈对照", "K", "t", (("T", "自愈开启 · T"), ("baseline_T", "关闭自愈 · T"), ("T_ref", "设定值 T_ref"))),
    "healing_concentration": ("釜内浓度 C 自愈对照", "mol/L", "t", (("C", "自愈开启 · C"), ("baseline_C", "关闭自愈 · C"), ("C_ref", "参考浓度 C_ref"))),
    "feedback": ("采样时实际釜温 T、主测温 T_m 与采纳反馈 T_fb", "K", "decision_t", (("T_start", "实际釜温 T"), ("T_raw", "主测温 T_m"), ("T_fb", "采纳反馈 T_fb"))),
    "command": ("区间阀指令 Q_c,cmd 与阀后实际流量 Q_c", "L/min", "decision_t", (("q_actual", "阀后实际流量 Q_c"), ("q_cmd", "阀指令 Q_c,cmd"))),
    "concentration": ("釜内反应物浓度 C", "mol/L", "t", (("C", "釜内浓度 C"),)),
}


TRUST_FUNCTIONS = {
    "measurement": "主釜温校验",
    "delivery": "流量交付偏差补偿",
    "replay": "观测副本时效校验",
}


def trust_traces(samples, time_key, quantity, domain):
    """Keep a separate path for each paired trajectory within the displayed window."""
    segments = []
    previous_episode = previous_seq = None
    left, right = domain[0] - 1e-9, domain[1] + 1e-9
    for row in samples:
        pair = row.get("trust_comparison")
        if not pair:
            previous_episode = None
            continue
        episode = (pair["episode"], pair["start_seq"])
        if episode != previous_episode or previous_seq != row["seq"] - 1:
            segments.append([])
            if (quantity == "T" and row["decision_seq"] == pair["start_seq"]
                    and left <= row["decision_t"] <= right):
                segments[-1].append((row["decision_t"], row["T_start"]))
        t = row[time_key]
        if t is not None and left <= t <= right:
            segments[-1].append((t, pair["baseline"][quantity]))
        previous_episode, previous_seq = episode, row["seq"]
    return [segment for segment in segments if segment]


def comparison_table(seq, full_label, alternative, readings):
    rows = [f"<tr><th align='left'>采样 #{seq}</th><th>{full_label}</th><th>{alternative}</th></tr>"]
    for name, full, baseline in readings:
        primary = f"{full:.8g}" if full is not None else "—"
        reference = f"{baseline:.8g}" if baseline is not None else "—"
        rows.append(f"<tr><td>{name}</td><td align='right'>{primary}</td><td align='right'>{reference}</td></tr>")
    return "<table cellpadding='3' cellspacing='1'>" + "".join(rows) + "</table>"


class IntegratedPage(StagePage):
    def __init__(self, service):
        super().__init__()
        self.service = service
        self.session = self.frame = None
        self.at = None
        self.draft = None
        catalog = options()
        self.scenarios = catalog["scenarios"]
        self.events = catalog["events"]
        self.normal_scenario = catalog["defaults"]["scenario"]
        self.combinations = {frozenset(keys) for keys in catalog["combinations"]}
        self.add_simulation_bar(self.command)
        self.parameters.addWidget(label("仿真场景", "heading"))
        self.checks = {}
        for group, keys in (("扰动", ("heat",)), ("攻击", ("measurement", "delivery", "replay")),
                            ("退化", ("catalyst", "exchanger"))):
            self.parameters.addWidget(label(group, "fieldLabel"))
            for key in keys:
                box = QCheckBox(self.events[key])
                box.clicked.connect(self._edit_events)
                self.parameters.addWidget(box)
                self.checks[key] = box
        self.pending_choice = label("", "guide")
        self.pending_choice.hide()
        self.parameters.addWidget(self.pending_choice)
        self.apply = action_button("施加到当前轮次", lambda: self.command("apply"), "primary")
        self.clear_events = action_button("撤除全部事件", lambda: self.command("clear"))
        self.parameters.addLayout(FlowRow(self.apply, self.clear_events))
        self.edit_help = label("", "guide")
        self.parameters.addWidget(self.edit_help)
        self.schedule = label("", "guide")
        self.message = label("", "guide")
        self.parameters.addWidget(self.schedule)
        self.parameters.addWidget(self.message)
        self.step = action_button("单步推进", lambda: self.command("step"))
        self.parameters.addLayout(FlowRow(self.step))
        self.parameters.addWidget(label("复位会归档本轮，从正常工况和零时刻重新开始。", "guide"))
        self.end, self.reset, self.save = add_record_actions(self, "integrated", self.command, self.export)

        self.display.addWidget(label("夹套式反应釜", "heading"))
        self.records = ControlComboBox()
        self.records.addItem("本轮", "")
        record_label = label("运行记录", "fieldLabel")
        record_label.setBuddy(self.records)
        self.records.setAccessibleName("运行记录")
        self.records.currentIndexChanged.connect(self._select_record)
        self.follow = action_button("回到实时", self.live)
        self.display.addLayout(FlowRow(record_label, self.records, self.follow, grow=self.records))
        self.position = QSlider(Qt.Horizontal)
        self.position.setAccessibleName("查看采样点")
        self.position.sliderPressed.connect(self._begin_pan)
        self.position.valueChanged.connect(self._move_position)
        self.position.sliderReleased.connect(self._finish_slider)
        self.display.addWidget(self.position)
        self.cursor = label("", "guide")
        self.display.addWidget(self.cursor)
        self.diagram = ProcessDiagram()
        self.diagram.installEventFilter(self)
        self.display.addWidget(self.diagram)
        self.window = ComparisonTrendWindow(self._queue_pan, self.live)
        self.panning = False
        self.pan_window = self.pan_anchor = None
        self.pan_target = self.pan_first = None
        self.pan_samples = []
        self.pan_timer = QTimer(self)
        self.pan_timer.setSingleShot(True)
        self.pan_timer.setInterval(24)
        self.pan_timer.timeout.connect(self._preview_pan)
        self.anchor_floor = 0
        self.verticalScrollBar().valueChanged.connect(self._trim_anchor_floor)
        self.charts = {}
        for key in ("temperature", "flow"):
            self.add_trend(key, self.display)
        self.trust_summary = label("", "guide")
        self.trust_summary.setTextFormat(Qt.RichText)
        self.trust_summary.hide()
        self.display.addWidget(self.trust_summary)
        self.comparison_summary = label("", "guide")
        self.comparison_summary.setTextFormat(Qt.RichText)
        self.comparison_summary.hide()
        self.display.addWidget(self.comparison_summary)
        for key in ("healing_temperature", "healing_concentration"):
            self.add_trend(key, self.display)
            self.charts[key].heading.hide()
            self.charts[key].hide()

        self.diagnostics_toggle = QToolButton()
        self.diagnostics_toggle.setText("控制诊断")
        self.diagnostics_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.diagnostics_toggle.setArrowType(Qt.RightArrow)
        self.diagnostics_toggle.setCheckable(True)
        self.diagnostics_toggle.setFocusPolicy(Qt.StrongFocus)
        self.display.addWidget(self.diagnostics_toggle)
        self.diagnostics = QWidget()
        diagnostic_layout = QVBoxLayout(self.diagnostics)
        diagnostic_layout.setContentsMargins(0, 0, 0, 0)
        self.display.addWidget(self.diagnostics)
        self.diagnostics.hide()
        self.diagnostics_toggle.toggled.connect(self.toggle_diagnostics)
        self.readings_grid = FieldGrid(diagnostic_layout)
        self.readings = []
        for _ in range(4):
            reading = label("", "guide")
            reading.setTextFormat(Qt.RichText)
            reading.setStyleSheet("font-size: 15px;")
            reading.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            self.readings_grid.add_item(reading)
            self.readings.append(reading)
        self.readings_grid.hide()
        self.trust_diagnostics = label("", "guide")
        self.trust_diagnostics.setTextFormat(Qt.RichText)
        self.trust_diagnostics.hide()
        diagnostic_layout.addWidget(self.trust_diagnostics)
        diagnostic_layout.addWidget(label("阴影标出有事件的区间。"))
        diagnostic_layout.addWidget(self.window.guide)
        for key in ("feedback", "command", "concentration"):
            self.add_trend(key, diagnostic_layout)
        self.timer = QTimer(self)
        self.timer.setInterval(350)
        self.timer.timeout.connect(lambda: self.refresh(only_if_changed=True))

    def add_trend(self, key, layout):
        title, unit, time_key, lines = CHARTS[key]
        x_title = "决策时间 (min)" if time_key == "decision_t" else "状态采样时间 (min)"
        chart = Trend(f"{title} ({unit})", [name for _, name in lines], x_title, unit, rich_labels=variable_label)
        for index, (signal, _) in enumerate(lines):
            if signal in ("C_ref", "T_ref"):
                chart.lines[index].setPen(QPen(QColor("#a4b7c8"), 2, Qt.DotLine))
            elif signal == "T_fb":
                chart.lines[index].setPen(QPen(QColor("#63d5ac"), 2, Qt.SolidLine))
        self.window.attach(chart)
        chart.pan_started.connect(self._begin_pan)
        chart.pan_finished.connect(self._finish_pan)
        chart.pan_cancelled.connect(self._interrupted_pan)
        layout.addWidget(chart.heading)
        layout.addWidget(chart)
        self.charts[key] = chart

    def toggle_diagnostics(self, expanded):
        self.diagnostics_toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.diagnostics.setVisible(expanded)
        if expanded and self.frame:
            self.draw(self.frame)

    def export(self):
        data = self.frame
        if self.session and data:
            run = self.records.currentData() or data["live_run"]
            save_selected_run(self, self.session, run, "integrated")

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        if self.session is not None:
            self.timer.start()

    def hideEvent(self, event):
        self.stop_display()
        super().hideEvent(event)

    def stop_display(self):
        self.timer.stop()
        self._cancel_pan()
        self.diagram.set_running(False)

    def shutdown(self):
        self.stop_display()
        if self.session is not None:
            self.service.release(self.session)
            self.session = None

    def _edit_events(self):
        self.draft = frozenset(key for key, box in self.checks.items() if box.isChecked())
        if self.frame:
            self._event_controls()

    def _event_controls(self):
        data = self.frame
        pinned = self.at is not None or bool(self.records.currentData())
        editable = not pinned and not data["error"] and data["status"] in ("running", "paused", "ready")
        applied = frozenset(data["active"] if pinned else data["upcoming"])
        selected = applied if pinned or self.draft is None else self.draft
        allowed = set(data["allowed"])
        for key, box in self.checks.items():
            box.setChecked(key in selected)
            supported = key in allowed and (key in selected or (selected | {key}) in self.combinations)
            box.setEnabled(editable and supported)
            box.setText(self.events[key] if supported else f"{self.events[key]}（不可组合）")
            box.setToolTip("" if supported else "该事件与当前选择没有可用的联合场景")
        legacy_schedule = not data["manual"] and data["live_scenario"] != self.normal_scenario
        changed = self.draft is not None and (selected != applied or legacy_schedule) and not pinned
        self.apply.setEnabled(editable and changed and selected in self.combinations)
        self.clear_events.setEnabled(editable)
        self.pending_choice.setVisible(changed)
        if changed:
            text = self._event_names([k for k in self.events if k in selected]) if selected else "撤除全部事件"
            self.pending_choice.setText(f"待应用 · {text}")

    def command(self, kind):
        if self.session is None or self.frame is None or self.at is not None or self.records.currentData():
            return
        settings = None
        if kind in ("apply", "clear"):
            if kind == "apply" and self.draft is None:
                return
            selected = self.draft if kind == "apply" else ()
            kind, settings = "events", {"active": [key for key in self.events if key in selected]}
        elif kind == "reset":
            settings = {"scenario": self.normal_scenario}
        try:
            self.session.command(kind, uuid4().hex, self.frame["live_run"], settings)
            if kind in ("reset", "events"):
                self.draft = None
            self.message.clear()
            self.refresh()
        except (KeyError, ValueError, RuntimeError, OSError) as exc:
            self.message.setText(str(exc))

    def _select_record(self):
        self._cancel_pan()
        self._clear_anchor_floor()
        self.message.clear()
        self.at = self.window.first = None
        self.refresh()

    def live(self):
        with QSignalBlocker(self.records):
            self.records.setCurrentIndex(0)
        self._select_record()

    def inspect(self, seq):
        self._cancel_pan()
        self._clear_anchor_floor()
        self.window.first = None
        self._pin(seq)

    def _move_position(self, seq):
        if self.position.isSliderDown() and self.panning:
            self.window.first = max(0, seq - TREND_INTERVALS + 1)
            self._queue_pan(seq)
        else:
            self.inspect(seq)

    def _finish_slider(self):
        if self.pan_target is not None:
            self.window.first = None
        self._finish_pan()

    def _pin(self, seq):
        if self.frame and not self.frame["samples"]:
            return
        self.at = seq
        self.refresh()

    def _begin_pan(self):
        if self.frame and self.frame["samples"] and not self.panning:
            self.panning = True
            self.pan_first = self.window.first
            self.pan_samples = self.frame["samples"]
            self.pan_anchor = self.sender()
            self.pan_window = QWidget.window(self)
            self.pan_window.installEventFilter(self)

    def eventFilter(self, watched, event):
        if watched is getattr(self, "diagram", None) and event.type() == QEvent.Resize:
            # Match the schematic's height to its width even when comparison sections below it disappear.
            height = watched.heightForWidth(event.size().width())
            if watched.minimumHeight() != height:
                watched.setFixedHeight(height)
        if watched is getattr(self, "pan_window", None) and event.type() == QEvent.WindowDeactivate:
            self._interrupted_pan()
        return super().eventFilter(watched, event)

    def _queue_pan(self, seq):
        if not self.panning:
            self._pin(seq)
            return
        self.pan_target = seq
        if not self.pan_timer.isActive():
            self.pan_timer.start()

    def _preview_pan(self):
        if not self.panning or self.pan_target is None:
            return
        first, target = self.window.first, self.pan_target
        samples = self.pan_samples
        if not samples or samples[0]["seq"] > max(0, first) or samples[-1]["seq"] < target:
            # Leave a margin on both sides for small reversals instead of reading the journal per move.
            end = min(self.frame["last"], target + 16)
            try:
                samples = self.session.frame(self.frame["run"], end)["samples"]
            except (KeyError, ValueError, RuntimeError, OSError) as exc:
                self.message.setText(str(exc))
                return
            self.pan_samples = samples
        rows = [sample for sample in samples if sample["seq"] <= target]
        domain = first * SAMPLE_MIN, (first + TREND_INTERVALS) * SAMPLE_MIN
        self._draw_curves(rows, domain, self.frame["point"] or {}, self.frame["run"], preview=True)

    def _finish_pan(self):
        if self.panning:
            target = self.pan_target
            anchor = self.pan_anchor
            anchor_y = anchor.mapTo(self.viewport(), QPoint()).y() if isinstance(anchor, Trend) else None
            self.panning = False
            self.pan_window.removeEventFilter(self)
            self.pan_window = self.pan_anchor = None
            self.pan_timer.stop()
            self.pan_samples = []
            self.pan_target = None
            if target is not None:
                run = self.frame["run"]
                scroll = self.verticalScrollBar().value()
                if anchor_y is not None and scroll:
                    # A shorter document can otherwise clamp the scroll bar before the chart is anchored.
                    self.anchor_floor = scroll + self.viewport().height()
                    self.widget().setMinimumHeight(self.anchor_floor)
                self._pin(target)
                if anchor_y is not None and anchor.isVisible():
                    # The detail table above the chart can gain or lose a whole section on release.
                    def keep_chart_position():
                        if self.panning or self.at != target or self.frame["run"] != run or not anchor.isVisible():
                            return
                        delta = anchor.mapTo(self.viewport(), QPoint()).y() - anchor_y
                        bar = self.verticalScrollBar()
                        bar.setValue(bar.value() + delta)
                    QTimer.singleShot(0, self, keep_chart_position)
                else:
                    self._clear_anchor_floor()

    def _clear_anchor_floor(self):
        if self.anchor_floor:
            self.anchor_floor = 0
            self.widget().setMinimumHeight(0)

    def _trim_anchor_floor(self, scroll):
        if self.anchor_floor and not self.panning:
            if not scroll:
                self._clear_anchor_floor()
            else:
                needed = scroll + self.viewport().height()
                if needed < self.anchor_floor:
                    self.anchor_floor = needed
                    self.widget().setMinimumHeight(needed)

    def _cancel_pan(self):
        if self.panning:
            self.window.first = self.pan_first
            self.pan_target = None
            self._finish_pan()
            for chart in self.charts.values():
                if chart.pan_origin is not None:
                    chart.cancel_pan()
            if self.position.isSliderDown():
                self.position.setSliderDown(False)

    def _interrupted_pan(self):
        if self.panning:
            self._cancel_pan()
            if self.frame and self.isVisible():
                self.draw(self.frame)

    def refresh(self, *, only_if_changed=False):
        if self.panning:
            return
        if self.service is None:
            self.message.setText("当前服务未提供综合仿真")
            return
        try:
            if self.session is None:
                self.session = self.service.create({"scenario": self.normal_scenario}, auto_start=True)
            data = self.session.frame(self.records.currentData() or None, self.at)
            if only_if_changed and self.frame == data:
                return
            new_run = self.frame is None or self.frame["live_run"] != data["live_run"]
            if new_run:
                self.draft = None
                with QSignalBlocker(self.records):
                    self.records.clear()
                    self.records.addItem("本轮", "")
                    for archive in reversed(data["archives"]):
                        last = archive["last"]
                        duration = "首个样本前" if last < 0 else f"{last * SAMPLE_MIN:.1f} min"
                        self.records.addItem(f"已归档 · {archive['run'][:8]} · {duration}", archive["run"])
            self.frame = data
            self.draw(data)
        except (KeyError, ValueError, RuntimeError, OSError) as exc:
            self.message.setText(str(exc))

    def draw(self, data):
        pinned = self.at is not None or bool(self.records.currentData())
        status = data["status"]
        self.show_simulation_state(status, max(0, data["live_seq"]) * SAMPLE_MIN)
        self.simulation_button.setEnabled(not pinned and not data["error"] and status in ("running", "ready", "paused"))
        self.step.setEnabled(not pinned and not data["error"] and status in ("ready", "paused"))
        self.reset.setEnabled(not pinned)
        self.end.setEnabled(not pinned and status != "ended")
        self.follow.setEnabled(pinned)
        self.edit_help.setText("回到实时后可修改本轮事件。" if pinned else
                               "施加或撤除从下一可更新区间生效，釜温、浓度和流量从当前状态继续变化。")
        self._event_controls()
        self.schedule.setVisible(not pinned)
        if not pinned:
            schedule = self.scenarios.get(data["live_scenario"], "既有场景")
            if data["manual"] and data["upcoming"]:
                schedule = "持续施加所选事件"
            self.schedule.setText(f"当前安排 · {schedule}\n本拍 · {self._event_names(data['active'])}"
                                  f"\n下一拍 · {self._event_names(data['upcoming'])}")
        if data["error"]:
            self.message.setText(str(data["error"]))
        point = data["point"]
        seq = point["seq"] if point else -1
        domain = self.window.update(data["run"], seq, data["last"], not pinned)
        with QSignalBlocker(self.position):
            self.position.setRange(0, max(0, data["last"]))
            self.position.setValue(max(0, seq))
        self.position.setEnabled(point is not None and data["last"] > 0)
        self.diagram.setVisible(point is not None)
        show_readings = bool(point and point["decision_t"] is not None)
        self.readings_grid.setVisible(show_readings)
        if point:
            process = data["process"]
            self.diagram.set_sample({**point, "Qc": process["flow"]}, data["run"],
                                    not pinned and status == "running", labels=process["labels"])
            interval = f"{point['decision_t']:.1f}–{point['t']:.1f} min" if show_readings else "初始状态"
            stamp = f"{'历史' if pinned else '实时'} · #{seq} · {interval} · {self._event_names(point['events'])}"
            if pinned and not point.get("manual"):
                stamp += " · " + self.scenarios.get(point.get("scenario", data["scenario"]), data["scenario"])
            self.cursor.setText(stamp)
            if show_readings and self.diagnostics_toggle.isChecked():
                self.show_readings(point)
        else:
            self.diagram.set_running(False)
            self.cursor.setText("历史 · 首个样本前" if pinned else "等待第一个完整采样区间")
        self.draw_trends(data, domain)

    def show_readings(self, point):
        def value(key, unit, digits=2):
            number = point.get(key)
            return f"{number:.{digits}f}&nbsp;{unit}" if number is not None else "—"

        source = point.get("source_seq")
        copy = "—" if source is None else f"{'历史' if point.get('source_run') == 'archive' else '本轮'} #{source}"
        groups = (
            ("③ 反馈与执行校验", "source", (
                f"决策时刻 <i>t</i><sub>k</sub> {value('decision_t', 'min', 1)}",
                f"采样时实际釜温 <i>T</i>(k) {value('T_start', 'K')}",
                f"主釜温读数 <i>T</i><sub>m</sub>(k) {value('T_raw', 'K')}",
                f"采纳反馈 <i>T</i><sub>fb</sub>(k) {value('T_fb', 'K')}",
                f"执行偏差估计 {value('delivery_est', 'L/min')}")),
            ("② 入口修正", "healing", (
                f"进料浓度 <i>C</i><sub>i</sub> {value('Ci', 'mol/L', 3)}",
                f"进料温度 <i>T</i><sub>i</sub> {value('Ti', 'K')}",
                f"冷却液入口温度 <i>T</i><sub>ci</sub> {value('Tci', 'K')}")),
            ("④ 热负荷观测", "observer", (
                f"温度副本 {copy}", f"热负荷估计 <i>ŵ</i> {value('heat_est', 'K/min', 3)}",
                f"有效估计 {value('heat_used', 'K/min', 3)}")),
            ("① 冷却流量", "controller", (
                f"下发指令 <i>Q</i><sub>c,cmd</sub> {value('q_cmd', 'L/min')}",
                f"阀后实际流量 <i>Q</i><sub>c</sub> {value('q_actual', 'L/min')}")),
        )
        for widget, (title, status, rows) in zip(self.readings, groups):
            widget.setText(f"<b>{title}</b> · {escape(point[status])}<br>" + "<br>".join(rows))

    def draw_trends(self, data, domain):
        point = data["point"] or {}
        self.show_trust_comparison(point)
        comparison = point.get("comparison")
        failure = point.get("comparison_error")
        lacks_reference = not comparison and bool({"catalyst", "exchanger"}.intersection(point.get("events", ())))
        for key in ("healing_temperature", "healing_concentration"):
            self.charts[key].heading.setVisible(bool(comparison))
            self.charts[key].setVisible(bool(comparison))
        self.comparison_summary.setVisible(bool(comparison or failure or lacks_reference))
        if failure:
            self.comparison_summary.setText(f"自愈对照不可用 · {escape(str(failure))}")
        elif comparison:
            full = comparison["full_iae"]
            baseline = comparison["baseline_iae"]
            other = comparison["baseline"]
            self.comparison_summary.setText(
                f"<b>退化工况下的自愈对照</b><br>两组从 {comparison['start_t']:.1f} min 的同一状态开始，经历相同事件。"
                f"对照组关闭模块②的入口修正，其余控制环节各自根据本组反馈运行。误差从对照起点累计至 {point['t']:.1f} min。"
                + comparison_table(point["seq"], "当前系统（自愈开启）", "关闭自愈", (
                    ("釜温 <i>T</i>（K）", point["T"], other["T"]),
                    ("釜内浓度 <i>C</i>（mol/L）", point["C"], other["C"]),
                    ("温度绝对误差积分（K·min）", full["T"], baseline["T"]),
                    ("浓度绝对误差积分（mol·min/L）", full["C"], baseline["C"]))))
        elif lacks_reference:
            self.comparison_summary.setText("该采样仅记录了完整系统的轨迹。")
        else:
            self.comparison_summary.clear()
        self._draw_curves(data["samples"], domain, point, data["run"])

    def _draw_curves(self, samples, domain, point, run, *, preview=False):
        comparison = point.get("comparison")
        first_pair = next((r["comparison"] for r in samples if r.get("comparison")), None)
        bands = []
        plot_samples = []
        for sample in samples:
            start = sample["decision_t"]
            if sample["events"] and start is not None:
                if bands and abs(bands[-1][1] - start) < 1e-8:
                    bands[-1][1] = sample["t"]
                else:
                    bands.append([start, sample["t"]])
            pair = sample.get("comparison")
            if pair:
                other = pair["baseline"]
            elif first_pair and sample["seq"] == first_pair["start_seq"]:
                # Both reactors have this measured common state at the fork.
                other = sample
            else:
                other = {}
            plot_samples.append({**sample, "baseline_T": other.get("T"), "baseline_C": other.get("C"),
                                 "C_ref": comparison.get("C_ref") if comparison else None})
        trust = point.get("trust_comparison")
        for key, chart in self.charts.items():
            if key.startswith("healing_") and not comparison:
                continue
            if key == "concentration":
                if not preview:
                    chart.heading.setVisible(not comparison)
                    chart.setVisible(not comparison)
                if comparison:
                    continue
            if key in ("feedback", "command", "concentration") and not self.diagnostics_toggle.isChecked():
                continue
            _, _, time_key, lines = CHARTS[key]
            rows = [[r[time_key], *(r[signal] for signal, _ in lines)] for r in plot_samples
                    if r[time_key] is not None and domain[0] - 1e-9 <= r[time_key] <= domain[1] + 1e-9]
            quantity = lines[0][0]
            groups = []
            symbol = "T" if key == "temperature" else "Q_c"
            if key in ("temperature", "flow"):
                if trust:
                    groups = trust_traces(samples, time_key, quantity, domain)
                    if preview and not groups and chart.comparison_lines:
                        groups = [[]]  # Keep the existing legend in place until the pointer is released.
                main = variable_label(f"补偿开启 · {symbol}" if trust else lines[0][1])
                if main != chart.lines[0].name():
                    chart.lines[0].setName(main)
            chart.draw(rows, domain, groups=groups, bands=bands, context=run,
                       group_label=f"关闭对应补偿 · {symbol}", preserve_y_range=preview)
            if not rows:
                for series in chart.lines:
                    series.clear()

    def show_trust_comparison(self, point):
        pair = point.get("trust_comparison")
        failure = point.get("trust_comparison_error")
        has_event = any(event in TRUST_FUNCTIONS for event in point.get("events", ()))
        self.trust_summary.setVisible(bool(pair or failure or has_event))
        self.trust_diagnostics.setVisible(bool(pair and not failure))
        if failure:
            self.trust_summary.setText(f"本段可信处理对照中断 · {escape(str(failure))}")
        elif pair:
            baseline = pair["baseline"]
            disabled = "、".join(TRUST_FUNCTIONS[key] for key in pair["conditions"])
            phase = "正在施加" if pair["phase"] == "exposure" else "已撤除，观察恢复"
            self.trust_summary.setText(
                f"<b>攻击工况下的可信处理对照</b><br>第 {pair['episode']} 段 · {self._event_names(pair['conditions'])} · "
                f"{phase}。两组从 {pair['start_t']:.1f} min 的同一状态开始。"
                f"对照组关闭{disabled}。两组采用相同自愈策略，各自按反馈修正入口。"
                + comparison_table(point["seq"], "补偿开启", "关闭对应补偿", (
                    ("区间末釜温 <i>T</i>（K）", point["T"], baseline["T"]),
                    ("阀后实际冷却流量 <i>Q</i><sub>c</sub>（L/min）", point["q_actual"], baseline["q_actual"]))))
            if self.diagnostics_toggle.isChecked():
                self.trust_diagnostics.setText(
                    comparison_table(point["seq"], "补偿开启", "关闭对应补偿", (
                        ("区间阀指令 <i>Q</i><sub>c,cmd</sub>（L/min）", point["q_cmd"], baseline["q_cmd"]),
                        ("本段温度绝对误差积分（K·min）",
                         pair.get("full_iae", {}).get("T"), pair.get("baseline_iae", {}).get("T")))))
        elif has_event:
            self.trust_summary.setText("该采样保留了完整系统的轨迹，可信处理对照数据缺失。")
        else:
            self.trust_summary.clear()

    def _event_names(self, keys):
        return "、".join(self.events.get(key, key) for key in keys) or "无"
