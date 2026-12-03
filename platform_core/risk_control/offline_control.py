"""Recorded DNN-MPC and self-healing samples in the units used by both clients."""
from bisect import bisect_left, bisect_right

from .cstr import FLOW_LIMITS, NOMINAL, SAMPLE_MIN, STATE_NAMES
from .healing import EFFECT_OUTPUT, GROUPS, SIGNALS
from .healing_display import COLORS, METHODS, effect_readout, effect_scale, event_label
from .healing_metrics import EffectHistory
from .presentation import tokens, trial_traces


def control_branches(module, report, sample):
    if module == "dnn":
        return [dict(id="dnn", label="DNN-MPC 闭环")]
    return [dict(id=key, label=GROUPS[key]) for key in ("scsc", "ccsc", "normal", "fault")
            if key in sample["groups"]]


def _process(row):
    # Only measured numeric channels from the file enter the diagram template.
    state = {key: row[key] for key in ("T", "Tc", "Qc", "T_ref", "Ci", "Ti", "Tci")}
    state["C"] = row.get("C")
    return dict(labels=tokens(state), flow=state["Qc"], T=state["T"], Tc=state["Tc"])


def _line(key, label, *, color=None, dashed=False):
    line = dict(key=key, label=label)
    if color:
        line["color"] = color
    if dashed:
        line["dashed"] = True
    return line


def _dnn_charts(rows, period):
    bands, segments = trial_traces(rows, period)
    charts = []
    for idx, (key, title, unit, actual, target, names) in enumerate((
        ("temperature", "釜内温度 T", "K", "T", "T_ref", ("实际釜温 T", "设定值 T_ref", "恒流对照 T")),
        ("flow", "冷却液流量 Q_c", "L/min", "Qc", "Qc_cmd", ("实际流量 Q_c", "控制指令 Q_c,cmd", "恒流对照 Q_c")),
    ), start=1):
        lines = [_line(actual, names[0]), _line(target, names[1], dashed=True)]
        data = [[r["t"], r[actual], r[target]] for r in rows]
        if segments:
            lines.append(_line("hold", names[2], color="#c6a6ff", dashed=True))
            # Include the real pre-pulse anchor used by the live comparison.
            holds = {point[0]: point[idx] for segment in segments for point in segment}
            for point in data:
                point.append(holds.get(point[0]))
        charts.append(dict(id=key, title=title, unit=unit, lines=lines, rows=data, bands=bands))
    return charts


class RecordedHealingEffect:
    """Index the overview once; scrubbing only reads anchors available at the selected sample."""

    def __init__(self, report, samples):
        self.signal = EFFECT_OUTPUT[report["config"]["scenario"]]
        self.reference = report.get("output_reference", NOMINAL)[STATE_NAMES.index(self.signal)]
        self.onset = report.get("fault_min")
        self.first = {}
        anchors = {0}
        for index, row in enumerate(samples):
            if row["seq"] % EffectHistory.stride == 0 or row["t"] == self.onset:
                anchors.add(index)
            if self.onset is None or row["t"] <= self.onset:
                continue
            for event in row.get("compensation", ()):
                method = event["group"]
                if (method in METHODS and method not in self.first and event["at"] >= self.onset
                        and any(event["applied"])):
                    self.first[method] = (index, event["at"])
                    anchors.update((max(0, index - 1), index))
        self.indices = sorted(anchors)
        self.times = [samples[i]["t"] for i in self.indices]

    def chart(self, samples, index, branch):
        now = samples[index]["t"]
        onset = self.onset if self.onset is not None and self.onset <= now else None
        start = (now if onset is None else onset) - EffectHistory.healthy_window_min
        anchors = self.indices[bisect_left(self.times, start):bisect_right(self.indices, index)]
        if not anchors or anchors[-1] != index:
            anchors.append(index)
        methods = [branch] if branch in METHODS else list(METHODS)
        signal = self.signal
        delta = "Δ" + signal
        keys = ["fault", *methods]
        rows = []
        for i in anchors:
            record = samples[i]
            rows.append([record["t"], 0., *(record["groups"][k][signal] - self.reference for k in keys)])
        unit = SIGNALS[signal][1]
        lines = [_line("reference", "正常参考 " + delta, color=COLORS[4], dashed=True),
                 _line("fault", "仅 PI · " + delta, color=COLORS[1])]
        markers = [] if onset is None else [dict(at=onset, label="退化开始", color=COLORS[1])]
        notes = [f"零线为健康参考 {self.reference:.6g} {unit}。"]
        for column, method in enumerate(methods, 3):
            color = COLORS[list(GROUPS).index(method)]
            lines.append(_line(method, f"PI + {method.upper()} · {delta}", color=color))
            first = self.first.get(method)
            if first is not None and first[0] <= index:
                label = "退化后首次补偿" if len(methods) == 1 else method.upper() + " 退化后首次补偿"
                markers.append(dict(at=first[1], label=label, color=color))
            notes.append(effect_readout(signal, method, rows[-1][2], rows[-1][column]))
        values = [value for row in rows for value in row[1:]]
        limits, tick = effect_scale(signal, min(values), max(values))
        title = " / ".join(m.upper() for m in methods) + " 自愈效果对照 · " + delta
        return dict(id="effect", title=title, unit=unit, lines=lines, rows=rows, markers=markers,
                    domain=[rows[0][0], max(rows[0][0] + 10., now)], limits=limits, tick=tick,
                    digits=6 if signal == "C" else 4, note="　".join(notes))


def _healing_charts(report, rows, branch):
    config = report["config"]
    signals = ("C", "T", "Tc", "Ci", "Ti", "Tci", "Qc")
    bounds_center = report.get("trigger_reference", config.get("references", NOMINAL))
    widths = config["widths"]
    groups = [key for key in GROUPS if key in rows[-1]["groups"]]
    charts = []
    for n, signal in enumerate(signals):
        title, unit = SIGNALS[signal]
        output = signal in STATE_NAMES
        keys = groups if output else [branch]
        lines = [_line(key, GROUPS[key] + " · " + signal, color=COLORS[list(GROUPS).index(key)]) for key in keys]
        bounds = ()
        if output:
            bounds = (bounds_center[n] - widths[n], bounds_center[n] + widths[n])
        elif signal == "Qc":
            bounds = report.get("pi", {}).get("flow_limits", FLOW_LIMITS)
        if bounds:
            lines.extend((_line("lower", "下限", dashed=True), _line("upper", "上限", dashed=True)))
        data = [[r["t"], *(r["groups"][key][signal] for key in keys), *bounds] for r in rows]
        chart = dict(id=signal, title=title, unit=unit, lines=lines, rows=data)
        if output:
            chart["marks"] = [[event["at"], bounds_center[n] + event["error"][n]]
                              for r in rows for event in r.get("compensation", ())
                              if event["group"] == branch and signal in event["channels"]]
        charts.append(chart)

    return charts


def control_frame(module, report, samples, index, branch, span, effect=None):
    rows = samples[max(0, index - span + 1):index + 1]
    point = rows[-1]
    if module == "dnn":
        details = [dict(label="釜温设定 T_ref", value=f"{point['T_ref']:.3f} K"),
                   dict(label="阀指令 Q_c,cmd", value=f"{point['Qc_cmd']:.3f} L/min")]
        if point.get("control_source"):
            details.append(dict(label="控制来源", value=str(point["control_source"])))
        return dict(process=_process(point), charts=_dnn_charts(rows, report.get("sample_min", SAMPLE_MIN)),
                    details=details, events=[])
    state = point["groups"][branch]
    details = [dict(label="对照组", value=GROUPS[branch]),
               dict(label="当前越限", value="、".join(state.get("outside", ())) or "无")]
    for key, label in (("a", "催化活性 a"), ("b", "换热系数 b")):
        if key in state:
            details.append(dict(label=label, value=f"{state[key]:.4f}"))
    charts = _healing_charts(report, rows, branch)
    if effect is not None:
        charts.insert(0, effect.chart(samples, index, branch))
    return dict(process=_process(state), charts=charts, details=details,
                events=[event_label(event) for event in point.get("compensation", ())])
