"""Shared clock, scenario selection and history for the fixed Stage 3 system."""
from collections import deque
from dataclasses import dataclass
from itertools import combinations, product
from threading import Condition, Thread
import time
from uuid import uuid4

from .comparison_service import ComparisonService
from .cstr import SAMPLE_MIN
from .integrated import IntegratedDisplayLoop
from .journal import Journal
from .presentation import tokens
from .session_lifecycle import lease_action


EVENTS = {
    "catalyst": "催化活性衰减", "exchanger": "夹套换热衰减", "heat": "额外放热",
    "measurement": "主釜温测量 FDI", "delivery": "冷却流量执行偏差", "replay": "观测支路测温重放",
}
# Each interval describes an external condition in the local numerical plant.
# Bounds are decision indices; the resulting state is published one sample later.
SCENARIOS = {
    "nominal": ("正常运行", ()),
    "catalyst": ("催化活性衰减", (("catalyst", 10, None),)),
    "exchanger": ("夹套换热衰减", (("exchanger", 10, None),)),
    "catalyst_feedback": ("催化衰减与主釜温测量偏差", (("catalyst", 10, None), ("measurement", 200, 214))),
    "feedback": ("持续放热下的测温校验与观测重放", (
        ("heat", 12, None), ("measurement", 32, 42), ("replay", 62, 72))),
    "constant": ("持续放热与观测重放", (("heat", 12, None), ("replay", 42, 52))),
    "withdrawal": ("观测重放期间撤除热负荷", (("heat", 12, 45), ("replay", 42, 52))),
    "dual_fdi": ("测量与冷却执行同时受扰", (("measurement", 20, 40), ("delivery", 20, 40))),
    "delivery_heat": ("冷却执行偏差与额外放热", (("heat", 12, 48), ("delivery", 20, 40))),
}
SIGNAL_LINKS = {"measurement": "measurement", "delivery": "execution", "replay": "observer"}
PAIRS = (*product(("catalyst", "exchanger", "heat"), SIGNAL_LINKS), *combinations(SIGNAL_LINKS, 2))
COMBINATIONS = {frozenset(), *(frozenset([key]) for key in EVENTS), *map(frozenset, PAIRS)}
HISTORY = 160


def options():
    allowed = [list(group) for size in range(3) for group in combinations(EVENTS, size)
               if frozenset(group) in COMBINATIONS]
    return dict(scenarios={key: value[0] for key, value in SCENARIOS.items()}, events=dict(EVENTS),
                combinations=allowed, defaults={"scenario": Config().scenario}, sample_min=SAMPLE_MIN,
                live_scenarios=True, reset_preserves_playback=True, healing_comparison=True,
                trust_comparison=True)


@dataclass(frozen=True)
class Config:
    scenario: str = "nominal"

    @classmethod
    def parse(cls, fields=None):
        fields = {} if fields is None else fields
        if not isinstance(fields, dict) or fields.keys() - {"scenario"}:
            raise ValueError("综合系统只接受场景选择")
        scenario = fields.get("scenario", cls.scenario)
        if not isinstance(scenario, str) or scenario not in SCENARIOS:
            raise ValueError("未知的综合展示场景")
        return cls(scenario)


def selected_events(fields):
    if not isinstance(fields, dict) or set(fields) != {"active"} or not isinstance(fields["active"], list):
        raise ValueError("请提交下一拍生效的场景事件")
    values = fields["active"]
    if any(not isinstance(v, str) or v not in EVENTS for v in values) or len(values) != len(set(values)):
        raise ValueError("场景事件名称无效或重复")
    if frozenset(values) not in COMBINATIONS:
        raise ValueError("此场景叠加超出当前综合系统的展示范围")
    return tuple(key for key in EVENTS if key in values)


def process_view(row):
    if row is None:
        return None
    signals = {link: EVENTS[event] for event, link in SIGNAL_LINKS.items() if event in row["events"]}
    summary = "同时受扰" if len(signals) > 1 else next(iter(signals.values()), "")
    marker = {"labels": signals, "label": summary, "active": bool(signals)}
    labels = tokens(dict(row, Qc=row["q_actual"], loop_side="measurement",
                         flow_read_previous=row["q_previous"] if row["seq"] else None, signal_marker=marker))
    return {"labels": labels, "flow": row["q_actual"]}


class IntegratedSession:
    def __init__(self, root, config, *, lease=False, auto_start=True):
        self.id, self.owner = uuid4().hex, uuid4().hex
        self.root, self.lock = root, Condition()
        self.leased, self.closed, self.connections = lease, False, 0
        self.receipts, self.archives = {}, {}
        self.last_seen = time.monotonic()
        self._new(config, auto_start)
        self.worker = Thread(target=self._loop, daemon=True, name="cstr-integrated")
        self.worker.start()

    def _new(self, config, start):
        run = uuid4().hex
        journal = Journal(self.root, run)
        if hasattr(self, "log"):
            self.log.close()
            self.archives[self.run] = (self.config, self.last, self.log)
        self.config, self.log, self.run = config, journal, run
        self.plan_start, self.plan_offset = 0, 0
        self.engine, self.manual_events, self.error = None, None, ""
        self.recent, self.last, self.due = deque(maxlen=HISTORY), -1, 0.
        self.one_step, self.busy, self.lease_paused = False, False, False
        self.status = "running" if start else "paused"

    def _next_decision(self):
        # A solver step outside the lock has already captured its inputs.
        return max(self.last, 0) + int(self.busy and self.engine is not None)

    def _upcoming(self):
        if self.manual_events is not None:
            return self.manual_events
        seq = self._next_decision() - self.plan_start + self.plan_offset
        return tuple(key for key, first, stop in SCENARIOS[self.config.scenario][1]
                     if seq >= first and (stop is None or seq < stop))

    def _loop(self):
        try:
            while True:
                with self.lock:
                    if self.closed:
                        return
                    now = time.monotonic()
                    lease = lease_action(self.leased, self.connections, now - self.last_seen, self.status)
                    if lease == "expire":
                        self.closed = True
                        return
                    if lease == "pause":
                        self.status, self.lease_paused = "paused", True
                    if self.error or (self.engine is not None and not self.one_step and self.status != "running"):
                        self.lock.wait(1 if self.leased else None)
                        continue
                    if self.engine is not None and not self.one_step and now < self.due:
                        self.lock.wait(min(1., self.due - now))
                        continue
                    run, engine, events = self.run, self.engine, self._upcoming()
                    manual = self.manual_events is not None
                    scenario, plan_start = self.config.scenario, self.plan_start
                    self.busy = True
                    if engine is not None:
                        self.one_step = False
                try:
                    if engine is None:
                        engine = IntegratedDisplayLoop()
                        row = engine.initial()
                    else:
                        row = engine.step(set(events))
                    row.update(manual=manual, scenario=scenario, plan_start=plan_start)
                    with self.lock:
                        if self.closed or self.run != run:
                            continue
                        self.log.append("sample", row)
                        self.engine, self.last = engine, row["seq"]
                        self.recent.append(row)
                        self.busy = False
                        self.due = now + 0.10
                        self.lock.notify_all()
                except Exception as exc:
                    with self.lock:
                        if run == self.run:
                            self.error = str(exc) or type(exc).__name__
                            self.status, self.busy, self.one_step = "paused", False, False
                            self.lock.notify_all()
        finally:
            self.log.close()

    def owner_connected(self):
        with self.lock:
            if self.closed:
                raise KeyError("会话已释放")
            self.connections += 1
            self.last_seen = time.monotonic()
            if self.lease_paused:
                self.status, self.lease_paused, self.due = "running", False, 0.
            self.lock.notify_all()

    def owner_disconnected(self):
        with self.lock:
            self.connections = max(0, self.connections - 1)
            self.last_seen = time.monotonic()
            self.lock.notify_all()

    def command(self, kind, key, run, settings=None):
        with self.lock:
            if self.closed:
                raise KeyError("会话已释放")
            if not isinstance(key, str) or not key or len(key) > 128:
                raise ValueError("需要有效指令标识")
            signature = (kind, run, settings)
            if key in self.receipts:
                original, receipt = self.receipts[key]
                if original != signature:
                    raise ValueError("指令标识已用于其他操作")
                return dict(receipt)
            if run != self.run:
                raise ValueError("运行已复位，请刷新")
            if settings is not None and kind not in ("events", "scenario", "reset"):
                raise ValueError("此操作不接受参数")
            if kind == "reset":
                self._new(Config.parse(settings), self.status == "running")
            elif self.error:
                raise ValueError("本次仿真已中断，请复位")
            elif kind == "events":
                self.manual_events = selected_events(settings)
                self.config = Config()
                self.plan_start, self.plan_offset = self._next_decision(), 0
            elif kind == "scenario":
                if not isinstance(settings, dict) or "scenario" not in settings:
                    raise ValueError("请选择本轮要施加的场景")
                config = Config.parse(settings)
                windows = SCENARIOS[config.scenario][1]
                self.manual_events = None
                self.config, self.plan_start = config, self._next_decision()
                self.plan_offset = min((start for _, start, _ in windows), default=0)
            elif kind == "step" and self.status == "paused" and not self.one_step and not (self.busy and self.engine is not None):
                self.one_step = True
            elif kind == "pause":
                self.status = "paused"
            elif kind == "resume":
                self.status, self.one_step, self.due = "running", False, 0.
            else:
                raise ValueError("当前状态无法执行此操作")
            self.last_seen, self.lease_paused = time.monotonic(), False
            receipt = {"run": self.run, "status": self.status}
            if kind in ("events", "scenario"):
                receipt["decision_seq"] = self.plan_start
            self.receipts[key] = (signature, receipt)
            self.lock.notify_all()
            return dict(receipt)

    def frame(self, run=None, at=None, owner=None):
        with self.lock:
            if self.closed:
                raise KeyError("会话已释放")
            if owner == self.owner:
                self.last_seen = time.monotonic()
            selected = run or self.run
            current = selected == self.run
            config, last, log = (self.config, self.last, self.log) if current else self.archives[selected]
            if at is not None and (type(at) is not int or not 0 <= at <= last):
                raise ValueError("所选采样点超出运行记录")
            end = last if at is None else at
            start = max(0, end - HISTORY + 1)
            following = current and at is None
            rows = None
            if current and (not self.recent or self.recent[0]["seq"] <= start):
                rows = [r for r in self.recent if start <= r["seq"] <= end]
            barrier = log.barrier() if rows is None and end >= 0 else None
            frame = dict(run=selected, live_run=self.run, scenario=config.scenario, last=last,
                         live_seq=self.last, live_scenario=self.config.scenario, status=self.status, error=self.error,
                         manual=self.manual_events is not None, upcoming=list(self._upcoming()) if following else [],
                         allowed=list(EVENTS), archives=[dict(run=k, scenario=c.scenario, last=n)
                                                        for k, (c, n, _) in self.archives.items()])
        if rows is None:
            rows = log.samples_between(barrier, start, end) if barrier else []
            for r in rows:
                r.pop("kind", None)
        point = rows[-1] if rows else None
        if not following:
            frame["manual"] = bool(point and point["manual"])
            if point is not None:
                frame["scenario"] = point.get("scenario", frame["scenario"])
        frame.update(active=list(point["events"]) if point else [], point=point, samples=rows, process=process_view(point))
        return frame

    def close(self):
        with self.lock:
            self.closed = True
            self.lock.notify_all()
        self.worker.join()


class IntegratedService(ComparisonService):
    session_type = IntegratedSession
    config_type = Config
