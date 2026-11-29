"""One locally simulated CSTR, one accepted inlet and one valve decision per interval."""
import json
import math
import time
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import cstr, healing, replay
from .dnn_mpc import model as predictor, mpc
from .dnn_mpc.supervision import DISPATCH_RESERVE_S, PI_KP, TRANSFER_STEP, backup_flow
from .fdi import BOOK
from .fdi_control import Gate, MeasurementLoop
from .thermal import plant_interval


EVENTS = frozenset(("catalyst", "exchanger", "heat", "measurement", "delivery", "replay"))
SIGNAL_CONDITIONS = frozenset(("measurement", "replay", "delivery"))
BASELINE_FIELDS = ("seq", "events", "C", "T", "Tc", "Ci", "Ti", "Tci", "q_cmd", "q_actual",
                   "controller", "source", "observer")
CALIBRATION = Path(__file__).resolve().parents[2] / "assets/cstr/integrated-scsc.json"
SETTINGS = mpc.Settings(reference=float(cstr.NOMINAL[1]))
HEALING = healing.Config()
RECORDS = tuple(replay.FIXTURE.values())
OBSERVER_LABELS = {"current": "当前测温更新", "hold": "保持可信估计", "fade": "降低估计权重",
                   "reanchor": "当前测温重新对齐", "local_update": "可信本地测温重估"}


@dataclass(frozen=True)
class TemperaturePacket:
    run: str
    sample: int
    vessel: float
    jacket: float
    measured: bool


@lru_cache(maxsize=1)
def _model():
    return predictor.load()


@lru_cache(maxsize=1)
def _mapping():
    data = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    values = np.array(data["pearson_input_output"], dtype=float)
    if (data["model"] != _model().version or data["horizon"] != SETTINGS.horizon
            or values.shape != (3, 3) or not np.isfinite(values).all()):
        raise ValueError("正常工况入口映射与当前综合闭环不匹配")
    return values


@lru_cache(maxsize=1)
def _sensitivity():
    def response(load):
        return plant_interval(cstr.NOMINAL, cstr.NOMINAL_FLOW, cstr.INLET, 1., load, cstr.INTEGRATION_MIN)
    return (response(.05) - response(-.05))/.1


def _degradation(profile, periods):
    _, rate, floor = healing.FAULT_PROFILE[profile]
    return max(floor, math.exp(-rate*periods*cstr.SAMPLE_MIN))


class IntegratedLoop:
    """During step, only the synthetic plant and instrument fixtures see scenario labels."""

    def __init__(self):
        self._reset()
        self.mapping = _mapping()

    def _reset(self):
        self.model = _model()
        self.seq = 0
        self.state = cstr.NOMINAL.copy()
        self.inlet = cstr.INLET.copy()
        self.last_command = self.flow_read = self.integral = cstr.NOMINAL_FLOW
        self.gate = MeasurementLoop("guard", Gate(), 0.)
        self.observer = replay.LocalHeatObserver("candidate", cstr.INTEGRATION_MIN)
        self.last_healing = None
        self.warm = None
        self.fallback = False
        self.ages = {event: 0 for event in EVENTS}
        self.failed = False

    def initial(self):
        c, t, tc = map(float, cstr.NOMINAL)
        return dict(seq=0, t=0., C=c, T=t, Tc=tc, T_ref=SETTINGS.reference, T_raw=t, T_fb=t,
                    T_start=t, heat_est=0., q_cmd=cstr.NOMINAL_FLOW, q_actual=cstr.NOMINAL_FLOW,
                    Ci=float(cstr.INLET[0]), Ti=float(cstr.INLET[1]), Tci=float(cstr.INLET[2]),
                    source="主釜温测量", observer="等待首拍", healing="入口保持", controller="等待首拍",
                    events=[], decision_seq=None, decision_t=None, source_seq=None, source_run=None,
                    model_version=self.model.version, command_count=0, plant_steps=0,
                    q_previous=cstr.NOMINAL_FLOW, delivery_est=0., heat_weight=1., heat_used=0.)

    def _feedback(self, primary, jacket, concentration):
        k = self.seq
        feedback, witness, residual, weight = self.gate.observe(
            primary, jacket, self.flow_read, self.inlet if k else None)
        # A primary reading awaiting confirmation is usable by the gate, but it
        # must not teach the heat observer an apparent physical disturbance.
        trusted = weight == 1. and self.gate.enter_count == 0
        source_label = "夹套独立估计" if weight == 0. else ("混合接回" if weight < 1. else "主釜温测量")
        fields = dict(T_raw=float(primary), T_fb=float(feedback), T_witness=float(witness),
                      T_residual=float(residual), primary_weight=float(weight), source=source_label)
        return np.array([concentration, feedback, jacket]), TemperaturePacket("current", k, feedback, jacket, trusted), fields

    def _heat(self, received, local):
        # Source numbers are comparable only inside the same acquisition run.
        fresh = received.run == local.run and received.sample == self.seq
        quality = ("历史记录" if not fresh else
                   "可信实测" if received.measured else "待确认或估计")
        use_copy = received.measured and (fresh or self.observer.policy == "raw")
        observation = ((received.sample, received.vessel, received.jacket) if use_copy
                       else (None, None, None))
        _, _, action, _ = self.observer.update_with_local(
            self.seq, observation, self.flow_read, local.vessel if local.measured else None, self.inlet)
        label = "按收到的测温更新" if use_copy and not fresh else OBSERVER_LABELS[action]
        return dict(observer=label, copy_quality=quality, source_seq=received.sample,
                    source_run=received.run, T_copy=float(received.vessel), Tc_copy=float(received.jacket),
                    heat_est=float(self.observer.heat), heat_weight=float(self.observer.weight),
                    heat_used=float(self.observer.weight*self.observer.heat))

    def _inlet(self, feedback):
        outside = np.any(np.abs(feedback-cstr.NOMINAL) > HEALING.widths)
        due = self.last_healing is None or (self.seq-self.last_healing)*cstr.SAMPLE_MIN >= HEALING.scsc_interval
        if not self.seq or not outside or not due:
            return self.inlet, "入口保持"
        request = HEALING.scsc_gain * healing.scsc_request(feedback, cstr.NOMINAL, self.inlet, self.mapping)
        limited = np.clip(request, -healing.LIMIT, healing.LIMIT)
        self.last_healing = self.seq
        return np.clip(self.inlet+limited, healing.LOWER, healing.UPPER), "SCSC 更新入口设定"

    def _delivery_bias(self):
        return self.flow_read-self.last_command

    def _decide(self, feedback, inlet, heat_used, *, calibration=False):
        # The previous measured valve error describes delivery, not vessel heat.
        # The optimizer chooses the valve command using both estimates with their own units.
        bias = self._delivery_bias()
        delta = _sensitivity()*heat_used if heat_used else None
        error = feedback[1]-SETTINGS.reference
        budget = 60*cstr.SAMPLE_MIN/SETTINGS.speed-DISPATCH_RESERVE_S
        deadline = None if calibration else time.perf_counter()+budget
        try:
            sequence, _ = mpc.solve(self.model, feedback, self.flow_read, SETTINGS.reference,
                                    SETTINGS, self.warm, inlet, deadline=deadline,
                                    first_step_offset=delta, delivery_bias=bias)
            command = float(sequence[0])
            if self.fallback and abs(command-self.flow_read) > TRANSFER_STEP:
                raise RuntimeError("MPC 首项超过接回步长")
            self.warm, self.fallback = sequence, False
            self.integral = self.flow_read - PI_KP*error
            controller = "DNN-MPC"
        except (TimeoutError, RuntimeError) as exc:
            if calibration:
                raise
            command, self.integral = backup_flow(self.integral, error, self.flow_read, SETTINGS)
            self.warm, self.fallback = None, True
            controller = f"备用 PI（{exc}）"
        expected = cstr.apply_flow(command+bias)
        with torch.no_grad():
            features = torch.from_numpy(np.r_[feedback, expected, inlet])
            predicted = self.model(features).numpy()
        if delta is not None:
            predicted = predicted+delta
        return command, controller, float(bias), float(predicted[1])

    def _interval(self, events, *, calibration_inlet=None, hold_inlet=False):
        k = self.seq
        cases = BOOK["cases"]
        measurement = cases["readout"]["readout_K"] if "measurement" in events else 0.
        delivery = cases["delivery"]["delivery_L_min"] if "delivery" in events else 0.
        load = replay.CASES["constant"].heat if "heat" in events else 0.
        start_c, start_t, start_jacket = self.state
        feedback, local, fields = self._feedback(start_t+measurement, start_jacket, start_c)
        if "replay" in events:
            record = RECORDS[self.ages["replay"] % len(RECORDS)]
            received = TemperaturePacket("archive", *record, measured=True)
        else:
            received = local
        fields.update(self._heat(received, local))
        if calibration_inlet is not None:
            inlet, healing_state = calibration_inlet, "正常标定"
        elif hold_inlet:
            inlet, healing_state = self.inlet, "保持分叉时的入口设定"
        else:
            inlet, healing_state = self._inlet(feedback)
        command, controller, bias, predicted = self._decide(
            feedback, inlet, fields["heat_used"], calibration=calibration_inlet is not None)
        actual = cstr.apply_flow(command+delivery)
        previous = self.flow_read
        activity = _degradation("catalyst", self.ages["catalyst"]) if "catalyst" in events else 1.
        exchange = _degradation("htc", self.ages["exchanger"]) if "exchanger" in events else 1.
        state = plant_interval(self.state, actual, inlet, exchange, load, cstr.INTEGRATION_MIN, activity)
        if not np.isfinite(state).all() or np.min(state) <= 0:
            raise FloatingPointError("综合闭环反应器积分越出有效物理域")
        self.seq += 1
        self.state, self.inlet = state, inlet
        self.last_command, self.flow_read = command, actual
        if not self.fallback:
            self.integral = actual-PI_KP*(feedback[1]-SETTINGS.reference)
        self.ages = {name: age+1 if name in events else 0 for name, age in self.ages.items()}
        return dict(seq=self.seq, t=self.seq*cstr.SAMPLE_MIN, decision_seq=k, decision_t=k*cstr.SAMPLE_MIN,
                    C=float(state[0]), T=float(state[1]), Tc=float(state[2]), T_ref=SETTINGS.reference,
                    C_start=float(start_c), T_start=float(start_t), Tc_start=float(start_jacket),
                    Ci=float(inlet[0]), Ti=float(inlet[1]), Tci=float(inlet[2]),
                    q_cmd=command, q_actual=actual, q_previous=previous, delivery_est=bias,
                    heat_actual=load, activity=activity, exchange=exchange, T_prediction=predicted,
                    healing=healing_state, controller=controller, events=sorted(events),
                    command_count=1, plant_steps=1, model_version=self.model.version, **fields)

    def step(self, events):
        events = frozenset(events)
        if events - EVENTS:
            raise ValueError("未知的综合工况")
        if self.failed:
            raise RuntimeError("该仿真分支已停止，请复位重新开始")
        try:
            return self._interval(events)
        except Exception:
            # The previous published row remains authoritative. Partially updated
            # observer or optimizer state can never produce the next interval.
            self.failed = True
            raise


class _SignalReference(IntegratedLoop):
    """A local counterfactual using the same MPC, inlet policy and plant equations."""

    def __init__(self, running, conditions):
        self.__dict__.update(deepcopy(vars(running), {id(running.model): running.model}))
        self.conditions = conditions
        if "measurement" in conditions:
            # Keep the independent witness for diagnostics but select the raw
            # primary thermometer from the first reference decision onwards.
            self.gate.mode, self.gate.weight, self.gate.enter_count = "raw", 1., 0

    def _feedback(self, primary, jacket, concentration):
        feedback, local, fields = super()._feedback(primary, jacket, concentration)
        if "measurement" in self.conditions:
            fields["source"] = "主釜温直通"
        return feedback, local, fields

    def _heat(self, received, local):
        stale = received.run != local.run or received.sample != self.seq
        if "replay" not in self.conditions or not received.measured or not stale:
            return super()._heat(received, local)
        # Use the standalone observer's as-received policy only for this recorded
        # sample. Estimated or missing local measurements keep their quality checks.
        policy = self.observer.policy
        self.observer.policy = "raw"
        try:
            return super()._heat(received, local)
        finally:
            self.observer.policy = policy

    def _delivery_bias(self):
        return 0. if "delivery" in self.conditions else super()._delivery_bias()


class IntegratedDisplayLoop:
    """Keep a degradation reference and a separate reference for each signal exposure."""

    def __init__(self):
        self.full = IntegratedLoop()
        self.baseline = None
        self.start_seq = None
        self.error = None
        self.full_iae = {"C": 0., "T": 0.}
        self.baseline_iae = {"C": 0., "T": 0.}
        self.signal_reference = None
        self.exposure = frozenset()
        self.episode = 0
        self.signal_error = None

    def initial(self):
        return dict(self.full.initial(), comparison=None, comparison_error=None,
                    trust_comparison=None, trust_comparison_error=None)

    def _fork(self):
        # The DNN weights are frozen. Copy all mutable state, including the EKF
        # covariance, local heat observer, solver history and currently applied inlet.
        self.baseline = deepcopy(self.full, {id(self.full.model): self.full.model})
        self.start_seq = self.full.seq

    @staticmethod
    def _accumulate(total, row):
        total["C"] += abs(row["C"]-cstr.NOMINAL[0])*cstr.SAMPLE_MIN
        total["T"] += abs(row["T"]-row["T_ref"])*cstr.SAMPLE_MIN
        return total.copy()

    def _new_exposure(self, conditions):
        self.episode += 1
        self.signal_start = self.full.seq
        self.signal_full_iae = {"C": 0., "T": 0.}
        self.signal_reference_iae = {"C": 0., "T": 0.}
        self.signal_reference, self.signal_error = None, None
        try:
            self.signal_reference = _SignalReference(self.full, conditions)
        except Exception as exc:
            self.signal_error = f"无法建立信号对照：{exc or type(exc).__name__}"

    def _signal_comparison(self, row, events):
        if self.signal_reference is None or self.signal_error is not None:
            return None
        try:
            other = self.signal_reference.step(events)
            fields = (*BASELINE_FIELDS, "T_raw", "T_fb", "heat_used", "delivery_est", "healing")
            return dict(episode=self.episode, start_seq=self.signal_start,
                        start_t=self.signal_start*cstr.SAMPLE_MIN, C_ref=float(cstr.NOMINAL[0]),
                        conditions=sorted(self.signal_reference.conditions),
                        phase="exposure" if self.exposure else "recovery",
                        baseline={name: other[name] for name in fields},
                        full_iae=self._accumulate(self.signal_full_iae, row),
                        baseline_iae=self._accumulate(self.signal_reference_iae, other))
        except Exception as exc:
            self.signal_error = f"第 {row['seq']} 拍信号对照中断：{exc or type(exc).__name__}"
            return None

    def step(self, events):
        events = frozenset(events)
        if events - EVENTS:
            raise ValueError("未知的综合工况")
        conditions = SIGNAL_CONDITIONS & events
        if conditions and conditions != self.exposure:
            self._new_exposure(conditions)
        self.exposure = conditions
        if self.baseline is None and self.error is None and events.intersection(("catalyst", "exchanger")):
            try:
                self._fork()
            except Exception as exc:
                self.error = f"无法建立入口保持对照：{exc or type(exc).__name__}"

        row = self.full.step(events)
        comparison = None
        if self.baseline is not None and self.error is None:
            try:
                # Run after the main decision. Both branches get their own solver
                # budget and observe only their own reactor's instruments.
                baseline = self.baseline._interval(events, hold_inlet=True)
                comparison = dict(start_seq=self.start_seq, start_t=self.start_seq*cstr.SAMPLE_MIN,
                                  C_ref=float(cstr.NOMINAL[0]), baseline={name: baseline[name] for name in BASELINE_FIELDS},
                                  full_iae=self._accumulate(self.full_iae, row),
                                  baseline_iae=self._accumulate(self.baseline_iae, baseline))
            except Exception as exc:
                self.error = f"第 {row['seq']} 拍入口保持对照中断：{exc or type(exc).__name__}"
        trust = self._signal_comparison(row, events)
        return dict(row, comparison=comparison, comparison_error=self.error,
                    trust_comparison=trust, trust_comparison_error=self.signal_error)


def calibrate_scsc():
    """Collect normal input/feedback pairs through the same frozen lower controller."""
    loop = IntegratedLoop.__new__(IntegratedLoop)
    loop._reset()
    seed, holds, steps = 42, 24, 20
    changes = np.random.default_rng(seed).uniform(-.005, .005, (holds, 3))
    inputs, outputs = [], []
    for target in cstr.INLET*(1.+changes):
        for index in range(steps):
            row = loop._interval(frozenset(), calibration_inlet=target)
            if index >= steps//2:
                inputs.append(target.copy())
                outputs.append([row["C_start"], row["T_fb"], row["Tc_start"]])
    corr = np.corrcoef(np.column_stack((inputs, outputs)), rowvar=False)[:3, 3:]
    if not np.isfinite(corr).all():
        raise ValueError("综合正常数据未激励全部入口和测量通道")
    return dict(model=loop.model.version, horizon=SETTINGS.horizon, seed=seed, holds=holds,
                steps_per_hold=steps, samples=len(inputs), feedback="M3 validated / M4 compensation / DNN-MPC",
                pearson_input_output=corr.tolist())
