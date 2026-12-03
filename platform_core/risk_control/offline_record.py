"""Read an exported CSTR journal without creating a model, controller or live session."""
from bisect import bisect_left, bisect_right
import json
import math

TITLES = {'dnn': 'DNN-MPC 闭环控制', 'healing': '异常工况自愈控制', 'fdi_measurement': '测量端 FDI',
          'fdi_execution': '执行端 FDI', 'replay': '观测支路重放', 'integrated': '综合展示'}
STATE = ('C', 'T', 'Tc', 'T_ref', 'Ci', 'Ti', 'Tci')
JOURNAL_EVENTS = {'created': '创建运行', 'maps_ready': '补偿映射就绪', 'command_received': '收到指令',
                  'command_applied': '操作已受理', 'command_rejected': '操作未受理', 'pi_takeover': 'PI 接管',
                  'mpc_recovered': 'MPC 恢复', 'reference_applied': '设定值生效', 'activated': '模型已启用',
                  'rollback': '模型已回退', 'disturbance_completed': '扰动试验完成', 'reset': '复位'}


COMMAND_LABELS = {
    'events': '施加所选事件', 'scenario': '施加场景', 'step': '单步推进', 'pause': '暂停仿真',
    'resume': '继续仿真', 'reset': '重新开始', 'end': '结束仿真', 'begin': '注入重放', 'finish': '提前结束', 'cancel': '取消排队',
}
AUDIT_LABELS = {
    'created': '创建本轮', 'command_applied': '操作已受理', 'command_rejected': '操作未受理',
    'effective': '已记录生效样本', 'failed': '仿真中断', 'lease_paused': '连接超时暂停',
    'lease_resumed': '重新连接后继续', 'lease_expired': '连接超时，本轮结束',
}


def _audit_label(event, sampled):
    position = f"#{event['seq']}" if sampled and event.get('last_published_seq') != -1 else '首个样本前'
    fields = [position, AUDIT_LABELS.get(event['event'], event['event'])]
    command = event.get('command')
    if isinstance(command, str) and command:
        fields.append(COMMAND_LABELS.get(command, command))
    settings = event.get('settings')
    active = settings.get('active') if command == 'events' and isinstance(settings, dict) else event.get('active')
    # A rejected request may legitimately retain an invalid payload alongside its reason.
    if _strings(active):
        from .integrated_session import EVENTS
        fields.append('、'.join(EVENTS.get(k, k) for k in active) or '撤除全部事件')
    if event.get('decision_seq') is not None and event['event'] == 'command_applied':
        fields.append(f"目标决策区间 #{event['decision_seq']}")
    if event['event'] == 'effective' and type(event.get('first_sample_seq')) is int:
        fields.append(f"首个生效样本 #{event['first_sample_seq']}")
    if event.get('reason'):
        fields.append(str(event['reason']))
    if event.get('wall_time_utc'):
        fields.append(str(event['wall_time_utc']))
    return ' · '.join(fields)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _numbers(row, required, optional=()):
    for key in required:
        _require(_number(row.get(key)), f'通道 {key} 缺少有效数值')
    for key in optional:
        _require(row.get(key) is None or _number(row[key]), f'通道 {key} 数值无效')


def _vector(obj, key, size):
    values = obj.get(key)
    _require(isinstance(values, (tuple, list)) and len(values) == size and all(_number(v) for v in values),
             f'字段 {key} 应包含 {size} 个有效数值')


def _strings(values):
    return isinstance(values, list) and all(isinstance(v, str) for v in values)


def _module(config, point):
    groups = point.get('groups')
    if isinstance(groups, dict):
        if config.get('side') in ('measurement', 'execution'):
            return 'fdi_' + config['side']
        if 'scsc' in groups and 'ccsc' in groups:
            return 'healing'
        if 'guard' in groups and 'pi' in groups and 'raw' in groups and 'fresh' in groups:
            return 'replay'
    elif {'q_cmd', 'q_actual', 'events'} <= point.keys():
        return 'integrated'
    elif 'horizon' in config and {'Qc', 'Qc_cmd', 'T_ref'} <= point.keys():
        return 'dnn'
    raise ValueError('无法识别 CSTR 运行记录类型，请打开从对应仿真页导出的 JSON')


def _healing_config(report, config):
    _require(isinstance(config.get('scenario'), str), '缺少自愈场景名称')
    if report.get('fault_min') is not None:
        _require(_number(report['fault_min']) and report['fault_min'] >= 0, '自愈退化起点无效')
    _vector(config, 'widths', 3)
    for obj, name in ((config, 'references'), (report, 'trigger_reference'), (report, 'output_reference')):
        if name in obj:
            _vector(obj, name, 3)
    if 'pi' in report and 'flow_limits' in report['pi']:
        _vector(report['pi'], 'flow_limits', 2)


def _group_sample(module, row, branch_ids):
    groups = row.get('groups')
    _require(isinstance(groups, dict) and groups.keys() == branch_ids, '采样的对照分支与本轮不一致')
    if module != 'healing':
        from .fdi_display import PHASES
        _require(row.get('phase') in PHASES, '缺少有效的试验阶段')
    if module == 'replay':
        from .replay import CASES
        from .replay_display import ACTIONS
        _require(row.get('scenario') in CASES, '未知观测工况')
    if module.startswith('fdi_'):
        from .fdi_display import READINGS
        _require(row.get('link') in (None, 'measurement', 'execution'), '未知作用支路')
    for group in groups.values():
        _require(isinstance(group, dict), '对照分支的读数格式无效')
        if module == 'healing':
            _numbers(group, (*STATE, 'Qc'), ('a', 'b'))
            _require(_strings(group.get('outside', [])), '越限通道格式无效')
        elif module == 'replay':
            _require(type(group.get('valid')) is bool and group.get('status') in ACTIONS, '观测分支状态无效')
            if group['valid']:
                _numbers(group, ('T_true_K', 'Tc_actual_K', 'command_L_min'),
                         ('C_true_mol_L', 'source_k', 'T_local_K', 'Tc_local_K', 'T_to_observer_K', 'Tc_to_observer_K',
                          'PI_L_min', 'comp_L_min', 'heat_true_K_min', 'heat_est_K_min', 'request_L_min', 'weight',
                          'local_prediction_K', 'local_residual_K'))
                _require(group.get('local_streak') is None or type(group['local_streak']) is int, '观测计数无效')
        else:
            _require(type(group.get('valid')) is bool, '测量或执行分支的有效性标记缺失')
            if group['valid'] or 'T' in group:
                _numbers(group, STATE, ('Qc', 'previous_Qc', *READINGS))
                _require(group.get('Qc') is not None or group.get('previous_Qc') is not None, '缺少冷却流量')
    if module == 'healing':
        for event in row.get('compensation', []):
            _numbers(event, ('at', 'first_sample_min'))
            _require(event.get('group') in groups and _strings(event.get('channels')), '自愈触发通道无效')
            for key in ('error', 'requested', 'applied'):
                _vector(event, key, 3)
            for key in ('step_limited', 'inlet_limited'):
                _require(isinstance(event.get(key), list) and len(event[key]) == 3, '自愈限幅标记无效')


def _integrated_sample(row):
    _numbers(row, (*STATE, 'q_cmd', 'q_actual'), ('decision_t', 'T_start', 'T_raw', 'T_fb', 'q_previous',
             'delivery_est', 'heat_est', 'heat_used'))
    _require('q_previous' in row or row['seq'] == 0, '缺少上一拍实际流量')
    _require(_strings(row.get('events')), '本拍场景事件无效')
    for key in ('comparison', 'trust_comparison'):
        pair = row.get(key)
        if pair is None:
            continue
        _require(isinstance(pair, dict) and isinstance(pair.get('baseline'), dict), '对照组读数无效')
        _numbers(pair, ('start_seq', 'start_t'), ('C_ref',))
        _numbers(pair['baseline'], ('T', 'C') if key == 'comparison' else ('T', 'q_actual'), ('q_cmd',))
        for metric in ('full_iae', 'baseline_iae'):
            if metric in pair:
                _numbers(pair[metric], (), ('T', 'C'))
        if key == 'trust_comparison':
            _require(type(pair.get('episode')) is int and _strings(pair.get('conditions'))
                     and pair.get('phase') in ('exposure', 'recovery'), '可信处理对照段标记无效')


class OfflineRecord:
    """Index immutable sample positions once. Frame navigation reads only this file's data."""

    @classmethod
    def load(cls, report, expected_module=None):
        if isinstance(report, (str, bytes, bytearray)):
            try:
                report = json.loads(report, parse_constant=lambda x: _require(False, f'不支持非有限数值 {x}'))
            except (ValueError, UnicodeError, RecursionError) as exc:
                raise ValueError('无法读取 JSON 运行记录') from exc
        try:
            return cls(report, expected_module)
        except (TypeError, KeyError, AttributeError, IndexError, OverflowError, RecursionError) as exc:
            raise ValueError('运行记录字段缺失或格式无效') from exc

    def __init__(self, report, expected_module):
        _require(isinstance(report, dict) and isinstance(report.get('config'), dict), '文件缺少运行配置')
        _require(isinstance(report.get('run'), str) and report['run'].strip(), '文件缺少运行编号')
        _require(isinstance(report.get('records'), list), '文件缺少采样记录')
        self.run, self._report = report['run'], report
        self._samples, journal = [], []
        for item in report['records']:
            _require(isinstance(item, dict) and type(item.get('seq')) is int and item['seq'] >= 0, '记录采样编号无效')
            _require(item.get('run', self.run) == self.run, '文件含有不同运行的样本')
            if item.get('kind') == 'sample':
                self._samples.append(item)
            elif item.get('kind') == 'event':
                _require(isinstance(item.get('event'), str), '事件记录缺少名称')
                journal.append((item['seq'], item))
            else:
                raise ValueError('记录必须是采样或事件')
        audit = report.get('audit_events', [])
        _require(isinstance(audit, list), '运行操作记录格式无效')
        for event in audit:
            _require(isinstance(event, dict) and isinstance(event.get('event'), str)
                     and type(event.get('seq')) is int, '运行操作记录缺少名称或位置')
        # A write fault can leave a completed prefix and a terminal reason outside its journal.
        reason = report.get('error')
        if isinstance(reason, str) and reason and not any(e.get('reason') == reason for e in audit):
            last = self._samples[-1]['seq'] if self._samples else -1
            audit = [*audit, dict(event='failed', seq=max(0, last), last_published_seq=last, reason=reason)]
        self._audit = sorted(audit, key=lambda e: e['seq'])
        self._audit_seq = [event['seq'] for event in self._audit]
        if not self._samples:
            self.module = report.get('module')
            _require(self.module in ('replay', 'integrated') and report.get('seq') == -1
                     and any(event['event'] in ('created', 'failed') for event in audit), '文件中没有可回看的采样点')
            _require(expected_module in (None, self.module), '请选择本页对应的实验记录')
            self.first = self.last = -1
            self.count, self.sample_min = 0, report['sample_min']
            _require(_number(self.sample_min) and self.sample_min > 0, '采样时间间隔无效')
            self.default_branch = 'run'
            self.branches = [dict(id='run', label='本轮')]
            return
        initial = self._samples[0]
        self.first, self.last, self.count = initial['seq'], self._samples[-1]['seq'], len(self._samples)
        config = report['config']
        self.module = _module(config, initial)
        _require(report.get('module', self.module) == self.module, '记录模块标记与采样结构不符')
        _require(expected_module is None or expected_module == self.module, f'请选择本页对应记录；该文件属于{TITLES[self.module]}')
        _require('seq' not in report or type(report['seq']) is int and report['seq'] == self.last, '文件末拍与导出记录不符')
        from .cstr import SAMPLE_MIN
        self.sample_min = report.get('sample_min', SAMPLE_MIN)
        _require(_number(self.sample_min) and self.sample_min > 0, '采样时间间隔无效')
        groups = set(initial.get('groups', {}))
        if self.module == 'healing':
            from .healing import GROUPS as HEALING_GROUPS
            _require(groups == HEALING_GROUPS.keys(), '自愈记录缺少对照组')
            _healing_config(report, config)
        elif self.module.startswith('fdi_'):
            from .fdi import GROUPS as FDI_GROUPS
            _require(groups == FDI_GROUPS[config['side']].keys(), 'FDI 记录分支与端别不符')
        elif self.module == 'replay':
            from .replay import ARMS
            _require(groups <= ARMS.keys(), '记录含有未知观测分支')
        previous_t = None
        for offset, row in enumerate(self._samples):
            _require(row['seq'] == self.first + offset, '采样编号重复、缺失或乱序')
            _numbers(row, ('t',))
            _require(row['t'] >= 0 and (previous_t is None or row['t'] > previous_t), '采样时间未严格递增')
            previous_t = row['t']
            if groups:
                _group_sample(self.module, row, groups)
            elif self.module == 'integrated':
                _integrated_sample(row)
            else:
                _numbers(row, (*STATE, 'Qc', 'Qc_cmd'), ('T_hold', 'Qc_hold'))
        journal.sort(key=lambda entry: entry[0])
        self._event_seq = [seq for seq, _ in journal]
        self._events = [event for _, event in journal]
        self._healing_effect = None
        if self.module in ('dnn', 'healing'):
            from .offline_control import RecordedHealingEffect, control_branches
            self.branches = control_branches(self.module, report, initial)
            if self.module == 'healing':
                from .healing import EFFECT_OUTPUT
                if config['scenario'] in EFFECT_OUTPUT:
                    self._healing_effect = RecordedHealingEffect(report, self._samples)
        else:
            from .offline_comparisons import comparison_branches
            self.branches = comparison_branches(self.module, initial)
        self.default_branch = self.branches[0]['id']

    def metadata(self):
        return dict(module=self.module, title=TITLES[self.module], run=self.run, first=self.first, last=self.last,
                    count=self.count, sample_min=self.sample_min, branches=self.branches, default_branch=self.default_branch)

    def frame(self, at=None, branch=None, span=120):
        at = self.last if at is None else at
        branch = self.default_branch if branch is None else branch
        _require(type(at) is int and self.first <= at <= self.last, '所选采样编号超出文件范围')
        _require(branch in [item['id'] for item in self.branches], '请选择记录中已有的分支')
        _require(type(span) is int and 1 <= span <= 1200, '趋势窗口须为 1–1200 拍')
        if not self.count:
            status = self._report.get('status')
            labels = {'running': '运行中', 'paused': '已暂停', 'ready': '准备就绪', 'ended': '已结束',
                      'archived': '已归档', 'closed': '已关闭'}
            details = [dict(label='记录状态', value=labels.get(status, status))] if isinstance(status, str) else []
            return dict(seq=-1, t=0., branch=branch, charts=[], process=None, details=details,
                        events=[_audit_label(event, False) for event in self._audit])
        index = at - self.first
        window = self._samples[max(0, index - span + 1):index + 1]
        try:
            if self.module in ('dnn', 'healing'):
                from .offline_control import control_frame
                data = control_frame(self.module, self._report, self._samples, index, branch, span, self._healing_effect)
            elif self.module == 'integrated':
                from .offline_comparisons import integrated_frame
                data = integrated_frame(window)
            elif self.module == 'replay':
                from .offline_comparisons import replay_frame
                data = replay_frame(self._report, window, branch)
            else:
                from .offline_comparisons import fdi_frame
                data = fdi_frame(self._report, window, branch)
        except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
            raise ValueError(f'采样 #{at} 的展示字段无效') from exc
        end = bisect_right(self._event_seq, at)
        for event in self._events[max(0, end - 12):end]:
            from .fdi_display import EVENTS as FDI_EVENTS
            name = JOURNAL_EVENTS.get(event['event'], FDI_EVENTS.get(event['event'], event['event']))
            parts = [f"#{event['seq']}", name]
            command = event.get('command')
            if isinstance(command, str):
                parts.append(COMMAND_LABELS.get(command, command))
            reason = event.get('reason') or event.get('error')
            if isinstance(reason, str) and reason:
                parts.append(reason)
            data['events'].append(' · '.join(parts))
        stop = bisect_right(self._audit_seq, at)
        # Include all commands at this sample even when many were issued while paused.
        start = min(bisect_left(self._audit_seq, at), max(0, stop - 12))
        data['events'].extend(_audit_label(event, True) for event in self._audit[start:stop])
        return dict(seq=at, t=window[-1]['t'], branch=branch, **data)
