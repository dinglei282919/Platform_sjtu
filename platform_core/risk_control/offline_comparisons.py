"""Read-only presentation of the exported FDI, replay and integrated samples."""
from . import fdi_display, replay_display
from .comparison_service import sample_bands
from .fdi import BOOK, DEMO_VIEWS, GROUPS
from .integrated_session import EVENTS, process_view
from .presentation import marker_tokens, tokens
from .replay import ARMS, CASES


def comparison_branches(module, point):
    if module == 'integrated':
        return [dict(id='full', label='完整系统')]
    if module == 'replay':
        labels, preferred = ARMS, 'guard'
    else:
        side = module.removeprefix('fdi_')
        labels, preferred = GROUPS[side], DEMO_VIEWS[side]['protected_group']
    return [dict(id=key, label=labels[key]) for key in dict.fromkeys((preferred, *labels))
            if key in point['groups']]


def _process(sample):
    if sample is None:
        return None
    return dict(labels=tokens(sample), flow=sample['Qc'], T=sample['T'], Tc=sample['Tc'])


def _details(pairs):
    return [dict(label=label, value='—' if value is None else str(value)) for label, value in pairs]


def _lines(spec):
    return [dict(key=s['key'], label=s['name'], color=s['color'], dashed=s.get('dashed', False)) for s in spec]


def fdi_frame(report, window, branch):
    point = window[-1]
    side = report['config']['side']
    bands = sample_bands(window)
    charts = []
    for i, chart in enumerate(DEMO_VIEWS[side]['charts']):
        signals = chart['signals']
        lines = _lines(signals)
        for line, signal in zip(lines, signals):
            line['key'] = f"{signal['group']}.{signal['key']}"
        rows = []
        for row in window:
            groups = row['groups']
            values = [groups[s['group']].get(s['key']) if groups[s['group']]['valid'] else None for s in signals]
            rows.append([row['t'], *values])
        charts.append(dict(id=f'fdi_{i}', title=chart['title'], unit=chart['unit'], lines=lines, rows=rows, bands=bands))

    # Very early exports did not save the pending-marker preview on each sample.
    # The event in progress is recorded in phase; a future preview cannot be inferred.
    sample = fdi_display.diagram_sample(report, {'preview': False, **point}, branch, live=False)
    group = point['groups'][branch]
    case = BOOK['cases'].get(point.get('scenario'), {})
    values = [('样本阶段', fdi_display.PHASES.get(point['phase'], point['phase'])),
              ('场景', case.get('label', point.get('scenario'))), ('样本段', point.get('segment')),
              ('反馈来源', group.get('source'))]
    if not group['valid']:
        values.append(('分支状态', '已停止，本拍没有有效采样'))
    values.extend((label, fdi_display.number(group[key], 4)) for key, label in fdi_display.READINGS.items()
                  if key in group)
    # Metrics in the export describe a particular scoring cutoff, sometimes well
    # after the inspected sample. Never present those future scores at an earlier point.
    for summary in (report, *report.get('segments', ())):
        if summary.get('segment') == point.get('segment') and summary.get('score_seq') is not None and summary['score_seq'] <= point['seq']:
            scores = summary.get('metrics', {}).get(branch, {})
            names = {k: v for k, v in fdi_display.METRICS.items() if isinstance(v, str)}
            names.update(fdi_display.METRICS[side])
            values.extend((name, fdi_display.number(scores[k])) for k, name in names.items() if k in scores)
            break
    loop = None
    if sample is not None:
        svg = fdi_display.loop_template()
        values_for_svg = {**fdi_display.loop_tokens(branch), **marker_tokens(sample['signal_marker'])}
        for key, value in values_for_svg.items():
            svg = svg.replace('@@' + key + '@@', value)
        loop = dict(label='所选分支的闭环信号图', svg=svg)
    return dict(process=_process(sample), loop=loop, charts=charts, details=_details(values), events=[])


def replay_frame(report, window, branch):
    point = window[-1]
    view = replay_display.display(point, branch, point.get('pending') == 'begin')
    data = [replay_display.trend(row, branch) for row in window]
    specs = [*replay_display.OBSERVATIONS.values(), *replay_display.CHARTS[1:], replay_display.HEAT_CHART]
    charts = []
    bands = sample_bands(window)
    for chart_id, spec in zip(('jacket', 'vessel', 'command', 'temperature', 'heat'), specs):
        signals = [s for s in spec['lines'] if 'arm' not in s or s['arm'] in point['groups']]
        rows = [[row['t'], *(row.get(s['key']) for s in signals)] for row in data]
        charts.append(dict(id=chart_id, title=spec['title'], unit=spec['unit'], lines=_lines(signals), rows=rows, bands=bands))
    fields = {'received': '接收时刻', 'source': '副本源时刻', 'link': '观测支路', 'local': '本地釜温 T_m(k)',
              'observed': '收到的釜温 T_m(j)', 'jacket': '本地夹套出口 T_c,m(k)', 'jacket_observed': '收到的夹套出口 T_c,m(j)',
              'action': '观测器动作', 'base': 'PI 基础流量', 'comp': '补偿流量', 'request': '流量请求',
              'final': '下发冷却阀指令', 'weight': '补偿权重'}
    if branch in ('candidate', 'continuous'):
        fields.update(local_prediction='本地预测釜温', local_residual='本地温度残差', local_mode='本地更新状态')
    details = [('场景', CASES[point['scenario']].label), ('样本阶段', fdi_display.PHASES.get(point['phase'], point['phase']))]
    details.extend((label, view[key]) for key, label in fields.items())
    return dict(process=_process(replay_display.diagram_sample(point, branch, view)), charts=charts,
                loop=dict(svg=view['svg'], label='测温副本至热负荷观测器的闭环信号图'),
                details=_details(details), events=[])


# Interval-end reactor readings and decision-boundary readings have different timestamps.
INTEGRATED_CHARTS = (
    ('temperature', '釜温 T 与设定值 T_ref', 'K', 't', (('T', '实际釜温 T'), ('T_ref', '设定值 T_ref'))),
    ('flow', '阀后实际冷却流量 Q_c', 'L/min', 'decision_t', (('q_actual', '阀后实际流量 Q_c'),)),
    ('healing_temperature', '釜温 T 自愈对照', 'K', 't', (('T', '自愈开启 · T'), ('baseline_T', '关闭自愈 · T'), ('T_ref', '设定值 T_ref'))),
    ('healing_concentration', '釜内浓度 C 自愈对照', 'mol/L', 't', (('C', '自愈开启 · C'), ('baseline_C', '关闭自愈 · C'), ('C_ref', '参考浓度 C_ref'))),
    ('feedback', '采样时实际釜温、主测温与采纳反馈', 'K', 'decision_t', (('T_start', '实际釜温 T'), ('T_raw', '主测温 T_m'), ('T_fb', '采纳反馈 T_fb'))),
    ('command', '区间阀指令与阀后实际流量', 'L/min', 'decision_t', (('q_actual', '阀后实际流量 Q_c'), ('q_cmd', '阀指令 Q_c,cmd'))),
    ('concentration', '釜内反应物浓度 C', 'mol/L', 't', (('C', '釜内浓度 C'),)),
)


def _trust_points(rows, window, clock, quantity):
    """Break only the reference path on episode changes, including adjacent episodes."""
    result = []
    previous = None
    for data, sample in zip(rows, (r for r in window if r.get(clock) is not None)):
        pair = sample.get('trust_comparison')
        episode = (pair['episode'], pair['start_seq']) if pair else None
        if pair and previous != episode:
            if clock == 't' and sample.get('decision_seq') == pair['start_seq']:
                time = sample['decision_t']
                # Use the last main state on both sides of a reference break.
                anchor = [time, sample['T_start'], sample['T_ref']]
                if result and result[-1][0] == time:
                    anchor = result[-1][:-1]
                result.extend(([*anchor, None], [*anchor, sample['T_start']]))
            elif previous is not None:
                result.append([*data, None])
        result.append([*data, pair['baseline'].get(quantity) if pair else None])
        previous = episode
    return result


def integrated_frame(window):
    point = window[-1]
    healing = point.get('comparison')
    trust = point.get('trust_comparison')
    first_pair = next((r['comparison'] for r in window if r.get('comparison')), {})
    bands, enriched = [], []
    for row in window:
        start = row.get('decision_t')
        if start is not None and row['events']:
            if bands and abs(bands[-1][1] - start) < 1e-8:
                bands[-1][1] = row['t']
            else:
                bands.append([start, row['t']])
        pair = row.get('comparison')
        other = pair['baseline'] if pair else row if row['seq'] == first_pair.get('start_seq') else {}
        enriched.append(dict(row, baseline_T=other.get('T'), baseline_C=other.get('C'), C_ref=healing.get('C_ref') if healing else None))
    charts = []
    for key, title, unit, clock, signals in INTEGRATED_CHARTS:
        if (key.startswith('healing_') and not healing) or (key == 'concentration' and healing):
            continue
        lines = [dict(key=k, label=name, dashed=k in ('T_ref', 'C_ref')) for k, name in signals]
        rows = [[r[clock], *(r.get(k) for k, _ in signals)] for r in enriched if r.get(clock) is not None]
        if trust and key in ('temperature', 'flow'):
            symbol = 'T' if key == 'temperature' else 'Q_c'
            lines[0]['label'] = '补偿开启 · ' + symbol
            lines.append(dict(key='trust_baseline', label='关闭对应补偿 · ' + symbol, dashed=True, color='#c6a6ff'))
            rows = _trust_points(rows, window, clock, signals[0][0])
        charts.append(dict(id=key, title=title, unit=unit, lines=lines, rows=rows, bands=bands))

    event_names = [EVENTS.get(key, key) for key in point['events']]
    pairs = [('本拍事件', '、'.join(event_names) or '无'), ('控制器', point.get('controller')),
             ('反馈来源', point.get('source')), ('观测器', point.get('observer')), ('入口修正', point.get('healing'))]
    if point.get('decision_t') is not None:
        for key, label, unit in (
                ('decision_t', '决策时刻', 'min'), ('T_start', '采样时实际釜温 T(k)', 'K'),
                ('T_raw', '主釜温读数 T_m(k)', 'K'), ('T_fb', '采纳反馈 T_fb(k)', 'K'),
                ('delivery_est', '执行偏差估计', 'L/min'), ('Ci', '进料浓度 C_i', 'mol/L'),
                ('Ti', '进料温度 T_i', 'K'), ('Tci', '冷却液入口温度 T_ci', 'K'),
                ('heat_est', '热负荷估计 ŵ', 'K/min'), ('heat_used', '有效热负荷估计', 'K/min'),
                ('q_cmd', '下发指令 Q_c,cmd', 'L/min'), ('q_actual', '阀后实际流量 Q_c', 'L/min')):
            value = point.get(key)
            pairs.append((label, None if value is None else f'{value:.8g} {unit}'))
        source = point.get('source_seq')
        pairs.append(('温度副本', None if source is None else f"{'历史' if point.get('source_run') == 'archive' else '本轮'} #{source}"))
    if trust:
        conditions = '、'.join(EVENTS.get(k, k) for k in trust['conditions'])
        phase = '正在施加' if trust['phase'] == 'exposure' else '已撤除，观察恢复'
        pairs.append(('可信处理对照', f"第 {trust['episode']} 段 · {conditions} · {phase} · {trust['start_t']:.1f} min 起"))
    for pair, title, quantities in ((healing, '自愈', (('T', 'K'), ('C', 'mol/L'))),
                                    (trust, '对应补偿', (('T', 'K'), ('q_actual', 'L/min'), ('q_cmd', 'L/min')))):
        if pair:
            for field, unit in quantities:
                if pair['baseline'].get(field) is not None:
                    pairs.append((f'关闭{title} · {field}', f"{pair['baseline'][field]:.8g} {unit}"))
            for setting, group in (('开启', 'full_iae'), ('关闭', 'baseline_iae')):
                for field, unit in (('T', 'K·min'), ('C', 'mol·min/L')):
                    value = pair.get(group, {}).get(field)
                    if value is not None:
                        pairs.append((f'{title}{setting} · {field} 绝对误差积分', f'{value:.8g} {unit}'))
    for key, label in (('comparison_error', '自愈对照不可用'), ('trust_comparison_error', '可信处理对照不可用')):
        if point.get(key):
            pairs.append((label, point[key]))
    process = process_view(point)
    process.update(T=point['T'], Tc=point['Tc'])
    return dict(process=process, charts=charts, details=_details(pairs), events=event_names)
