import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { api, ApiError } from '../api'
import { Page, SimulationBar } from '../PlatformUI'
import {
  bufferedPanDomain, chartHelp, comparisonDomain, InteractiveComparisonTrend, pannedPosition,
  type ComparisonLine, type SamplePosition, type TrendNavigation,
} from './ComparisonTrend'
import { CstrProcessDiagram } from './CstrProcessDiagram'
import { emptyHandle, integratedOwner } from './cstrOwner'
import { ExperimentRecordReader } from './ExperimentRecordReader'
import { RunActions, SimulationLayout } from './SimulationLayout'
import { variableLabel } from './variableLabel'

type Labels = Record<string, string>
type Options = {
  scenarios: Labels
  events: Labels
  combinations: string[][]
  sample_min?: number
  reset_preserves_playback?: boolean
  healing_comparison?: boolean
  trust_comparison?: boolean
}
type HealingComparison = {
  start_seq: number; start_t: number; C_ref: number
  baseline: { C: number; T: number }
  full_iae: { C: number; T: number }; baseline_iae: { C: number; T: number }
}
type TrustComparison = {
  episode: number; start_seq: number; start_t: number
  conditions: string[]; phase: 'exposure' | 'recovery'
  baseline: {T: number; q_cmd: number; q_actual: number}
  full_iae?: {T: number}; baseline_iae?: {T: number}
}
type Sample = {
  seq: number; t: number; decision_t: number | null; events: string[]
  C: number; T: number; Tc: number; T_ref: number; T_start: number; T_raw: number; T_fb: number
  Ci: number; Ti: number; Tci: number; heat_est: number; heat_used: number
  delivery_est: number; q_cmd: number; q_actual: number
  source_seq: number | null; source_run: string | null
  source: string; observer: string; healing: string; controller: string
  comparison?: HealingComparison | null; comparison_error?: string | null
  trust_comparison?: TrustComparison | null; trust_comparison_error?: string | null
}
type Frame = {
  run: string; last: number; scenario: string; point: Sample | null; samples: Sample[]
  live_run: string; live_seq: number; live_scenario: string; status: string; error: string
  active: string[]; upcoming: string[]; allowed: string[]; manual: boolean
  process: {labels: Labels; flow: number} | null
  archives: {run: string; scenario: string; last: number}[]
}
type Command = 'pause' | 'resume' | 'step' | 'end' | 'reset' | 'events'
type View = { frame: Frame; position: SamplePosition | null }

async function downloadRun(run: string, period: number) {
  const handle = integratedOwner.stored()
  if (!handle) throw new Error('当前会话已断开，请刷新后重试。')
  const query = '?run=' + encodeURIComponent(run)
  const response = await fetch('/api' + integratedOwner.path + '/' + handle.id + '/export' + query)
  let file: Blob
  if (response.status === 404) {
    // Older local services expose the full sample rows through bounded history windows.
    const read = (suffix: string) => integratedOwner.request<Frame>(handle, query + suffix)
    let frame = await read('')
    const last = frame.last
    const config = {scenario: frame.scenario}
    const records = new Array(last + 1)
    let end = last
    while (end >= 0) {
      const first = end + 1 - frame.samples.length
      if (frame.run !== run || first < 0 || first > end ||
          frame.samples.some((row, i) => row.seq !== first + i)) {
        throw new Error('所选运行的历史采样不连续，请重新导出。')
      }
      for (const row of frame.samples) records[row.seq] = {...row, kind: 'sample'}
      end = first - 1
      if (end >= 0) frame = await read('&at=' + end)
    }
    file = new Blob([JSON.stringify({id: handle.id, run, seq: last, module: 'integrated',
      config, sample_min: period, records})], {type: 'application/json'})
  } else {
    if (!response.ok || !response.headers.get('content-type')?.includes('application/json')) {
      throw new Error('读取整轮实验记录失败（HTTP ' + response.status + '）')
    }
    file = await response.blob()
  }
  const url = URL.createObjectURL(file)
  const link = document.createElement('a')
  link.href = url
  link.download = 'cstr-integrated-' + run + '.json'
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}
const eventSections = [
  {title: '扰动', events: ['heat']},
  {title: '攻击', events: ['measurement', 'delivery', 'replay']},
  {title: '退化', events: ['catalyst', 'exchanger']},
]
function involvesDegradation(ids: string[]) { return ids.includes('catalyst') || ids.includes('exchanger') }
const trustProtections: Labels = {
  measurement: '主釜温校验', replay: '观测副本时效校验', delivery: '流量交付偏差补偿',
}
function involvesTrust(ids: string[]) { return ids.some(id => id in trustProtections) }
function describeEvents(ids: string[], labels: Labels) {
  return ids.map(id => labels[id] ?? id).join('、') || '无'
}

function formatted(value: number | null, unit: string, decimals = 2) {
  return value != null && Number.isFinite(value) ? value.toFixed(decimals) + ' ' + unit : '—'
}

function eventBands(samples: Sample[]) {
  const bands: [number, number][] = []
  for (const p of samples) {
    if (!p.events.length || p.decision_t == null || p.t <= p.decision_t) continue
    const previous = bands[bands.length - 1]
    if (previous && Math.abs(previous[1] - p.decision_t) < 1e-8) previous[1] = p.t
    else bands.push([p.decision_t, p.t])
  }
  return bands
}

const temperatureLines: ComparisonLine<Sample>[] = [
  {name: '实际釜温 T', color: '#69c7ff', read: p => p.T},
  {name: '设定值 T_ref', color: '#edc66a', dashed: true, reference: true, read: p => p.T_ref},
]
const feedbackLines: ComparisonLine<Sample>[] = [
  {name: '采样时实际釜温 T', color: '#69c7ff', read: p => p.T_start},
  {name: '主釜温读数 T_m', color: '#edb35b', dashed: true, read: p => p.T_raw},
  {name: '采纳反馈 T_fb', color: '#63d5ac', read: p => p.T_fb},
]
const actualFlowLines: ComparisonLine<Sample>[] = [
  {name: '阀后实际流量 Q_c', color: '#69c7ff', read: p => p.q_actual},
]
const flowLines: ComparisonLine<Sample>[] = [
  {name: '阀指令 Q_c,cmd', color: '#edc66a', dashed: true, read: p => p.q_cmd},
  ...actualFlowLines,
]
const concentrationLines: ComparisonLine<Sample>[] = [
  {name: '釜内浓度 C', color: '#63d5ac', read: p => p.C},
]
function pairedLines(field: 'T' | 'C', pair: HealingComparison): ComparisonLine<Sample>[] {
  return [
    {name: '自愈开启 · ' + field, color: '#69c7ff', read: p => p[field]},
    {name: '关闭自愈 · ' + field, color: '#f6a765', dashed: true,
      read: p => p.seq === pair.start_seq ? p[field] : p.comparison?.baseline[field] ?? null},
    {name: field === 'T' ? '设定值 T_ref' : '参考浓度 C_ref', color: '#aebdcc', dashed: true, reference: true,
      read: p => field === 'T' ? p.T_ref : pair.C_ref},
  ]
}
const comparisonNumber = new Intl.NumberFormat('zh-CN', {maximumSignificantDigits: 8})

type Reading = [label: string, full: number | undefined, baseline: number | undefined]
function ReadingsTable({seq, fullLabel, baselineLabel, readings}: {
  seq: number; fullLabel: string; baselineLabel: string; readings: Reading[]
}) {
  return <table className="cstr-healing-comparison"><thead><tr>
    <th scope="col">采样 #{seq}</th><th scope="col">{fullLabel}</th><th scope="col">{baselineLabel}</th>
  </tr></thead><tbody>{readings.map(([label, full, baseline]) =>
    <tr key={label}><th scope="row">{variableLabel(label)}</th>
      <td>{full == null ? '—' : comparisonNumber.format(full)}</td>
      <td>{baseline == null ? '—' : comparisonNumber.format(baseline)}</td></tr>)}</tbody></table>
}

function HealingReadings({point, comparison}: {point: Sample; comparison: HealingComparison}) {
  return <>
    <h3>退化工况下的自愈对照</h3>
    <p className="cstr-data-help">从 {comparison.start_t.toFixed(1)} min 起，对照组关闭模块②入口修正。
      浓度参考 C<sub>ref</sub> = {comparisonNumber.format(comparison.C_ref)} mol/L，误差累计至 {point.t.toFixed(1)} min。</p>
    <ReadingsTable seq={point.seq} fullLabel="当前系统（自愈开启）" baselineLabel="关闭自愈" readings={[
      ['釜温 T（K）', point.T, comparison.baseline.T],
      ['釜内浓度 C（mol/L）', point.C, comparison.baseline.C],
      ['温度绝对误差积分（K·min）', comparison.full_iae.T, comparison.baseline_iae.T],
      ['浓度绝对误差积分（mol·min/L）', comparison.full_iae.C, comparison.baseline_iae.C],
    ]}/>
  </>
}

function trustLines(field: 'T' | 'q_actual', episodes: TrustComparison[]): ComparisonLine<Sample>[] {
  const symbol = field === 'T' ? 'T' : 'Q_c'
  const lines: ComparisonLine<Sample>[] = [{name: '补偿开启 · ' + symbol, color: '#69c7ff', read: p => p[field]}]
  for (const segment of episodes) {
    lines.push({name: '关闭对应补偿 · 第 ' + segment.episode + ' 段 · ' + symbol, color: '#f6a765', dashed: true,
      read: p => {
        if (p.trust_comparison?.episode === segment.episode) return p.trust_comparison.baseline[field]
        // Temperature is a state at the fork; valve flow belongs to the interval that follows its decision.
        return field === 'T' && p.seq === segment.start_seq ? p.T : null
      }})
  }
  if (field === 'T') lines.push({name: '设定值 T_ref', color: '#aebdcc', dashed: true, reference: true, read: p => p.T_ref})
  return lines
}

function TrustReadings({point, comparison, labels}: {point: Sample; comparison: TrustComparison; labels: Labels}) {
  return <>
    <h3>攻击工况下的可信处理对照</h3>
    <p className="cstr-data-help">第 {comparison.episode} 段 · {describeEvents(comparison.conditions, labels)} · {
      comparison.phase === 'exposure' ? '正在施加' : '已撤除，观察恢复'}。从 {comparison.start_t.toFixed(1)} min 的同一状态起，
      对照组关闭{describeEvents(comparison.conditions, trustProtections)}。两组采用相同自愈策略，各自按反馈修正入口。</p>
    <ReadingsTable seq={point.seq} fullLabel="补偿开启" baselineLabel="关闭对应补偿" readings={[
      ['区间末釜温 T（K）', point.T, comparison.baseline.T],
      ['区间阀后实际冷却流量 Q_c（L/min）', point.q_actual, comparison.baseline.q_actual],
    ]}/>
  </>
}

function IntegratedTrends({samples, point, labels, comparisonNotice, trustNotice, period, navigation, scaleKey}: {
  samples: Sample[]; point: Sample | null; labels: Labels; comparisonNotice: string; trustNotice: string
  period: number; navigation: TrendNavigation; scaleKey: string
}) {
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false)
  const intervals = eventBands(samples)
  const shared = {period, intervals, ...navigation, mathLabels: true}
  const decisions = samples.flatMap(p => p.decision_t == null ? [] : [{...p, t: p.decision_t}])
  const pair = point?.comparison
  const trust = point?.trust_comparison
  const episodes = new Map<number, TrustComparison>()
  if (trust) {
    for (const row of samples) {
      if (row.trust_comparison) episodes.set(row.trust_comparison.episode, row.trust_comparison)
    }
  }
  const segments = Array.from(episodes.values())
  return <>
    {trustNotice && <p className="cstr-data-help">{trustNotice}</p>}
    <section className="cstr-healing-pair" aria-label={trust ? '攻击工况下的可信处理对照' : '釜温与实际冷却流量'}>
      <div className="cstr-output-plots">
        <InteractiveComparisonTrend key={scaleKey + '-temperature'} title={trust ? '实际釜温 T 对照' : '实际釜温 T'} unit="K"
          rows={samples} lines={trust ? trustLines('T', segments) : temperatureLines} {...shared}/>
        <InteractiveComparisonTrend key={scaleKey + '-flow'} title={trust ? '阀后实际冷却流量 Q_c 对照' : '阀后实际冷却流量 Q_c'} unit="L/min"
          rows={decisions} lines={trust ? trustLines('q_actual', segments) : actualFlowLines} {...shared}/>
      </div>
      {point && trust && <TrustReadings point={point} comparison={trust} labels={labels}/>}
    </section>
    {comparisonNotice && <p className="cstr-data-help">{comparisonNotice}</p>}
    {point && pair && <section className="cstr-healing-pair" aria-label="退化工况下的自愈对照">
      <HealingReadings point={point} comparison={pair}/>
      <div className="cstr-output-plots">
        <InteractiveComparisonTrend key={scaleKey + '-paired-temperature'} title="釜温 T 对照" unit="K"
          rows={samples} lines={pairedLines('T', pair)} {...shared}/>
        <InteractiveComparisonTrend key={scaleKey + '-paired-concentration'} title="釜内浓度 C 对照" unit="mol/L"
          rows={samples} lines={pairedLines('C', pair)} {...shared}/>
      </div>
    </section>}
    <details className="cstr-details cstr-control-diagnostics" onToggle={event => setDiagnosticsOpen(event.currentTarget.open)}>
      <summary>控制诊断</summary>
      {diagnosticsOpen && <>
        {point?.decision_t != null && <SampleReadings point={point}/>}
        {point && trust && <ReadingsTable seq={point.seq} fullLabel="补偿开启" baselineLabel="关闭对应补偿" readings={[
          ['区间阀指令 Q_c,cmd（L/min）', point.q_cmd, trust.baseline.q_cmd],
          ['本段温度绝对误差积分（K·min）', trust.full_iae?.T, trust.baseline_iae?.T],
        ]}/>}
        <p className="cstr-chart-help">阴影标出事件生效区间。{chartHelp}</p>
        <InteractiveComparisonTrend key={scaleKey + '-feedback'} title="采样时刻的釜温 T、读数 T_m 与反馈 T_fb" unit="K"
          rows={decisions} lines={feedbackLines} {...shared}/>
        <InteractiveComparisonTrend key={scaleKey + '-command'} title="区间冷却阀指令 Q_c,cmd 与阀后流量 Q_c" unit="L/min"
          rows={decisions} lines={flowLines} {...shared}/>
        {!pair && <InteractiveComparisonTrend key={scaleKey + '-concentration'} title="釜内反应物浓度 C" unit="mol/L"
          rows={samples} lines={concentrationLines} {...shared}/>}
      </>}
    </details>
  </>
}

function SampleReadings({point}: {point: Sample}) {
  return <dl className="cstr-readings cstr-integrated-readings">
    <div><dt>③ 反馈与执行校验 · {point.source}</dt><dd>决策时刻 t<sub>k</sub> {formatted(point.decision_t, 'min', 1)}<br/>
      采样时实际釜温 T(k) {formatted(point.T_start, 'K')}<br/>主釜温读数 T<sub>m</sub>(k) {formatted(point.T_raw, 'K')}<br/>
      采纳反馈 T<sub>fb</sub>(k) {formatted(point.T_fb, 'K')}<br/>
      执行偏差估计 {formatted(point.delivery_est, 'L/min')}</dd></div>
    <div><dt>② 入口修正 · {point.healing}</dt>
      <dd>进料浓度 C<sub>i</sub> {formatted(point.Ci, 'mol/L', 3)}<br/>
        进料温度 T<sub>i</sub> {formatted(point.Ti, 'K')}<br/>冷却液入口温度 T<sub>ci</sub> {formatted(point.Tci, 'K')}</dd></div>
    <div><dt>④ 热负荷观测 · {point.observer}</dt><dd>温度副本 {point.source_seq == null ? '—' :
      (point.source_run === 'archive' ? '历史' : '本轮') + ' #' + point.source_seq}<br/>热负荷估计 ŵ {formatted(point.heat_est, 'K/min', 3)}<br/>
      有效估计 {formatted(point.heat_used, 'K/min', 3)}</dd></div>
    <div><dt>① 冷却流量 · {point.controller}</dt>
      <dd>下发指令 Q<sub>c,cmd</sub> {formatted(point.q_cmd, 'L/min')}<br/>阀后实际流量 Q<sub>c</sub> {formatted(point.q_actual, 'L/min')}</dd></div>
  </dl>
}

export function IntegratedPage() {
  const [options, setOptions] = useState<Options | null>(null)
  const [view, setView] = useState<View | null>(null)
  const [position, setPosition] = useState<SamplePosition | null>(null)
  const [preview, setPreview] = useState<SamplePosition | null>(null)
  const [draft, setDraft] = useState<string[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [configError, setConfigError] = useState('')
  const [pollError, setPollError] = useState('')
  const [commandError, setCommandError] = useState('')
  const [exporting, setExporting] = useState(false)
  const [configAttempt, retryConfig] = useState(0)
  const [revision, reload] = useState(0)
  const [scaleReset, resetScales] = useState(0)
  const runRef = useRef('')
  const submitting = useRef(false)
  const epoch = useRef(0)
  const target = useRef<SamplePosition | null>(null)
  const dragging = useRef(false)
  const dragFirst = useRef(0)
  const dragTarget = useRef<SamplePosition | null>(null)
  const grabbedPlot = useRef<HTMLElement | null>(null)
  const pendingPlot = useRef<HTMLElement | null>(null)
  const scrollAnchor = useRef<{plot: HTMLElement; top: number} | null>(null)
  const historyRun = position?.run, historyAt = position?.at

  function navigate(next: SamplePosition | null, plot: HTMLElement | null = null) {
    pendingPlot.current = plot
    target.current = next
    setPosition(next)
    // Near the end of a run, different viewports can share the same last sample.
    if (next) setView(current => current?.position?.run === next.run && current.position.at === next.at
      ? {...current, position: next} : current)
  }

  useEffect(() => {
    function cancelAnchor() {pendingPlot.current = null; scrollAnchor.current = null}
    window.addEventListener('wheel', cancelAnchor, {capture: true, passive: true})
    window.addEventListener('scroll', cancelAnchor, true)
    return () => {
      window.removeEventListener('wheel', cancelAnchor, true)
      window.removeEventListener('scroll', cancelAnchor, true)
    }
  }, [])

  useLayoutEffect(() => {
    // A confirmed sample can insert or remove comparison sections above a diagnostic
    // plot. Keep the surviving plot under the pointer when its history request commits.
    const anchor = scrollAnchor.current
    scrollAnchor.current = null
    if (!anchor?.plot.isConnected) return
    for (let node = anchor.plot.parentElement; node; node = node.parentElement) {
      const shift = anchor.plot.getBoundingClientRect().top - anchor.top
      if (Math.abs(shift) < 1) break
      if (node.scrollHeight > node.clientHeight &&
          (node === document.scrollingElement || /auto|scroll/.test(getComputedStyle(node).overflowY))) {
        node.scrollTop += shift
      }
    }
  }, [view])

  useEffect(() => {
    const c = new AbortController()
    api<Options>('/cstr/integrated/config', {signal: c.signal})
      .then(data => {setOptions(data); setConfigError('')})
      .catch(e => {if (!c.signal.aborted) setConfigError(String(e))})
    return () => c.abort()
  }, [configAttempt])

  useEffect(() => {
    if (!options) return
    const abort = new AbortController()
    let timer: number
    function isCurrent() {
      return !abort.signal.aborted && !dragging.current &&
        target.current?.run === historyRun && target.current?.at === historyAt
    }
    async function poll() {
      let delay = 350
      const generation = epoch.current
      try {
        if (!isCurrent() || submitting.current) return
        const h = await integratedOwner.ensure()
        if (!isCurrent()) return
        const query = historyRun !== undefined && historyAt !== undefined
          ? '?' + new URLSearchParams({run: historyRun, at: String(historyAt)}) : ''
        let next: Frame
        try { next = await integratedOwner.request<Frame>(h, query, undefined, false, abort.signal) }
        catch (e) {
          if (isCurrent() && e instanceof ApiError && e.status === 404) {
            if (historyRun) navigate(null)
            else if (integratedOwner.stored()?.id === h.id) integratedOwner.save(emptyHandle)
          }
          throw e
        }
        if (!isCurrent() || submitting.current || generation !== epoch.current) return
        if (historyRun && (next.run !== historyRun || next.point?.seq !== historyAt)) {
          throw new Error('未读取到所选历史采样，正在重试。')
        }
        if (runRef.current !== next.live_run) {
          runRef.current = next.live_run
          setDraft(null)
        }
        const plot = pendingPlot.current
        pendingPlot.current = null
        if (plot?.isConnected) {
          const {top, bottom} = plot.getBoundingClientRect()
          if (bottom > 0 && top < window.innerHeight) scrollAnchor.current = {plot, top}
        }
        setView({frame: next, position: target.current})
        setPollError('')
      } catch (e) {
        if (isCurrent() && generation === epoch.current) setPollError(String(e))
        delay = 1000
      } finally {
        if (!abort.signal.aborted) timer = window.setTimeout(poll, delay)
      }
    }
    timer = window.setTimeout(poll, historyRun ? 35 : 0)
    return () => {abort.abort(); clearTimeout(timer)}
  }, [options, historyRun, historyAt, revision])

  async function command(kind: Command, settings?: object) {
    if (!view || view.position || target.current || dragging.current || submitting.current) return
    submitting.current = true
    epoch.current++
    setBusy(true)
    setCommandError('')
    try {
      const h = await integratedOwner.ensure()
      const receipt = await integratedOwner.request<{run: string; status: string}>(h, '/commands', {
        kind, settings, run: view.frame.live_run, key: crypto.randomUUID(),
      })
      if (kind === 'reset') {
        navigate(null)
        setView(null)
        resetScales(n => n + 1)
        if (!options?.reset_preserves_playback && view.frame.status === 'running' && receipt.status === 'paused') {
          await integratedOwner.request(h, '/commands', {
            kind: 'resume', run: receipt.run, key: 'live-reset-' + receipt.run,
          })
        }
      }
      if (kind === 'events' || kind === 'reset') setDraft(null)
    } catch (e) {setCommandError(String(e))}
    finally {
      submitting.current = false
      setBusy(false)
      reload(n => n + 1)
    }
  }

  const frame = view?.frame
  const combinations = options?.combinations ?? []
  const period = options?.sample_min ?? 0.1
  const requested = preview ?? position
  const run = requested?.run ?? frame?.live_run ?? ''
  const archive = frame?.archives.find(a => a.run === run)
  const latest = Math.max(0, archive?.last ?? frame?.live_seq ?? 0)
  const at = requested?.at ?? latest
  const ready = !!view && view.position?.run === position?.run && view.position?.at === position?.at
  const point = frame?.point
  const rows = frame?.samples ?? []
  const displayedDomain = comparisonDomain(point?.seq ?? 0, period, view?.position?.first)
  const recordedLast = frame?.last ?? 0
  const previewWindow = preview ?? (!ready && position?.run === frame?.run ? position : null)
  const domain = previewWindow?.first != null && rows.length
    ? bufferedPanDomain(displayedDomain, previewWindow.first, period, rows[0].seq, rows[rows.length-1].seq, recordedLast)
    : displayedDomain
  const liveControls = ready && !requested && !view?.position
  const appliedEvents = (view?.position ? point?.events : frame?.upcoming) ?? []
  const selectedEvents = (liveControls ? draft : null) ?? appliedEvents
  const isPermitted = combinations.some(group => group.length === selectedEvents.length &&
    selectedEvents.every(id => group.includes(id) && frame?.allowed.includes(id)))
  const scheduled = frame && !frame.manual && frame.live_scenario !== 'nominal'
  const changed = draft !== null && (scheduled || selectedEvents.length !== appliedEvents.length ||
    selectedEvents.some(id => !appliedEvents.includes(id)))
  const navigation: TrendNavigation = {domain,
    beginPan: plot => {
      dragging.current = true
      dragFirst.current = Math.round(domain[0] / period)
      grabbedPlot.current = plot
      pendingPlot.current = null
    },
    pan: left => {
      if (!frame) return
      const next = pannedPosition(frame.run, recordedLast, left, period)
      const moved = next.first !== dragFirst.current
      const pending = moved ? next : null
      if (dragTarget.current?.first === pending?.first) return
      dragTarget.current = pending
      setPreview(pending)
    },
    endPan: () => {
      dragging.current = false
      const next = dragTarget.current
      dragTarget.current = null
      setPreview(null)
      if (next) navigate(next, grabbedPlot.current)
      grabbedPlot.current = null
    },
    restore: () => {navigate(null); resetScales(n => n + 1)},
  }
  const error = configError || commandError || pollError || frame?.error
  const disableEvents = !liveControls || busy || frame?.status === 'ended' || !!frame?.error
  let comparisonNotice = ''
  if (point?.comparison_error) comparisonNotice = '本轮自愈对照中断 · ' + point.comparison_error
  else if (point && !point.comparison && involvesDegradation(point.events)) {
    comparisonNotice = '本采样没有关闭自愈的对照记录，仅显示当前系统的仿真轨迹。'
  } else if (point && !point.comparison && !view?.position && involvesDegradation(frame?.upcoming ?? [])) {
    comparisonNotice = options?.healing_comparison
      ? '退化已安排，对照将在首个退化区间完成后显示。'
      : '本服务未提供退化工况的自愈对照记录。'
  }
  let trustNotice = ''
  if (point?.trust_comparison_error) trustNotice = '可信处理对照中断 · ' + point.trust_comparison_error
  else if (point && !point.trust_comparison && involvesTrust(point.events)) {
    trustNotice = '本采样没有关闭对应保护的对照记录。'
  } else if (point && !point.trust_comparison && !view?.position && involvesTrust(frame?.upcoming ?? [])) {
    trustNotice = options?.trust_comparison
      ? '可信处理对照将在首个受影响区间完成后显示。'
      : '本服务未提供攻击工况的可信处理对照记录。'
  }
  return <Page title="综合仿真展示" className="cstr-page">
    <ExperimentRecordReader module="integrated"/>
    {error && <div role="alert" className="error">{error} {configError &&
      <button className="secondary" onClick={() => retryConfig(n => n + 1)}>重试连接</button>}</div>}
    {options && frame ? <div className="cstr-stage">
      <SimulationBar state={frame.status} time={Math.max(0, frame.live_seq) * period}
        busy={busy || !liveControls} command={kind => void command(kind)}/>
      <SimulationLayout controls={<>
        <h3>仿真场景</h3>
        <div className="cstr-disturbance-settings">
          {eventSections.map(section => <fieldset key={section.title} className="cstr-event-picker" disabled={disableEvents}>
            <legend>{section.title}</legend>
            {section.events.filter(id => id in options.events).map(id => {
              const checked = selectedEvents.includes(id)
              const compatible = frame.allowed.includes(id) && combinations.some(group => group.includes(id) &&
                selectedEvents.every(selected => group.includes(selected)))
              return <label key={id}><input type="checkbox" checked={checked} disabled={!checked && !compatible}
                onChange={() => setDraft(checked ? selectedEvents.filter(key => key !== id) : [...selectedEvents, id])}/>
                <span>{options.events[id]}</span>{!checked && !compatible && <small>不可组合</small>}
              </label>
            })}
          </fieldset>)}
          {changed && !position && !view?.position && <p className="cstr-data-help">待应用 · {
              selectedEvents.length ? describeEvents(selectedEvents, options.events) : '撤除全部事件'}</p>}
          <div className="actions">
            <button type="button" disabled={disableEvents || !changed || !isPermitted}
              onClick={() => void command('events', {active: selectedEvents})}>施加到当前轮次</button>
            <button type="button" className="secondary" disabled={disableEvents}
              onClick={() => void command('events', {active: []})}>撤除全部事件</button>
          </div>
          <p className="cstr-data-help">{position || view?.position ? '回到实时后可修改本轮事件。' :
            '施加或撤除从下一可更新区间生效，釜温、浓度和流量从当前状态继续变化。'}</p>
        </div>
        {!view?.position && <div className="cstr-integrated-events">
          <p>当前安排 · {frame.manual
            ? (frame.upcoming.length ? '持续施加所选事件' : options.scenarios.nominal)
            : options.scenarios[frame.live_scenario] ?? '既有场景'}</p>
          <p>本拍 · {describeEvents(frame.active, options.events)}</p>
          <p>下一拍 · {describeEvents(frame.upcoming, options.events)}</p>
        </div>}
        <div className="actions">
          <button type="button" className="secondary" disabled={disableEvents || frame.status === 'running'}
            onClick={() => void command('step')}>单步推进</button>
        </div>
        <p className="cstr-data-help">复位会归档本轮，并从正常工况的零时刻重新开始。</p>
        <RunActions disabled={busy || exporting} endDisabled={!liveControls || frame.status === 'ended'}
          resetDisabled={!liveControls} exportDisabled={!run}
          onEnd={() => void command('end')} onReset={() => void command('reset', {scenario: 'nominal'})}
          onExport={async () => {
            setExporting(true)
            setCommandError('')
            try { await downloadRun(run, period) }
            catch (e) { setCommandError('导出失败：' + String(e)) }
            finally { setExporting(false) }
          }}/>
      </>}>
        <h3>夹套式反应釜</h3>
        <div className="cstr-history-tools">
          <label>运行记录<select value={run} onChange={e => {
            const selected = frame.archives.find(a => a.run === e.target.value)
            navigate(selected ? {run: selected.run, at: selected.last} : null)
          }}><option value={frame.live_run}>本轮</option>
            {[...frame.archives].reverse().map(a => <option key={a.run} value={a.run} disabled={a.last < 0}>
              已归档 · {a.run.slice(0, 8)} · {(Math.max(0, a.last) * period).toFixed(1)} min</option>)}
          </select></label>
          <button type="button" className="secondary small" disabled={!position} onClick={() => navigate(null)}>回到实时</button>
        </div>
        <input type="range" aria-label="查看采样点" min={0} max={latest} value={at} disabled={!latest}
          onChange={e => navigate({run, at: Number(e.target.value)})}/>
        <p className="cstr-data-help" role="status" data-displayed-run={frame.run} data-displayed-seq={point?.seq}>{point
          ? (view?.position ? '历史' : '实时') + ' · #' + point.seq + ' · ' +
            (point.decision_t == null ? '初始状态' : point.decision_t.toFixed(1) + '–' + point.t.toFixed(1) + ' min') +
            ' · ' + describeEvents(point.events, options.events) +
            (view?.position && !frame.manual ? ' · ' + (options.scenarios[frame.scenario] ?? frame.scenario) : '')
          : '等待第一个完整采样区间'}
          <span className="cstr-history-target">{preview ? '松开定位到 #' + preview.at :
            !ready && position ? '正在读取' + (position.run !== frame.run ? '记录 ' + position.run.slice(0, 8) : '') + ' #' + position.at +
                (position.run !== frame.run ? '，当前显示 ' + frame.run.slice(0, 8) : '') :
            !ready ? '正在回到实时…' : ''}</span>
        </p>
        <div className="cstr-sample-group">
          {point && frame.process && <CstrProcessDiagram key={frame.run} display={frame.process.labels}
            appliedFlow={frame.process.flow} running={!view?.position && frame.status === 'running'}/>}
        </div>
        <IntegratedTrends samples={rows} point={point ?? null} labels={options.events}
          comparisonNotice={comparisonNotice} trustNotice={trustNotice}
          period={period} navigation={navigation} scaleKey={frame.run + scaleReset}/>
      </SimulationLayout>
    </div> : !error && <p className="module-status-bar" role="status">正在连接综合仿真…</p>}
  </Page>
}
