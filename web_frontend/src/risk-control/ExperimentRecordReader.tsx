import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import { api, ApiError } from '../api'
import { InteractiveComparisonTrend } from './ComparisonTrend'
import { ControlDiagram, CstrProcessDiagram } from './CstrProcessDiagram'
import { variableLabel } from './variableLabel'

type Module = 'dnn' | 'healing' | 'fdi_measurement' | 'fdi_execution' | 'replay' | 'integrated'
type RecordInfo = {
  id: string; module: Module; title: string; run: string; first: number; last: number; count: number
  sample_min: number; branches: {id: string; label: string}[]; default_branch: string
}
type RecordChart = {
  id: string; title: string; unit: string
  lines: {key: string; label: string; color?: string; dashed?: boolean}[]
  rows: [number, ...(number | null)[]][]
  bands?: [number, number][]
  marks?: [number, number][]
  markers?: {at: number; label: string; color: string}[]
  domain?: [number, number]
  limits?: [number, number]
  tick?: number
  digits?: number
  note?: string
}
type Frame = {
  seq: number; t: number; branch: string
  process: {labels: Record<string, string>; flow: number} | null
  loop?: {label: string; svg: string} | null
  charts: RecordChart[]; details: {label: string; value: string}[]; events: string[]
}
type FilePosition = {at: number; branch: string}
type Opened = {info: RecordInfo; frame: Frame; file: File}
const colors = ['#69c7ff', '#f6a765', '#63d5ac', '#ce98ef', '#edc66a', '#bdd1e5']
const endpoint = (info: RecordInfo) => '/cstr/records/' + info.module + '/' + encodeURIComponent(info.id)
function release(info: RecordInfo | undefined) {
  if (info) void api(endpoint(info), {method: 'DELETE', keepalive: true}).catch(() => {})
}
async function readFrame(info: RecordInfo, at: number, branch: string, signal?: AbortSignal) {
  const query = new URLSearchParams({at: String(at)})
  if (branch) query.set('group', branch)
  const result = await api<Frame>(endpoint(info) + '/frame?' + query, {signal})
  if (result.seq !== at || (branch && result.branch !== branch)) throw new Error('读取结果与所选采样或分支不一致。')
  return result
}

function FilePicker({select, label}: {select: (file: File) => void; label: string}) {
  const input = useRef<HTMLInputElement>(null)
  return <>
    <button type="button" className="secondary" onClick={() => input.current?.click()}>{label}</button>
    <input ref={input} type="file" accept=".json,application/json" hidden aria-label={label}
      onChange={e => {const file = e.currentTarget.files?.[0]; e.currentTarget.value = ''; if (file) select(file)}}/>
  </>
}

function FileTrend({chart, period, at, first, last, navigate}: {
  chart: RecordChart; period: number; at: number; first: number; last: number; navigate: (seq: number) => void
}) {
  const origin = useRef({seq: at, time: 0})
  const samples = chart.rows.map(([t, ...values]) => ({t, values}))
  if (!samples.length) return <section><h3>{variableLabel(chart.title)} ({chart.unit})</h3>
    <p className="cstr-data-help">此采样窗口没有该趋势的数据。</p></section>
  const lines = chart.lines.map((line, i) => ({
    name: line.label, color: line.color ?? colors[i % colors.length], dashed: line.dashed,
    reference: chart.id === 'effect' && line.key === 'reference',
    constant: chart.id === 'effect' && line.key === 'reference' ? 0 : undefined,
    read: (row: typeof samples[number]) => row.values[i] ?? null,
  }))
  const [left, right] = chart.domain ?? [samples[0].t, Math.max(samples[0].t + period, samples[samples.length - 1].t)]
  return <InteractiveComparisonTrend domain={[left, right]} beginPan={() => {origin.current = {seq: at, time: left}}}
    pan={time => navigate(Math.max(first, Math.min(last, origin.current.seq + Math.round((time - origin.current.time) / period))))}
    restore={() => navigate(last)} title={chart.title} unit={chart.unit} rows={samples} lines={lines}
    period={period} intervals={chart.bands ?? []} marks={chart.marks} markers={chart.markers} limits={chart.limits}
    tick={chart.tick} digits={chart.digits} note={chart.note} mathLabels/>
}

function ReaderDialog({opened, close, select, opening, fileError}: {
  opened: Opened; close: () => void; select: (file: File, position?: FilePosition) => void; opening: boolean; fileError: string
}) {
  const {info} = opened
  const heading = useId()
  const dialog = useRef<HTMLDialogElement>(null)
  const [frame, setFrame] = useState(opened.frame)
  const [at, setAt] = useState(opened.frame.seq)
  const [branch, setBranch] = useState(opened.frame.branch)
  const [error, setError] = useState(''), [attempt, retry] = useState(0)
  const [expired, setExpired] = useState(false)
  const selection = useRef({at, branch})
  function navigate(next: number, group = branch) {
    selection.current = {at: next, branch: group}
    setAt(next); setBranch(group); setError(''); setExpired(false)
  }
  useLayoutEffect(() => {
    const node = dialog.current!
    node.showModal()
    return () => node.close()
  }, [])
  const loading = at !== frame.seq || branch !== frame.branch
  useEffect(() => {
    if (!loading) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      readFrame(info, at, branch, controller.signal).then(data => {
        if (!controller.signal.aborted && selection.current.at === at && selection.current.branch === branch) {
          setFrame(data); setError('')
        }
      }).catch(e => {
        if (!controller.signal.aborted && selection.current.at === at && selection.current.branch === branch) {
          const missing = e instanceof ApiError && e.status === 404
          setExpired(missing)
          setError(missing ? '文件回看连接已过期。重试可从原文件恢复所选采样。' : String(e))
        }
      })
    }, 30)
    return () => {clearTimeout(timer); controller.abort()}
  }, [info, at, branch, loading, attempt])
  const branchLabel = info.branches.find(b => b.id === frame.branch)?.label
  const renderChart = (chart: RecordChart) => <FileTrend key={frame.branch + chart.id} chart={chart} period={info.sample_min}
    at={frame.seq} first={info.first} last={info.last} navigate={navigate}/>
  const effect = frame.charts.find(chart => chart.id === 'effect')
  return <dialog ref={dialog} className="cstr-record-dialog" aria-labelledby={heading}
    onCancel={e => {e.preventDefault(); close()}}>
    <header>
      <h2 id={heading}>{info.title} · 实验记录回看</h2>
      <div className="actions"><FilePicker label="导入其他记录" select={select}/>
        <button type="button" onClick={close}>返回在线仿真</button></div>
    </header>
    <p className="cstr-data-help">{opened.file.name} · 轮次 {info.run} · 共 {info.count} 个采样点</p>
    {opening && <p role="status">正在读取实验记录…</p>}
    {fileError && <p role="alert" className="error">{fileError}</p>}
    {info.count > 0 && <div className="cstr-record-controls">
      <button type="button" className="secondary" disabled={at <= info.first} onClick={() => navigate(at-1)}>上一拍</button>
      <input type="range" aria-label="记录采样点" min={info.first} max={info.last} value={at}
        disabled={info.count < 2} onChange={e => navigate(Number(e.target.value))}/>
      <button type="button" className="secondary" disabled={at >= info.last} onClick={() => navigate(at+1)}>下一拍</button>
      {info.branches.length > 1 && <label>记录分支<select value={branch} onChange={e => navigate(at,e.target.value)}>
        {info.branches.map(b => <option value={b.id} key={b.id}>{b.label}</option>)}</select></label>}
    </div>}
    <p role="status" className="module-status-bar" data-displayed-seq={frame.seq}>文件回看 · {info.count ?
      '#' + frame.seq + ' · ' + Number(frame.t.toFixed(6)) + ' min' : '首个样本前'}
      {branchLabel && ' · ' + branchLabel}{loading && !error && '　正在读取 #' + at + '…'}</p>
    {error && <p role="alert" className="error">{error} <button className="secondary" disabled={opening} onClick={() => expired ? select(opened.file, {at, branch}) : retry(n => n+1)}>重试</button></p>}
    {effect && renderChart(effect)}
    {frame.process && <CstrProcessDiagram display={frame.process.labels} appliedFlow={frame.process.flow} running={false}/>}
    {frame.loop && <ControlDiagram svg={frame.loop.svg} label={frame.loop.label}/>}
    {frame.details.length > 0 && <dl className="cstr-readings">{frame.details.map(({label,value},i) =>
      <div key={i}><dt>{variableLabel(label)}</dt><dd>{value}</dd></div>)}</dl>}
    {frame.events.length > 0 && <section><h3>采样事件与运行记录</h3>
      <ul className="cstr-events">{frame.events.map((event,i) => <li key={i}>{event}</li>)}</ul></section>}
    <div className="cstr-output-plots">{frame.charts.filter(chart => chart !== effect).map(renderChart)}</div>
  </dialog>
}

export function ExperimentRecordReader({module, initialBranch}: {module: Module; initialBranch?: string}) {
  const [opened, setOpened] = useState<Opened | null>(null)
  const [opening, setOpening] = useState(false), [error, setError] = useState('')
  const version = useRef(0), current = useRef<RecordInfo | undefined>(undefined)
  useEffect(() => () => {version.current++; release(current.current); current.current = undefined}, [])
  function close() {
    version.current++
    release(current.current); current.current = undefined
    setOpened(null); setError(''); setOpening(false)
  }
  async function select(file: File, position?: FilePosition) {
    const ticket = ++version.current
    setOpening(true); setError('')
    let incoming: RecordInfo | undefined
    try {
      incoming = await api<RecordInfo>('/cstr/records/' + module, {method:'POST', body:file})
      if (ticket !== version.current) return
      const branch = initialBranch && incoming.branches.some(group => group.id === initialBranch)
        ? initialBranch : incoming.default_branch
      const frame = await readFrame(incoming, position?.at ?? incoming.last, position?.branch ?? branch)
      if (ticket !== version.current) return
      release(current.current)
      current.current = incoming
      setOpened({info: incoming, frame, file})
      incoming = undefined
    } catch (e) {
      if (ticket === version.current) setError('无法导入历史记录。' + (e instanceof Error ? e.message : String(e)))
    } finally {
      release(incoming)
      if (ticket === version.current) setOpening(false)
    }
  }
  return <div className="cstr-record-entry">
    <FilePicker label="导入历史记录" select={select}/>
    {!opened && opening && <span role="status">正在读取实验记录…</span>}
    {!opened && error && <span role="alert" className="error">{error}</span>}
    {opened && <ReaderDialog key={opened.info.id} opened={opened} close={close} select={select} opening={opening} fileError={error}/>}
  </div>
}
