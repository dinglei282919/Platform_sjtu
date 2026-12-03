import type { EChartsOption, LineSeriesOption } from 'echarts'
import { SampleChart } from './SampleChart'
import { variableLabel, variableLegend } from './variableLabel'
import {trendGrid, useTrendGestures, type Range} from './trendGestures'

export type SamplePosition = {run:string; at:number; first?:number}
// Each frame contains 120 sampled intervals. The inspector uses the last recorded sample in the view.
const windowSamples = 120
export const chartHelp = '在绘图区内按住左键拖动可平移曲线，双击回到实时并恢复自动纵轴。滚轮滚动页面，Shift + 滚轮缩放当前纵轴。'

export function comparisonDomain(at:number, period:number, first?:number):Range {
  const start = first ?? Math.max(0,at-windowSamples+1)
  return [start*period,(start+windowSamples)*period]
}

export function pannedPosition(run:string, latest:number, firstMin:number, period:number):SamplePosition {
  const first = Math.max(1-windowSamples, Math.min(Math.max(0,latest),Math.round(firstMin/period)))
  return {run, first, at:Math.min(Math.max(0,latest),first+windowSamples-1)}
}

// Only preview recorded intervals that the displayed frame actually contains. The
// unexecuted space before sample zero and beyond the run's last sample is still pannable.
export function bufferedPanDomain(current:Range, requestedFirst:number, period:number,
  firstSample:number, lastSample:number, runLast:number):Range {
  const first = Math.round(current[0]/period)
  const earliest = firstSample === 0 ? 1-windowSamples : firstSample
  const latest = lastSample === runLast ? runLast : lastSample-windowSamples+1
  const clamped = Math.max(Math.min(earliest,first),Math.min(Math.max(latest,first),requestedFirst))
  return comparisonDomain(lastSample,period,clamped)
}

export type ComparisonLine<Row> = {
  name: string
  color: string
  dashed?: boolean
  reference?: boolean
  constant?: number
  read: (row: Row) => number | null
}

type Props<Row> = {
  title: string
  unit: string
  note?: string
  rows: readonly Row[]
  lines: ComparisonLine<Row>[]
  period: number
  intervals: ReadonlyArray<readonly [start: number, stop: number | null]>
  marks?: [number, number][]
  markers?: {at: number; label: string; color: string}[]
  domain?: Range
  limits?: Range
  tick?: number
  digits?: number
  vertical?: Range
  mathLabels?: boolean
}

const textStyle = { color: '#a9c1d5', fontSize: 11, hideOverlap: true }

export function ComparisonTrend<Row extends { t: number }>({
  title, unit, note, rows, lines, period, intervals, marks, markers, domain, limits, tick, digits, vertical, mathLabels,
}: Props<Row>) {
  if ((!rows.length && !domain) || !lines.length) return null
  const samples = domain ? rows.filter(row=>row.t>=domain[0]-1e-9 && row.t<=domain[1]+1e-9) : rows
  const first = samples[0]?.t ?? 0
  const last = samples[samples.length - 1]?.t ?? first
  let low = Infinity, high = -Infinity
  const series: LineSeriesOption[] = lines.map(line => ({
    name: line.name, type: 'line', symbol: 'circle', symbolSize: 4, showSymbol: samples.length === 1,
    itemStyle: { color: line.color },
    lineStyle: { color: line.color, type: line.dashed ? 'dashed' : 'solid', width: line.reference ? 1 : 2 },
    z: line.reference ? 1 : 2,
    data: line.constant !== undefined && domain ? [[domain[0], line.constant], [domain[1], line.constant]] : samples.map(row => {
      const value = line.read(row)
      if (value !== null && Number.isFinite(value)) {
        low = Math.min(low, value)
        high = Math.max(high, value)
      }
      return [row.t, value]
    }),
  }))
  const visibleMarks = (marks ?? []).filter(([time]) => !domain || (time >= domain[0] && time <= domain[1]))
  for (const [, value] of visibleMarks) {
    low = Math.min(low, value)
    high = Math.max(high, value)
  }
  // Match the Qt Trend's minimum padding when the process is at steady state.
  const yRange = vertical ?? limits ?? (low <= high && high - low < 0.001 ? [low - 0.001, high + 0.001] : undefined)
  const visibleBands = intervals
    .filter(([start, stop]) => samples.length && start <= last && (stop === null || stop > first))
    .map(([start, stop]): [{xAxis: number}, {xAxis: number}] => [
      { xAxis: Math.max(first, start) }, { xAxis: Math.min(domain?.[1]??Infinity, last + period, stop ?? last + period) },
    ])
  if (visibleBands.length) {
    series[0].markArea = {
      silent: true, itemStyle: { color: 'rgba(237,185,103,.14)' },
      data: visibleBands,
    }
  }
  if (markers?.length) {
    series[0].markLine = {silent: true, symbol: 'none', data: markers.map((marker, i) => ({
      xAxis: marker.at, lineStyle: {color: marker.color, type: 'dashed'},
      label: {formatter: marker.label, color: marker.color, rotate: 0, position: i === 0 ? 'insideEndTop' : 'insideStartTop'},
    }))}
  }
  const option: EChartsOption = {
    animation: false, color: lines.map(line => line.color),
    series: visibleMarks.length ? [...series, {
      name: '所选组触发', type: 'scatter', symbolSize: 8, z: 4,
      itemStyle: {color: '#ff8f79'}, data: visibleMarks,
    }] : series,
    legend: { top: 1, type: 'scroll', formatter: mathLabels ? variableLegend.formatter : undefined,
      textStyle: {color:'#c9dbe9', fontSize:11, rich: mathLabels ? variableLegend.rich : undefined} },
    grid: trendGrid,
    xAxis: {
      type: 'value', min: domain?.[0] ?? first, max: domain?.[1] ?? Math.max(first + period, last),
      name: '仿真时间 t (min)', nameLocation: 'middle', nameGap: 26,
      axisLabel: textStyle, nameTextStyle: textStyle, splitLine: { show: false },
    },
    yAxis: { type: 'value', scale: true, min:yRange?.[0], max:yRange?.[1], interval: vertical ? undefined : tick,
      axisLabel: digits === undefined ? textStyle : {...textStyle, formatter: (v: number) => v.toFixed(digits)},
      splitLine: { lineStyle: { color: '#30465d' } } },
  }
  function readings(row: Row): [string, number][] {
    const values: [string, number][] = []
    for (const line of lines) {
      const value = line.read(row)
      if (value !== null) values.push([line.name, value])
    }
    return values
  }
  return <section className="cstr-trend-panel cstr-comparison-trend">
    <h3>{mathLabels ? variableLabel(title) : title} ({unit}){vertical && <span className="cstr-y-scale">
      纵轴 {Number(vertical[0].toPrecision(7))}–{Number(vertical[1].toPrecision(7))} {unit}</span>}</h3>
    {note && <p className="cstr-data-help">{note}</p>}
    <SampleChart option={option} height={235} samples={samples} timeOf={row => row.t}
      readingsOf={readings} unit={unit} digits={digits} mathLabels={mathLabels}/>
  </section>
}

export type TrendNavigation = {
  domain:Range; pan:(firstMin:number)=>void; restore:()=>void; beginPan?:(plot:HTMLElement)=>void; endPan?:()=>void
}

export function InteractiveComparisonTrend<Row extends {t:number}>(props:Props<Row> & TrendNavigation) {
  const {vertical,plotProps}=useTrendGestures(props.domain, props.pan, props.restore, props.beginPan, props.endPan)
  return <div {...plotProps}><ComparisonTrend {...props} vertical={vertical}/></div>
}
