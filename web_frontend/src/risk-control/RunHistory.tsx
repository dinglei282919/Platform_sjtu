import type {SamplePosition} from './ComparisonTrend'

type Archive = {run: string; last: number; scenario: string}

export function RunHistory({run, liveRun, archives, label, select}: {
  run: string; liveRun: string; archives: Archive[]; label: (archive: Archive) => string
  select: (position: SamplePosition | null) => void
}) {
  return <label>运行记录<select value={run} onChange={event => {
    const archive = archives.find(item => item.run === event.target.value)
    select(archive ? {run: archive.run, at: archive.last} : null)
  }}>
    <option value={liveRun}>本轮</option>
    {[...archives].reverse().map(archive => <option key={archive.run} value={archive.run}>
      {label(archive)}{archive.last < 0 && ' · 首个样本前'}
    </option>)}
  </select></label>
}

export function historyQuery(run?: string, at?: number) {
  const query = new URLSearchParams()
  if (run) {
    query.set('run', run)
    // An empty archive has metadata and events, but no sample to request.
    if (at !== undefined && at >= 0) query.set('at', String(at))
  }
  return query
}

export function matchesHistory(frame: {run: string; last: number; point: {seq: number} | null},
  run: string, at?: number) {
  return frame.run === run && (at === -1 ? frame.last === -1 && frame.point === null : frame.point?.seq === at)
}
