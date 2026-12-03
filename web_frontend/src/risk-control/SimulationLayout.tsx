import type { ReactNode } from 'react'

type Props = {
  controls: ReactNode
  controlsKey?: string
  children: ReactNode
}

export function SimulationLayout({ controls, controlsKey, children }: Props) {
  return <div className="two-column cstr-layout">
    <aside className="panel" key={controlsKey}>{controls}</aside>
    <section className="panel cstr-results">{children}</section>
  </div>
}

type RunActionsProps = {
  disabled?: boolean
  endDisabled?: boolean
  resetDisabled?: boolean
  exportDisabled?: boolean
  onEnd: () => void
  onReset: () => void
  onExport: () => void
}

export function RunActions({disabled, endDisabled, resetDisabled, exportDisabled, onEnd, onReset, onExport}: RunActionsProps) {
  return <div className="cstr-run-actions" role="group" aria-label="运行操作">
    <button type="button" className="secondary" disabled={disabled || endDisabled} onClick={onEnd}>结束</button>
    <button type="button" className="secondary" disabled={disabled || resetDisabled} onClick={onReset}>复位</button>
    <button type="button" className="secondary" disabled={disabled || exportDisabled} onClick={onExport}>导出记录</button>
  </div>
}

export function downloadFromUrl(url: string, filename = '') {
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
}
