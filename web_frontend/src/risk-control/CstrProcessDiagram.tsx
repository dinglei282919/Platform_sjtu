/// <reference types="vite/client" />
import { useLayoutEffect, useRef } from 'react'
import processSvg from '../../../assets/cstr/process.svg?raw'

const diagram = { __html: processSvg }
const token = /@@([A-Z]+)@@/g
const branchLabels = new Set(['MEASURELABEL', 'EXECLABEL', 'OBSLABEL'])
type Label = { node: SVGTextElement; format: string }
type Props = { display: Record<string, string>; appliedFlow: number; running: boolean }

export function CstrProcessDiagram({ display, appliedFlow, running }: Props) {
  const host = useRef<HTMLDivElement>(null)
  const labels = useRef<Label[]>([])
  const attributes = useRef<{node: Element; name: string; key: string}[]>([])

  // Keep one SVG tree for this run so updating a reading never restarts the moving stripes.
  useLayoutEffect(() => {
    if (labels.current.length) return
    const root = host.current!
    labels.current = Array.from(root.querySelectorAll<SVGTextElement>('text'))
      .map(node => ({ node, format: node.textContent ?? '' }))
      .filter(label => label.format.includes('@@'))
    for (const node of root.querySelectorAll('[fill], [opacity], [stroke-width], [stroke-dasharray]')) {
      for (const name of ['fill','opacity','stroke-width','stroke-dasharray']) {
        const match = /^@@([A-Z]+)@@$/.exec(node.getAttribute(name) ?? '')
        if (match) attributes.current.push({node, name, key: match[1]})
      }
    }
    const layer = root.querySelector('#pipe-motion')!
    const pattern = layer.getAttribute('stroke-dasharray')!.split(/\s+/).map(Number)
    const pitch = pattern.reduce((sum, value) => sum + value, 0)
    root.style.setProperty('--cstr-dash-end', -pitch + 'px')
  }, [])

  useLayoutEffect(() => {
    for (const { node, format } of labels.current) {
      const text = format.replace(token, (_, key: string) =>
        display[key] ?? (branchLabels.has(key) ? display.SIGNALLABEL ?? '' : '—'))
      if (node.textContent !== text) node.textContent = text
    }
    for (const {node, name, key} of attributes.current) {
      const value = display[key] ?? (name === 'opacity' ? '0' : '')
      if (node.getAttribute(name) !== value) node.setAttribute(name, value)
    }
  }, [display])

  useLayoutEffect(() => {
    const layer = host.current!.querySelector('#pipe-motion')!
    const referenceFlow = Number(layer.getAttribute('data-reference-flow'))
    const coolant = layer.querySelector('[data-stream="coolant"]')!.getAnimations()[0]
    const rate = Number.isFinite(appliedFlow) ? Math.max(0, appliedFlow) / referenceFlow : 0
    coolant?.updatePlaybackRate(rate)
  }, [appliedFlow])

  const marker = Array.from(branchLabels, key => display[key]).filter(Boolean).join('、') || display.SIGNALLABEL || ''
  return <div ref={host} className="cstr-diagram" role="img" aria-label="夹套式 CSTR 实时工艺图"
    aria-description={`釜内温度 T ${display.TEMP} K，夹套出口温度 T_c ${display.JACKET} K，实际冷却液流量 Q_c ${display.FLOW} L/min　${marker}`}
    data-running={running} dangerouslySetInnerHTML={diagram} />
}

export function ControlDiagram({ svg, label }: { svg: string; label: string }) {
  return <details>
    <summary>展开控制框图</summary>
    <img className="cstr-loop-diagram" src={'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg)} alt={label} />
  </details>
}
