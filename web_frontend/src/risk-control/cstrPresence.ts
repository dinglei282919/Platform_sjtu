import { useEffect } from 'react'
import { api } from '../api'
import { dnnOwner, emptyHandle, fdiOwners, healingOwners, integratedOwner, replayOwner } from './cstrOwner'

const owners = {
  dnn: dnnOwner, healing: healingOwners.scsc, healing_ccsc: healingOwners.ccsc, integrated: integratedOwner,
  fdi_measurement: fdiOwners.measurement, fdi_execution: fdiOwners.execution, replay: replayOwner,
}
type Module = keyof typeof owners
type Lease = {module: Module; id: string; owner: string}
const modules = Object.keys(owners) as Module[]

function leases(): Lease[] {
  return modules.flatMap(module => {
    const handle = owners[module].stored()
    return handle ? [{module, ...handle}] : []
  })
}

function forget(lease: Lease) {
  const store = owners[lease.module]
  const current = store.stored()
  if (current?.id === lease.id && current.owner === lease.owner) store.save(emptyHandle)
}

// A running pre-upgrade server already owns the user's training and simulations.
// One of its heartbeat streams supplies the clock even in a background tab.
async function renewLegacy(lease: Lease, signal: AbortSignal, onBeat?: () => Promise<void>) {
  const controller = new AbortController()
  const abort = () => controller.abort()
  if (signal.aborted) return
  signal.addEventListener('abort', abort, {once: true})
  const deadline = onBeat ? undefined : window.setTimeout(abort, 2000)
  try {
    const response = await fetch('/api' + owners[lease.module].path + '/' + lease.id + '/presence', {
      headers: {'X-Control-Owner': lease.owner}, signal: controller.signal,
    })
    if (response.status === 403 || response.status === 404) { forget(lease); return }
    if (!response.ok || !response.body) return
    const reader = response.body.getReader()
    try {
      while (!(await reader.read()).done) {
        if (!onBeat) break
        await onBeat()
      }
    } finally {
      reader.releaseLock()
    }
  } finally {
    controller.abort()
    clearTimeout(deadline)
    signal.removeEventListener('abort', abort)
  }
}

export function useCstrPresence() {
  useEffect(() => {
    let stopped = false
    let pending = false
    let timer: number | undefined
    let socket: WebSocket | undefined
    let olderSocketProtocol = false
    let anchor: Lease | undefined
    let revision = 0
    let sent: Lease[] = []
    const stop = new AbortController()
    let legacy: AbortController | undefined

    function send() {
      sent = leases()
      if (!sent.length) { socket?.close(); return }
      socket?.send(JSON.stringify({revision: ++revision, sessions: sent}))
    }

    function retry() {
      if (!stopped && leases().length) timer = window.setTimeout(connect, 1500)
    }

    async function connect() {
      if (stopped || pending || socket || !leases().length) return
      clearTimeout(timer)
      pending = true
      try {
        const health = await api<{cstr_presence?: string}>('/health', {signal: stop.signal})
        if (stopped || !leases().length) return
        if (health.cstr_presence === 'multiplex-v1' && !olderSocketProtocol) {
          const url = new URL('/api/cstr/presence', window.location.href)
          url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
          const ws = new WebSocket(url.href)
          socket = ws
          ws.onopen = () => { if (!stopped && socket === ws) send() }
          ws.onmessage = event => {
            if (stopped || socket !== ws) return
            const reply = JSON.parse(event.data)
            if (reply.revision !== revision || !Array.isArray(reply.invalid)) return
            const snapshot = sent
            for (const {module, id} of reply.invalid) {
              const lease = snapshot.find(h => h.module === module && h.id === id)
              if (lease) forget(lease)
            }
          }
          ws.onclose = event => {
            if (socket !== ws) return
            socket = undefined
            // Older multiplex servers reject the second healing slot. Keep both owners alive via HTTP.
            if (event?.code === 1008 && sent.some(lease => lease.module === 'healing_ccsc')) olderSocketProtocol = true
            retry()
          }
        } else {
          const first = leases()[0]
          anchor = first
          const cycle = new AbortController()
          legacy = cycle
          await renewLegacy(first, cycle.signal, async () => {
            for (const other of leases()) {
              if (cycle.signal.aborted) break
              if (other.module !== first.module) {
                try { await renewLegacy(other, cycle.signal) }
                catch { /* A transient failure remains eligible on the next beat. */ }
              }
            }
          })
        }
      } catch {
        // Retry with the same owner after a network failure or a server restart.
      } finally {
        pending = false
        anchor = undefined
        legacy = undefined
        if (!socket) retry()
      }
    }

    function changed() {
      if (socket?.readyState === WebSocket.OPEN) send()
      else if (anchor) {
        const current = owners[anchor.module].stored()
        if (current?.id !== anchor.id || current.owner !== anchor.owner) legacy?.abort()
      } else void connect()
    }
    for (const module of modules) window.addEventListener(owners[module].event, changed)
    void connect()
    return () => {
      stopped = true
      clearTimeout(timer)
      stop.abort()
      legacy?.abort()
      socket?.close()
      for (const module of modules) window.removeEventListener(owners[module].event, changed)
    }
  }, [])
}
