import { api, post } from '../api'
import { readSession, writeSession } from '../taskSession'

type Handle = { id: string; owner: string }
export const emptyHandle: Handle = { id: '', owner: '' }

function liveOwner(path: string, storage: string, event: string, initial: object = {auto_start:true}) {
  let creating: Promise<Handle> | null = null
  function stored() {
    const h = readSession(storage, emptyHandle)
    return h.id && h.owner ? h : null
  }
  function save(h: Handle) {
    writeSession(storage, {id: h.id, owner: h.owner})
    window.dispatchEvent(new Event(event))
  }
  async function ensure() {
    const h = stored()
    if (h) return h
    if (!creating) creating = post<Handle>(path, initial)
      .then(next => { save(next); return next })
      .finally(() => { creating = null })
    return creating
  }
  function request<T>(h: Handle, suffix: string, body?: unknown, keepalive = false, signal?: AbortSignal) {
    return api<T>(path+'/'+h.id+suffix, {
      headers: {'X-Control-Owner': h.owner, 'Content-Type': 'application/json'}, keepalive, signal,
      method: body === undefined ? 'GET' : 'POST', body: body === undefined ? undefined : JSON.stringify(body),
    })
  }
  return {stored, save, ensure, request, path, event}
}

export const dnnOwner = liveOwner('/cstr/sessions', 'cstr-control-owner', 'cstr-owner-changed')
export const healingOwners = {
  // Keep the pre-split tab handle with SCSC so an existing experiment can resume.
  scsc: liveOwner('/cstr/healing/sessions', 'cstr-healing-owner', 'cstr-healing-owner-changed'),
  ccsc: liveOwner('/cstr/healing/sessions', 'cstr-healing-ccsc-owner', 'cstr-healing-ccsc-owner-changed'),
}
export const integratedOwner = liveOwner('/cstr/integrated/sessions', 'cstr-integrated-owner', 'cstr-integrated-owner-changed',
  {auto_start: true, settings: {scenario: 'nominal'}})
export const replayOwner = liveOwner('/cstr/replay/sessions', 'cstr-replay-owner', 'cstr-replay-owner-changed')
export const fdiOwners = {
  measurement: liveOwner('/cstr/fdi/sessions', 'cstr-fdi-measurement', 'cstr-fdi-measurement-changed',
    {auto_start:true, settings:{side:'measurement'}}),
  execution: liveOwner('/cstr/fdi/sessions', 'cstr-fdi-execution', 'cstr-fdi-execution-changed',
    {auto_start:true, settings:{side:'execution'}}),
}
