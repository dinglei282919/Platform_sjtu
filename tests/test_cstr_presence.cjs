const {test} = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const ts = require('../web_frontend/node_modules/typescript')

const input = path.join(__dirname, '../web_frontend/src/risk-control/cstrPresence.ts')
const compiled = ts.transpileModule(fs.readFileSync(input, 'utf8'), {
  compilerOptions: {module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022},
}).outputText
const flush = () => new Promise(resolve => setImmediate(resolve))

function setup(modern) {
  const window = new EventTarget()
  const sockets = [], lasting = new Set(), connections = []
  const timers = new Map()
  let nextTimer = 0, cleanup
  window.location = {href: 'http://127.0.0.1:8000/'}
  window.setTimeout = callback => { timers.set(++nextTimer, callback); return nextTimer }
  function clearTimeout(id) { timers.delete(id) }

  function store(name) {
    let handle = {id: name, owner: name+'-key'}
    return {path: '/cstr/'+name, event: name, stored: () => handle.id ? handle : null,
      save(next) { handle = next; window.dispatchEvent(new Event(name)) }}
  }
  const controls = {dnnOwner: store('d'), integratedOwner: store('i'), healingOwners: {scsc: store('h'), ccsc: store('c')},
    replayOwner: store('r'), fdiOwners: {measurement: store('m'), execution: store('e')},
    emptyHandle: {id: '', owner: ''}}
  class WebSocket {
    static OPEN = 1
    readyState = 0
    messages = []
    constructor(url) { this.url = url; sockets.push(this) }
    open() { this.readyState = 1; this.onopen() }
    send(value) { this.messages.push(JSON.parse(value)) }
    close() { this.readyState = 3; this.onclose() }
  }
  async function fetch(url, {signal}) {
    connections.push(url)
    lasting.add(url)
    const anchor = connections.length === 1
    let first = true
    return {ok: true, status: 200, body: {getReader() { return {
      async read() {
        if (first || !anchor) { first = false; return {done: false} }
        await new Promise(resolve => signal.addEventListener('abort', resolve, {once: true}))
        return {done: true}
      },
      releaseLock() { lasting.delete(url) },
    }}}}
  }
  const imports = {
    react: {useEffect: fn => { cleanup = fn() }},
    '../api': {api: async () => modern ? {cstr_presence: 'multiplex-v1'} : {}},
    './cstrOwner': controls,
  }
  const exports = {}
  vm.runInNewContext(compiled, {exports, require: k => imports[k], window, WebSocket, fetch,
    clearTimeout, AbortController, URL})
  exports.useCstrPresence()
  return {controls, sockets, connections, lasting, timers, stop: () => cleanup()}
}

test('a legacy healing run reopens only in SCSC and CCSC has one independent creation', async () => {
  const source = fs.readFileSync(path.join(path.dirname(input), 'cstrOwner.ts'), 'utf8')
  const {outputText} = ts.transpileModule(source, {compilerOptions: {
    module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  }})
  const old = {id: 'previous', owner: 'owner-1'}
  const data = new Map([['cstr-healing-owner', old]])
  let created = 0
  const imports = {
    '../taskSession': {readSession: (key, fallback) => data.get(key) ?? fallback,
      writeSession: (key, value) => data.set(key, value)},
    '../api': {post: async () => ({id: 'run-' + ++created, owner: 'owner-2'})},
  }
  function reopen() {
    const exports = {}
    vm.runInNewContext(outputText, {exports, require: k => imports[k], window: new EventTarget(), Event})
    return exports.healingOwners
  }
  const owners = reopen()
  assert.equal(owners.ccsc.stored(), null)
  assert.equal(await owners.scsc.ensure(), old)
  const [first, duplicate] = await Promise.all([owners.ccsc.ensure(), owners.ccsc.ensure()])
  assert.equal(first.id, duplicate.id)
  assert.notEqual(first.id, old.id)
  const refreshed = reopen()
  assert.equal((await refreshed.ccsc.ensure()).id, first.id)
  assert.equal((await refreshed.scsc.ensure()).id, old.id)
  assert.equal(created, 1)
})

test('all seven stored sessions use one socket; changing a handle rejects its obsolete reply', async () => {
  const f = setup(true)
  await flush()
  assert.equal(f.sockets.length, 1)
  const ws = f.sockets[0]
  ws.open()
  const first = ws.messages[0]
  assert.equal(first.sessions.length, 7)
  assert.equal(ws.url, 'ws://127.0.0.1:8000/api/cstr/presence')
  f.controls.dnnOwner.save({id: 'new', owner: 'next'})
  const revised = ws.messages.at(-1)
  assert.equal(revised.sessions.find(h => h.module === 'dnn').id, 'new')
  ws.onmessage({data: JSON.stringify({revision: first.revision, invalid: [{module:'healing', id:'h'}]})})
  assert.ok(f.controls.healingOwners.scsc.stored())
  ws.onmessage({data: JSON.stringify({revision: revised.revision, invalid: [{module:'healing', id:'h'}]})})
  assert.equal(f.controls.healingOwners.scsc.stored(), null)
  assert.equal(f.controls.healingOwners.ccsc.stored().id, 'c')
  assert.equal(ws.messages.at(-1).sessions.length, 6)
  assert.equal(f.sockets.length, 1)
  assert.equal(f.connections.length, 0)
  f.stop()
  assert.equal(ws.readyState, 3)
  assert.equal(f.timers.size, 0)
})

test('older multiplex server falls back to HTTP for both independent healing leases', async () => {
  const f = setup(true)
  await flush()
  f.sockets[0].open()
  f.sockets[0].onclose({code: 1008})
  assert.equal(f.timers.size, 1)
  const retry = f.timers.values().next().value
  void retry()
  await flush()
  assert.equal(f.sockets.length, 1)
  assert.equal(new Set(f.connections).size, 7)
  assert.equal(f.lasting.size, 1)
  f.stop()
  await flush()
  assert.equal(f.lasting.size, 0)
})

test('pre-upgrade service renews seven owners and holds only the clock stream between beats', async () => {
  const f = setup(false)
  await flush()
  assert.equal(new Set(f.connections).size, 7)
  assert.equal(f.lasting.size, 1)
  assert.equal(f.sockets.length, 0)
  f.stop()
  await flush()
  assert.equal(f.lasting.size, 0)
  assert.equal(f.timers.size, 0)
})
