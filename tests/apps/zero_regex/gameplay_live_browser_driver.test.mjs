// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { execFile, execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, symlinkSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { ARENA_PRESETS, connectRawCdpSession, createAttestedGameplayDriver, discoverCdpPageWsUrl } from './gameplay_live_browser_driver.mjs';
import { createExternalPinCustodian, runAttestedArenaMatrix, verifyExternallyPinnedSession } from './gameplay_live_custodian_cli.mjs';
import { runTurnkeyLiveGameplaySession } from './gameplay_live_session_harness.mjs';

const http = 'qwen3_molmo_http', duplex = 'minicpm_o55_duplex';
const png = ['iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGMQAQAAFgAVbm54LgAAAABJRU5ErkJggg==',
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGO4AwAA3gDdXeHJVgAAAABJRU5ErkJggg=='];
const key = key => ({ do: 'key', key });
const strict = minChangedMoves => ({ minChangedMoves, minCaptureGapMs: 556, requireCompleteAttestation: true });
const text = path => readFileSync(path, 'utf8');
const json = path => JSON.parse(text(path));
const privateFile = path => assert.equal(statSync(path).mode & 0o777, 0o600);
const here = name => fileURLToPath(new URL(name, import.meta.url));

function frame(op, value, fin = true) {
  const bytes = Buffer.from(value), n = bytes.length;
  const h = Buffer.alloc(n < 126 ? 2 : n < 65536 ? 4 : 10);
  h[0] = op | (fin ? 128 : 0); h[1] = h.length === 2 ? n : h.length === 4 ? 126 : 127;
  if (h.length === 4) h.writeUInt16BE(n, 2);
  if (h.length === 10) h.writeBigUInt64BE(BigInt(n), 2);
  return Buffer.concat([h, bytes]);
}

// Independent wire peer. Every client frame must be masked, including pong and close.
function upgrade(req, socket, peer, respond) {
  const accept = createHash('sha1').update(req.headers['sec-websocket-key'] + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
  socket.write('HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ' + accept + '\r\n\r\n');
  let buf = Buffer.alloc(0);
  socket.on('error', () => {});
  socket.on('data', part => {
    buf = Buffer.concat([buf, part]);
    while (buf.length >= 2) {
      assert.ok(buf[0] & 128 && buf[1] & 128);
      const op = buf[0] & 15, k = buf[1] & 127, start = k < 126 ? 2 : k === 126 ? 4 : 10;
      if (buf.length < start + 4) return;
      const n = start === 2 ? k : start === 4 ? buf.readUInt16BE(2) : Number(buf.readBigUInt64BE(2));
      const end = start + 4 + n;
      if (buf.length < end) return;
      const data = Buffer.from(buf.subarray(start + 4, end));
      for (let i = 0; i < data.length; i++) data[i] ^= buf[start + i % 4];
      buf = buf.subarray(end);
      if (op === 8) { peer.closes++; socket.end(frame(8, data)); return; }
      if (op === 10) { assert.equal(data.toString(), 'ping'); peer.pongs++; continue; }
      assert.equal(op, 1);
      const answer = respond(JSON.parse(data));
      if (!answer) continue;
      if (peer.duplicate && answer.call_id && peer.previous) socket.write(frame(1, peer.previous));
      const bytes = Buffer.from(JSON.stringify(answer));
      if (answer.call_id) peer.previous = bytes;
      socket.write(frame(1, bytes.subarray(0, 3), false));
      socket.write(Buffer.concat([frame(9, 'ping'), frame(0, bytes.subarray(3))]));
    }
  });
}

async function peer(t, opts = {}) {
  const root = mkdtempSync(join(tmpdir(), 'attested-'));
  const p = { root, pongs: 0, closes: 0, moves: 0, captures: 0, calls: [], inputs: [], chats: [], frames: [], controls: [
    { id: 'mode-2048', n: 1, x: 480, y: 20, w: 240, h: 30, kind: 'button', name: '2048 Grid' }], ...opts };
  p.pinFilePath = join(root, 'custody', 'ledger.json');
  let turn = 0, mode;
  function cdp({ id, method, params }) {
    p.calls.push(method);
    let result = {};
    if (method === 'Missing') return { id, error: { message: 'No such method' } };
    if (method === 'Ignore') return;
    if (method === 'Page.navigate') {
      mode = params.url.includes('mode=2048') ? 'catcher' : 'other';
      p.moves = 0; turn = 0;
    }
    if (method === 'Runtime.evaluate') {
      const e = params.expression;
      assert.ok(params.returnByValue && params.awaitPromise);
      const value = e.includes('readyState') ? true : e.includes('querySelectorAll') ? p.controls :
        e.includes('__vlive') ? { mode, score: p.moves * 10, moves: p.moves, stateSig: mode + '-' + p.moves } : e;
      result.result = { value };
    }
    if (method === 'Page.captureScreenshot') result = { data: png[p.captures++ % 2] };
    if (method.startsWith('Input.')) {
      p.inputs.push({ method, params });
      if (params.type === 'mouseReleased' && mode === 'catcher') mode = '2048';
      else if (params.type === 'mouseReleased' || params.type === 'keyDown' && !params.autoRepeat || method === 'Input.insertText') p.moves++;
      if (params.type === 'keyDown' && p.cancel) setTimeout(() => p.cancel.abort(), 80);
    }
    return { id, result };
  }
  function act() { const i = turn++; return p.propose?.(i, mode) ?? key('ArrowUp'); }
  function model(msg) {
    p.frames.push(msg);
    if (msg.type !== 'input_audio_buffer.append') return;
    return { type: 'response.function_call_arguments.done', name: 'act', call_id: 'c' + turn, arguments: JSON.stringify(act()) };
  }
  const server = createServer(async (req, res) => {
    const reply = body => res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(body));
    const page = { type: 'page', webSocketDebuggerUrl: p.cdpWsUrl };
    if (req.url === '/json/list') return reply(p.blank ? [] : [{ type: 'worker' }, page]);
    if (req.url === '/json/new') { p.created = req.method; return reply(page); }
    if (req.url === '/v1/models' && !p.noCatalog) return reply({ data: [{ id: 'test' }, { id: 'locate' }] });
    if (req.url === '/v1/realtime/capabilities') return reply({ simulated: true });
    if (req.url !== '/v1/chat/completions') return res.writeHead(404).end();
    const parts = [];
    for await (const b of req) parts.push(b);
    const body = JSON.parse(Buffer.concat(parts));
    assert.equal(body.stream, false);
    assert.equal(req.headers['accept-encoding'], 'identity');
    const images = body.messages[0].content.filter(c => c.type === 'image_url').map(c => c.image_url.url);
    p.chats.push({ model: body.model, images });
    const answer = body.model === 'locate' ? p.ground(turn - 1) : act();
    const message = p.tools ? { tool_calls: [{ id: 'call-' + turn, function: { name: 'act', arguments: JSON.stringify(answer) } }] } :
      { role: 'assistant', content: JSON.stringify(answer) };
    return reply({ id: 'r' + p.chats.length, model: body.model, choices: [{ message }] });
  });
  const sockets = new Set();
  server.on('connection', s => { sockets.add(s); s.on('close', () => sockets.delete(s)); });
  server.on('upgrade', (req, s) => upgrade(req, s, p, req.url === '/v1/realtime' ? model : cdp));
  server.listen(0, '127.0.0.1'); await once(server, 'listening');
  t.after(async () => {
    const closed = new Promise(resolve => server.close(resolve));
    for (const s of sockets) s.destroy();
    await closed;
    rmSync(root, { recursive: true, force: true });
  });
  p.origin = 'http://127.0.0.1:' + server.address().port;
  p.cdpWsUrl = 'ws://127.0.0.1:' + server.address().port + '/devtools/page/p';
  return p;
}

async function session(p, { topology = http, arenaPreset = 'cards', min = 1, forbiddenSecrets = [], ...opts } = {}) {
  const outDir = join(p.root, 'session'), { pinFilePath } = p;
  const custodian = createExternalPinCustodian({ pinFilePath }), auditOpts = strict(min);
  const driver = createAttestedGameplayDriver({ model: 'test', cdpWsUrl: p.cdpWsUrl, topology, arenaPreset, targetChangedMoves: min || 1, ...opts });
  const preset = ARENA_PRESETS[arenaPreset];
  let summary, observed = false;
  const result = await runTurnkeyLiveGameplaySession({ outDir, upstreamOrigin: p.origin, topology, model: 'test',
    game: preset.game, htmlPath: here('../../../' + preset.htmlPath), urlQuery: preset.urlQuery, auditOpts, forbiddenSecrets,
    executeBrowserRun: async ctx => { summary = await driver(ctx); },
    onManifestSealed(info) {
      assert(!existsSync(join(outDir, 'bundle.json')));
      custodian.onManifestSealed(info);
      observed = custodian.readPin(outDir).manifestSha256 === info.manifestSha256;
    } });
  const replay = () => verifyExternallyPinnedSession({ outDir, pinFilePath, auditOpts, forbiddenSecrets });
  const verified = replay();
  assert(observed && result.ok && verified.ok, JSON.stringify([result.provenanceResult?.violations, verified.violations]));
  assert(verified.attestation.complete);
  assert.equal(verified.metrics.unattributedCdpInputCount, 0);
  assert.equal(verified.traceSha256, result.provenanceResult.metrics.traceSha256);
  const bundle = json(result.files.bundle);
  assert.ok(bundle.trace.steps.every(s => !s.inferred));
  return { result, summary, bundle, custodian, replay, verified, outDir };
}

test('discover a page or PUT a blank target and reject redirects and external addresses', async t => {
  const p = await peer(t);
  const discover = () => discoverCdpPageWsUrl({ cdpHttpOrigin: p.origin });
  assert.equal(await discover(), p.cdpWsUrl);
  p.blank = true;
  assert.equal(await discover(), p.cdpWsUrl);
  assert.equal(p.created, 'PUT');
  for (const cdpHttpOrigin of ['http://192.0.2.1', 'http://user@localhost', 'http://127.0.0.1/a', 'file:///']) {
    await assert.rejects(discoverCdpPageWsUrl({ cdpHttpOrigin, fetchFn: assert.fail }));
  }
  await assert.rejects(discoverCdpPageWsUrl({ cdpHttpOrigin: p.origin, fetchFn: async (url, opts) => {
    assert.equal(opts.redirect, 'error');
    return { ok: true, json: () => [{ type: 'page', webSocketDebuggerUrl: 'ws://127.evil.invalid/page' }] };
  } }));
  await assert.rejects(connectRawCdpSession({ cdpWsUrl: 'ws://user@localhost/devtools/page/p' }));
});

test('raw CDP handles fragmentation, ping, all length forms, per-call failure and clean close', async t => {
  const p = await peer(t);
  const port = await connectRawCdpSession({ cdpWsUrl: p.cdpWsUrl, timeoutMs: 800 });
  try {
    assert.deepEqual(p.calls.slice(0,2), ['Page.enable','Runtime.enable']);
    await port.navigate('about:blank');
    const inputs = ['one','x'.repeat(300), 'λ'.repeat(40000)];
    assert.deepEqual(await Promise.all(inputs.map(port.evaluateJson)), inputs);
    assert.equal(await port.captureScreenshot(), 'data:image/png;base64,' + png[0]);
    await port.sendCdp('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Q' });
    assert.equal(p.inputs.length, 1);
    await assert.rejects(port.sendCdp('Missing'));
    await assert.rejects(port.sendCdp('Ignore'));
    assert.equal(await port.evaluateJson('still alive'), 'still alive');
  } finally { await port.close(); }
  assert.ok(p.pongs >= 6 && p.closes === 1);
});

test('duplex on two real WebSockets has five strictly bound moves, PCM, video and correlated outputs', async t => {
  const p = await peer(t, { duplicate: true, propose: i => key(i % 2 ? 'ArrowUp' : 'ArrowDown') });
  const { bundle, verified, summary } = await session(p, { topology: duplex, min: 5 });
  assert.equal(summary.changedMoves, 5);
  assert.equal(verified.metrics.changedMoves, 5);
  assert.ok(verified.metrics.minObservedCaptureGapMs >= 556);
  assert.equal(verified.metrics.boundCdpInputCount, 10);
  assert.deepEqual(p.inputs.filter(e => e.params.type === 'keyDown').map(e => e.params.key),
    ['ArrowDown','ArrowUp','ArrowDown','ArrowUp','ArrowDown']);
  assert.equal(verified.latencies.count, 5);
  assert.equal(p.frames[0].session.tools[0].name, 'act');
  assert.ok(!p.frames.some(m => m.type === 'input.text.append'));
  const replies = p.frames.filter(m => m.type === 'conversation.item.create');
  const asks = p.frames.filter(m => m.type === 'input_audio_buffer.append');
  assert.equal(replies.length, 5); assert.equal(asks.length, 5);
  for (const [i, frame] of asks.entries()) {
    assert.equal(frame.video_frames.length, 1);
    assert.ok(frame.audio.length && Buffer.from(frame.audio, 'base64').length % 2 === 0);
    assert.equal(replies[i].item.call_id, 'c' + i);
    assert.equal(replies[i].item.type, 'function_call_output');
    assert.equal(bundle.decisions[i].receipt.status, 'ok');
  }
});

test('two-stage HTTP boot and five drags use an independently captured prior frame', async t => {
  const p = await peer(t, {
    propose: i => i ? { do: 'drag', targetLabel: 'board', to: [200,120] } : { do: 'click', targetLabel: 'grid' },
    ground: i => ({ point: i ? [200,240] : [480,20] }),
  });
  const { summary, verified, bundle } = await session(p, { arenaPreset: '2048', min: 5, grounderModel: 'locate' });
  assert.equal(summary.changedMoves, 5);
  assert.equal(p.captures, 7); assert.equal(p.chats.length, 12);
  assert.equal(verified.metrics.changedMoves, 6);
  assert.equal(verified.latencies.count, 12);
  assert.equal(bundle.trace.steps.filter(s => s.action.do === 'drag').length, 5);
  assert.equal(bundle.trace.steps[0].action.do, 'click');
  const shots = bundle.cdpEvents.filter(e => e.method === 'Page.captureScreenshot');
  for (const [i, binding] of bundle.bindings.entries()) {
    const [planner, ground] = p.chats.slice(i*2);
    assert.equal(planner.images.length, 2);
    assert.deepEqual(ground.images, [planner.images[0]]);
    assert.equal(binding.beforeCaptureSeq, shots[i].cdpSeq);
    assert.equal(binding.captureSeq, shots[i+1].cdpSeq);
    assert.ok(shots[i+1].atMonoNs - shots[i].atMonoNs >= 556000000);
    if (i) assert.equal(planner.images[1], p.chats[i*2-2].images[0]);
  }
});

test('ordered burst shares the reply while each attempt owns its complete gesture and receipt', async t => {
  const p = await peer(t, { propose: () => ({ burst: [key('ArrowLeft'), { do: 'click', x: 7, y: 20 }, key('ArrowDown')] }) });
  const { bundle: b, summary } = await session(p, { min: 3 });
  const distinct = k => new Set(b.decisions.map(d => d[k])).size;
  assert.equal(summary.turns, 1);
  assert.equal(distinct('replySeq'), 1);
  assert.equal(distinct('decisionId'), 3);
  assert.equal(distinct('attemptId'), 3);
  assert.deepEqual(b.bindings.map(b => b.cdpSeqs.length), [2, 3, 2]);
  for (const [i, d] of b.decisions.entries()) {
    assert.ok(d.receipt.dispatchedToPage && d.receipt.effectOccurred);
    assert.ok(b.bindings[i].cdpSeqs.every(j => b.cdpEvents[j].attemptId === d.attemptId));
  }
});

test('purchase holds and restricted typing send no input and persist no PIN payload', async t => {
  const pin = '7391';
  const p = await peer(t, { controls: [
    { id: 'a', n: 1, x: 10, y: 10, w: 20, h: 20, asks: true, priceAmount: 4.99 },
    { id: 'b', n: 2, focused: true, type: 'password', isPersonal: true },
  ], propose: i => i ? { do: 'type', on: 'b', text: pin } : { do: 'click', on: 'a', approvedCommit: true } });
  const { result, bundle: b } = await session(p, { forbiddenSecrets: [pin], min: 0, maxTurns: 2 });
  assert.deepEqual(b.decisions.map(d => d.authorizedVerdict), ['held', 'refused']);
  assert.ok(b.decisions.every(d => d.attemptId === null));
  assert.equal(p.inputs.length, 0);
  assert.equal(b.decisions[1].action.text, '[REDACTED]');
  assert.ok(b.wireEvents.some(e => e.summary.modelRawReply === '[REDACTED]'));
  for (const path of Object.values(result.files)) {
    const body = text(path);
    assert.ok(!body.includes('"' + pin + '"') && !body.includes('\\"' + pin + '\\"'));
  }
});

test('a late sensitive refusal closes one authorized attempt without dispatch', async t => {
  const p = await peer(t, { controls: [{ x: 17, y: 20, w: 8, h: 10, type: 'password' }], propose: () => ({ do: 'click', x: 18, y: 19 }) });
  const { bundle } = await session(p, { min: 0, maxTurns: 1 });
  const [d] = bundle.decisions;
  assert.equal(d.authorizedVerdict, 'authorized');
  assert.ok(d.preInputRefused && d.attemptId && !d.receipt.dispatchedToPage);
  assert.equal(d.receipt.code, 'REFUSED');
  assert.equal(p.inputs.length, 0);
});

test('host key boundary and structural risks cannot be waived by model flags', async t => {
  const controls = [{ x: 25, y: 18, w: 8, h: 8, priceAmount: 0, name: '○' }];
  const p = await peer(t, { controls, propose: () => ({ burst: [key('F11'), key('Ctrl+X'), { do: 'click', x: 25, y: 18 }] }) });
  const { bundle } = await session(p, { min: 0, maxTurns: 1 });
  assert.deepEqual(bundle.decisions.map(d => d.authorizedVerdict), ['refused','refused','held']);
  assert.equal(p.inputs.length, 0);
});

test('abort during an 800 ms hold delivers one attributed emergency release', async t => {
  const cancel = new AbortController();
  const p = await peer(t, { cancel, propose: () => ({ do: 'key', k: 'ArrowLeft', ms: 800 }) });
  const { bundle, summary } = await session(p, { signal: cancel.signal });
  assert.ok(summary.aborted);
  const releases = bundle.cdpEvents.filter(e => e.isEmergencyRelease);
  assert.equal(releases.length, 1);
  assert.equal(releases[0].params.type, 'keyUp');
  assert.equal(releases[0].attemptId, bundle.decisions[0].attemptId);
  assert.equal(p.inputs.filter(e => e.params.type === 'keyUp').length, 1);
});

test('OpenAI tool calls run through the tracker and an injected decoder', async t => {
  const p = await peer(t, { tools: true, propose: () => ({ do: 'key', k: 'Space' }) });
  const { summary } = await session(p, { decodeLuma: data => {
    assert.ok(data.startsWith('data:image/png;base64,'));
    return Array.from({ length: 256 }, (_, i) => i);
  } });
  assert.equal(summary.uniformReadback, false);
  assert.equal(p.inputs[0].params.code, 'Space');
});test('asynchronous host denials take effect before dispatch', async t => {
  const p = await peer(t);
  await session(p, { min: 0, maxTurns: 1, authorizeControl: async () => false });
  assert.equal(p.inputs.length, 0);
});

test('the pre-audit pin detects a one-byte change to every sealed input, manifest or derived bundle', async t => {
  const p = await peer(t);
  const { custodian, outDir, replay } = await session(p);
  privateFile(p.pinFilePath);
  const pin = custodian.readPin('session');
  assert.deepEqual(custodian.readPin(outDir), pin);
  assert.equal(pin.manifestSha256, replay().manifestSha256);
  assert.throws(() => custodian.onManifestSealed(pin));
  for (const name of ['wire-events','decisions','cdp-events','snapshots','telemetry','manifest','bundle']) {
    const path = join(outDir, name + '.json'), bytes = readFileSync(path);
    privateFile(path);
    const changed = Buffer.from(bytes);
    changed[bytes.length - 1] = 32;
    writeFileSync(path, changed);
    assert.equal(replay().ok, false, name);
    writeFileSync(path, bytes);
  }
  assert.ok(replay().ok);
  const store = json(p.pinFilePath);
  store.sessions[0].chainHeadSha256 = '0'.repeat(64);
  writeFileSync(p.pinFilePath, JSON.stringify(store));
  assert.equal(replay().ok, false);
});

test('custody rejects nested destinations, including aliases through a symlink parent', async t => {
  const p = await peer(t);
  const outDir = join(p.root, 'session'), alias = join(p.root, 'alias');
  mkdirSync(outDir); symlinkSync(outDir, alias, 'dir');
  for (const dir of [alias, outDir]) {
    const pinFilePath = join(dir, 'inner', 'pins.json');
    assert.throws(() => createExternalPinCustodian({ pinFilePath, outDir }));
    const custodian = createExternalPinCustodian({ pinFilePath });
    assert.throws(() => custodian.onManifestSealed({ manifestPath: join(outDir,'manifest.json'),
      manifestSha256: 'a'.repeat(64), chainHeadSha256: 'b'.repeat(64) }));
    assert(!existsSync(pinFilePath));
  }
});

const matrix = p => ({ upstreamOrigin: p.origin, topology: http, model: 'test', arenas: ['2048','cards'],
  pinFilePath: p.pinFilePath, outRootDir: join(p.root,'runs'), auditOpts: strict(1), cdpHttpOrigin: p.origin });
test('sequential arena matrix pins both sessions and reports custom readings as unverified', async t => {
  const p = await peer(t, { propose: (i, mode) => mode === 'catcher' ? { do: 'click', on: 'mode-2048' } : key('ArrowRight') });
  const order = [];
  const result = await runAttestedArenaMatrix({ ...matrix(p), verifiedGpuHost: true, pollGpu: async () => 'Simulated, 999, 32, 512, 1',
    browserPortFactory: name => { order.push(name); return connectRawCdpSession({ cdpWsUrl: p.cdpWsUrl }); } });
  assert.deepEqual(order, ['2048','cards']);
  assert.ok(result.ok, JSON.stringify(result.sessions));
  privateFile(result.evidencePath);
  const report = text(result.evidencePath);
  assert.ok(report.includes('Unverified upstream') && !report.includes('Live GPU upstream'));
  assert.ok(report.includes('32 / 512') && report.includes('p95'));
  for (const s of result.sessions) assert.ok(report.includes(s.manifestSha256) && s.summary.changedMoves === 1);
  const { outDir } = result.sessions[0], path = join(outDir, 'bundle.json'), bundle = json(path);
  bundle.envelope.vllmVersion = 'changed';
  writeFileSync(path, JSON.stringify(bundle, null, 2) + '\n');
  assert.equal(verifyExternallyPinnedSession({ outDir, pinFilePath: p.pinFilePath, auditOpts: strict(1) }).ok, false);
});

test('a mode switch alone cannot satisfy the requested gameplay move count', async t => {
  const p = await peer(t, { propose: () => ({ do: 'click', on: 'mode-2048' }) });
  const result = await runAttestedArenaMatrix({ ...matrix(p), arenas: ['2048'], maxTurns: 1 });
  assert.equal(result.ok, false);
  assert.equal(result.sessions[0].summary.changedMoves, 0);
  assert.ok(text(result.evidencePath).includes('FAIL'));
});

test('CLI serializes results and returns a nonzero status on failed attestation', async t => {
  const p = await peer(t);
  const run = (name, ...args) => new Promise(resolve => execFile(process.execPath, [here('./gameplay_live_custodian_cli.mjs'),
    '--upstream', p.origin, '--topology', http, '--model', 'test', '--arenas','cards', '--cdp-ws', p.cdpWsUrl,
    '--min-moves','1', '--out-dir', join(p.root,name), '--pin-file', join(p.root,name + '.json'), ...args],
    (error, stdout) => resolve({ code: error?.code ?? 0, ...JSON.parse(stdout) })));
  const result = await run('pass');
  assert.ok(result.ok && result.code === 0);
  p.noCatalog = true;
  const failed = await run('fail');
  assert.ok(!failed.ok && failed.code === 1 && failed.sessions[0].ok === false);
  assert.equal((await run('invalid','--unknown')).code, 1);
});

// The only unquoted slash permitted by these sources starts a line comment.
function tokens(src) {
  let code = '', quote = '';
  for (let i = 0; i < src.length; i++) {
    const c = src[i];
    if (quote) {
      if (c === '\\') i++;
      else if (c === quote) quote = '';
      else if (quote === String.fromCharCode(96)) assert(!src.startsWith('$' + '{', i));
    } else if (c === "'" || c === '"' || c === String.fromCharCode(96)) {
      quote = c; code += '#';
    } else if (src.startsWith('//', i)) {
      i = src.indexOf('\n', i); assert(i >= 0);
    } else {
      assert(c !== '/' && c !== '\\');
      if (c.trim()) code += c;
    }
  }
  assert.equal(quote, '');
  return code;
}
test('three source files meet the syntax, license, size, static import and lexical contracts', () => {
  const names = ['browser_driver','custodian_cli','browser_driver.test'].map(s => './gameplay_live_' + s + '.mjs');
  const builtins = ['assert/strict','child_process','crypto','events','fs','http','net','os','path','test','url'].map(n => 'node:' + n);
  const web = ['lib/luma','lib/surface_driver','lib/identity_scope','models/verifier_envelope','tasks/job/game_input_cdp'];
  const modules = ['gpu_telemetry','live_proxy','live_provenance','live_session_harness'].map(n => './gameplay_' + n + '.mjs');
  const allowed = [...builtins, ...modules, ...web.map(n => '../../../apps/vlive/web/' + n + '.mjs'), ...names.slice(0,2)];
  for (const [i, name] of names.entries()) {
    const src = text(here(name)), code = tokens(src);
    assert(src.startsWith('// SPDX-License-Identifier: Apache-2.0\n// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project\n'));
    assert(src.endsWith('\n') && src.split('\n').length - 1 <= [340,240,445][i], name);
    execFileSync(process.execPath, ['--check', here(name)]);
    for (const token of ['Reg'+'Exp','.ma'+'tch(','.ma'+'tchAll(','.se'+'arch(','requ'+'ire(','imp'+'ort(','ev'+'al(','new'+'Function(']) {
      assert(!code.includes(token), token);
    }
    const sources = src.split('\n').filter(s => s.includes(" from '") && s.endsWith("';"));
    assert.equal(code.replaceAll('import.meta','').split('import').length - 1, sources.length);
    for (const line of sources) assert(allowed.some(m => line.endsWith(" from '" + m + "';")), line);
  }
});
