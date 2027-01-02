// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Every server, browser page and GPU in this file is simulated. The Part 9 recorder, custodian and verifier are the real ones.
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { chmodSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { delimiter, join } from 'node:path';
import test, { after, before } from 'node:test';
import { fileURLToPath } from 'node:url';
import { runAttestedArenaMatrix } from './gameplay_live_custodian_cli.mjs';
import { preflightLiveTopology, probeHttpModelEndpoint, probeRealtimeDuplexEndpoint } from './v24_live_gpu_preflight.mjs';
import { compilePr12364EvidenceMarkdown, verifyAndClassifyPinnedSessions } from './v24_pr_evidence_compiler.mjs';

const MODEL = 'openbmb/MiniCPM-o-5_5', TOKEN = 'sk-secret-7391';
const CAPS = { supports_image_input: false, optional_input_modalities: ['audio', 'video'], required_input_modalities: [],
  supported_output_modalities: ['text'], supports_model_native_turn_policy: true, function_call_output_continuation: 'next_observation' };
const SMI = 'NVIDIA H100, 570.10, 71900, 97887, 88', BASE = 'a'.repeat(40), HEAD = 'b'.repeat(40);
const LIVE = '### Live GPU Attested Sessions', LOOP = '### Deterministic Loopback & Custody-Verified Sessions';
const here = name => fileURLToPath(new URL(name, import.meta.url));
const root = mkdtempSync(join(tmpdir(), 'part10-')), open = new Set();
after(() => { rmSync(root, { recursive: true, force: true }); for (const item of open) item.destroy ? item.destroy() : item.close(); });

function frame(op, data, fin = 128) {
  const body = Buffer.from(data), n = body.length;
  return Buffer.concat([Buffer.from(n < 126 ? [op | fin, n] : [op | fin, 126, n >> 8, n & 255]), body]);
}
const text = value => frame(1, JSON.stringify(value));
// One simulated machine: an HTTP model list, a realtime socket and a browser's page list.
async function serve({ models = [MODEL], http, script, caps = CAPS, accept, status } = {}) {
  const peer = { requests: [], messages: [], closeCode: null, unmasked: 0 };
  const server = createServer((req, res) => {
    peer.requests.push(req); if (http) return http(req, res);
    const pages = [{ type: 'page', webSocketDebuggerUrl: peer.origin.replace('http', 'ws') + '/devtools/page/1' }];
    const value = { '/v1/models': { data: models.map(id => ({ id })) }, '/json/list': pages }[req.url];
    res.writeHead(value ? 200 : 404).end(JSON.stringify(value));
  });
  const answer = ({ type, session }, socket) => {
    if (type === 'session.close') return socket.write(text({ type: 'session.closed', reason: 'closed' }));
    const bytes = Buffer.from(JSON.stringify({ type: 'session.created', session: { id: 'duplex-1', model: session.model, capabilities: caps } }));
    // Cut the reply at a frame border and in the middle of a TCP write, with a ping in between.
    socket.write(Buffer.concat([frame(1, bytes.subarray(0, 9), 0), frame(9, 'hi'), frame(0, bytes.subarray(9)).subarray(0, 7)]));
    setTimeout(() => socket.write(frame(0, bytes.subarray(9)).subarray(7)), 5);
  };
  server.on('upgrade', (req, socket) => {
    peer.requests.push(req); peer.closed = new Promise(done => socket.on('close', done));
    if (status) return socket.end('HTTP/1.1 ' + status + '\r\nContent-Length: 0\r\n\r\n');
    const digest = createHash('sha1').update(req.headers['sec-websocket-key'] + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
    socket.write('HTTP/1.1 101 OK\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ' + (accept ?? digest) + '\r\n\r\n');
    let buffer = Buffer.alloc(0);
    socket.on('error', () => {}).on('end', () => socket.end()).on('data', chunk => {
      buffer = Buffer.concat([buffer, chunk]);
      while (buffer.length >= 6) {
        const long = (buffer[1] & 127) === 126, n = long ? buffer.readUInt16BE(2) : buffer[1] & 127, at = long ? 8 : 6;
        peer.unmasked += !(buffer[1] & 128); if (buffer.length < at + n) return;
        const body = Buffer.from(buffer.subarray(at, at + n).map((b, i) => b ^ buffer[at - 4 + i % 4])), op = buffer[0] & 15;
        buffer = buffer.subarray(at + n);
        if (op === 8) { peer.closeCode = body.readUInt16BE(0); return void socket.end(frame(8, body)); }
        if (op === 10) peer.pong = body.toString();
        if (op === 1) (script ?? answer)(peer.messages[peer.messages.push(JSON.parse(body)) - 1], socket);
      }
    });
  });
  open.add(server.on('connection', socket => open.add(socket))); await new Promise(ready => server.listen(0, '127.0.0.1', ready));
  const origin = 'http://127.0.0.1:' + server.address().port;
  return Object.assign(peer, { origin, wsUrl: origin.replace('http', 'ws') + '/v1/realtime?duplex=1' });
}
const frozen = value => { assert(Object.isFrozen(value)); Object.values(value).filter(v => v && typeof v === 'object').forEach(frozen); };
function silent(value) { assert(!JSON.stringify(value).includes(TOKEN)); return value; }

test('HTTP probe accepts only the exact model ID', async () => {
  const { origin } = await serve({ models: ['Whisper', MODEL] });
  const hit = await probeHttpModelEndpoint({ origin, expectedModelId: MODEL });
  assert.deepEqual(hit, { ok: true, origin, statusCode: 200, modelIds: ['Whisper', MODEL], matchedModelId: MODEL, reason: '' });
  frozen(hit); assert.equal((await probeHttpModelEndpoint({ origin: origin + '/' })).ok, true);
  for (const expectedModelId of ['MiniCPM-o-5_5', MODEL + '-AWQ', MODEL.toLowerCase(), ' ' + MODEL]) {
    const miss = await probeHttpModelEndpoint({ origin, expectedModelId });
    assert.deepEqual([miss.ok, miss.matchedModelId, miss.reason], [false, '', 'model_mismatch'], expectedModelId);
  }
  assert.equal((await probeHttpModelEndpoint({ origin: (await serve({ models: [] })).origin })).reason, 'no_models');
});

test('HTTP probe follows no redirect and sends nothing to an address that is not a plain http origin', async () => {
  const target = await serve(), from = await serve({ http: (req, res) => res.writeHead(307, { Location: target.origin + '/v1/models' }).end() });
  const { ok, statusCode, reason } = await probeHttpModelEndpoint({ origin: from.origin, expectedModelId: MODEL });
  assert.deepEqual([ok, statusCode, reason], [false, 307, 'redirect_refused']);
  for (const origin of [...['user:', ''].map(user => target.origin.replace('//', '//' + user + TOKEN + '@')), target.origin + '/v1', target.origin + '/?a=1',
    target.origin + '/#a', target.origin.replace('http', 'https'), target.origin.replace('http', 'ws'), 'not a url', '', undefined, null]) {
    const result = silent(await probeHttpModelEndpoint({ origin }));
    assert.deepEqual([result.ok, result.reason, result.origin], [false, 'invalid_origin', ''], String(origin));
  }
  assert.equal(target.requests.length, 0);
});

test('HTTP probe fails closed on silence, a dripping body, errors and unusable lists', async () => {
  const cases = [
    ['timeout', () => {}],
    ['timeout', (req, res) => { const drip = setInterval(() => res.write(' '), 20); res.on('close', () => clearInterval(drip)); }],
    ['http_status', (req, res) => res.writeHead(503).end('{"data":[{"id":"' + MODEL + '"}]}')],
    ...['<html>', '{"models":[]}', '{"data":[{"id":5}]}', '{"data":[{"id":"m"}]}' + ' '.repeat(3e6)].map(body =>
      ['invalid_response', (req, res) => res.end(body)]),
    ['unreachable', (req, res) => res.socket.destroy()],
    ['unreachable', (req, res) => { res.writeHead(200, { 'Content-Length': 999 }).write('{'); setTimeout(() => res.destroy(), 20); }],
  ];
  for (const [reason, http] of cases) {
    const { origin } = await serve({ http }), start = performance.now();
    const result = await probeHttpModelEndpoint({ origin, expectedModelId: MODEL, timeoutMs: 200 });
    assert.deepEqual([result.ok, result.reason, performance.now() - start < 1500], [false, reason, true]);
  }
  await assert.rejects(probeHttpModelEndpoint({ origin: 'http://127.0.0.1:1', timeoutMs: 0 }), RangeError);
});

test('the auth token travels only in its header and never comes back', async () => {
  const echo = await serve({ http: (req, res) => res.writeHead(200).end(JSON.stringify({ data: [{ id: req.headers.authorization ?? 'none' }] })) });
  assert.deepEqual((await probeHttpModelEndpoint({ origin: echo.origin })).modelIds, ['none']);
  assert.deepEqual(silent(await probeHttpModelEndpoint({ origin: echo.origin, authToken: TOKEN })).modelIds, ['Bearer [REDACTED]']);
  assert.equal(echo.requests[1].headers.authorization, 'Bearer ' + TOKEN);
  silent(await probeHttpModelEndpoint({ origin: 'http://127.0.0.1:1', authToken: TOKEN }));
  assert.equal(silent(await probeHttpModelEndpoint({ origin: echo.origin, authToken: TOKEN + '\r\nX: 1' })).reason, 'invalid_auth_token');
  const ws = await serve({ caps: { ...CAPS, supported_output_modalities: [TOKEN], function_call_output_continuation: TOKEN } });
  const made = silent(await probeRealtimeDuplexEndpoint({ wsUrl: ws.wsUrl + '&k=' + TOKEN, modelId: MODEL, authToken: TOKEN }));
  assert(made.ok && ws.requests[0].headers.authorization === 'Bearer ' + TOKEN);
  const bad = await serve({ script: (m, s) => s.write(text({ type: 'error', error: { code: TOKEN, message: TOKEN } })) });
  assert.equal(silent(await probeRealtimeDuplexEndpoint({ wsUrl: bad.wsUrl, modelId: MODEL, authToken: TOKEN })).ok, false);
});

test('duplex probe reads session.created and gives the session back before it closes the socket', async () => {
  const peer = await serve();
  const result = await probeRealtimeDuplexEndpoint({ wsUrl: peer.wsUrl, modelId: MODEL });
  assert.deepEqual(result, { ok: true, wsUrl: peer.wsUrl, modelId: MODEL, sessionReleased: true, errorCode: '', reason: '', capabilities: {
    supportsImageInput: false, optionalInputModalities: ['audio', 'video'], requiredInputModalities: [], supportedOutputModalities: ['text'],
    supportsModelNativeTurnPolicy: true, functionCallOutputContinuation: 'next_observation' } });
  frozen(result); await peer.closed;
  assert.deepEqual(peer.messages, [{ type: 'session.update', session: { model: MODEL, input_audio_format: 'pcm16' } }, { type: 'session.close' }]);
  assert.deepEqual([peer.closeCode, peer.pong, peer.unmasked, peer.requests.length], [1000, 'hi', 0, 1]);
  // A capability that the server leaves out stays unknown. It does not become "no".
  const sparse = await serve({ caps: { required_input_modalities: ['audio'] } });
  const { capabilities } = await probeRealtimeDuplexEndpoint({ wsUrl: sparse.wsUrl, modelId: 'long/'.repeat(99) });
  assert.deepEqual([capabilities.supportsImageInput, capabilities.functionCallOutputContinuation], [null, null]);
  assert.equal(sparse.messages[0].session.model, 'long/'.repeat(99));
});

test('duplex probe fails closed on errors, bad frames, bad handshakes and silence', async () => {
  const send = (...frames) => (m, s) => { if (m.type === 'session.update') s.write(Buffer.concat(frames)); };
  const created = JSON.stringify({ type: 'session.created', session: { capabilities: CAPS } });
  const cases = [
    ['server_error', { script: send(text({ type: 'error', error: { code: 'resource_exhausted' } }), text(JSON.parse(created))) }],
    ['timeout', { script: () => {} }], ['timeout', { script: send(text({ type: 'session.updated', session: { capabilities: CAPS } })) }],
    ['missing_capabilities', { script: send(text({ type: 'session.created', session: { model: MODEL } })) }],
    ...[frame(1, '{oops'), frame(1, '[]'), frame(2, created), frame(0, created), frame(1 | 64, created), Buffer.from([129, 130, 0, 0, 0, 0, 123, 125]),
      frame(1, Buffer.from(created.replace('text', 'te\xfft'), 'latin1')), Buffer.from([129, 127, 255, 255, 255, 255, 255, 255, 255, 255]),
    ].map(bytes => ['malformed_frame', { script: send(bytes) }]),
    ['connection_closed', { script: (m, s) => s.end(frame(8, [3, 240])) }], ['connection_closed', { script: (m, s) => s.destroy() }],
    ['invalid_handshake', { accept: 'AAAA' }], ['http_status', { status: '401 Unauthorized' }],
    ['redirect_refused', { status: '302 Found\r\nLocation: ws://127.0.0.1:1/' }],
  ];
  for (const [i, [reason, options]] of cases.entries()) {
    const peer = await serve(options);
    const result = await probeRealtimeDuplexEndpoint({ wsUrl: peer.wsUrl, modelId: MODEL, timeoutMs: 250 });
    assert.deepEqual([result.ok, result.reason, result.capabilities], [false, reason, null], 'case ' + i);
    assert.equal(result.errorCode, i ? '' : 'resource_exhausted'); await peer.closed;
  }
  const target = await serve();
  for (const wsUrl of [target.wsUrl.replace('//', '//user:' + TOKEN + '@'), target.origin, target.wsUrl + '#a', 'nonsense', undefined]) {
    assert.equal(silent(await probeRealtimeDuplexEndpoint({ wsUrl, modelId: MODEL })).reason, 'invalid_url');
  }
  assert.equal(target.requests.length, 0);
});

// A shell script with the name nvidia-smi goes first on PATH. It prints `csv`, fails when `csv` is null, and is missing without `csv`.
async function withSmi(csv, run) {
  const bin = mkdtempSync(join(root, 'bin-')), saved = process.env.PATH;
  const body = csv ? "printf '%s\\n' '" + csv.split('\n').join("' '") + "'" : csv === null ? 'exit 9' : '';
  if (csv !== undefined) writeFileSync(join(bin, 'nvidia-smi'), '#!/bin/sh\n' + body + '\n', { mode: 0o755 });
  process.env.PATH = csv === undefined ? bin : bin + delimiter + saved;
  try { return await run(); } finally { process.env.PATH = saved; }
}
const reasons = report => report.failures.map(f => f.role + ':' + f.reason);
const fake = async () => 'Simulated GPU, 1.0, 71900, 97887, 80';
test('minicpm_duplex needs audio and video input and the right model on the duplex port', async () => {
  const run = (duplexWsUrl, duplex = MODEL) => preflightLiveTopology({ topology: 'minicpm_duplex', requireLiveGpu: false,
    runNvidiaSmi: fake, timeoutMs: 1000, endpoints: { duplexWsUrl, expectedModels: { duplex } } });
  const pass = await run((await serve()).wsUrl), split = { ...CAPS, optional_input_modalities: ['video'], required_input_modalities: ['audio'] };
  assert.deepEqual([pass.ok, pass.reason, pass.failures, pass.topology], [true, '', [], 'minicpm_duplex']);
  assert(new Date(pass.checkedAtIso).toISOString() === pass.checkedAtIso); frozen(pass);
  assert.equal((await run((await serve({ caps: split })).wsUrl)).ok, true);
  for (const optional_input_modalities of [['audio'], ['video'], ['audio', 'video_frames'], 'audio video']) {
    const peer = await serve({ caps: { ...CAPS, supports_image_input: true, optional_input_modalities } });
    assert.deepEqual(reasons(await run(peer.wsUrl)), ['duplex:missing_input_modality']);
  }
  // In the hybrid setup the planner sees the page, so audio is enough for the duplex model.
  const heard = await serve({ caps: { ...CAPS, optional_input_modalities: ['audio'] } }), endpoints = { duplexWsUrl: heard.wsUrl, plannerOrigin: heard.origin };
  assert((await preflightLiveTopology({ topology: 'minicpm_hybrid', endpoints, requireLiveGpu: false, runNvidiaSmi: fake })).ok);
  // The simulated server repeats the requested name in session.created, as vLLM-Omni does. Only its model list shows the truth.
  assert.deepEqual(reasons(await run((await serve({ models: ['other'] })).wsUrl)), ['duplex:model_mismatch']);
});

test('each topology needs all of its endpoints and reports every broken one', async () => {
  const duplex = await serve(), [planner, grounder, listener] = await Promise.all(['P', 'G', 'L'].map(id => serve({ models: [id] })));
  const all = { duplexWsUrl: duplex.wsUrl, plannerOrigin: planner.origin, grounderOrigin: grounder.origin, listenerOrigin: listener.origin };
  const expectedModels = { duplex: MODEL, planner: 'P', grounder: 'G', listener: 'L' };
  const run = (topology, endpoints) => preflightLiveTopology({ topology, endpoints, requireLiveGpu: false, runNvidiaSmi: fake, timeoutMs: 1000 });
  const needs = { minicpm_duplex: ['duplex'], minicpm_hybrid: ['duplex', 'planner'], http_trio: ['planner', 'grounder', 'listener'], single_http: ['planner'] };
  const field = role => role + (role === 'duplex' ? 'WsUrl' : 'Origin');
  for (const [topology, roles] of Object.entries(needs)) {
    const endpoints = { ...Object.fromEntries(roles.map(role => [field(role), all[field(role)]])), expectedModels };
    assert.deepEqual((await run(topology, endpoints)).endpoints.map(e => e.ok), roles.map(() => true), topology);
    for (const role of roles) {
      assert.deepEqual(reasons(await run(topology, { ...endpoints, [field(role)]: undefined })), [role + ':missing_endpoint']);
      assert.deepEqual(reasons(await run(topology, { ...endpoints, expectedModels: { ...expectedModels, [role]: 'X' } })), [role + ':model_mismatch']);
    }
  }
  const broken = await run('http_trio', { ...all, duplexWsUrl: undefined, grounderOrigin: 'http://127.0.0.1:1', listenerOrigin: planner.origin, expectedModels });
  assert.deepEqual(reasons(broken), ['grounder:unreachable', 'listener:model_mismatch']);
  for (const topology of ['toString', 'other', undefined]) assert.deepEqual(reasons(await run(topology, all)), ['topology:unknown_topology']);
});

test('an injected GPU reading passes a rehearsal and always fails a live check', async () => {
  const duplex = await serve(), http = await serve();
  const endpoints = { duplexWsUrl: duplex.wsUrl, plannerOrigin: http.origin, grounderOrigin: http.origin, listenerOrigin: http.origin };
  for (const topology of ['minicpm_duplex', 'minicpm_hybrid', 'http_trio']) {
    const run = more => preflightLiveTopology({ topology, endpoints, runNvidiaSmi: fake, ...more });
    const { ok, gpu } = await run({ requireLiveGpu: false });
    assert.deepEqual([ok, gpu], [true, { ok: true, gpuVerified: false, telemetrySource: 'custom_runner', deviceCount: 1,
      totalMemoryMiB: 97887, usedMemoryMiB: 71900, models: ['Simulated GPU'], drivers: ['1.0'] }]);
    for (const more of [{ requireLiveGpu: true }, {}]) {
      const live = await withSmi(SMI, () => run(more)); // A working nvidia-smi doesn't rescue an injected reading.
      assert.deepEqual([live.ok, live.reason, live.gpu.gpuVerified, live.failures.length], [false, 'unverified_gpu_inventory', false, 1]);
    }
  }
});

test('a live check runs nvidia-smi itself and refuses missing, failing, empty and idle GPUs (simulated executable)', async () => {
  const { origin } = await serve();
  const run = (plannerOrigin = origin) => preflightLiveTopology({ topology: 'single_http', endpoints: { plannerOrigin }, timeoutMs: 4000 });
  const two = await withSmi(SMI + '\nNVIDIA H100, 570.10, 100, 97887, 0', run);
  assert.deepEqual([two.ok, two.gpu], [true, { ok: true, gpuVerified: true, telemetrySource: 'nvidia_smi', deviceCount: 2,
    totalMemoryMiB: 195774, usedMemoryMiB: 72000, models: ['NVIDIA H100'], drivers: ['570.10'] }]);
  for (const csv of [undefined, null, '', 'No devices were found', 'H100, 1, 0, 0, 0', 'H100, 1, [N/A], 97887, 0']) {
    const report = await withSmi(csv, run);
    assert.deepEqual([report.ok, report.reason, report.gpu.gpuVerified, report.gpu.telemetrySource], [false, 'unverified_gpu_inventory', false, 'unavailable']);
  }
  assert.deepEqual(reasons(await withSmi('NVIDIA H100, 570.10, 3, 97887, 0', run)), ['gpu:no_model_on_gpu']);
  // This machine's GPU says nothing about a server on another machine (192.0.2.1 is reserved for documentation).
  assert.deepEqual(reasons(await withSmi(SMI, () => run('http://192.0.2.1:8098'))), ['planner:not_on_gpu_host']);
});

test('a browser check leaves an open page alone and refuses a dead or remote browser', async () => {
  const peer = await serve();
  const run = cdpOrigin => preflightLiveTopology({ topology: 'single_http', requireLiveGpu: false, runNvidiaSmi: fake, timeoutMs: 1000,
    endpoints: { plannerOrigin: peer.origin, cdpOrigin } });
  assert.deepEqual((await run(peer.origin)).endpoints.map(e => [e.role, e.ok]), [['planner', true], ['cdp', true]]);
  assert.deepEqual(peer.requests.map(r => r.method + r.url).sort(), ['GET/json/list', 'GET/v1/models']);
  const bad = ['http://127.0.0.1:1', 'http://192.0.2.1:9222', 'http://user:' + TOKEN + '@127.0.0.1'];
  for (const cdpOrigin of bad) assert.deepEqual(reasons(silent(await run(cdpOrigin))), ['cdp:cdp_unavailable']);
});

// A simulated page for the real Part 9 driver. Each key press moves the board once.
function page() {
  let moves = 0, shots = 0;
  return { navigate: async () => {}, close: async () => {},
    evaluateJson: async code => code.includes('querySelectorAll') ? [] : { mode: '2048', score: moves * 10, moves, stateSig: 's' + moves },
    captureScreenshot: async () => 'data:image/png;base64,' + Buffer.from('shot-' + shots++).toString('base64'),
    sendCdp: async (method, params) => { if (params.type === 'keyDown') moves++; return {}; } };
}
const EVIL = 'evil|`model`\r\n| a | b |<b>', ledger = { pinFilePath: join(root, 'custody', 'pins.json') };
const folder = name => join(root, name === '2048' ? 'live' : 'runs', name);
const entry = sessionName => ({ sessionName, sessionDir: folder(sessionName), expectedGitSha: HEAD });
async function record(arenas, { model = 'scripted', ...opts }, pinFilePath = ledger.pinFilePath, outRootDir = join(root, 'runs')) {
  const { origin } = await serve({ http: (req, res) => req.resume().on('end', () => {
    const answer = { id: 'r', model, choices: [{ message: { content: JSON.stringify({ do: 'key', key: 'ArrowUp' }) } }] };
    if (req.url === '/v1/realtime/capabilities') return res.writeHead(404).end();
    res.writeHead(200).end(JSON.stringify(req.url === '/v1/models' ? { data: [{ id: model }] } : answer));
  }) });
  const result = await runAttestedArenaMatrix({ upstreamOrigin: origin, topology: 'qwen3_molmo_http', model, arenas, pinFilePath, outRootDir,
    auditOpts: { minChangedMoves: 1 }, baseSha: BASE, headSha: HEAD, browserPortFactory: page, ...opts });
  assert(result.ok, JSON.stringify(result.sessions));
}
before(async () => {
  await record(['cards', 'tactical'], { model: EVIL, verifiedGpuHost: true, pollGpu: fake });
  await withSmi(SMI, () => record(['2048'], { verifiedGpuHost: true }, ledger.pinFilePath, join(root, 'live')));
});
const classify = (names, more) => verifyAndClassifyPinnedSessions({ ...ledger, sessionEntries: names.map(entry), minChangedMoves: 1, ...more });
const compile = (report, more) => compilePr12364EvidenceMarkdown(report, { baseSha: BASE, headSha: HEAD, ...more });
const part = (md, heading) => md.split('\n' + heading + '\n')[1].split('\n###')[0];
const why = report => report.sessions.map(s => s.evidenceClass + ':' + s.reasons[0]);
test('two pinned Part 9 loopback sessions verify, never appear as live, and refuse a live claim', async () => {
  const report = classify(['cards', 'tactical']); frozen(report);
  assert.deepEqual([report.ok, report.totalSessions, report.liveGpuCount, report.loopbackCount, report.rejectedCount], [true, 2, 0, 2, 0]);
  for (const s of report.sessions) {
    assert.deepEqual([s.evidenceClass, s.telemetrySource, s.unattributedCdpInputCount, s.inferredDecisionCount, s.changedMoves, s.boundCdpInputCount],
      ['deterministic_loopback_verified', 'custom_injected', 0, 0, 1, 2]);
  }
  const md = compile(report), live = part(md, LIVE), loop = part(md, LOOP);
  assert.equal(live.trim(), '_None in this bundle (deferred / loopback-only run)._');
  assert(loop.includes('| cards |') && loop.includes('| tactical |'));
  assert(md.includes(BASE + '..' + HEAD) && md.includes(createHash('sha256').update(readFileSync(ledger.pinFilePath)).digest('hex')));
  for (const s of report.sessions) assert(md.includes(s.manifestSha256) && loop.includes(s.manifestSha256.slice(0, 12)));
  for (const column of ['Telemetry Source', 'Manifest SHA-256 (prefix)', 'Terminal Wire Hash (prefix)', 'Bound CDP Inputs',
    'Unattributed Inputs', 'Changed Moves', 'p50 / p95 Request Latency (ms)']) assert(loop.includes('| ' + column + ' |'), column);
  // The recordings hold an invented GPU with 97887 MiB. A live claim is still refused.
  assert.equal(JSON.parse(readFileSync(join(folder('cards'), 'telemetry.json'))).vramTotalMiB, 97887); assert.equal(classify([]).ok, false);
  for (const names of [['cards', 'tactical'], ['2048', 'cards'], []]) {
    assert.throws(() => compile(classify(names), { requireAllLiveGpu: true }), { message: 'Live GPU evidence is required, but only ' +
      (names[0] === '2048' ? 1 : 0) + ' of ' + names.length + ' sessions have it' });
  }
  // Counts that disagree with the sessions can't smuggle a claim through.
  assert.throws(() => compile({ ...classify(['cards']), liveGpuCount: 1, loopbackCount: 0 }),
    { message: 'The counts in the audit report do not match its sessions' });
});

test('only an nvidia-smi reading on a confirmed, loaded GPU host counts as live (simulated executable)', async () => {
  const report = classify(['2048', 'cards']);
  assert.deepEqual([report.sessions[0].evidenceClass, report.liveGpuCount, report.loopbackCount], ['live_gpu_attested', 1, 1]);
  const md = compile(report), live = part(md, LIVE), loop = part(md, LOOP);
  assert(live.includes('| 2048 |') && live.includes('NVIDIA H100') && !live.includes('cards') && loop.includes('| cards |') && !loop.includes('2048'));
  assert(compile(classify(['2048']), { requireAllLiveGpu: true }).includes('_None in this bundle._'));
  // The same reading without the host confirmation, and an idle GPU with it, both stay out of the live table.
  for (const [i, [csv, opts]] of [[SMI, {}], ['NVIDIA H100, 570.10, 3, 97887, 0', { verifiedGpuHost: true }]].entries()) {
    const pinFilePath = join(root, 'other-' + i, 'pins.json'), out = join(root, 'other-' + i, 'runs');
    await withSmi(csv, () => record(['cards'], opts, pinFilePath, out));
    const other = classify([], { pinFilePath, sessionEntries: [{ sessionName: 'cards', sessionDir: join(out, 'cards') }] });
    assert.deepEqual([other.liveGpuCount, other.loopbackCount], [0, 1]);
  }
});

const cli = (...args) => {
  const all = [here('./v24_pr_evidence_compiler.mjs'), '--pin-file', ledger.pinFilePath, ...args];
  const { status, output } = spawnSync(process.execPath, all, { encoding: 'utf8' });
  return output.with(0, status);
};
const pick = name => ['--session', name + '=' + folder(name)];
test('one changed byte or loosened permission rejects the session and the CLI exits 1', async () => {
  const dir = folder('cards'), restore = (path, loose, tight) => {
    for (const mode of [loose, tight]) { chmodSync(path, mode); assert.equal(classify(['cards']).ok, mode === tight); }
  };
  for (const name of ['wire-events', 'cdp-events', 'snapshots', 'decisions', 'telemetry', 'manifest', 'bundle']) {
    const path = join(dir, name + '.json'), bytes = readFileSync(path);
    for (const at of [Math.floor(bytes.length * 0.5), bytes.length - 1]) {
      writeFileSync(path, bytes.map((byte, i) => i === at ? byte ^ 1 : byte));
      const report = classify(['cards', 'tactical']);
      assert.deepEqual([report.ok, report.rejectedCount, report.sessions[0].evidenceClass], [false, 1, 'rejected'], name);
    }
    const [code, out, err] = cli(...pick('cards'), '--min-moves', '1');
    assert.deepEqual([code, out, JSON.parse(err).ok, JSON.parse(err).sessions[0].evidenceClass], [1, '', false, 'rejected'], name);
    writeFileSync(path, bytes); restore(path, 0o644, 0o600);
  }
  restore(dir, 0o755, 0o700);
});

test('unpinned, repeated, too short and wrong-commit sessions are rejected', async () => {
  assert.deepEqual(why(classify(['cards'], { minChangedMoves: undefined })), ['rejected:INSUFFICIENT_GENUINE_MOVES']);
  assert.deepEqual(why(classify(['cards'], { strict: false })), ['deterministic_loopback_verified:TELEMETRY_NOT_FROM_NVIDIA_SMI']);
  const cards = entry('cards'), reject = (...sessionEntries) => why(classify([], { sessionEntries })).at(-1);
  assert.equal(reject({ ...cards, expectedGitSha: BASE }), 'rejected:GIT_SHA_MISMATCH');
  assert.equal(reject(cards, cards), 'rejected:DUPLICATE_SESSION');
  assert.equal(reject({ ...cards, sessionDir: folder('tactical') }), 'rejected:MANIFEST_DIGEST_MISMATCH');
  for (const sessionName of [cards.sessionDir, 'nobody', undefined]) assert.equal(reject({ ...cards, sessionName }), 'rejected:EXTERNAL_PIN_MISMATCH');
  // Without a pinned bundle digest, an edited bundle could promote an invented GPU to a live one. Part 9 alone accepts it.
  const saved = [ledger.pinFilePath, ...['bundle.json', 'LIVE_EVIDENCE.md'].map(n => join(cards.sessionDir, n))].map(p => [p, readFileSync(p)]);
  const pins = JSON.parse(saved[0][1]), bundle = JSON.parse(saved[1][1]);
  delete pins.sessions[0].bundleSha256; Object.assign(bundle.envelope, { originKind: 'live_gpu_upstream', telemetrySource: 'nvidia_smi' });
  writeFileSync(saved[0][0], JSON.stringify(pins));
  writeFileSync(saved[1][0], JSON.stringify(bundle, null, 2) + '\n'); rmSync(saved[2][0]);
  assert.equal(reject(cards), 'deterministic_loopback_verified:BUNDLE_NOT_PINNED');
  for (const [path, bytes] of saved) writeFileSync(path, bytes, { mode: 0o600 });
  assert.equal(classify(['cards']).ok, true);
});

test('hostile names stay inside their table cell', async () => {
  const report = classify(['cards', '2048']);
  const rename = s => ({ ...s, sessionName: EVIL, game: '</table>\u0000\u2028' + EVIL, gpuModel: EVIL });
  for (const md of [compile(report), compile({ ...report, sessions: report.sessions.map(rename) }, { baseSha: EVIL, headSha: EVIL })]) {
    assert(!md.includes('`model`') && !md.includes('<b>') && !md.includes('\r') && !md.includes('\u0000') && !md.includes('\u2028'));
    for (const heading of [LIVE, LOOP]) {
      const widths = part(md, heading).split('\n').filter(line => line.startsWith('|')).map(row => row.split('|').length);
      assert.deepEqual(widths, Array(3).fill(widths[0]));
    }
  }
});

test('the CLI prints Markdown on success and only JSON diagnostics on failure', async () => {
  const shas = ['--base-sha', BASE, '--head-sha', HEAD, '--min-moves', '1'];
  assert.deepEqual(cli(...pick('cards'), ...pick('2048'), ...shas), [0, compile(classify(['cards', '2048'])), '']);
  assert.equal(cli(...pick('2048'), ...shas, '--require-live-gpu')[0], 0);
  symlinkSync(here('./v24_pr_evidence_compiler.mjs'), join(root, 'link.mjs')); // A silent exit 0 through a link would look like a pass.
  assert.equal(spawnSync(process.execPath, [join(root, 'link.mjs')]).status, 1);
  for (const args of [[...pick('cards'), ...shas, '--require-live-gpu'], pick('cards'), shas, ['--session', 'cards'], [...pick('cards'), '--what'],
    [...pick('cards'), '--min-moves', '0'], [...pick('cards'), '--min-moves', '1', '--head-sha', BASE], [...pick('cards'), ...shas, '--base-sha', BASE]]) {
    const [code, out, err] = cli(...args);
    assert.deepEqual([code, out, JSON.parse(err).ok], [1, '', false], args.join(' '));
  }
});

// Runs in a child process, where Node lends its own JavaScript parser. It lists the regexes and the imports of each file.
const SCAN = `const { parse } = require('internal/deps/acorn/acorn/dist/acorn');
const files = JSON.parse(require('fs').readFileSync(0, 'utf8')), out = {}, is = (n, ...names) => names.includes(n?.name ?? n?.value);
for (const [name, source] of Object.entries(files)) {
  const { hits, imports } = out[name] = { hits: [], imports: [] };
  (function walk(n) {
    if (typeof n?.type !== 'string') return void (Array.isArray(n) && n.forEach(walk));
    if (n.regex || ['Identifier', 'Literal'].includes(n.type) && is(n, 'RegExp')) hits.push('regex');
    if (n.type === 'CallExpression' && is(n.callee.property, 'match', 'matchAll', 'search')) hits.push('string regex call');
    if (n.type === 'Property' && is(n.key, 'regex')) hits.push('regex field');
    if (n.type === 'ImportExpression' || n.type === 'CallExpression' && is(n.callee, 'require', 'eval', 'Function')) imports.push('dynamic code');
    if (['ImportDeclaration', 'ExportNamedDeclaration', 'ExportAllDeclaration'].includes(n.type) && n.source) imports.push(n.source.value);
    Object.values(n).forEach(walk);
  })(parse(source, { ecmaVersion: 'latest', sourceType: 'module' }));
}
console.log(JSON.stringify(out));`;

test('source contract: syntax, license, size, imports, and no regex in all 38 files of Parts 1 to 10', () => {
  const limits = { './v24_live_gpu_preflight.mjs': 320, './v24_pr_evidence_compiler.mjs': 320, './v24_live_gpu_preflight.test.mjs': 445 };
  const web = '../../../apps/vlive/web/', list = (start, names, end = '.mjs') => names.split(' ').map(name => start + name + end);
  const parts = list('./gameplay_', 'gpu_telemetry live_provenance live_proxy live_session_harness live_browser_driver live_custodian_cli');
  const names = [...Object.keys(limits), ...parts,
    ...list(web + 'lib/', 'game_keys identity_scope luma surface_bridge_client surface_driver value_semantics'),
    ...list(web, 'models/verifier_envelope tasks/job/game_input_cdp tasks/job/gameplay tasks/job/remote_surface'),
    ...list('../fixtures/', 'card_and_strategy_showcase playable_arcade_showcase tactical_skillshot_arena', '.html'),
    ...list('./', 'gameplay_arena_fixtures gameplay_proof_auditor gameplay_topology_harness nmk_mcp_desktop_drivers nmk_surface_host_daemon'),
    ...list('./', 'nmk_surface_bridge v24_identity_values_codecs', '.test.mjs'), ...list('./gameplay_', 'drag_and_tactical live_browser_driver ' +
      'live_provenance live_session_harness multi_topology primitives proof_auditor surface_driver tracker', '.test.mjs')];
  assert.equal(new Set(names).size, 38);
  const files = { a: 'x = 1 / 2; y = /z/g', b: 'new RegExp("a")', c: 'globalThis["RegExp"]', d: '"a".match(b)', e: 'x = { "regex": 1 }' };
  const planted = Object.keys(files);
  for (const name of names) {
    const source = readFileSync(here(name), 'utf8'), scripts = source.split('<script').slice(1);
    if (!name.endsWith('.html')) files[name] = source;
    else scripts.forEach((s, i) => { files[name + '#' + i] = s.slice(s.indexOf('>') + 1).split('</script>')[0]; });
    assert(!name.endsWith('.html') || scripts.length && !source.includes('pattern='), name);
  }
  const scan = JSON.parse(execFileSync(process.execPath, ['--expose-internals', '-e', SCAN], { input: JSON.stringify(files), maxBuffer: 1e8 }));
  for (const [name, { hits }] of Object.entries(scan)) assert.equal(hits.length, planted.includes(name) ? 1 : 0, name + ': ' + hits);
  const builtins = ['assert/strict', 'child_process', 'crypto', 'fs', 'fs/promises', 'http', 'net', 'os', 'path', 'test', 'url'].map(n => 'node:' + n);
  const allowed = [...builtins, ...parts, web + 'lib/surface_bridge_client.mjs', ...Object.keys(limits).slice(0, 2)];
  for (const [name, limit] of Object.entries(limits)) {
    assert(files[name].startsWith('// SPDX-License-Identifier: Apache-2.0\n// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project\n'));
    assert(files[name].endsWith('\n') && files[name].split('\n').length - 1 <= limit, name);
    assert.deepEqual(scan[name].imports.filter(from => !allowed.includes(from)), [], name);
    execFileSync(process.execPath, ['--check', here(name)]);
  }
});
