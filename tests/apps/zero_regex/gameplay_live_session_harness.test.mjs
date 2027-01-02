// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { createConnection } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { createSharedMonotonicClock, parseNvidiaSmiCsv, createGpuTelemetrySampler, summarizeTurnLatencies,
  sealPreAuditManifest, verifySealedManifest } from './gameplay_gpu_telemetry.mjs';
import { serveOfflineArena, runTurnkeyLiveGameplaySession } from './gameplay_live_session_harness.mjs';
import { GENESIS_HASH } from './gameplay_live_proxy.mjs';
import { verifyLiveProvenanceBundle } from './gameplay_live_provenance.mjs';

const loop = '127.0.0.1', chat = '/v1/chat/completions', secret = 'restricted-demo-input';
const fixture = n => fileURLToPath(new URL('../fixtures/' + n + '.html', import.meta.url));
const arcade = fixture('playable_arcade_showcase'), tactical = fixture('tactical_skillshot_arena');
const csv = used => 'Synthetic GPU, 555.10, ' + used + ', 97871, 81';
const sleep = ms => new Promise(done => setTimeout(done, ms));
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const read = path => readFileSync(path, 'utf8');
const json = path => JSON.parse(read(path));
const image = n => 'data:image/png;base64,' + Buffer.from('frame' + n).toString('base64');
const mismatch = 'MANIFEST_DIGEST_MISMATCH';
function temp(t) {
  const dir = mkdtempSync(join(tmpdir(), 'vlive-p5-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}
async function closed(address) {
  const { port, hostname } = new URL(address);
  const socket = createConnection(Number(port), hostname);
  try {
    const code = await new Promise(resolveCode => {
      socket.once('error', e => resolveCode(e.code));
      socket.once('connect', () => resolveCode('open'));
    });
    assert.equal(code, 'ECONNREFUSED');
  } finally { socket.destroy(); }
}

// A local peer for the small, masked, single-frame text messages in this fixture.
function upgrade(req, socket) {
  const key = req.headers['sec-websocket-key'];
  const accept = createHash('sha1').update(key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
  socket.write('HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Accept: ' + accept + '\r\n\r\n');
  let pending = Buffer.alloc(0), i = 0;
  socket.on('data', chunk => {
    pending = Buffer.concat([pending, chunk]);
    while (pending.length >= 6) {
      const n = pending[1] & 127;
      assert.ok(n < 126 && (pending[1] & 128));
      if (pending.length < 6 + n) return;
      if (pending[0] === 136) return socket.end(Buffer.from([136, 0]));
      const data = pending.subarray(6, 6 + n).map((v, j) => v ^ pending[2 + j % 4]);
      pending = pending.subarray(6 + n);
      assert.equal(JSON.parse(data).type, 'input_audio_buffer.append');
      const k = ['ArrowUp', 'ArrowLeft', 'ArrowDown', 'ArrowRight', 'ArrowUp', secret][i];
      const body = Buffer.from(JSON.stringify({ type: 'response.function_call_arguments.done', name: 'act',
        call_id: 'tool-' + i++, arguments: JSON.stringify({ do: 'key', k }) }));
      const prefix = Buffer.from([129, 126, 0, 0]);
      prefix.writeUInt16BE(body.length, 2);
      socket.write(Buffer.concat([prefix, body]));
    }
  });
}
async function withUpstream(run) {
  const sockets = new Set();
  const server = createServer(async (req, res) => {
    if (req.url === '/v1/models') return res.end('{"data":[{"id":"scripted"}]}');
    if (req.url !== chat) return res.writeHead(404).end();
    const { turn, model, messages } = JSON.parse(Buffer.concat(await Array.fromAsync(req)));
    const content = messages[0].content;
    assert.equal(content.length, model === 'planner' ? 2 : 1);
    if (model === 'listener') assert.equal(content[0].type, 'input_audio');
    const reply = model === 'listener' ? 'continue' : JSON.stringify(model === 'planner' ?
      { do: 'click', button: 'left' } : { do: 'click', x: 100 + turn, y: 200 });
    res.end(JSON.stringify({ id: model + turn, model, choices: [{ message: { role: 'assistant', content: reply } }] }));
  });
  server.on('connection', socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
  server.on('upgrade', upgrade);
  await new Promise((ok, fail) => { server.once('error', fail); server.listen(0, loop, ok); });
  try { return await run('http://' + loop + ':' + server.address().port); }
  finally {
    for (const socket of sockets) socket.destroy();
    await new Promise(done => server.close(done));
  }
}

async function duplex({ wsProxyUrl, recordSnapshot, recordCdpEvent, recordDecision }) {
  const ws = new WebSocket(wsProxyUrl);
  await new Promise((ok, fail) => { ws.onopen = ok; ws.onerror = fail; });
  const snap = moves => recordSnapshot({ stateSig: 'cell-' + moves, score: moves, moves });
  try {
    for (let i = 0; i < 6; i++) {
      snap(i);
      const incoming = new Promise((ok, fail) => { ws.onmessage = ok; ws.onerror = fail; });
      ws.send(JSON.stringify({ type: 'input_audio_buffer.append', video_frames: [image(i)] }));
      const reply = JSON.parse((await incoming).data), { k: key } = JSON.parse(reply.arguments);
      const refused = key === secret;
      recordDecision({ operationId: reply.call_id, action: { do: 'key', key }, authorizedVerdict: refused ? 'refused' : 'authorized' });
      if (!refused) for (const type of ['keyDown', 'keyUp']) recordCdpEvent({ method: 'Input.dispatchKeyEvent', params: { key, type } });
      snap(refused ? i : i + 1);
    }
  } finally { await new Promise(done => { ws.onclose = done; ws.close(); }); }
}
async function grounded({ proxyOrigin, recordSnapshot, recordCdpEvent, recordDecision }) {
  let last;
  const snapshot = moves => recordSnapshot({ stateSig: 'square-' + moves, score: 10 * moves, moves });
  const capture = i => recordCdpEvent({ method: 'Page.captureScreenshot', params: {}, imageDataUrl: image(i) });
  last = capture(0);
  for (let turn = 1; turn <= 5; turn++) {
    snapshot(turn - 1);
    await sleep(560);
    const now = capture(turn);
    const ask = async (model, content) => {
      const body = JSON.stringify({ turn, model, messages: [{ role: 'user', content }] });
      const response = await fetch(proxyOrigin + chat, { method: 'POST', body });
      return (await response.json()).choices[0].message.content;
    };
    const images = (...events) => events.map(e => ({ type: 'image_url', image_url: { url: e.imageDataUrl } }));
    const [heard, plan] = await Promise.all([ask('listener', [{ type: 'input_audio', input_audio: { data: 'AAAA' } }]),
      ask('planner', images(now, last))]);
    assert.equal(heard, 'continue');
    const action = { ...JSON.parse(plan), ...JSON.parse(await ask('grounder', images(now))) };
    recordDecision({ stepIndex: turn - 1, operationId: 'op-' + turn, action, authorizedVerdict: 'authorized' });
    const { x, y, button } = action;
    for (const type of ['mouseMoved', 'mousePressed', 'mouseReleased']) {
      recordCdpEvent({ method: 'Input.dispatchMouseEvent', params: { x, y, button, type } });
    }
    snapshot(turn);
    last = now;
  }
}

function demo(outDir, ws, extra = {}) {
  let polls = 0;
  return withUpstream(upstreamOrigin => runTurnkeyLiveGameplaySession({
    upstreamOrigin, outDir, htmlPath: ws ? tactical : arcade, urlQuery: ws ? '?speed=slow' : '?mode=2048',
    game: ws ? 'Movement simulation' : 'Target simulation', model: 'Scripted loopback',
    topology: ws ? 'minicpm_o55_duplex' : 'qwen_3model_http', forbiddenSecrets: [secret],
    telemetryIntervalMs: 10, pollGpu: async () => csv([72100, 83450][polls++] ?? 73900),
    executeBrowserRun: async driver => {
      const response = await fetch(driver.arenaUrl);
      assert.equal(await response.text(), read(ws ? tactical : arcade));
      await (ws ? duplex : grounded)(driver);
      await sleep(25);
    }, ...extra,
  }));
}

if (process.argv[2] === '--demo') {
  const dir = resolve(process.argv[3] || 'loopback-evidence');
  const runs = await Promise.all([demo(join(dir, 'duplex'), true), demo(join(dir, 'http'), false)]);
  for (const r of runs) {
    console.log(r.ok ? 'PASS' : 'FAIL', r.outDir, r.manifestCheck.manifestSha256);
    if (!r.ok) process.exitCode = 1;
  }
} else tests();

function tests() {
  test('one monotonic epoch aligns wall time on frozen observations', () => {
    const clock = createSharedMonotonicClock(), first = clock();
    const base = e => Date.parse(e.atIso) - Math.floor(e.atMonoNs / 1e6);
    for (let i = 0; i < 100; i++) {
      const sample = clock();
      assert.ok(sample.atMonoNs >= first.atMonoNs && Object.isFrozen(sample));
      assert.equal(base(sample), base(first));
    }
  });

  test('multiple GPUs aggregate bytes and use the largest utilization, malformed rows fail together', () => {
    assert.deepEqual(parseNvidiaSmiCsv(' A, 550, 14, 30, 90 \r\nA,550, 29,30, 80\n'),
      { gpuModel: '2x A', driverVersion: '550', vramUsedMiB: 43, vramTotalMiB: 60, gpuUtilPct: 90 });
    for (const item of [null, '', 'x', 'a,b,1,0,1', 'a,b,1,2,NaN', 'a,b,0,Infinity,1', 'a,b,,3,4',
      'a,b,-1,2,3', 'a,b,1,2,101', 'a,b,1,2,0\nbroken']) assert.equal(parseNvidiaSmiCsv(item), null);
  });

  test('a mid-run spike survives a slow in-flight poll, final sample and repeated stop', async () => {
    const started = Promise.withResolvers(), resume = Promise.withResolvers();
    let calls = 0;
    const sampler = createGpuTelemetrySampler({ intervalMs: 5, pollGpu: async () => {
      const n = ++calls;
      if (n === 2) { started.resolve(); await resume.promise; }
      return csv([72100, 83450, 73900][n - 1]);
    } });
    await sampler.start();
    await started.promise;
    await sleep(20);
    const stopping = sampler.stop();
    resume.resolve();
    const t = await stopping;
    assert.equal(calls, 3);
    assert.equal(t, await sampler.stop());
    assert.ok(t.available && Object.isFrozen(t) && Object.isFrozen(t.samples) && Object.isFrozen(t.samples[0]));
    assert.deepEqual([t.baselineVramMiB, t.peakVramMiB, t.finalVramMiB, t.vramTotalMiB], [72100, 83450, 73900, 97871]);
    assert.equal(t.maxGpuUtilPct, 81);
    assert.ok(t.samples[0].atMonoNs < t.samples[2].atMonoNs);
  });

  test('missing and nonzero nvidia-smi produce no readings, and a test binary sees the exact query', async t => {
    const path = temp(t), bin = join(path, 'nvidia-smi'), saved = process.env.PATH;
    const run = async () => {
      const sampler = createGpuTelemetrySampler({ intervalMs: 60000 });
      await sampler.start();
      return sampler.stop();
    };
    const unavailable = { available: false, gpuModel: '', driverVersion: '', sampleCount: 0, samples: [],
      baselineVramMiB: null, peakVramMiB: null, finalVramMiB: null, vramTotalMiB: null, maxGpuUtilPct: null };
    try {
      process.env.PATH = path;
      assert.deepEqual(await run(), unavailable);
      writeFileSync(bin, '#!/bin/sh\nexit 2\n', { mode: 0o700 });
      assert.deepEqual(await run(), unavailable);
      const query = '--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits';
      writeFileSync(bin, '#!/bin/sh\n[ "$*" = "' + query + '" ] || exit 4\necho "' + csv(72100) + '"\n');
      const result = await run();
      assert.deepEqual([result.sampleCount, result.peakVramMiB], [2, 72100]);
    } finally { if (saved === undefined) delete process.env.PATH; else process.env.PATH = saved; }
  });

  test('latency follows HTTP request IDs, independent duplex connections and the latest eligible client event', () => {
    const client = 'client_to_server', server = 'server_to_client';
    const http = (seq, t, extra) => ({ seq, path: chat, transport: 'http', atMonoNs: t * 1e6, ...extra,
      direction: extra ? server : client });
    const ws = (connectionId, t, type) => ({ connectionId, transport: 'ws', path: '/v1/realtime', atMonoNs: t * 1e6,
      direction: type ? client : server, summary: type ? { duplexFrameType: type } : { modelRawReply: 'tool' } });
    const values = summarizeTurnLatencies([http(0, 0), http(1, 1), ws(1, 2, 'input_audio_buffer.append'),
      ws(2, 3, 'conversation.item.create'), ws(1, 4, 'input_audio_buffer.commit'), ws(1, 5, 'keepalive'),
      http(6, 7, { path: undefined, summary: { requestSeq: 1 } }), ws(1, 8.125), ws(2, 14), http(9, 20, { requestSeq: 0 }),
      ws(3, 21), http(11, 22, { requestSeq: 100 }), ws(4, 33, 'input_audio_buffer.append'), ws(4, 30)]);
    assert.deepEqual(values, { count: 4, minMs: 4.13, p50Ms: 6, p95Ms: 20, maxMs: 20 });
    const many = Array.from({ length: 20 }, (_, i) => [http(i, i * 100), http(25 + i, i * 101 + 1, { requestSeq: i })]);
    assert.deepEqual(summarizeTurnLatencies(many.flat()), { count: 20, minMs: 1, p50Ms: 10, p95Ms: 19, maxMs: 20 });
    assert.deepEqual(summarizeTurnLatencies([]), { count: 0, minMs: null, p50Ms: null, p95Ms: null, maxMs: null });
    assert.ok(Object.isFrozen(values));
    const reply = ws(1, 9); reply.summary.callId = 'once';
    assert.equal(summarizeTurnLatencies([ws(1, 0, 'input_audio_buffer.append'), reply, { ...reply }]).count, 1);
  });

  test('offline fixtures serve only two routes with exact headers and close idle or incomplete sockets', async () => {
    for (const [htmlPath, query] of [[arcade, '?mode=2048'], [tactical, '?speed=slow']]) {
      const arena = await serveOfflineArena({ htmlPath });
      const raw = createConnection(arena.port, loop);
      raw.on('error', () => {});
      try {
        raw.write('GET / HTTP/1.1\r\n');
        for (const route of ['', htmlPath.split('/').at(-1)]) {
          const r = await fetch(arena.url + route + query);
          assert.equal(r.status, 200);
          assert.equal(r.headers.get('content-type'), 'text/html; charset=utf-8');
          assert.equal(r.headers.get('cache-control'), 'no-store');
          assert.equal(r.headers.get('content-security-policy'),
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; connect-src 'none'");
          assert.equal(await r.text(), read(htmlPath));
        }
        assert.equal((await fetch(arena.url + 'private')).status, 404);
        assert.equal(arena.requestCount(), 3);
      } finally { await Promise.all([arena.close(), arena.close()]); raw.destroy(); }
      await closed(arena.url);
    }
  });

  const raw = { wireEvents: [{ eventSha256: hash('event') }], chainHeadSha256: hash('event'), baseSha: 'abc', headSha: 'def',
    cdpEvents: [{ method: 'Input.insertText', params: { text: '日本語' } }], stateSnapshots: [{ stateSig: '🂡' }],
    decisions: [{ authorizedVerdict: 'held' }], telemetry: { available: false } };

  test('the manifest binds exact bytes, metadata and all five raw artifacts and rejects every one-byte change', t => {
    const dir = temp(t), m = sealPreAuditManifest(dir, raw), path = join(dir, 'manifest.json');
    assert.deepEqual(json(path), m);
    assert.equal(m.baseSha, 'abc'); assert.equal(m.headSha, 'def');
    assert.ok(Number.isFinite(Date.parse(m.sealedAtIso)));
    const pin = hash(readFileSync(path));
    assert.ok(verifySealedManifest(dir, { expectedManifestSha256: pin }).ok);
    assert.equal(verifySealedManifest(dir, { expectedManifestSha256: GENESIS_HASH }).code, mismatch);
    assert.equal(Object.keys(m.files).length, 5);
    for (const [name, info] of Object.entries(m.files)) {
      const file = join(dir, name), data = readFileSync(file), changed = Buffer.from(data);
      assert.deepEqual(info, { byteLength: data.length, sha256: hash(data) });
      changed[1] ^= 1;
      writeFileSync(file, changed);
      assert.equal(verifySealedManifest(dir).code, mismatch);
      writeFileSync(file, data);
      assert.ok(verifySealedManifest(dir).ok);
    }
    assert.throws(() => sealPreAuditManifest(dir, raw), { code: 'EEXIST' });
    assert.equal(hash(readFileSync(path)), pin);
    appendFileSync(path, '\n');
    assert.equal(verifySealedManifest(dir).code, mismatch);
  });

  test('missing files, an inconsistent terminal event and an occupied target fail safely', t => {
    const dir = temp(t);
    assert.equal(verifySealedManifest(dir).code, mismatch);
    sealPreAuditManifest(dir, { ...raw, chainHeadSha256: GENESIS_HASH });
    assert.equal(verifySealedManifest(dir).code, mismatch);
    const other = join(dir, 'other');
    sealPreAuditManifest(other, raw);
    rmSync(join(other, 'decisions.json'));
    assert.equal(verifySealedManifest(other).code, mismatch);
    const occupied = temp(t);
    writeFileSync(join(occupied, 'manifest.json'), 'keep');
    assert.throws(() => sealPreAuditManifest(occupied, raw), { code: 'EEXIST' });
    assert.deepEqual(readdirSync(occupied), ['manifest.json']);
    assert.equal(read(join(occupied, 'manifest.json')), 'keep');
  });

  for (const ws of [true, false]) test('turnkey ' + (ws ? 'duplex' : 'three-model HTTP') + ' seals evidence before audit', async t => {
    const dir = join(temp(t), 'session');
    let pin;
    const result = await demo(dir, ws, { onManifestSealed: data => {
      pin = data;
      assert.equal(readdirSync(dir).length, 6);
      assert.equal(hash(readFileSync(data.manifestPath)), data.manifestSha256);
      assert.ok(!existsSync(join(dir, 'bundle.json')));
    } });
    const { files, telemetry, manifestCheck, provenanceResult, latencies } = result;
    assert.ok(result.ok && manifestCheck.ok && provenanceResult.ok, JSON.stringify(provenanceResult.violations));
    assert.ok(Object.isFrozen(result) && Object.isFrozen(files) && Object.isFrozen(manifestCheck.manifest.files));
    assert.equal(statSync(dir).mode & 0o777, 0o700);
    assert.equal(readdirSync(dir).length, 8);
    for (const file of Object.values(files)) {
      assert.equal(statSync(file).mode & 0o777, 0o600);
      assert.ok(!read(file).includes(secret));
    }
    assert.equal(pin.chainHeadSha256, provenanceResult.chainHeadSha256);
    assert.equal(provenanceResult.metrics.unattributedCdpInputCount, 0);
    assert.equal(provenanceResult.metrics.boundCdpInputCount, ws ? 10 : 15);
    assert.equal(telemetry.peakVramMiB, 83450);
    assert.equal(latencies.count, ws ? 6 : 15);
    const bundle = json(files.bundle), md = read(files.evidence);
    assert.ok(verifyLiveProvenanceBundle(bundle).ok && verifySealedManifest(dir).ok);
    assert.equal(bundle.envelope.gpuSnapshot.vramUsedMiB, 83450);
    assert.equal(bundle.trace.steps.length, ws ? 6 : 5);
    if (ws) assert.equal(bundle.trace.steps.at(-1).authorizedVerdict, 'refused');
    else assert.ok(provenanceResult.traceAudit.metrics.minObservedCaptureGapMs >= 550);
    for (const part of ['### Runtime Telemetry & Sealed Manifest', 'GPU Samples', 'Baseline / Peak / Total VRAM (MiB)',
      '72100 / 83450 / 97871', 'Turn Latency (p50 / p95 / max ms)', pin.manifestSha256, hash(readFileSync(files.bundle))]) {
      assert.ok(md.includes(part), part);
    }
    assert.ok(!md.includes('Live GPU upstream'));
    await assert.rejects(demo(dir, ws, { executeBrowserRun: () => assert.fail('collision') }), { code: 'EEXIST' });
    assert.ok(verifySealedManifest(dir).ok);
  });

  test('a thrown driver stops both servers, finalizes a last poll and rejects late records', async t => {
    const dir = join(temp(t), 'aborted'), failure = new Error('driver stopped');
    let calls = 0, saved;
    await assert.rejects(demo(dir, true, { pollGpu: async () => csv(++calls), executeBrowserRun: async driver => {
      saved = driver;
      assert.ok((await fetch(driver.arenaUrl)).ok);
      assert.ok((await fetch(driver.proxyOrigin + '/v1/models')).ok);
      throw failure;
    } }), error => error === failure);
    const total = calls;
    assert.ok(total >= 2);
    await Promise.all([closed(saved.arenaUrl), closed(saved.proxyOrigin), sleep(35)]);
    assert.equal(calls, total);
    assert.throws(() => saved.recordSnapshot({}), e => e.message.includes('ended'));
    assert.ok(!existsSync(join(dir, 'manifest.json')));
  });

  test('an edit between sealing and verification prevents both derived files', async t => {
    const dir = temp(t);
    const r = await demo(dir, true, { executeBrowserRun() {}, onManifestSealed() {
      appendFileSync(join(dir, 'cdp-events.json'), ' ');
    } });
    assert.equal(r.ok, false); assert.equal(r.manifestCheck.code, mismatch);
    assert.equal(r.provenanceResult, null);
    assert.equal(readdirSync(dir).length, 6);
  });

  test('timestamped copies isolate the caller and preserve an unmatched input as failed evidence', async t => {
    const dir = temp(t);
    const r = await demo(dir, true, { pollGpu: async () => '', executeBrowserRun: async d => {
      await duplex(d);
      const input = { method: 'Input.dispatchKeyEvent', params: { type: 'keyDown', key: 'ArrowLeft' } };
      const e = d.recordCdpEvent(input);
      assert.ok(!('cdpSeq' in input) && !('atMonoNs' in input));
      input.params.key = 'ArrowRight';
      assert.equal(e.params.key, 'ArrowLeft');
    } });
    assert.ok(!r.ok && r.manifestCheck.ok && !r.telemetry.available);
    assert.equal(r.provenanceResult.metrics.unattributedCdpInputCount, 1);
    assert.ok(r.provenanceResult.violations.some(v => v.code === 'UNATTRIBUTED_CDP_INPUT'));
    assert.equal(json(r.files.cdpEvents).at(-1).params.key, 'ArrowLeft');
    assert.ok(read(r.files.evidence).includes('FAIL'));
    for (const [file, seq] of [['cdpEvents', 'cdpSeq'], ['stateSnapshots', 'snapSeq'], ['decisions', 'decisionSeq']]) {
      for (const [i, e] of json(r.files[file]).entries()) {
        assert.equal(e[seq], i);
        assert.ok(e.atMonoNs >= 0 && Number.isFinite(Date.parse(e.atIso)));
      }
    }
  });

  test('a restrictive umask keeps private outputs usable and field names cannot bypass redaction', async t => {
    const dir = join(temp(t), 'nested', 'strict');
    const saved = process.umask(0o777);
    try {
      const r = await demo(dir, true, { executeBrowserRun: d => {
        d.recordCdpEvent({ method: 'Input.insertText', params: { text: secret, rawSha256: secret } });
      } });
      assert.ok(r.manifestCheck.ok && !r.ok);
      assert.ok(!read(r.files.cdpEvents).includes(secret));
      for (const f of Object.values(r.files)) assert.equal(statSync(f).mode & 0o777, 0o600);
    } finally { process.umask(saved); }
  });

  test('all three sources use exact SPDX headers, allowed imports, line budgets and zero regexes', () => {
    const paths = ['gpu_telemetry', 'live_session_harness', 'live_session_harness.test'].map(n => './gameplay_' + n + '.mjs');
    const proxy = './gameplay_live_proxy.mjs', common = [proxy, './gameplay_live_provenance.mjs', './gameplay_proof_auditor.mjs'];
    const local = [[proxy], [...common, paths[0]], [...common, ...paths.slice(0, 2)]];
    const builtins = ['child_process crypto fs path util/types', 'fs http path url', 'assert/strict child_process crypto fs http net os path test url'];
    paths.forEach((p, i) => {
      const source = read(new URL(p, import.meta.url));
      assert.ok(source.startsWith('// SPDX-License-Identifier: Apache-2.0\n// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project\n'));
      assert.ok(source.endsWith('\n') && source.split('\n').length - 1 <= [240, 340, 445][i], p);
      execFileSync(process.execPath, ['--check', '--input-type=module'], { input: source });
      let quoted = '', code = '';
      for (let j = 0; j < source.length; j++) {
        const c = source[j];
        if (quoted) { if (c === '\\') j++; else if (c === quoted) quoted = ''; }
        else if (c === "'" || c === '"') quoted = c;
        else if (source.startsWith('//', j)) j = source.indexOf('\n', j);
        else code += c;
      }
      for (const term of [' / 1000000n', ' / 1e6', ' / 10000', ' / 100']) code = code.replaceAll(term, '');
      const flat = code.replaceAll(' ', '').replaceAll('\n', '').replaceAll('\t', '');
      for (const banned of ['/', String.fromCharCode(96), 'Reg' + 'Exp', '.' + 'match(', '.' + 'matchAll(', '.' + 'search(',
        'req' + 'uire(', 'imp' + 'ort(', 'export*', 'export{']) assert.ok(!flat.includes(banned), p);
      const allowed = [...local[i], ...builtins[i].split(' ').map(k => 'node:' + k)];
      const lines = source.split('\nimport ').slice(1).map(v => v.split(';')[0]);
      assert.equal(flat.replaceAll('import.meta', '').split('import').length - 1, lines.length);
      for (const l of lines) assert.ok(allowed.some(k => l.endsWith(" from '" + k + "'")), l);
    });
  });
}
