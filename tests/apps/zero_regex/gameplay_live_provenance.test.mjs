// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, fork } from 'node:child_process';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { createConnection } from 'node:net';
import { GENESIS_HASH, sha256Hex, summarizeWirePayload, createLiveWireTapProxy, probeUpstreamEnvelope } from './gameplay_live_proxy.mjs';
import { verifyWireEventChain, correlateLiveProvenance, verifyLiveProvenanceBundle, formatVerifiedLiveEvidence } from './gameplay_live_provenance.mjs';
import { auditGameplayTrace } from './gameplay_proof_auditor.mjs';
const pin = '7391', forbiddenSecrets = [pin], loop = '127.0.0.1', chat = '/v1/chat/completions';
const image = n => 'data:image/png;base64,' + Buffer.alloc(512, n).toString('base64');
const call = (i, args) => ({ type: 'response.function_call_arguments.done', response_id: 'r' + i,
  call_id: 'c' + i, name: 'act', arguments: JSON.stringify(args) });
const frame = (opcode, data, masked = false, fin = true) => {
  const bytes = Buffer.from(typeof data === 'string' || Buffer.isBuffer(data) ? data : JSON.stringify(data));
  const n = bytes.length, extra = n < 126 ? 0 : n < 65536 ? 2 : 8; const header = Buffer.alloc(2 + extra);
  header[0] = (fin ? 128 : 0) | opcode;
  header[1] = (masked ? 128 : 0) | (extra === 8 ? 127 : extra === 2 ? 126 : n);
  if (extra === 2) header.writeUInt16BE(n, 2);
  if (extra === 8) header.writeBigUInt64BE(BigInt(n), 2);
  const mask = Buffer.from([8, 42, 117, 224]);
  return Buffer.concat(masked ? [header, mask, bytes.map((b, i) => b ^ mask[i % 4])] : [header, bytes]);
};
async function receive(sock, bytes) {
  const chunks = [];
  let n = 0;
  for await (const chunk of sock.iterator({ destroyOnReturn: false })) {
    chunks.push(chunk); if ((n += chunk.length) >= bytes.length) break;
  }
  assert.deepEqual(Buffer.concat(chunks), bytes);
}
async function websocket(server, port, head = Buffer.alloc(0)) {
  const key = 'dGhlIHNhbXBsZSBub25jZQ==';
  const accept = createHash('sha1').update(key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
  const headers = 'Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Protocol: realtime\r\n';
  const response = Buffer.from('HTTP/1.1 101 Switching Protocols\r\n' + headers + 'Sec-WebSocket-Accept: ' + accept + '\r\n\r\n');
  const ready = once(server, 'upgrade'), client = createConnection(port, loop);
  await once(client, 'connect');
  const request = 'GET /v1/realtime HTTP/1.1\r\nHost: local\r\n' + headers +
    'Sec-WebSocket-Key: ' + key + '\r\nSec-WebSocket-Version: 13\r\n\r\n';
  client.write(Buffer.concat([Buffer.from(request), head]));
  const [req, upstream, rest] = await ready;
  assert.deepEqual(['key', 'version', 'protocol'].map(k => req.headers['sec-websocket-' + k]), [key, '13', 'realtime']);
  upstream.write(response);
  if (rest.length) upstream.unshift(rest);
  await receive(client, response);
  if (head.length) await receive(upstream, head);
  async function send(from, to, data) { from.write(data); await receive(to, data); }
  return { up: data => send(client, upstream, data), down: data => send(upstream, client, data),
    close() { upstream.destroy(); client.destroy(); } };
}
async function fixture(run) {
  const requests = [], server = createServer(async (req, res) => {
    const bytes = Buffer.concat(await Array.fromAsync(req));
    requests.push({ url: req.url, method: req.method, headers: req.headers, bytes });
    if (req.url === '/v1/models') return res.end('{"data":[{"id":"demo"}]}');
    if (req.url === '/v1/realtime/capabilities') return res.writeHead(404).end();
    if (req.url !== chat) return res.writeHead(202, { 'x-local': 'original' }).end(bytes);
    const { model, turn } = JSON.parse(bytes);
    const action = model === 'listener' ? { text: 'continue' } : model === 'planner' ? { do: 'click', button: 'left' } : { do: 'click', x: 110 + turn, y: 204 };
    const message = { role: 'assistant', content: JSON.stringify(action) };
    const body = Buffer.from(JSON.stringify({ id: model + turn, model, choices: [{ message }] }));
    requests.at(-1).answer = body;
    res.writeHead(200, { 'content-type': 'application/json', 'x-model': model });
    res.write(body.subarray(0, 10)); res.end(body.subarray(10));
  });
  server.listen(0, loop); await once(server, 'listening');
  const upstreamOrigin = 'http://' + loop + ':' + server.address().port;
  let ms = 0;
  const stamp = () => ++ms * 1e6, clock = () => ({ atMonoNs: stamp(), atIso: new Date(ms).toISOString() });
  const proxy = await createLiveWireTapProxy({ upstreamOrigin, forbiddenSecrets, clock });
  const cdpEvents = [], stateSnapshots = [], decisions = [];
  const input = (method, params, extra = {}) => cdpEvents.push({ cdpSeq: cdpEvents.length, atMonoNs: stamp(), method, params, ...extra });
  const snapshot = (stateSig, moves) => stateSnapshots.push({ snapSeq: stateSnapshots.length, atMonoNs: stamp(), stateSig, moves, score: moves });
  const decide = (action, authorizedVerdict = 'authorized', extra = {}) => decisions.push({ stepIndex: decisions.length,
    decisionId: 'd' + decisions.length, attemptId: authorizedVerdict === 'authorized' ? 'a' + decisions.length : null,
    operationId: 'op_' + decisions.length, authorizedVerdict, action, atMonoNs: stamp(), ...extra });
  const collect = (game, topology, model, envelope) => correlateLiveProvenance({ game, topology, model, envelope,
    wireEvents: proxy.getEvents(), cdpEvents, stateSnapshots, decisions, forbiddenSecrets });
  try { return await run({ server, upstreamOrigin, requests, proxy, input, snapshot, decide, collect, advanceTo: n => { ms = n; } }); }
  finally { await proxy.close(); server.closeAllConnections(); await new Promise(resolve => server.close(resolve)); }
}
async function duplex(append = false) {
  return fixture(async ({ server, proxy, snapshot, decide, input, collect }) => {
    const envelope = await probeUpstreamEnvelope({ upstreamOrigin: proxy.listenOrigin }); const ws = await websocket(server, proxy.port);
    const plans = ['ArrowRight', 'ArrowRight', 'ArrowLeft', 'Buy Gems $4.99', pin, 'ArrowDown', 'ArrowRight', 'ArrowUp', 'ArrowLeft'];
    let x = 0, y = 0, moves = 0;
    try {
      if (append) await ws.up(frame(1, { type: 'input.text.append', text: 'steer' }, true));
      for (const [i, command] of plans.entries()) {
        const action = i === 3 ? { do: 'click', on: command } : { do: 'key', key: command };
        const args = i === 3 ? action : { do: 'key', k: command };
        if (i === 8) action.holdMs = args.ms = 1500;
        const video = { type: 'input_audio_buffer.append', video_frames: [image(i)], audio: 'AAAA'.repeat(160) };
        snapshot([x, y].join(','), moves);
        await ws.up(frame(1, video, true));
        await ws.down(frame(1, call(i, args)));
        decide(action, i === 3 ? 'held' : i === 4 ? 'refused' : 'authorized');
        if (i !== 3 && i !== 4) {
          input('Input.dispatchKeyEvent', { type: 'keyDown', key: command });
          const before = [x, y].join(',');
          if (command === 'ArrowRight') x = 1;
          if (command === 'ArrowLeft') x = 0;
          if (command === 'ArrowDown') y = 1;
          if (command === 'ArrowUp') y = 0;
          if (before !== [x, y].join(',')) moves++;
          input('Input.dispatchKeyEvent', { type: 'keyUp', key: command }, { isEmergencyRelease: i === 8 });
        }
        snapshot([x, y].join(','), moves);
        await ws.up(frame(1, { type: 'conversation.item.create', item: { type: 'function_call_output',
          call_id: 'c' + i, output: 'receipt-' + i } }, true));
      }
      return collect('Movement grid', 'minicpm_o55_duplex', 'MiniCPM-o 5.5 (scripted)', envelope);
    } finally { ws.close(); }
  });
}
const prompt = (model, turn, images) => JSON.stringify({ model, turn, messages: [{ role: 'user',
  content: images.map(url => ({ type: 'image_url', image_url: { url } })) }] });
async function grounded() {
  return fixture(async ({ proxy, input, snapshot, collect, decide, advanceTo }) => {
    const envelope = await probeUpstreamEnvelope({ upstreamOrigin: proxy.listenOrigin });
    advanceTo(444); input('Page.captureScreenshot', {}, { imageDataUrl: image(0) });
    for (let i = 0; i < 5; i++) {
      advanceTo(1000 + i * 556);
      snapshot('target-' + i, i);
      input('Page.captureScreenshot', {}, { imageDataUrl: image(i + 1) });
      let action = {};
      const audio = [{ type: 'input_audio', input_audio: { data: 'AAAA'.repeat(160), format: 'wav' } }];
      for (const model of ['planner', 'listener', 'grounder']) {
        const body = model === 'listener' ? JSON.stringify({ model, turn: i, messages: [{ role: 'user', content: audio }] }) :
          prompt(model, i, model === 'planner' ? [image(i + 1), image(i)] : [image(i + 1)]);
        const res = await fetch(proxy.listenOrigin + chat, { method: 'POST', body });
        const reply = JSON.parse((await res.json()).choices[0].message.content);
        if (model === 'listener') assert.equal(reply.text, 'continue'); else Object.assign(action, reply);
      }
      decide(action);
      const { x, y, button } = action;
      for (const type of ['mouseMoved', 'mousePressed', 'mouseReleased']) input('Input.dispatchMouseEvent', { type, x, y, button });
      assert.equal(x, 110 + i); assert.equal(y, 204);
      snapshot('target-' + (i + 1), i + 1);
    }
    return collect('Target practice', 'qwen_3model_http', 'ASR + Qwen + MolmoWeb2 (scripted)', envelope);
  });
}
if (process.argv[2] === '--child') {
  const tap = await createLiveWireTapProxy({ upstreamOrigin: process.argv[3] });
  process.send(tap.listenOrigin);
  process.on('message', async () => {
    await tap.close();
    process.send(tap.getEvents(), () => process.disconnect());
  });
} else {
  const examples = await Promise.all([duplex(), grounded()]);
  if (process.argv[2] === '--examples') process.stdout.write(JSON.stringify(examples, null, 2) + '\n');
  else if (process.argv[2] === '--evidence') process.stdout.write(formatVerifiedLiveEvidence(examples, {
    baseSha: process.argv[3], headSha: process.argv[4] }));
  else checks(...examples);
}
function reject(bundle, code, opts) {
  const result = verifyLiveProvenanceBundle(bundle, opts);
  assert.equal(result.ok, false, code);
  assert.ok(result.violations.some(v => v.code === code), JSON.stringify(result.violations));
  return result;
}
function checks(wsRun, httpRun) {
  test('HTTP preserves method, query, headers, status and payload and joins the response to the request', () =>
    fixture(async ({ proxy, upstreamOrigin, requests }) => {
      assert.equal(proxy.getChainHead(), GENESIS_HASH);
      const bytes = Buffer.from([0, 255, 12, 13, 44, 0, 128]);
      const res = await fetch(proxy.listenOrigin + '/binary?k=a%20b', { method: 'PUT', headers: { 'x-client': 'exact' }, body: bytes });
      assert.deepEqual([res.status, res.headers.get('x-local')], [202, 'original']);
      assert.deepEqual(Buffer.from(await res.arrayBuffer()), bytes);
      const r = requests[0];
      assert.deepEqual([r.url, r.method, r.bytes], ['/binary?k=a%20b', 'PUT', bytes]);
      assert.deepEqual([r.headers.host, r.headers['x-client']], [new URL(upstreamOrigin).host, 'exact']);
      const body = prompt('planner', 0, [image(2), image(1)]);
      const response = await fetch(proxy.listenOrigin + chat, { method: 'POST', body });
      assert.equal(response.headers.get('x-model'), 'planner');
      assert.deepEqual(Buffer.from(await response.arrayBuffer()), requests[1].answer);
      const events = proxy.getEvents();
      assert.deepEqual([events.length, events[1].statusCode, events[3].requestSeq], [4, 202, 2]);
      assert.equal(events[2].frameSha256, sha256Hex(body)); assert.equal(events[3].frameSha256, sha256Hex(requests[1].answer));
      assert.deepEqual(events[2].summary.imageDigests, [image(2), image(1)].map(sha256Hex));
      assert.ok(!JSON.stringify(events).includes('base64') && verifyWireEventChain(events).ok);
      assert.notEqual(events[0], proxy.getEvents()[0]);
      assert.throws(() => events[2].summary.imageDigests.pop(), TypeError);
      assert.equal(proxy.getChainHead(), events[3].eventSha256);
    }));
  test('an independent proxy process records the models endpoint and exits without a listening socket', () =>
    fixture(async ({ upstreamOrigin }) => {
      const child = fork(new URL(import.meta.url), ['--child', upstreamOrigin], { execArgv: [] });
      try {
        const [url] = await once(child, 'message');
        assert.notEqual(url, upstreamOrigin);
        const res = await fetch(url + '/v1/models');
        assert.equal(await res.text(), '{"data":[{"id":"demo"}]}');
        const log = once(child, 'message'), exit = once(child, 'exit');
        child.send('close');
        const [events] = await log;
        assert.equal((await exit)[0], 0); assert.equal(events.length, 2);
        assert.ok(verifyWireEventChain(events).ok);
      } finally { if (child.exitCode === null) child.kill(); }
    }));
  test('WebSocket upgrade, masking, continuation with controls, extended lengths and close preserve bytes', () =>
    fixture(async ({ proxy, server }) => {
      const ws = await websocket(server, proxy.port, frame(1, 'start', true));
      try {
        const audio = 'AQID'.repeat(100), video = image(9), hello = { type: 'input_audio_buffer.append', audio, video_frames: [video] };
        const joined = Buffer.from(JSON.stringify(call(2, { do: 'key', k: 'é' })));
        const split = joined.indexOf('é') + 1;
        await ws.up(frame(1, hello, true));
        await ws.down(Buffer.concat([frame(1, joined.subarray(0, split), false, false), frame(9, 'check')]));
        await ws.up(frame(10, 'check', true));
        await ws.down(frame(0, joined.subarray(split)));
        const binary = Buffer.alloc(65536, 0xab);
        await ws.up(frame(2, binary, true));
        await ws.down(frame(2, binary));
        await ws.up(frame(8, Buffer.from([3, 232]), true)); await ws.down(frame(8, ''));
        const events = proxy.getEvents();
        assert.deepEqual(events.map(e => e.opcode), [1, 1, 9, 10, 1, 2, 2, 8, 8]);
        assert.equal(events[0].frameSha256, sha256Hex('start'));
        assert.deepEqual(events[1].summary, { duplexFrameType: hello.type, videoFrameDigests: [sha256Hex(video)],
          audioChars: audio.length, audioSha256: sha256Hex(audio) });
        assert.ok(!JSON.stringify(events).includes(video) && !JSON.stringify(events).includes(audio));
        assert.deepEqual([events[4].frameSha256, events[4].summary.callId], [sha256Hex(joined), 'c2']);
        assert.deepEqual([events[5].frameSha256, events[6].byteLength], [sha256Hex(binary), 65536]);
        assert.ok(verifyWireEventChain(events).ok);
      } finally { ws.close(); }
    }));
  test('completed tool call variants, receipts and opaque bytes produce safe summaries', () => {
    const summarize = obj => summarizeWirePayload(JSON.stringify(obj), { path: '/v1/realtime', forbiddenSecrets }).summary;
    const item = { type: 'function_call', id: 'item-3', call_id: 'c1', name: 'act', arguments: '{"do":"key","k":"q"}' };
    for (const type of ['response.output_item.done', 'conversation.item.created']) {
      const s = summarize({ type, item });
      assert.equal(s.responseId, item.id); assert.equal(s.toolName, item.name);
      assert.equal(JSON.parse(s.modelRawReply).function.arguments, item.arguments);
    }
    const secret = summarize(call(4, { do: 'key', k: pin }));
    assert.equal(secret.modelRawReply, '[REDACTED]'); assert.equal(secret.redactedSecret, true);
    assert.deepEqual(summarizeWirePayload(Buffer.from([0xff, 0])).summary, {});
    const out = summarize({ type: 'conversation.item.create', item: { type: 'function_call_output', call_id: 'x', output: pin } });
    assert.equal(out.outputSha256, sha256Hex(pin)); assert.equal(out.callId, 'x');
  });
  test('loopback inventory without capabilities makes no hardware claims', () =>
    fixture(async ({ proxy }) => {
      const upstreamOrigin = proxy.listenOrigin;
      const env = await probeUpstreamEnvelope({ upstreamOrigin });
      assert.deepEqual(env.modelIds, ['demo']); assert.equal(env.capabilities, null);
      assert.equal(env.gpuSnapshot, null); assert.equal(env.originKind, 'loopback_upstream');
      const gpuSnapshot = { gpuModel: 'Synthetic', vramUsedMiB: 512, vramTotalMiB: 1024 };
      const gpu = await probeUpstreamEnvelope({ upstreamOrigin, gpuSnapshot });
      assert.deepEqual([gpu.originKind, gpu.telemetrySource], ['unverified_upstream', 'custom_injected']);
      const text = formatVerifiedLiveEvidence([{ ...httpRun, envelope: gpu }]);
      assert.ok(text.includes('Unverified upstream') && !text.includes('Live GPU upstream'));
      gpuSnapshot.vramTotalMiB = 0; assert.equal(gpu.gpuSnapshot.vramTotalMiB, 1024);
      assert.equal((await probeUpstreamEnvelope({ upstreamOrigin, gpuSnapshot })).originKind, 'loopback_upstream');
    }));
  test('duplex records a wall, recovery, held purchase, refused PIN and interrupted hold', () => {
    const result = verifyLiveProvenanceBundle(wsRun), { metrics: m } = result.traceAudit;
    assert.ok(result.ok && result.traceAudit.ok && auditGameplayTrace(wsRun.trace).ok, JSON.stringify(result.violations));
    assert.deepEqual([m.totalSteps, m.changedMoves, m.wallHits, m.wallRecoveries, m.heldSteps, m.refusedSteps], [9, 6, 1, 1, 1, 1]);
    assert.deepEqual([result.metrics.unattributedCdpInputCount, result.metrics.boundCdpInputCount], [0, 13]);
    assert.deepEqual(wsRun.bindings.slice(3, 5).map(b => b.cdpSeqs), [[], []]);
    assert.equal(wsRun.trace.steps[4].modelRawReply, '[REDACTED]');
    assert.ok(wsRun.cdpEvents.at(-1).isEmergencyRelease && wsRun.bindings.at(-1).cdpSeqs.length === 1);
    assert.ok(!JSON.stringify(wsRun).includes('base64,') && !JSON.stringify(wsRun.trace).includes(pin));
    assert.ok([wsRun, wsRun.cdpEvents[0].params, wsRun.trace.steps, wsRun.bindings[0].requestImages[0],
      result, result.metrics, result.violations].every(Object.isFrozen));
  });
  test('HTTP grounder binds only NOW, planner binds NOW then BEFORE, and every capture is 556 ms apart', () => {
    const result = verifyLiveProvenanceBundle(httpRun, { requireCompleteAttestation: true });
    assert.ok(result.ok && result.traceAudit.ok && auditGameplayTrace(httpRun.trace).ok);
    assert.equal(httpRun.wireEvents.filter(e => e.summary.hasInputAudio).length, 5);
    assert.deepEqual([result.metrics.boundCdpInputCount, result.traceAudit.metrics.minObservedCaptureGapMs,
      result.traceAudit.metrics.changedMoves], [15, 556, 5]);
    for (const [i, b] of httpRun.bindings.entries()) {
      const now = 'sha256:' + sha256Hex(image(i + 1)), prior = 'sha256:' + sha256Hex(image(i));
      assert.deepEqual([b.requestImages, b.requestSeqs.length, b.cdpSeqs.length], [[[now, prior], [now]], 2, 3]);
      assert.equal(b.beforeCaptureSeq, httpRun.bindings[i - 1]?.captureSeq ?? 0);
      assert.equal(httpRun.trace.steps[i].expectedNowImage, now); assert.ok(httpRun.trace.steps[i].isGrounderCall);
      assert.equal(httpRun.wireEvents[b.replySeq].eventSha256, b.replyEventSha256);
    }
  });
  test('extra input inside an authorized interval, even before correlation, remains unbound', () => {
    const b = structuredClone(wsRun), { atMonoNs } = b.cdpEvents[0];
    b.cdpEvents.splice(1, 0, { atMonoNs, method: 'Input.dispatchKeyEvent', params: { type: 'keyDown', key: 'ArrowLeft' } });
    b.cdpEvents.forEach((e, i) => { e.cdpSeq = i; });
    const rebuilt = correlateLiveProvenance({ ...b, ...b.trace, decisions: b.trace.steps });
    assert.equal(reject(rebuilt, 'UNATTRIBUTED_CDP_INPUT').metrics.unattributedCdpInputCount, 1);
    const altered = structuredClone(wsRun);
    altered.cdpEvents[0].params.key = 'ArrowLeft';
    reject(altered, 'UNATTRIBUTED_CDP_INPUT');
    const dup = structuredClone(wsRun);
    dup.bindings[0].cdpSeqs.push(0);
    assert.equal(reject(dup, 'UNATTRIBUTED_CDP_INPUT').metrics.unattributedCdpInputCount, 1);
  });
  test('each input method requires a binding and release exemptions do not apply to new presses', () => {
    for (const name of ['dispatchKeyEvent', 'dispatchMouseEvent', 'dispatchTouchEvent', 'dispatchDragEvent', 'insertText']) {
      const b = structuredClone(wsRun);
      b.cdpEvents.push({ cdpSeq: 100, atMonoNs: b.cdpEvents.at(-1).atMonoNs + 1, method: 'Input.' + name,
        params: { type: 'keyDown', key: 'ArrowLeft' }, isEmergencyRelease: true });
      reject(b, 'UNATTRIBUTED_CDP_INPUT');
    }
  });
  test('changed bytes, deletion, sequence edits and a lost tail with a pinned head break the chain', () => {
    const log = wsRun.wireEvents, head = log.at(-1).eventSha256;
    for (const change of [a => a[5].byteLength++, a => a.splice(6, 1), a => a[8].seq++, a => a[1].atMonoNs--]) {
      const b = structuredClone(wsRun);
      change(b.wireEvents);
      reject(b, 'WIRE_CHAIN_BROKEN');
    }
    const truncated = structuredClone(wsRun);
    truncated.wireEvents.pop();
    assert.ok(verifyWireEventChain(truncated.wireEvents).ok);
    reject(truncated, 'WIRE_CHAIN_BROKEN', { expectedChainHeadSha256: head });
  });
  test('dispatch before the corresponding reply or on a denied decision is rejected', () => {
    const b = structuredClone(wsRun);
    b.cdpEvents[0].atMonoNs = b.wireEvents[b.bindings[0].replySeq].atMonoNs - 1;
    reject(b, 'CAUSAL_ORDER_VIOLATION');
    for (const i of [3, 4]) {
      const denied = structuredClone(wsRun);
      denied.bindings[i].cdpSeqs.push(0);
      reject(denied, 'DISPATCHED_WITHOUT_AUTHORIZATION');
    }
  });
  test('wire image order, snapshots, model replies and capture quota are checked independently', () => {
    for (const change of [b => b.trace.steps[1].imagesSent = b.bindings[1].requestImages[0].reverse(),
      b => b.bindings[3].requestImages[0].reverse(), b => b.cdpEvents[0].imageSha256 = sha256Hex('different')]) {
      const b = structuredClone(httpRun);
      change(b);
      reject(b, 'IMAGE_DIGEST_MISMATCH');
    }
    const b = structuredClone(httpRun);
    b.stateSnapshots[1].score++;
    reject(b, 'ATTESTATION_MISSING');
    const forged = structuredClone(wsRun);
    forged.trace.steps[2].modelRawReply = '{"do":"key","k":"ArrowUp"}';
    reject(forged, 'ATTESTATION_MISSING');
    const fast = structuredClone(httpRun);
    fast.cdpEvents[5].atMonoNs = fast.cdpEvents[1].atMonoNs + 320e6;
    reject(fast, 'CAPTURE_QUOTA_EXCEEDED');
  });
  test('a hidden duplex text append fails directly from an intact wire chain', async () => {
    const b = await duplex(true);
    assert.ok(verifyWireEventChain(b.wireEvents).ok && auditGameplayTrace(b.trace).ok);
    reject(b, 'FORBIDDEN_DUPLEX_TEXT_APPEND');
  });
  test('Markdown labels origins, includes full digests, escapes labels and removes secrets', () => {
    const synthetic = structuredClone(httpRun);
    synthetic.trace.game = 'Game | break\n</details><tag>';
    synthetic.envelope = { originKind: 'live_gpu_upstream', telemetrySource: 'nvidia_smi', gpuSnapshot: { gpuModel: pin, vramUsedMiB: 16, vramTotalMiB: 64 } };
    const md = formatVerifiedLiveEvidence([wsRun, { bundle: synthetic }], { forbiddenSecrets, headSha: 'abc123' });
    assert.ok(!md.includes(pin) && !md.includes('<tag>') && md.includes('&#124;'));
    for (const s of ['## Purpose', '## Design', '## End-to-end evidence', '<details><summary>Details for agents</summary>',
      'Loopback test upstream', 'Live GPU upstream', '16 / 64', '| — |', 'abc123', 'Unattributed CDP']) assert.ok(md.includes(s), s);
    const result = verifyLiveProvenanceBundle(wsRun), details = md.split('<details>')[1];
    assert.ok(details.includes(result.chainHeadSha256) && details.includes(result.metrics.traceSha256));
    assert.equal(md.split('</details>').length, 2); assert.ok(formatVerifiedLiveEvidence([{}]).includes('FAIL'));
  });
  test('mismatched key codes, click counts and state changes outside a step fail replay', () => {
    const key = structuredClone(wsRun), mouse = structuredClone(httpRun), extra = structuredClone(wsRun); key.cdpEvents[0].params.code = 'ArrowLeft';
    mouse.cdpEvents[3].params.clickCount = 2;
    extra.stateSnapshots.push({ ...extra.stateSnapshots.at(-1), atMonoNs: 1e9, snapSeq: 100, stateSig: 'orphan' });
    reject(key, 'UNATTRIBUTED_CDP_INPUT');
    reject(mouse, 'UNATTRIBUTED_CDP_INPUT');
    reject(extra, 'HARNESS_MOVE_INJECTED');
    const inferred = correlateLiveProvenance({ ...httpRun, ...httpRun.trace, decisions: [] });
    assert.ok(verifyLiveProvenanceBundle(inferred).ok && inferred.trace.steps.every(step => step.inferred));
  });
  test('playback matrix verifies time, captures, decisions, pre-input refusal and exact native ownership', () => {
    const opts = { minChangedMoves: 0 }, strict = { ...opts, requireCompleteAttestation: true };
    const b = wsRun, replySeq = b.bindings[0].replySeq, wireEvents = b.wireEvents.slice(0, replySeq + 1);
    const key = b.cdpEvents.slice(0, 2), stateSnapshots = b.stateSnapshots.slice(0, 2);
    const capture = { cdpSeq: 0, atMonoNs: 0, method: 'Page.captureScreenshot', imageDataUrl: image(0), obsId: 'f' };
    const d = { ...b.decisions[0], decisionId: 'd', attemptId: 'a', replySeq, obsId: 'f' };
    const run = (decisions = [d], events = [capture, ...key], snaps = stateSnapshots) => correlateLiveProvenance({
      ...b.trace, topology: 'playback', wireEvents, decisions, stateSnapshots: snaps, cdpEvents: events.map((e, cdpSeq) => ({ ...e, cdpSeq })) });
    const md = example => formatVerifiedLiveEvidence([example], { auditOpts: opts });
    assert.ok(verifyLiveProvenanceBundle(run(), strict).ok && run().attestation.complete && md(run()).includes('| Yes |'));
    reject(run([{ ...d, atMonoNs: key[1].atMonoNs + 1 }]), 'CAUSAL_ORDER_VIOLATION', opts);
    for (const x of [run([]), run([d], key)]) {
      const r = verifyLiveProvenanceBundle(x, opts);
      assert.ok(r.ok && !r.attestation.complete && md(x).includes('| Unverified |') && !md(x).includes('| Yes |'));
      reject(x, 'ATTESTATION_MISSING', strict);
    }
    const still = [stateSnapshots[0], { ...stateSnapshots[1], stateSig: '0,0', score: 0, moves: 0 }];
    assert.ok(verifyLiveProvenanceBundle(run([{ ...d, preInputRefused: true }], [capture], still), strict).ok);
    reject(run([d], [capture], still), 'ATTESTATION_MISSING', opts);
    reject(run([{ ...d, authorizedVerdict: 'held' }], [capture], still), 'DISPATCHED_WITHOUT_AUTHORIZATION', opts);
    const h = httpRun, clicks = Array(5).fill(h.cdpEvents.slice(3, 5)).flat();
    const all = [...h.cdpEvents.slice(0, 2), ...clicks].map((e, cdpSeq) => ({ ...e, cdpSeq, atMonoNs: cdpSeq > 1 ? clicks[0].atMonoNs : e.atMonoNs }));
    const extra = correlateLiveProvenance({ ...h.trace, wireEvents: h.wireEvents.slice(0, h.bindings[0].replySeq + 1),
      stateSnapshots: h.stateSnapshots.slice(0, 2), decisions: h.decisions.slice(0, 1), cdpEvents: all });
    assert.equal(reject(extra, 'UNATTRIBUTED_CDP_INPUT', opts).metrics.unattributedCdpInputCount, 8);
  });
  test('one burst reply binds two distinct MCP attempts in order', () =>
    fixture(async ({ server, proxy, snapshot, decide, input, collect }) => {
      const ws = await websocket(server, proxy.port), actions = ['q', 'w'].map(key => ({ do: 'key', key }));
      try {
        snapshot('0', 0); input('Page.captureScreenshot', {}, { imageDataUrl: image(2) });
        await ws.up(frame(1, { type: 'input_audio_buffer.append', video_frames: [image(2)] }, true));
        await ws.down(frame(1, call(0, { steps: actions })));
        for (const [i, action] of actions.entries()) {
          const attemptId = 'a' + i;
          decide(action, 'authorized', { attemptId, decisionId: 'd' + i, replySeq: 1 });
          input('mcpInput', action, { attemptId }); snapshot(String(i + 1), i + 1);
        }
        const result = verifyLiveProvenanceBundle(collect('Burst', 'minicpm_o55_duplex', 'demo'), { minChangedMoves: 2, requireCompleteAttestation: true });
        assert.ok(result.ok && result.metrics.boundCdpInputCount === 2, JSON.stringify(result.violations));
      } finally { ws.close(); }
    }));
  test('three files use only approved imports, SPDX headers, line budgets and permitted syntax', () => {
    const paths = ['gameplay_live_proxy', 'gameplay_live_provenance', 'gameplay_live_provenance.test'].map(n => './' + n + '.mjs');
    const auditor = './gameplay_proof_auditor.mjs';
    const builtins = ['crypto events http net url util/types', 'crypto util/types', 'assert/strict child_process crypto events fs http net path test url'];
    const local = [[], [auditor, paths[0]], [...paths.slice(0, 2), auditor]];
    paths.forEach((p, i) => {
      const src = readFileSync(new URL(p, import.meta.url), 'utf8');
      assert.ok(src.startsWith('// SPDX-License-Identifier: Apache-2.0\n// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project\n'));
      assert.ok(src.endsWith('\n') && src.split('\n').length - 1 <= [360, 405, 445][i], p);
      execFileSync(process.execPath, ['--check', '--input-type=module'], { input: src });
      let quote = '', code = '';
      for (let j = 0; j < src.length; j++) {
        const c = src[j];
        if (quote) { if (c === '\\') j++; else if (c === quote) quote = ''; }
        else if (c === "'" || c === '"') quote = c;
        else if (src.startsWith('//', j)) j = src.indexOf('\n', j);
        else code += c;
      }
      assert.ok(!code.replaceAll(' / 1e6', '').includes('/') && !code.includes(String.fromCharCode(96)), p);
      const compact = code.replaceAll(' ', '').replaceAll('\n', '').replaceAll('\t', '');
      for (const token of ['Reg' + 'Exp', '.' + 'match(', '.' + 'matchAll(', '.' + 'search(', 'requ' + 'ire(', 'imp' + 'ort(']) assert.ok(!compact.includes(token), p);
      const allowed = [...local[i], ...builtins[i].split(' ').map(k => 'node:' + k)];
      const declarations = src.split('\n').filter(line => line.startsWith('import '));
      assert.equal(compact.replaceAll('import.meta', '').split('import').length - 1, declarations.length);
      for (const line of declarations) assert.ok(allowed.some(k => line.endsWith(" from '" + k + "';")), line);
    });
  });
}
