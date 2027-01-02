// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { summarizeTurnLatencies } from './gameplay_gpu_telemetry.mjs';
import { createAttestedGameplayDriver } from './gameplay_live_browser_driver.mjs';
import { verifyLiveProvenanceBundle } from './gameplay_live_provenance.mjs';
import { probeUpstreamEnvelope, summarizeWirePayload } from './gameplay_live_proxy.mjs';
import { runTurnkeyLiveGameplaySession } from './gameplay_live_session_harness.mjs';

const sha256Hex = (v) => createHash('sha256').update(v).digest('hex');

function wsFrame(op, payload) {
  const body = Buffer.from(typeof payload === 'string' ? payload : JSON.stringify(payload));
  const len = body.length;
  const hdr = len < 126 ? Buffer.from([128 | op, len]) : Buffer.from([128 | op, 126, (len >> 8) & 255, len & 255]);
  return Buffer.concat([hdr, body]);
}

test('1. probeUpstreamEnvelope preserves telemetrySource nvidia_smi on loopback while gating live_gpu_upstream on verifiedGpuHost', async () => {
  const srv = createServer((req, res) => {
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify(req.url === '/v1/models' ? { data: [{ id: 'openbmb/MiniCPM-o-5_5' }] } : {}));
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const origin = `http://127.0.0.1:${srv.address().port}`;
  try {
    const gpuSnapshot = { gpuModel: 'NVIDIA H100', vramUsedMiB: 71900, vramTotalMiB: 97887, driverVersion: '570.10' };
    const unconfirmed = await probeUpstreamEnvelope({ upstreamOrigin: origin, gpuSnapshot, telemetrySource: 'nvidia_smi', verifiedGpuHost: false });
    assert.equal(unconfirmed.telemetrySource, 'nvidia_smi');
    assert.equal(unconfirmed.originKind, 'unverified_upstream');

    const confirmed = await probeUpstreamEnvelope({ upstreamOrigin: origin, gpuSnapshot, telemetrySource: 'nvidia_smi', verifiedGpuHost: true });
    assert.equal(confirmed.telemetrySource, 'nvidia_smi');
    assert.equal(confirmed.originKind, 'live_gpu_upstream');
  } finally {
    srv.close();
  }
});

test('2. summarizeWirePayload normalizes bare base64 video_frames to match data-URL screenshot digests', () => {
  const rawPngB64 = Buffer.from('\x89PNG\r\n\x1a\nfake-png-frame', 'binary').toString('base64');
  const dataUrl = `data:image/png;base64,${rawPngB64}`;
  const sum = summarizeWirePayload(JSON.stringify({ type: 'input_audio_buffer.append', video_frames: [rawPngB64], audio: 'AAAA' }), {
    direction: 'client_to_server',
    transport: 'ws',
    path: '/v1/realtime',
  });
  assert.deepEqual(sum.videoFrameDigests, [sha256Hex(dataUrl)]);
});

test('3. vllm-omni duplex session handles bare base64 video_frames, auto_response, response.listen pacing, nameless arguments.done + named output_item.done, and session.close', async () => {
  const tmp = mkdtempSync(join(tmpdir(), 'v24-duplex-live-'));
  const observed = { autoResponse: false, bareBase64Only: true, listenTicks: 0, sawSessionClose: false };
  let callNum = 0;

  const server = createServer((req, res) => {
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ data: [{ id: 'openbmb/MiniCPM-o-5_5' }] }));
  });

  server.on('upgrade', (req, socket) => {
    const accept = createHash('sha1').update(`${req.headers['sec-websocket-key']}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`).digest('base64');
    socket.write(`HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`);
    let buf = Buffer.alloc(0);
    let awaitingSecondChunk = false;
    socket.on('data', (chunk) => {
      buf = Buffer.concat([buf, chunk]);
      while (buf.length >= 2) {
        const lenByte = buf[1] & 127;
        let offset = 2;
        let len = lenByte;
        if (lenByte === 126) {
          if (buf.length < 4) return;
          len = buf.readUInt16BE(2);
          offset = 4;
        } else if (lenByte === 127) {
          if (buf.length < 10) return;
          len = Number(buf.readBigUInt64BE(2));
          offset = 10;
        }
        const masked = Boolean(buf[1] & 128);
        const total = offset + (masked ? 4 : 0) + len;
        if (buf.length < total) return;
        const op = buf[0] & 15;
        const payload = Buffer.from(buf.subarray(offset + (masked ? 4 : 0), total));
        if (masked) {
          const mask = buf.subarray(offset, offset + 4);
          for (let i = 0; i < payload.length; i += 1) payload[i] ^= mask[i % 4];
        }
        buf = buf.subarray(total);
        if (op === 8) { socket.end(wsFrame(8, payload)); return; }
        if (op !== 1) continue;
        const msg = JSON.parse(payload.toString('utf8'));
        if (msg.type === 'session.update') {
          observed.autoResponse = msg.session?.extra_body?.auto_response === true;
          socket.write(wsFrame(1, {
            type: 'session.created',
            session: { id: 'sess_1', capabilities: { optional_input_modalities: ['audio', 'video'], function_call_output_continuation: 'next_observation' } },
          }));
        } else if (msg.type === 'session.close') {
          observed.sawSessionClose = true;
          socket.write(wsFrame(1, { type: 'session.closed' }));
        } else if (msg.type === 'input_audio_buffer.append') {
          if (Array.isArray(msg.video_frames)) {
            if (msg.video_frames.some((f) => String(f).startsWith('data:'))) {
              observed.bareBase64Only = false;
              socket.write(wsFrame(1, { type: 'error', error: { message: 'video_frames entries must be valid base64' } }));
              return;
            }
            awaitingSecondChunk = true;
            socket.write(wsFrame(1, { type: 'response.listen', response_id: `resp_${callNum + 1}` }));
            continue;
          }
          if (!observed.autoResponse || !awaitingSecondChunk) continue;
          awaitingSecondChunk = false;
          observed.listenTicks += 1;
          callNum += 1;
          const callId = `call_${callNum}`;
          const args = JSON.stringify({ do: 'key', key: 'ArrowUp' });
          socket.write(wsFrame(1, { type: 'conversation.item.created', item: { id: `it_${callNum}`, type: 'function_call', call_id: callId, name: 'act', arguments: '' } }));
          // Real vllm-omni omits `name` on response.function_call_arguments.done!
          socket.write(wsFrame(1, { type: 'response.function_call_arguments.done', response_id: `resp_${callNum}`, item_id: `it_${callNum}`, call_id: callId, arguments: args }));
          socket.write(wsFrame(1, { type: 'response.output_item.done', response_id: `resp_${callNum}`, item: { id: `it_${callNum}`, type: 'function_call', call_id: callId, name: 'act', arguments: args } }));
          socket.write(wsFrame(1, { type: 'response.done', response: { id: `resp_${callNum}`, status: 'completed' } }));
        }
      }
    });
  });

  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const origin = `http://127.0.0.1:${server.address().port}`;
  let moves = 0;
  let shots = 0;
  const fakePage = () => ({
    navigate: async () => {},
    close: async () => {},
    evaluateJson: async (code) => (code.includes('querySelectorAll') ? [] : { mode: 'cards', score: moves * 10, moves, stateSig: `sig_${moves}` }),
    captureScreenshot: async () => `data:image/png;base64,${Buffer.from(`\x89PNG\r\n\x1a\nframe-${shots++}`, 'binary').toString('base64')}`,
    sendCdp: async (_method, params) => { if (params.type === 'keyDown') moves += 1; return {}; },
  });

  try {
    const outDir = join(tmp, 'duplex-run');
    const driver = createAttestedGameplayDriver({
      browserPort: fakePage,
      topology: 'minicpm_o55_duplex',
      model: 'openbmb/MiniCPM-o-5_5',
      arenaPreset: 'cards',
      targetChangedMoves: 1,
      maxTurns: 3,
      captureMinGapMs: 10,
      turnTimeoutMs: 3000,
    });
    const session = await runTurnkeyLiveGameplaySession({
      outDir,
      htmlPath: 'tests/apps/fixtures/card_and_strategy_showcase.html',
      upstreamOrigin: origin,
      game: 'Card & Strategy',
      topology: 'minicpm_o55_duplex',
      model: 'openbmb/MiniCPM-o-5_5',
      auditOpts: { minChangedMoves: 1, minCaptureGapMs: 5 },
      pollGpu: async () => 'Simulated GPU, 1.0, 1000, 2000, 10',
      executeBrowserRun: driver,
    });
    assert.equal(observed.autoResponse, true);
    assert.equal(observed.bareBase64Only, true);
    assert.equal(observed.listenTicks, 1);
    assert.equal(observed.sawSessionClose, true);
    assert.equal(session.ok, true, JSON.stringify(session.provenanceResult?.violations));
    const bundle = JSON.parse(readFileSync(session.files.bundle, 'utf8'));
    const strict = verifyLiveProvenanceBundle(bundle, { minChangedMoves: 1, minCaptureGapMs: 5, requireCompleteAttestation: true });
    assert.equal(strict.ok, true, JSON.stringify(strict.violations));
    assert.equal(strict.metrics.unattributedCdpInputCount, 0);
    const lat = summarizeTurnLatencies(bundle.wireEvents);
    assert.equal(lat.count, 1);
  } finally {
    server.close();
    rmSync(tmp, { recursive: true, force: true });
  }
});
