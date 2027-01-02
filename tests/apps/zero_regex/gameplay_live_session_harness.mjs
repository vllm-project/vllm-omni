// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { closeSync, fchmodSync, fsyncSync, lstatSync, openSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { basename, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createLiveWireTapProxy, probeUpstreamEnvelope, sha256Hex } from './gameplay_live_proxy.mjs';
import { correlateLiveProvenance, verifyLiveProvenanceBundle, formatVerifiedLiveEvidence } from './gameplay_live_provenance.mjs';
import { createSharedMonotonicClock, createGpuTelemetrySampler, summarizeTurnLatencies,
  sealPreAuditManifest, verifySealedManifest } from './gameplay_gpu_telemetry.mjs';

const policy = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; connect-src 'none'";
function freeze(value) {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) {
    Object.values(value).forEach(freeze);
    Object.freeze(value);
  }
  return value;
}

export async function serveOfflineArena({ htmlPath, host = '127.0.0.1', port = 0 }) {
  const path = htmlPath instanceof URL ? fileURLToPath(htmlPath) : htmlPath;
  const page = readFileSync(path), route = '/' + encodeURIComponent(basename(path));
  const sockets = new Set();
  let count = 0, closing;
  const server = createServer((req, res) => {
    count++;
    const target = req.url.split('?')[0];
    res.setHeader('Content-Security-Policy', policy);
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    if (target !== '/' && target !== route) return res.writeHead(404).end();
    if (!['GET', 'HEAD'].includes(req.method)) return res.writeHead(405, { Allow: 'GET, HEAD' }).end();
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Content-Length': page.length });
    res.end(req.method === 'HEAD' ? undefined : page);
  });
  server.on('connection', socket => {
    sockets.add(socket);
    socket.once('close', () => sockets.delete(socket));
    if (closing) socket.destroy();
  });
  await new Promise((ready, reject) => {
    server.once('error', reject);
    server.listen(port, host, () => { server.off('error', reject); ready(); });
  });
  const address = server.address();
  const ip = address.family === 'IPv6' ? '[' + address.address + ']' : address.address;
  function close() {
    if (!closing) {
      closing = new Promise(done => server.close(done));
      for (const socket of sockets) socket.destroy();
    }
    return closing;
  }
  return Object.freeze({ url: 'http://' + ip + ':' + address.port + '/', port: address.port, requestCount: () => count, close });
}

function destinations(outDir) {
  const current = lstatSync(outDir, { throwIfNoEntry: false });
  if (current && (!current.isDirectory() || readdirSync(outDir).length)) {
    throw Object.assign(new Error('Use a new or empty evidence directory'), { code: 'EEXIST' });
  }
  const at = name => join(outDir, name);
  return { wireEvents: at('wire-events.json'), cdpEvents: at('cdp-events.json'), stateSnapshots: at('snapshots.json'),
    decisions: at('decisions.json'), telemetry: at('telemetry.json'), manifest: at('manifest.json') };
}

function makeRecorders(clock, secrets, lastReply) {
  const cdpEvents = [], stateSnapshots = [], decisions = [];
  const restricted = text => typeof text === 'string' && secrets.some(s => text.includes(s));
  const clean = value => JSON.parse(JSON.stringify(value, (_, v) => restricted(v) ? '[REDACTED]' : v));
  let accepting = true, observation;
  function stamp() {
    if (!accepting) throw new Error('Recording has ended');
    return clock();
  }
  function append(log, entry) {
    const saved = freeze(clean(entry));
    log.push(saved);
    return saved;
  }
  function recordCdpEvent({ method, params = {}, imageDataUrl, imageSha256, isEmergencyRelease,
    attemptId, decisionId, obsId, mcpInput, kind }) {
    if (['Page.captureScreenshot', 'mcpCapture', 'MCP.captureScreenshot'].includes(method)) {
      observation = obsId ??= 'capture-' + cdpEvents.length;
    }
    const e = { ...stamp(), clockDomain: 'local_monotonic', cdpSeq: cdpEvents.length, method, params, imageDataUrl,
      imageSha256, isEmergencyRelease, attemptId, decisionId, obsId, mcpInput, kind };
    if (restricted(imageDataUrl)) {
      e.imageSha256 = sha256Hex(imageDataUrl);
      if (imageSha256 && imageSha256 !== e.imageSha256) e.conflict = true;
      delete e.imageDataUrl;
    }
    return append(cdpEvents, e);
  }
  function recordSnapshot({ stateSig, score, moves, blocked }) {
    return append(stateSnapshots, { ...stamp(), snapSeq: stateSnapshots.length, stateSig, score, moves, blocked });
  }
  function recordDecision({ stepIndex = decisions.length, operationId, action, authorizedVerdict, rationale, replySeq = lastReply(),
    obsId = observation, decisionId = 'decision-' + decisions.length, preInputRefused = false,
    attemptId = authorizedVerdict === 'authorized' ? 'attempt-' + decisions.length : null }) {
    return append(decisions, { ...stamp(), clockDomain: 'local_monotonic', decisionSeq: decisions.length, stepIndex,
      decisionId, attemptId, replySeq, obsId, preInputRefused, operationId, action, authorizedVerdict, rationale });
  }
  const recordMcpInput = input => recordCdpEvent({ ...input, method: 'mcpInput', params: input.params ?? input.mcpInput ?? input });
  // Complete a previously authorized attempt without overwriting its original authorization time.
  function recordReceipt({ attemptId, driverReceipt }) {
    const { atMonoNs } = stamp(), i = decisions.findIndex(d => d.attemptId === attemptId);
    const d = decisions[i], sent = driverReceipt?.issuedInput;
    if (!attemptId || d?.authorizedVerdict !== 'authorized' || d.receipt || !driverReceipt) throw new TypeError('Unknown or closed attempt');
    const preInputRefused = sent?.preInputRefused ?? driverReceipt.preInputRefused ?? d.preInputRefused;
    if (typeof preInputRefused !== 'boolean' || sent?.preInputRefused != null &&
        driverReceipt.preInputRefused != null && sent.preInputRefused !== driverReceipt.preInputRefused) {
      throw new TypeError('Inconsistent pre-input refusal');
    }
    const effectOccurred = Boolean(driverReceipt.effectOccurred);
    const receipt = { atMonoNs, clockDomain: 'local_monotonic', status: driverReceipt.status, code: driverReceipt.code,
      dispatchedToPage: sent?.dispatchedToPage, effectOccurred, stateDelta: { preInputRefused, effectOccurred } };
    return decisions[i] = freeze(clean({ ...d, preInputRefused, receipt }));
  }
  return { callbacks: { recordCdpEvent, recordMcpInput, recordSnapshot, recordDecision, recordReceipt }, clean,
    finish() {
      accepting = false;
      return freeze({ cdpEvents, stateSnapshots, decisions });
    } };
}

function writeDerived(path, data) {
  const fd = openSync(path, 'wx', 0o600);
  try {
    fchmodSync(fd, 0o600);
    writeFileSync(fd, data, 'utf8');
    fsyncSync(fd);
  } finally { closeSync(fd); }
}

function runtimeTable({ telemetry: t, latencies: l, interval, custom, manifestSha256, bundleSha256, inventory, ok }) {
  const series = values => values.join(' / ');
  const memory = t.available ? series([t.baselineVramMiB, t.peakVramMiB, t.vramTotalMiB]) : 'Unavailable';
  const latency = l.count ? series([l.p50Ms, l.p95Ms, l.maxMs].map(v => v.toFixed(2))) : 'Unavailable';
  const source = custom ? 'Custom poller, unverified' : 'Local nvidia-smi';
  const observations = t.samples.map(s => s.atMonoNs);
  const span = t.available ? ((observations.at(-1) - observations[0]) * 1e-6).toFixed(2) : 'Unavailable';
  let largestGap = 0;
  for (let i = 1; i < observations.length; i++) largestGap = Math.max(largestGap, observations[i] - observations[i - 1]);
  return ['', '### Runtime Telemetry & Sealed Manifest', '', '| Measurement | Result |', '| --- | --- |',
    '| Session verdict | ' + (ok ? 'PASS' : 'FAIL') + ' |',
    '| Upstream inventory | ' + (inventory ? 'Read' : 'Probe failed') + ' |',
    '| GPU source | ' + source + ' |',
    '| Baseline / Peak / Total VRAM (MiB) | ' + memory + ' |',
    '| Final VRAM (MiB) | ' + (t.finalVramMiB ?? 'Unavailable') + ' |',
    '| Maximum GPU utilization (%) | ' + (t.maxGpuUtilPct ?? 'Unavailable') + ' |',
    '| GPU Samples | ' + t.sampleCount + ' |',
    '| Requested poll interval (ms) | ' + interval + ' |',
    '| First to last GPU sample (ms) | ' + span + ' |',
    '| Largest gap between GPU samples (ms) | ' + (t.sampleCount > 1 ? (largestGap * 1e-6).toFixed(2) : 'Unavailable') + ' |',
    '| Timed replies | ' + l.count + ' |',
    '| Turn Latency (p50 / p95 / max ms) | ' + latency + ' |',
    '| manifest.json SHA-256 | ' + manifestSha256 + ' |',
    '| bundle.json SHA-256 | ' + bundleSha256 + ' |', '',
    'Peak memory is the highest successful sample. A short spike can occur between polls. Confirm that the poller observes the inference host.',
    'The baseline and final values use the first and last successful polls. Missing readings contribute no sample.',
    'Each timed reply is one HTTP completion or duplex tool response. A single move can use several requests.',
    'The manifest covers five input records. Keep its digest independently. The bundle and this report are derived after verification.', ''].join('\n');
}

export async function runTurnkeyLiveGameplaySession({
  upstreamOrigin, htmlPath, urlQuery = '', game, topology, model, vllmVersion = 'unreported',
  forbiddenSecrets = [], baseSha = '', headSha = '', outDir,
  auditOpts = { minChangedMoves: 5, minCaptureGapMs: 550 }, telemetryIntervalMs = 250,
  pollGpu, verifiedGpuHost = false, executeBrowserRun, onManifestSealed,
}) {
  if (typeof executeBrowserRun !== 'function') throw new TypeError('A browser driver is required');
  if (onManifestSealed !== undefined && typeof onManifestSealed !== 'function') throw new TypeError('Invalid manifest callback');
  if (typeof outDir !== 'string' || !outDir.trim()) throw new TypeError('A session directory is required');
  const dir = resolve(outDir), files = destinations(dir);
  const secrets = forbiddenSecrets.filter(s => typeof s === 'string' && s);
  const clock = createSharedMonotonicClock();
  const latestReply = () => {
    const seen = new Set(); let seq;
    for (const e of proxy?.getEvents() ?? []) {
      const s = e.summary, ws = e.transport !== 'http';
      if (e.direction !== 'server_to_client' || !s.modelRawReply) continue;
      if (ws && (s.duplexFrameType === 'conversation.item.created' || s.toolName === '')) continue;
      const key = ws && s.callId ? JSON.stringify([e.connectionId ?? 0, s.callId]) : '';
      if (key && seen.has(key)) continue;
      if (key) seen.add(key);
      seq = e.seq;
    }
    return seq;
  };
  const recorder = makeRecorders(clock, secrets, latestReply);
  const labels = recorder.clean({ game, topology, model, baseSha, headSha, vllmVersion });
  const options = structuredClone(auditOpts);
  let arena, proxy, sampler, telemetry, records;
  try {
    arena = await serveOfflineArena({ htmlPath });
    proxy = await createLiveWireTapProxy({ upstreamOrigin, forbiddenSecrets: secrets, clock });
    sampler = createGpuTelemetrySampler({ intervalMs: telemetryIntervalMs, clock, pollGpu });
    await sampler.start();
    const location = new URL(arena.url);
    location.search = urlQuery;
    const ws = new URL('/v1/realtime', proxy.listenOrigin);
    ws.protocol = 'ws:';
    await executeBrowserRun(Object.freeze({ arenaUrl: location.href, proxyOrigin: proxy.listenOrigin,
      wsProxyUrl: ws.href, clock, ...recorder.callbacks }));
  } finally {
    records = recorder.finish();
    const [, readings] = await Promise.all([proxy?.close(), sampler?.stop(), arena?.close()]);
    if (readings) telemetry = freeze(recorder.clean(readings));
  }

  const wireEvents = proxy.getEvents(), chainHeadSha256 = proxy.getChainHead();
  const latencies = summarizeTurnLatencies(wireEvents);
  const gpuSnapshot = telemetry.available ? { gpuModel: telemetry.gpuModel, vramUsedMiB: telemetry.peakVramMiB,
    vramTotalMiB: telemetry.vramTotalMiB, driverVersion: telemetry.driverVersion } : null;
  const telemetrySource = pollGpu ? 'custom_injected' : 'nvidia_smi';
  const probe = await probeUpstreamEnvelope({ upstreamOrigin, gpuSnapshot, telemetrySource, verifiedGpuHost,
    vllmVersion: labels.vllmVersion }).catch(() => null);
  const envelope = recorder.clean(probe ?? { originKind: 'unverified_upstream', probeFailed: true, gpuSnapshot,
    telemetrySource: pollGpu ? 'custom_injected' : null });

  const raw = { wireEvents, ...records, telemetry, chainHeadSha256, baseSha: labels.baseSha, headSha: labels.headSha };
  const manifest = sealPreAuditManifest(dir, raw);
  // Pin the bytes generated here before calling any external evidence custodian.
  const manifestSha256 = sha256Hex(JSON.stringify(manifest, null, 2) + '\n');
  if (onManifestSealed) await onManifestSealed(freeze({ manifestSha256, chainHeadSha256, manifestPath: files.manifest }));
  const manifestCheck = verifySealedManifest(dir, { expectedManifestSha256: manifestSha256 });
  const result = { manifestCheck, telemetry, latencies, outDir: dir, files };
  if (!manifestCheck.ok) return freeze({ ...result, ok: false, provenanceResult: null });

  const bundle = correlateLiveProvenance({ ...labels, ...records, envelope, wireEvents, forbiddenSecrets: secrets });
  // The manifest check pins the recorder's head. Honor an additional independent head if supplied.
  options.expectedChainHeadSha256 ||= chainHeadSha256;
  const provenanceResult = verifyLiveProvenanceBundle(bundle, options);
  const ok = !!probe && provenanceResult.ok;
  const bundleBytes = JSON.stringify(bundle, null, 2) + '\n';
  let evidence = formatVerifiedLiveEvidence([bundle], { baseSha: labels.baseSha || 'unreported', headSha: labels.headSha || 'unreported',
    forbiddenSecrets: secrets, auditOpts: options });
  if (!probe) {
    evidence = evidence.replace('## End-to-end evidence', '## End-to-end evidence\n\n' +
      '**Session failed.** The upstream inventory probe failed. The table below covers the recorded provenance only.');
  }
  evidence += runtimeTable({ telemetry, latencies, interval: telemetryIntervalMs, custom: !!pollGpu,
    manifestSha256, bundleSha256: sha256Hex(bundleBytes), inventory: !!probe, ok });
  files.bundle = join(dir, 'bundle.json');
  files.evidence = join(dir, 'LIVE_EVIDENCE.md');
  writeDerived(files.bundle, bundleBytes);
  writeDerived(files.evidence, evidence);
  return freeze({ ...result, ok, provenanceResult });
}
