// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { execFile } from 'node:child_process';
import { chmodSync, closeSync, constants, fchmodSync, fstatSync, fsyncSync, lstatSync, mkdirSync, openSync,
  readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { sha256Hex } from './gameplay_live_proxy.mjs';

function freeze(value) {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) {
    Object.values(value).forEach(freeze);
    Object.freeze(value);
  }
  return value;
}

export function createSharedMonotonicClock() {
  const startHr = process.hrtime.bigint(), startWallMs = Date.now();
  return () => {
    const elapsed = process.hrtime.bigint() - startHr;
    return Object.freeze({ atMonoNs: Number(elapsed), atIso: new Date(startWallMs + Number(elapsed / 1000000n)).toISOString() });
  };
}

function defaultPollNvidiaSmi() {
  const args = ['--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'];
  return new Promise((resolvePoll, reject) => {
    execFile('nvidia-smi', args, { timeout: 1500, encoding: 'utf8', windowsHide: true },
      (error, stdout) => error ? reject(error) : resolvePoll(stdout));
  });
}

export function parseNvidiaSmiCsv(csvText) {
  if (typeof csvText !== 'string' || !csvText.trim()) return null;
  const models = new Map(), drivers = new Set();
  let vramUsedMiB = 0, vramTotalMiB = 0, gpuUtilPct = 0;
  for (const line of csvText.trim().split('\n')) {
    const fields = line.split(',').map(s => s.trim());
    if (fields.length !== 5 || fields.some(s => !s || ['N/A', '[Not Supported]'].includes(s))) return null;
    const [name, driver] = fields, numbers = fields.slice(2);
    if (numbers.some(s => [...s].some(c => !'0123456789.'.includes(c)))) return null;
    const [used, total, util] = numbers.map(Number);
    if (![used, total, util].every(Number.isFinite) || total <= 0 || used > total || util > 100) return null;
    models.set(name, (models.get(name) ?? 0) + 1);
    drivers.add(driver);
    vramUsedMiB += used; vramTotalMiB += total;
    gpuUtilPct = Math.max(gpuUtilPct, util);
  }
  if (!Number.isFinite(vramTotalMiB)) return null;
  const gpuModel = [...models].map(([name, n]) => (n > 1 ? n + 'x ' : '') + name).join(' + ');
  return Object.freeze({ gpuModel, driverVersion: [...drivers].join(' / '), vramUsedMiB, vramTotalMiB, gpuUtilPct });
}

export function createGpuTelemetrySampler({
  intervalMs = 250, clock = createSharedMonotonicClock(), pollGpu = defaultPollNvidiaSmi,
} = {}) {
  if (!Number.isInteger(intervalMs) || intervalMs < 1 || intervalMs > 2147483647) throw new RangeError('Invalid intervalMs');
  const samples = [];
  let timer, baseline, inFlight, stopping;
  async function sample() {
    try {
      const reading = parseNvidiaSmiCsv(await pollGpu());
      if (reading) samples.push({ ...clock(), ...reading });
    } catch {} // A failed poll contributes no reading.
  }
  function poll() {
    if (!inFlight) inFlight = sample().finally(() => { inFlight = null; });
    return inFlight;
  }
  function start() {
    if (stopping) throw new Error('Sampler already stopped');
    if (!baseline) {
      baseline = poll();
      timer = setInterval(poll, intervalMs);
    }
    return baseline;
  }
  function stop() {
    if (stopping) return stopping;
    clearInterval(timer);
    stopping = (async () => {
      await inFlight;
      if (baseline) await sample();
      let peak = null, maxGpuUtilPct = null;
      for (const s of samples) {
        if (!peak || s.vramUsedMiB > peak.vramUsedMiB) peak = s;
        maxGpuUtilPct = Math.max(maxGpuUtilPct ?? 0, s.gpuUtilPct);
      }
      return freeze({ available: !!peak, gpuModel: peak?.gpuModel ?? '', driverVersion: peak?.driverVersion ?? '',
        sampleCount: samples.length, baselineVramMiB: samples[0]?.vramUsedMiB ?? null,
        peakVramMiB: peak?.vramUsedMiB ?? null, finalVramMiB: samples.at(-1)?.vramUsedMiB ?? null,
        vramTotalMiB: peak?.vramTotalMiB ?? null, maxGpuUtilPct, samples });
    })();
    return stopping;
  }
  return Object.freeze({ start, stop });
}

export function summarizeTurnLatencies(wireEvents) {
  const http = new Map(), ws = new Map(), replied = new Set(), completed = new Map(), values = [];
  const relevant = ['input_audio_buffer.append', 'input_audio_buffer.commit', 'conversation.item.create'];
  for (const e of wireEvents) {
    if (!Number.isFinite(e?.atMonoNs) || e.atMonoNs < 0) continue;
    const s = e.summary ?? {}, path = typeof e.path === 'string' ? e.path.split('?')[0] : '';
    const id = e.connectionId ?? s.connectionId ?? e.wsConnectionId ?? 0;
    const chat = e.transport === 'http' && path === '/v1/chat/completions';
    const duplex = ['ws', 'websocket'].includes(e.transport) && path === '/v1/realtime';
    if (e.direction === 'client_to_server') {
      if (chat && e.seq != null) http.set(e.seq, e.atMonoNs);
      const pace = s.duplexFrameType === 'input_audio_buffer.append' && !s.videoFrameDigests?.length && ws.has(id) && !replied.has(id);
      if (duplex && relevant.includes(s.duplexFrameType) && !pace) { ws.set(id, e.atMonoNs); replied.delete(id); }
    } else if (e.direction === 'server_to_client') {
      // Realtime servers announce items and argument completion before the named output item finishes.
      if (duplex && (s.duplexFrameType === 'conversation.item.created' || s.toolName === '')) continue;
      const seq = e.requestSeq ?? s.requestSeq;
      const linked = chat || (e.transport === 'http' && !path);
      const start = linked ? http.get(seq) : duplex && s.modelRawReply ? ws.get(id) : undefined;
      if (start !== undefined && e.atMonoNs >= start) {
        if (duplex && s.callId) {
          const key = JSON.stringify([id, s.callId]);
          if (completed.get(key) === s.modelRawReply) continue;
          completed.set(key, s.modelRawReply);
        }
        values.push(e.atMonoNs - start);
        if (linked) http.delete(seq);
        else if (duplex) replied.add(id);
      }
    }
  }
  values.sort((a, b) => a - b);
  const count = values.length;
  // Keep integer nanoseconds until after nearest-rank selection, then round to hundredths of a millisecond.
  const at = p => count ? Math.round(values[Math.max(0, Math.ceil(count * p / 100) - 1)] / 10000) / 100 : null;
  return Object.freeze({ count, minMs: at(0), p50Ms: at(50), p95Ms: at(95), maxMs: at(100) });
}

const names = ['wire-events.json', 'cdp-events.json', 'snapshots.json', 'decisions.json', 'telemetry.json'];
const genesis = '0'.repeat(64);
const json = x => Buffer.from(JSON.stringify(x, null, 2) + '\n', 'utf8');
function write(path, bytes) {
  const fd = openSync(path, 'wx', 0o600);
  try {
    fchmodSync(fd, 0o600);
    writeFileSync(fd, bytes);
    fsyncSync(fd);
  } finally { closeSync(fd); }
}

// Set permissions on newly created parents as well, even with a restrictive process umask.
function createDirectory(dir) {
  const parent = dirname(dir);
  if (parent !== dir && !lstatSync(parent, { throwIfNoEntry: false })) createDirectory(parent);
  try { mkdirSync(dir, { mode: 0o700 }); }
  catch (error) {
    if (error.code === 'EEXIST') return;
    throw error;
  }
  chmodSync(dir, 0o700);
}
const digest = s => typeof s === 'string' && s.length === 64 && [...s].every(c => '0123456789abcdef'.includes(c));

export function sealPreAuditManifest(outDir, {
  wireEvents, cdpEvents, stateSnapshots, decisions, telemetry, chainHeadSha256, baseSha = '', headSha = '',
}) {
  const dir = resolve(outDir), files = {};
  const raw = [wireEvents, cdpEvents, stateSnapshots, decisions, telemetry];
  if (!raw.slice(0, 4).every(Array.isArray) || !telemetry || typeof telemetry !== 'object' || Array.isArray(telemetry)) {
    throw new TypeError('Expected session records');
  }
  createDirectory(dir);
  if (!lstatSync(dir).isDirectory() || readdirSync(dir).length) {
    throw Object.assign(new Error('Evidence directory must be empty'), { code: 'EEXIST' });
  }
  chmodSync(dir, 0o700);
  for (const [i, name] of names.entries()) {
    const bytes = json(raw[i]);
    write(join(dir, name), bytes);
    files[name] = { byteLength: bytes.length, sha256: sha256Hex(bytes) };
  }
  const fields = { version: 1, sealedAtIso: new Date().toISOString(), baseSha, headSha,
    chainHeadSha256: chainHeadSha256 ?? wireEvents.at(-1)?.eventSha256 ?? genesis, files };
  // This checksum detects metadata edits. Retain the digest of the whole manifest outside the directory.
  const manifest = { ...fields, contentSha256: sha256Hex(json(fields)) };
  write(join(dir, 'manifest.json'), json(manifest));
  return freeze(manifest);
}

function read(dir, name) {
  const fd = openSync(join(dir, name), constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const info = fstatSync(fd);
    if (!info.isFile() || (info.mode & 0o777) !== 0o600 || info.nlink !== 1) throw new Error('Unsafe evidence file');
    return readFileSync(fd);
  } finally { closeSync(fd); }
}

export function verifySealedManifest(outDir, { expectedManifestSha256 } = {}) {
  const fail = detail => Object.freeze({ ok: false, code: 'MANIFEST_DIGEST_MISMATCH', detail });
  let current = 'manifest.json';
  try {
    const dir = resolve(outDir), info = lstatSync(dir);
    if (!info.isDirectory() || (info.mode & 0o777) !== 0o700) return fail('Unsafe directory');
    const bytes = read(dir, current), manifestSha256 = sha256Hex(bytes);
    if (expectedManifestSha256 !== undefined && expectedManifestSha256 !== manifestSha256) return fail(current);
    const manifest = JSON.parse(bytes), { contentSha256, ...fields } = manifest;
    const { version, sealedAtIso, baseSha, headSha, chainHeadSha256, files } = fields;
    if (version !== 1 || new Date(sealedAtIso).toISOString() !== sealedAtIso || !digest(chainHeadSha256) ||
        typeof baseSha !== 'string' || typeof headSha !== 'string' || Object.keys(files).length !== names.length ||
        !bytes.equals(json(manifest)) || contentSha256 !== sha256Hex(json(fields))) return fail(current);
    for (const name of names) {
      current = name;
      const raw = read(dir, name), item = files[name];
      if (item?.byteLength !== raw.length) return fail('Length mismatch in ' + name);
      if (item.sha256 !== sha256Hex(raw)) return fail('Digest mismatch in ' + name);
      const data = JSON.parse(raw);
      if (name === 'telemetry.json' ? !data || typeof data !== 'object' || Array.isArray(data) : !Array.isArray(data)) return fail(name);
      if (name === 'wire-events.json' && (data.length ? data.at(-1)?.eventSha256 : genesis) !== chainHeadSha256) {
        return fail('Terminal wire event does not match the manifest');
      }
    }
    return freeze({ ok: true, manifestSha256, manifest });
  } catch { return fail(current); }
}
