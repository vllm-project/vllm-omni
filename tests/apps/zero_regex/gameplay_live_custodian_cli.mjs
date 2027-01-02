// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { closeSync, constants, fchmodSync, fstatSync, fsyncSync, lstatSync, mkdirSync, openSync,
  readFileSync, realpathSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { summarizeTurnLatencies, verifySealedManifest } from './gameplay_gpu_telemetry.mjs';
import { sha256Hex } from './gameplay_live_proxy.mjs';
import { correlateLiveProvenance, verifyLiveProvenanceBundle, formatVerifiedLiveEvidence } from './gameplay_live_provenance.mjs';
import { runTurnkeyLiveGameplaySession } from './gameplay_live_session_harness.mjs';
import { ARENA_PRESETS, createAttestedGameplayDriver } from './gameplay_live_browser_driver.mjs';

const json = value => JSON.stringify(value, null, 2) + '\n';
const stat = path => lstatSync(path, { throwIfNoEntry: false });
const digest = v => typeof v === 'string' && v.length === 64 && [...v].every(c => '0123456789abcdef'.includes(c));
function real(path) {
  return stat(path) ? realpathSync(path) : join(real(dirname(path)), basename(path));
}
function external(pinFilePath, outDir) {
  const pin = resolve(pinFilePath), file = join(real(dirname(pin)), basename(pin));
  if (outDir) {
    const rel = relative(real(resolve(outDir)), file);
    assert(rel === '..' || rel.startsWith('..' + sep) || isAbsolute(rel), 'Pin must reside outside the session directory');
  }
  assert(!stat(file)?.isSymbolicLink(), 'Unsafe pin path');
  return file;
}
function read(file) {
  const fd = openSync(file, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const s = fstatSync(fd);
    assert(s.isFile() && s.nlink === 1 && (s.mode & 0o777) === 0o600, 'Unsafe file');
    return readFileSync(fd);
  } finally { closeSync(fd); }
}
function write(file, bytes) {
  const fd = openSync(file, 'wx', 0o600);
  try { fchmodSync(fd, 0o600); writeFileSync(fd, bytes); fsyncSync(fd); }
  finally { closeSync(fd); }
}
function pins(file) {
  const { sessions } = JSON.parse(read(file));
  assert(Array.isArray(sessions) && sessions.every(p => typeof p.sessionName === 'string' && p.sessionName.trim() && isAbsolute(p.outDir) &&
    (p.bundleSha256 === undefined || digest(p.bundleSha256)) &&
    digest(p.manifestSha256) && digest(p.chainHeadSha256) && new Date(p.sealedAtIso).toISOString() === p.sealedAtIso), 'Invalid pin store');
  return sessions;
}
function update(file, change) {
  const parent = dirname(file), lock = file + '.lock', temp = file + '.' + randomUUID();
  mkdirSync(parent, { recursive: true, mode: 0o700 });
  const fd = openSync(lock, 'wx', 0o600);
  try {
    const sessions = stat(file) ? pins(file) : [];
    change(sessions);
    write(temp, json({ sessions }));
    renameSync(temp, file);
    const dir = openSync(parent, 'r');
    try { fsyncSync(dir); } finally { closeSync(dir); }
  } finally {
    closeSync(fd); unlinkSync(lock);
    if (stat(temp)) unlinkSync(temp);
  }
}
function lookup(file, key) {
  const matches = pins(file).filter(p => p.sessionName === key || p.outDir === real(resolve(key)));
  assert(matches.length === 1, 'Missing or ambiguous external pin');
  return matches[0];
}
export function createExternalPinCustodian({ pinFilePath, outDir, sessionName }) {
  const file = external(pinFilePath, outDir);
  return Object.freeze({
    onManifestSealed(info) {
      const dir = real(resolve(info.outDir ?? outDir ?? dirname(info.manifestPath)));
      const name = info.sessionName ?? sessionName ?? basename(dir);
      const { manifestSha256, chainHeadSha256 } = info;
      assert(typeof name === 'string' && name.trim() && digest(manifestSha256) && digest(chainHeadSha256), 'Invalid external pin');
      if (info.manifestPath) assert.equal(real(resolve(info.manifestPath)), join(dir, 'manifest.json'));
      update(external(file, dir), sessions => {
        assert(!sessions.some(p => p.sessionName === name || p.outDir === dir), 'Session already pinned');
        sessions.push({ sessionName: name, outDir: dir, manifestSha256, chainHeadSha256, sealedAtIso: new Date().toISOString() });
      });
    },
    readPin(key) {
      const { bundleSha256, ...pin } = lookup(file, key);
      external(file, pin.outDir);
      return Object.freeze(pin);
    },
  });
}

const strict = opts => ({ minChangedMoves: 5, minCaptureGapMs: 550, ...opts, requireCompleteAttestation: true });
export function verifyExternallyPinnedSession({ outDir, pinFilePath, sessionName, forbiddenSecrets = [], auditOpts }) {
  let code = 'EXTERNAL_PIN_MISMATCH', info = {}, latencies = null;
  try {
    const dir = resolve(outDir), pin = lookup(external(pinFilePath, dir), sessionName ?? dir);
    const { manifestSha256, chainHeadSha256 } = pin;
    info = { manifestSha256, chainHeadSha256 };
    if (auditOpts?.expectedChainHeadSha256) assert.equal(auditOpts.expectedChainHeadSha256, chainHeadSha256);
    code = 'MANIFEST_DIGEST_MISMATCH';
    const sealed = verifySealedManifest(dir, { expectedManifestSha256: manifestSha256 });
    assert(sealed.ok && sealed.manifest.chainHeadSha256 === chainHeadSha256);
    const raw = name => {
      const bytes = read(join(dir, name));
      assert.equal(sha256Hex(bytes), sealed.manifest.files[name].sha256);
      return JSON.parse(bytes);
    };
    const wireEvents = raw('wire-events.json'), cdpEvents = raw('cdp-events.json');
    const stateSnapshots = raw('snapshots.json'), decisions = raw('decisions.json');
    latencies = summarizeTurnLatencies(wireEvents);
    code = 'BUNDLE_MISMATCH';
    const bytes = read(join(dir, 'bundle.json')), original = JSON.parse(bytes);
    info.bundleSha256 = sha256Hex(bytes);
    if (pin.bundleSha256) assert.equal(info.bundleSha256, pin.bundleSha256);
    const report = join(dir, 'LIVE_EVIDENCE.md'), gpu = original.envelope?.gpuSnapshot, t = raw('telemetry.json');
    if (stat(report)) assert(read(report).includes('| bundle.json SHA-256 | ' + info.bundleSha256 + ' |'));
    if (original.envelope?.originKind === 'live_gpu_upstream') assert(t.available && original.envelope.telemetrySource === 'nvidia_smi' &&
      t.gpuModel === gpu?.gpuModel && t.peakVramMiB === gpu.vramUsedMiB && t.vramTotalMiB === gpu.vramTotalMiB);
    const { game, model, topology } = original.trace;
    const bundle = correlateLiveProvenance({ wireEvents, cdpEvents, stateSnapshots, decisions, game, model, topology,
      envelope: original.envelope, forbiddenSecrets });
    assert.deepEqual(bundle, original);
    assert(bytes.equals(Buffer.from(json(bundle))));
    code = 'ATTESTATION_MISSING';
    const audit = verifyLiveProvenanceBundle(bundle, { ...strict(auditOpts), expectedChainHeadSha256: chainHeadSha256 });
    const violations = [...audit.violations], metrics = { ...audit.traceAudit.metrics, ...audit.metrics };
    const shots = cdpEvents.filter(e => e.method === 'Page.captureScreenshot');
    if (shots.some((e, i) => i && e.atMonoNs - shots[i-1].atMonoNs < (auditOpts?.minCaptureGapMs ?? 550) * 1e6)) {
      violations.push({ code: 'CAPTURE_QUOTA_EXCEEDED' });
    }
    for (const [i, d] of decisions.entries()) {
      const allowed = d.authorizedVerdict === 'authorized', receipt = d.receipt;
      const transport = wireEvents[d.replySeq]?.transport;
      if (!['minicpm_o55_duplex', 'qwen3_molmo_http'].includes(topology) || transport !== (topology === 'minicpm_o55_duplex' ? 'ws' : 'http') ||
          allowed && (!receipt || receipt.dispatchedToPage !== !d.preInputRefused || d.preInputRefused && receipt.status !== 'refused')) {
        violations.push({ code, stepIndex: i });
      }
    }
    for (const e of cdpEvents.filter(e => e.isEmergencyRelease)) {
      const d = decisions.find(d => d.attemptId && d.attemptId === e.attemptId && d.decisionId === e.decisionId && d.obsId === e.obsId);
      const prior = cdpEvents.findLast(p => p.attemptId === e.attemptId && p.cdpSeq < e.cdpSeq && p.method === e.method && p.params.type !== 'mouseMoved');
      assert(d?.receipt?.dispatchedToPage && d.receipt.atMonoNs >= e.atMonoNs && prior &&
        (e.params.type === 'keyUp' && prior.params.type === 'keyDown' && prior.params.code === e.params.code ||
         e.params.type === 'mouseReleased' && prior.params.type === 'mousePressed' && prior.params.button === e.params.button));
    }
    return { ...info, ok: !violations.length, violations, metrics, latencies, traceSha256: metrics.traceSha256, attestation: audit.attestation };
  } catch {
    return { ...info, ok: false, violations: [{ code }], metrics: {}, latencies, traceSha256: null };
  }
}

export async function runAttestedArenaMatrix(opts) {
  const { upstreamOrigin, arenas = ['2048','cards','tactical'], topology, model, browserPortFactory, outRootDir,
    pinFilePath, baseSha, headSha, vllmVersion, forbiddenSecrets = [], verifiedGpuHost = false, pollGpu } = opts;
  const root = resolve(outRootDir), file = external(pinFilePath), auditOpts = strict(opts.auditOpts);
  const host = new URL(upstreamOrigin).hostname, local = ['localhost','[::1]'].includes(host) || host.startsWith('127.');
  const disabled = !pollGpu && !local && verifiedGpuHost !== true;
  assert(Number.isSafeInteger(auditOpts.minChangedMoves) && auditOpts.minChangedMoves >= 0);
  assert(arenas.length && arenas.every(k => Object.hasOwn(ARENA_PRESETS, k)) && new Set(arenas).size === arenas.length, 'Invalid arenas');
  const evidencePath = join(root, 'COMBINED_LIVE_EVIDENCE.md');
  assert(!stat(evidencePath) && file !== real(evidencePath), 'Use a new matrix output');
  for (const key of arenas) external(file, join(root, key));
  mkdirSync(root, { mode: 0o700, recursive: true });
  const sessions = [], bundles = [], lines = ['### External manifest pins and runtime', '',
    '| Arena | Session | Manifest SHA-256 | Peak / total VRAM (MiB) | p50 / p95 / max ms |',
    '| --- | --- | --- | --- | --- |'];
  for (const key of arenas) {
    const outDir = join(root, key), { htmlPath, game, urlQuery } = ARENA_PRESETS[key];
    let summary;
    try {
      const custodian = createExternalPinCustodian({ pinFilePath: file, outDir, sessionName: key });
      const driver = createAttestedGameplayDriver({ targetChangedMoves: Math.max(1, auditOpts.minChangedMoves), ...opts, arenaPreset: key,
        browserPort: browserPortFactory ? () => browserPortFactory(key) : opts.browserPort });
      const result = await runTurnkeyLiveGameplaySession({ game, upstreamOrigin, model, topology, baseSha, headSha, urlQuery,
        htmlPath: fileURLToPath(new URL('../../../' + htmlPath, import.meta.url)), vllmVersion, verifiedGpuHost,
        pollGpu: disabled ? async () => null : pollGpu,
        outDir, auditOpts, forbiddenSecrets, onManifestSealed: custodian.onManifestSealed,
        executeBrowserRun: async ctx => { summary = await driver(ctx); } });
      const replay = verifyExternallyPinnedSession({ outDir, pinFilePath: file, forbiddenSecrets, auditOpts });
      const violations = [...replay.violations];
      if (!result.ok && replay.ok) violations.push({ code: 'UPSTREAM_PROBE_FAILED' });
      if (summary.changedMoves < auditOpts.minChangedMoves) violations.push({ code: 'INSUFFICIENT_GAMEPLAY_MOVES' });
      const ok = !violations.length;
      const bytes = read(result.files.bundle), bundle = JSON.parse(bytes);
      if (replay.ok) {
        assert.equal(replay.traceSha256, result.provenanceResult.metrics.traceSha256);
        assert.equal(replay.bundleSha256, sha256Hex(bytes));
        update(file, all => {
          const pin = all.find(p => p.outDir === real(outDir));
          assert(pin.manifestSha256 === replay.manifestSha256 && !pin.bundleSha256);
          pin.bundleSha256 = replay.bundleSha256;
        });
        assert(verifyExternallyPinnedSession({ outDir, pinFilePath: file, forbiddenSecrets, auditOpts }).ok);
      }
      const t = result.telemetry, l = replay.latencies;
      const vram = t.available ? t.peakVramMiB + ' / ' + t.vramTotalMiB : 'Unavailable';
      const latency = l?.count ? [l.p50Ms, l.p95Ms, l.maxMs].join(' / ') : 'Unavailable';
      lines.push('| ' + [key, ok ? 'PASS' : 'FAIL', replay.manifestSha256, vram, latency].join(' | ') + ' |');
      sessions.push({ ...replay, ok, violations, arena: key, outDir, summary, peakVramMiB: t.peakVramMiB,
        originKind: replay.ok ? bundle.envelope.originKind : 'unverified_upstream', vramTotalMiB: t.vramTotalMiB });
      if (replay.ok) bundles.push(bundle);
    } catch (e) {
      sessions.push({ arena: key, outDir, ok: false, violations: [{ code: 'SESSION_FAILED' }] });
      lines.push('| ' + key + ' | FAIL | Incomplete | — | — |');
    }
    if (opts.signal?.aborted) break;
  }
  const ok = sessions.length === arenas.length && sessions.every(s => s.ok);
  const evidence = formatVerifiedLiveEvidence(bundles, { baseSha, headSha, forbiddenSecrets, auditOpts });
  const source = disabled ? 'Unverified upstream · remote GPU host unconfirmed.' :
    pollGpu ? 'Unverified upstream · custom GPU poller.' : 'Local nvidia-smi telemetry when available.';
  const title = '# Arena matrix · ' + (ok ? 'PASS' : 'FAIL') + '\n\n';
  write(evidencePath, title + lines.join('\n') + '\n\n' + source + ' Latencies are per model reply.\n\n' + evidence);
  return { ok, sessions, evidencePath, pinFilePath: file };
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  try {
    const args = process.argv.slice(2), opts = {}, flags = new Map([
      ['--upstream','upstreamOrigin'], ['--cdp-origin','cdpHttpOrigin'], ['--cdp-ws','cdpWsUrl'],
      ['--topology','topology'], ['--model','model'], ['--grounder-model','grounderModel'], ['--arenas','arenas'],
      ['--out-dir','outRootDir'], ['--pin-file','pinFilePath'], ['--min-moves','minMoves'],
      ['--base-sha','baseSha'], ['--head-sha','headSha'], ['--vllm-version','vllmVersion']]);
    while (args.length) {
      const flag = args.shift();
      if (flag === '--verified-gpu-host') { assert(!opts.verifiedGpuHost); opts.verifiedGpuHost = true; continue; }
      assert(flags.has(flag) && !Object.hasOwn(opts, flags.get(flag)) && args[0] && !args[0].startsWith('--'));
      opts[flags.get(flag)] = args.shift();
    }
    if (opts.arenas) opts.arenas = opts.arenas.split(',').map(s => s.trim());
    const n = Number(opts.minMoves ?? 5);
    assert(opts.upstreamOrigin && opts.model && opts.topology && Number.isSafeInteger(n) && n > 0);
    assert(opts.outRootDir && opts.pinFilePath && !(opts.cdpHttpOrigin && opts.cdpWsUrl));
    const result = await runAttestedArenaMatrix({ ...opts, auditOpts: { minChangedMoves: n } });
    console.log(JSON.stringify(result));
    if (!result.ok) process.exitCode = 1;
  } catch { console.log(JSON.stringify({ ok: false, error: 'Invalid options or unavailable evidence store' })); process.exitCode = 1; }
}
