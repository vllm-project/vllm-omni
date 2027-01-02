// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Sorts recorded sessions into live GPU, loopback and rejected ones, and writes the Markdown evidence for PR #12364.
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, realpathSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { verifyExternallyPinnedSession } from './gameplay_live_custodian_cli.mjs';
import { freeze, MIN_LOADED_MODEL_MIB } from './v24_live_gpu_preflight.mjs';

const LIVE = 'live_gpu_attested', LOOPBACK = 'deterministic_loopback_verified', REJECTED = 'rejected';
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');

function readLedger(path) {
  try {
    const bytes = readFileSync(path);
    return { pinLedgerSha256: sha256(bytes), pins: JSON.parse(bytes).sessions };
  } catch { return { pinLedgerSha256: '', pins: [] }; } // Part 9 then rejects every session.
}

// Read a file again only if it still is the one that Part 9 has just verified.
function readVerified(dir, name, expectedSha256) {
  const bytes = readFileSync(join(dir, name));
  if (sha256(bytes) !== expectedSha256) throw new Error(name + ' changed during the check');
  return JSON.parse(bytes);
}

// Every reason that keeps a verified session out of the live table.
function missingForLive({ pinned, telemetrySource, originKind, vramTotalMiB, peakVramMiB }) {
  return [
    [!pinned, 'BUNDLE_NOT_PINNED'],
    [telemetrySource !== 'nvidia_smi', 'TELEMETRY_NOT_FROM_NVIDIA_SMI'],
    [originKind !== 'live_gpu_upstream', 'GPU_HOST_NOT_CONFIRMED'],
    [!(vramTotalMiB > 0), 'NO_GPU_MEMORY'],
    [!(peakVramMiB >= MIN_LOADED_MODEL_MIB), 'NO_MODEL_ON_GPU'],
  ].filter(([missing]) => missing).map(([, code]) => code);
}

function inspect(entry, { pinFilePath, pins, minChangedMoves }) {
  const { sessionName = '', sessionDir = '', expectedGitSha = '' } = entry ?? {};
  const row = { sessionName: String(sessionName), sessionDir: String(sessionDir), evidenceClass: REJECTED, reasons: [] };
  // Part 9 also accepts a folder in place of a name. Evidence needs the exact name from the ledger.
  const pin = pins.find(p => p.sessionName === sessionName);
  if (!pin) return { ...row, reasons: ['EXTERNAL_PIN_MISMATCH'] };
  const check = verifyExternallyPinnedSession({ outDir: sessionDir, pinFilePath, sessionName, auditOpts: { minChangedMoves } });
  const { manifestSha256 = '', chainHeadSha256 = '', bundleSha256 = '', metrics, latencies } = check;
  Object.assign(row, { manifestSha256, chainHeadSha256, bundleSha256 });
  if (!check.ok) return { ...row, reasons: [...new Set(check.violations.map(v => v.code))] };
  try {
    const manifest = readVerified(sessionDir, 'manifest.json', pin.manifestSha256);
    const telemetry = readVerified(sessionDir, 'telemetry.json', manifest.files['telemetry.json'].sha256);
    const { trace, envelope } = readVerified(sessionDir, 'bundle.json', bundleSha256);
    // The GPU source stands only in bundle.json. Without a pin of that file it is just a claim.
    const pinned = pin.bundleSha256 === bundleSha256;
    Object.assign(row, { game: trace.game, model: trace.model, topology: trace.topology, baseSha: manifest.baseSha, headSha: manifest.headSha,
      telemetrySource: pinned ? envelope.telemetrySource ?? 'none' : 'unpinned', originKind: pinned ? envelope.originKind : 'unpinned',
      gpuModel: telemetry.gpuModel, driverVersion: telemetry.driverVersion, vramTotalMiB: telemetry.vramTotalMiB,
      peakVramMiB: telemetry.peakVramMiB, maxGpuUtilPct: telemetry.maxGpuUtilPct, boundCdpInputCount: metrics.boundCdpInputCount,
      unattributedCdpInputCount: metrics.unattributedCdpInputCount, inferredDecisionCount: trace.steps.filter(step => step.inferred).length,
      changedMoves: metrics.changedMoves, p50Ms: latencies?.p50Ms ?? null, p95Ms: latencies?.p95Ms ?? null });
    const reasons = [];
    if (expectedGitSha && manifest.headSha !== expectedGitSha) reasons.push('GIT_SHA_MISMATCH');
    if (row.unattributedCdpInputCount !== 0) reasons.push('UNATTRIBUTED_CDP_INPUT');
    if (row.inferredDecisionCount) reasons.push('INFERRED_DECISION');
    if (reasons.length) return { ...row, reasons };
    const missing = missingForLive({ ...row, pinned });
    return { ...row, evidenceClass: missing.length ? LOOPBACK : LIVE, reasons: missing };
  } catch { return { ...row, reasons: ['CHANGED_DURING_CHECK'] }; }
}

// `strict: false` loosens nothing: Part 9's verifier always demands complete attestation, and it may not be changed here.
export function verifyAndClassifyPinnedSessions({ pinFilePath, sessionEntries, strict = true, minChangedMoves = 5 }) {
  if (typeof strict !== 'boolean') throw new TypeError('strict must be true or false');
  if (!Number.isSafeInteger(minChangedMoves) || minChangedMoves < 1) throw new RangeError('minChangedMoves must be a whole number from 1');
  const { pinLedgerSha256, pins } = readLedger(pinFilePath), names = new Set(), manifests = new Set();
  const sessions = sessionEntries.map(entry => {
    const row = inspect(entry, { pinFilePath, pins, minChangedMoves });
    // One recording counts once, whatever it is called.
    const repeated = names.has(row.sessionName) || !!row.manifestSha256 && manifests.has(row.manifestSha256);
    names.add(row.sessionName); manifests.add(row.manifestSha256);
    return repeated ? { ...row, evidenceClass: REJECTED, reasons: ['DUPLICATE_SESSION'] } : row;
  });
  const count = kind => sessions.filter(s => s.evidenceClass === kind).length, rejectedCount = count(REJECTED);
  return freeze({ ok: !rejectedCount && sessions.length > 0, totalSessions: sessions.length, liveGpuCount: count(LIVE),
    loopbackCount: count(LOOPBACK), rejectedCount, pinLedgerSha256, minChangedMoves, sessions });
}

// Characters that end a cell or start markup become entities. Line breaks, control and text-direction characters become spaces.
const HIDDEN = [[0, 31], [127, 159], [0x200b, 0x200f], [0x2028, 0x202e], [0x2066, 0x2069]];
function cell(value) {
  return [...String(value ?? 'Unavailable')].map(c => {
    const code = c.codePointAt(0);
    if (HIDDEN.some(([from, to]) => code >= from && code <= to)) return ' ';
    return '&<>|\\*`[]~'.includes(c) ? '&#' + code + ';' : c;
  }).join('');
}
const table = (columns, sessions) => [columns.map(([title]) => title), columns.map(() => '---'),
  ...sessions.map(s => columns.map(([, value]) => cell(value(s))))].map(row => '| ' + row.join(' | ') + ' |').join('\n');

const prefix = digest => String(digest ?? '').slice(0, 12);
const pair = (a, b) => (a ?? 'Unavailable') + ' / ' + (b ?? 'Unavailable');
const NAME = [['Session', s => s.sessionName], ['Game', s => s.game], ['Model', s => s.model]];
const PROOF = [['Telemetry Source', s => s.telemetrySource], ['Manifest SHA-256 (prefix)', s => prefix(s.manifestSha256)],
  ['Terminal Wire Hash (prefix)', s => prefix(s.chainHeadSha256)], ['Bound CDP Inputs', s => s.boundCdpInputCount],
  ['Unattributed Inputs', s => s.unattributedCdpInputCount], ['Changed Moves', s => s.changedMoves],
  ['p50 / p95 Request Latency (ms)', s => pair(s.p50Ms, s.p95Ms)]];
const GPU = [['GPU', s => s.gpuModel], ['Peak / Total VRAM (MiB)', s => pair(s.peakVramMiB, s.vramTotalMiB)],
  ['Max GPU Utilization (%)', s => s.maxGpuUtilPct]];

export function compilePr12364EvidenceMarkdown(auditReport, { baseSha, headSha, requireAllLiveGpu = false } = {}) {
  const { sessions, totalSessions, ok, pinLedgerSha256 } = auditReport;
  const [live, loopback, rejected] = [LIVE, LOOPBACK, REJECTED].map(kind => sessions.filter(s => s.evidenceClass === kind));
  const counts = [sessions.length, live.length, loopback.length, rejected.length];
  if ([totalSessions, auditReport.liveGpuCount, auditReport.loopbackCount, auditReport.rejectedCount].some((n, i) => n !== counts[i])) {
    throw new Error('The counts in the audit report do not match its sessions');
  }
  if (requireAllLiveGpu && (!ok || !live.length || live.length !== totalSessions)) {
    throw new Error('Live GPU evidence is required, but only ' + live.length + ' of ' + totalSessions + ' sessions have it');
  }
  const base = cell(baseSha || 'unreported'), head = cell(headSha || 'unreported');
  const lines = ['## vLive gameplay evidence for PR #12364', '',
    'The checks cover unchanged recordings, the origin of every input, and the source of the GPU reading. ' +
    'They do not prove which program answered as the model, and they do not measure its quality.', '',
    '### Live GPU Attested Sessions', '',
    live.length ? table([...NAME, ...GPU, ...PROOF], live) : '_None in this bundle (deferred / loopback-only run)._', '',
    '### Deterministic Loopback & Custody-Verified Sessions', '',
    ...loopback.length ? ['These sessions carry no verified GPU reading and are no evidence of a live model.', '',
      table([...NAME, ...PROOF], loopback)] : ['_None in this bundle._'], ''];
  if (rejected.length) {
    lines.push('### Rejected Sessions (not evidence)', '', table([NAME[0], ['Reasons', s => s.reasons.join(', ')]], rejected), '');
  }
  lines.push('### Custody Digest Summary', '', '- Revision range: ' + base + '..' + head,
    '- Pin ledger SHA-256: ' + cell(pinLedgerSha256 || 'Unavailable'),
    ...[...live, ...loopback].map(s => '- ' + cell(s.sessionName) + ': manifest SHA-256 ' + cell(s.manifestSha256) + ', recorded at ' +
      cell(s.baseSha || 'unreported') + '..' + cell(s.headSha || 'unreported') + (s.headSha === headSha ? '' : ' (not this revision)')));
  return lines.join('\n') + '\n';
}

function parseArguments(args) {
  const flags = { '--pin-file': 'pinFilePath', '--base-sha': 'baseSha', '--head-sha': 'headSha', '--min-moves': 'minMoves' };
  const opts = { sessions: [] };
  const fail = message => { throw Object.assign(new Error(message), { reason: 'invalid_arguments' }); };
  for (let i = 0; i < args.length; i++) {
    const flag = args[i], key = Object.hasOwn(flags, flag) ? flags[flag] : flag === '--require-live-gpu' ? 'requireAllLiveGpu' : '';
    if (flag !== '--session' && (!key || Object.hasOwn(opts, key))) fail('Unknown or repeated argument: ' + flag);
    if (key === 'requireAllLiveGpu') { opts[key] = true; continue; }
    const value = args[++i];
    if (!value || value.startsWith('--')) fail(flag + ' needs a value');
    if (key) { opts[key] = value; continue; }
    const at = value.indexOf('=');
    if (at < 1 || at === value.length - 1) fail('--session needs <name>=<dir>');
    opts.sessions.push({ sessionName: value.slice(0, at), sessionDir: value.slice(at + 1) });
  }
  const minChangedMoves = Number(opts.minMoves ?? 5);
  if (!opts.pinFilePath || !opts.sessions.length) fail('--pin-file and at least one --session are needed');
  if (!Number.isSafeInteger(minChangedMoves) || minChangedMoves < 1) fail('--min-moves needs a whole number from 1');
  return { ...opts, minChangedMoves };
}

function main(args) {
  let report = {};
  try {
    const { pinFilePath, sessions, baseSha, headSha, minChangedMoves, requireAllLiveGpu } = parseArguments(args);
    report = verifyAndClassifyPinnedSessions({ pinFilePath, minChangedMoves,
      sessionEntries: sessions.map(entry => ({ ...entry, expectedGitSha: headSha })) });
    if (!report.ok) throw Object.assign(new Error(report.rejectedCount + ' sessions were rejected'), { reason: 'rejected_sessions' });
    process.stdout.write(compilePr12364EvidenceMarkdown(report, { baseSha, headSha, requireAllLiveGpu }));
  } catch (e) {
    process.stderr.write(JSON.stringify({ ...report, ok: false, reason: e.reason ?? 'live_gpu_required', message: e.message }, null, 2) + '\n');
    process.exitCode = 1;
  }
}

// Compare real paths, so that a call through a symbolic link also runs.
const script = process.argv[1];
if (script && existsSync(script) && realpathSync(script) === fileURLToPath(import.meta.url)) main(process.argv.slice(2));
