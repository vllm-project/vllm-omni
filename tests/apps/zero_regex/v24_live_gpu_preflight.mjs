// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Checks the model servers, the browser and the GPU before a live run. It plays no game and records no evidence.
// A pass means: the expected names are served, the realtime server opens a session, and this machine's GPU holds memory.
// It can't prove which program answered. A scripted server beside a loaded GPU would pass too.
import { execFile } from 'node:child_process';
import { createHash, randomBytes } from 'node:crypto';
import { request } from 'node:http';
import { isIPv4 } from 'node:net';
import { hostname, networkInterfaces } from 'node:os';
import { parseNvidiaSmiCsv } from './gameplay_gpu_telemetry.mjs';
import { discoverCdpPageWsUrl } from './gameplay_live_browser_driver.mjs';

const MAX_REPLY_BYTES = 1 << 20, CLOSE_WAIT_MS = 500;
// The servers in question hold tens of GiB. A GPU below this limit has no model loaded.
export const MIN_LOADED_MODEL_MIB = 1024;
const SMI_ARGS = ['--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'];
const TOPOLOGIES = { minicpm_duplex: ['duplex'], minicpm_hybrid: ['duplex', 'planner'],
  http_trio: ['planner', 'grounder', 'listener'], single_http: ['planner'] };
const FIELDS = { duplex: 'duplexWsUrl', planner: 'plannerOrigin', grounder: 'grounderOrigin', listener: 'listenerOrigin' };

class Refusal extends Error {
  constructor(reason, detail = {}) { super(reason); Object.assign(this, { reason, detail }); }
}
const refuse = (reason, detail) => { throw new Refusal(reason, detail); };
const isRecord = value => !!value && typeof value === 'object' && !Array.isArray(value);

export function freeze(value) {
  if (value && typeof value === 'object') Object.values(Object.freeze(value)).forEach(freeze);
  return value;
}

// One deadline covers a whole probe, so a server that sends a byte now and then can't hold it open.
function startDeadline(ms) {
  if (!Number.isFinite(ms) || ms <= 0 || ms > 2147483647) throw new RangeError('Invalid timeoutMs');
  const late = Promise.withResolvers();
  late.promise.catch(() => {});
  const timer = setTimeout(() => late.reject(new Refusal('timeout')), ms);
  return { race: promise => Promise.race([promise, late.promise]), stop: () => clearTimeout(timer) };
}

function parseUrl(value, protocol) {
  if (typeof value !== 'string' || !URL.canParse(value)) return null;
  const url = new URL(value);
  return url.protocol === protocol && !url.username && !url.password && !value.includes('#') ? url : null;
}

function parseOrigin(value) {
  const url = parseUrl(value, 'http:');
  return url && url.pathname === '/' && !value.includes('?') ? url.origin : '';
}

function authorize(token) {
  const visible = typeof token === 'string' && [...token].every(c => c > ' ' && c < '\x7f');
  if (!visible) refuse('invalid_auth_token');
  return token ? { Authorization: 'Bearer ' + token } : {};
}

// A server may repeat the token. Nothing that a probe returns may contain it.
function redactor(token) {
  const forms = token ? [String(token), encodeURIComponent(String(token).toWellFormed())] : [];
  return value => forms.reduce((text, form) => text.replaceAll(form, '[REDACTED]'), String(value));
}

function send(url, headers) {
  const reply = Promise.withResolvers(), req = request(url, { agent: false, headers });
  req.on('error', reply.reject);
  req.on('response', res => reply.resolve({ res }));
  req.on('upgrade', (res, socket, head) => {
    socket.on('error', () => {}); // The reader below reports a broken connection.
    if (head.length) socket.unshift(head);
    reply.resolve({ res, socket });
  });
  req.end();
  return { req, reply: reply.promise };
}

function checkStatus({ statusCode }, expected) {
  if (statusCode >= 300 && statusCode < 400) refuse('redirect_refused');
  if (statusCode !== expected) refuse('http_status');
}

async function readJson(res) {
  const chunks = [];
  let size = 0;
  for await (const chunk of res) {
    size += chunk.length;
    if (size > MAX_REPLY_BYTES) refuse('invalid_response');
    chunks.push(chunk);
  }
  try { return JSON.parse(Buffer.concat(chunks)); } catch { return refuse('invalid_response'); }
}

export async function probeHttpModelEndpoint({ origin, expectedModelId = '', authToken = '', timeoutMs = 4000 }) {
  const deadline = startDeadline(timeoutMs), hide = redactor(authToken), base = parseOrigin(origin);
  const result = { ok: false, origin: hide(base), statusCode: 0, modelIds: [], matchedModelId: '', reason: '' };
  let req;
  try {
    if (!base) refuse('invalid_origin');
    const call = send(base + '/v1/models', { Accept: 'application/json', ...authorize(authToken) });
    req = call.req;
    const { res } = await deadline.race(call.reply);
    result.statusCode = res.statusCode;
    checkStatus(res, 200);
    const ids = (await deadline.race(readJson(res)))?.data?.map?.(model => model?.id);
    if (!ids || ids.some(id => typeof id !== 'string' || !id)) refuse('invalid_response');
    result.modelIds = ids.map(hide);
    if (!ids.length) refuse('no_models');
    if (expectedModelId && !ids.includes(expectedModelId)) refuse('model_mismatch');
    result.matchedModelId = hide(expectedModelId);
    result.ok = true;
  } catch (e) {
    result.reason = e instanceof Refusal ? e.reason : 'unreachable';
  } finally {
    deadline.stop();
    req?.destroy();
  }
  return freeze(result);
}

// Client frames must be masked (RFC 6455, section 5.3). A probe sends less than 64 KiB.
function encodeFrame(op, body) {
  const long = body.length > 125, start = long ? 8 : 6, bytes = Buffer.alloc(start + body.length), mask = randomBytes(4);
  bytes[0] = 128 | op;
  bytes[1] = 128 | (long ? 126 : body.length);
  if (long) bytes.writeUInt16BE(body.length, 2);
  mask.copy(bytes, start - 4);
  for (const [i, byte] of body.entries()) bytes[start + i] = byte ^ mask[i % 4];
  return bytes;
}
const encodeEvent = event => encodeFrame(1, Buffer.from(JSON.stringify(event)));

function decodeFrame(buffer) {
  if (buffer.length < 2) return null;
  const [first, second] = buffer, op = first & 15, final = !!(first & 128);
  // Refuse reserved bits, masked server frames, unknown or binary types, and long or split control frames.
  if (first & 112 || second & 128 || ![0, 1, 8, 9, 10].includes(op) || op > 7 && (second > 125 || !final)) refuse('malformed_frame');
  const start = second < 126 ? 2 : second === 126 ? 4 : 10;
  if (buffer.length < start) return null;
  const size = second < 126 ? second : second === 126 ? buffer.readUInt16BE(2) : Number(buffer.readBigUInt64BE(2));
  if (size > MAX_REPLY_BYTES) refuse('malformed_frame');
  const end = start + size;
  return buffer.length < end ? null : { op, final, body: buffer.subarray(start, end), rest: buffer.subarray(end) };
}

function decodeEvent(body) {
  let event;
  try { event = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(body)); } catch {}
  return isRecord(event) ? event : refuse('malformed_frame');
}

async function* readEvents(socket) {
  let buffer = Buffer.alloc(0), message = null;
  for await (const chunk of socket) {
    buffer = Buffer.concat([buffer, chunk]);
    for (let frame = decodeFrame(buffer); frame; frame = decodeFrame(buffer)) {
      const { op, final, body } = frame;
      buffer = frame.rest;
      if (op === 8) return;
      if (op === 9) socket.write(encodeFrame(10, body));
      if (op > 8) continue;
      if (!op !== !!message) refuse('malformed_frame'); // A continuation needs a start, and a start needs a finished message.
      message = Buffer.concat([message ?? Buffer.alloc(0), body]);
      if (message.length > MAX_REPLY_BYTES) refuse('malformed_frame');
      if (final) yield decodeEvent(message);
      if (final) message = null;
    }
  }
}

async function openSocket(url, headers, deadline) {
  const key = randomBytes(16).toString('base64');
  const { req, reply } = send('http://' + url.host + url.pathname + url.search, { ...headers, Connection: 'Upgrade', Upgrade: 'websocket',
    'Sec-WebSocket-Version': 13, 'Sec-WebSocket-Key': key });
  let socket, res, accepted;
  try {
    ({ res, socket } = await deadline.race(reply));
    checkStatus(res, 101);
    const digest = createHash('sha1').update(key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
    if (res.headers['sec-websocket-accept'] !== digest || res.headers.upgrade?.toLowerCase() !== 'websocket' ||
        res.headers['sec-websocket-extensions'] || res.headers['sec-websocket-protocol']) refuse('invalid_handshake');
    accepted = true;
    return socket;
  } finally {
    if (!accepted) (socket ?? req).destroy(); // After the upgrade, the request no longer owns the connection.
  }
}

function readCapabilities(session, hide) {
  const source = session?.capabilities;
  if (!isRecord(source)) refuse('missing_capabilities');
  // A field that the server leaves out stays null, because "not said" isn't "no".
  const flag = value => typeof value === 'boolean' ? value : null;
  const list = value => Array.isArray(value) ? value.filter(item => typeof item === 'string').map(hide) : [];
  const next = source.function_call_output_continuation;
  return { supportsImageInput: flag(source.supports_image_input), optionalInputModalities: list(source.optional_input_modalities),
    requiredInputModalities: list(source.required_input_modalities), supportedOutputModalities: list(source.supported_output_modalities),
    supportsModelNativeTurnPolicy: flag(source.supports_model_native_turn_policy),
    functionCallOutputContinuation: typeof next === 'string' ? hide(next) : null };
}

function errorCode(event, hide) {
  const code = event.error?.code ?? event.code, letters = 'abcdefghijklmnopqrstuvwxyz0123456789_';
  return typeof code === 'string' && code.length < 65 && [...hide(code)].every(c => letters.includes(c)) ? code : '';
}

export async function probeRealtimeDuplexEndpoint({ wsUrl, modelId = '', authToken = '', timeoutMs = 5000 }) {
  const deadline = startDeadline(timeoutMs), hide = redactor(authToken), url = parseUrl(wsUrl, 'ws:');
  const result = { ok: false, wsUrl: url ? hide(url.href) : '', modelId: hide(modelId), capabilities: null,
    sessionReleased: false, errorCode: '', reason: '' };
  let socket, events, fallback = 'unreachable';
  async function waitFor(type) {
    for (;;) {
      const { done, value } = await deadline.race(events.next());
      if (done) refuse('connection_closed');
      if (value.type === 'error') refuse('server_error', { errorCode: errorCode(value, hide) });
      if (value.type === type) return value;
    }
  }
  try {
    if (!url) refuse('invalid_url');
    socket = await openSocket(url, authorize(authToken), deadline);
    fallback = 'connection_closed';
    events = readEvents(socket);
    socket.write(encodeEvent({ type: 'session.update', session: { ...modelId && { model: modelId }, input_audio_format: 'pcm16' } }));
    result.capabilities = readCapabilities((await waitFor('session.created')).session, hide);
    result.ok = true;
  } catch (e) {
    Object.assign(result, e instanceof Refusal ? { reason: e.reason, ...e.detail } : { reason: fallback });
  }
  // Give the session back, also after a failure. A server that only sees the socket close may keep the slot busy for a while.
  if (socket?.writable) {
    socket.write(encodeEvent({ type: 'session.close' }));
    if (result.ok) result.sessionReleased = await waitFor('session.closed').then(() => true, () => false);
    const gone = new Promise(done => { socket.on('close', done); setTimeout(done, CLOSE_WAIT_MS).unref(); });
    if (socket.writable) socket.end(encodeFrame(8, Buffer.from([3, 232]))); // Code 1000, normal closure.
    events.next().catch(() => {});
    await gone;
  }
  socket?.destroy();
  deadline.stop();
  return freeze(result);
}

function runLocalNvidiaSmi(timeout) {
  const { promise, resolve, reject } = Promise.withResolvers();
  execFile('nvidia-smi', SMI_ARGS, { timeout, killSignal: 'SIGKILL', windowsHide: true }, (error, stdout) => error ? reject(error) : resolve(stdout));
  return promise;
}

async function readGpu(runNvidiaSmi, timeoutMs) {
  const injected = runNvidiaSmi !== undefined, deadline = startDeadline(timeoutMs);
  let csv = '';
  try {
    csv = await deadline.race(injected ? runNvidiaSmi() : runLocalNvidiaSmi(timeoutMs));
  } catch {} // No reading. The report says so below.
  deadline.stop();
  const reading = parseNvidiaSmiCsv(csv), rows = reading ? csv.trim().split('\n').map(line => line.split(',')) : [];
  const column = i => [...new Set(rows.map(row => row[i].trim()))];
  return { ok: !!reading, gpuVerified: !!reading && !injected, telemetrySource: injected ? 'custom_runner' : reading ? 'nvidia_smi' : 'unavailable',
    deviceCount: rows.length, totalMemoryMiB: reading?.vramTotalMiB ?? 0, usedMemoryMiB: reading?.vramUsedMiB ?? 0,
    models: column(0), drivers: column(1) };
}

// nvidia-smi reads this machine only, so it says nothing about a model on another one.
function isThisMachine(url) {
  const name = url.hostname, addresses = Object.values(networkInterfaces()).flat().map(a => a.family === 'IPv6' ? '[' + a.address + ']' : a.address);
  return name === 'localhost' || isIPv4(name) && name.startsWith('127.') || [hostname().toLowerCase(), '[::1]', ...addresses].includes(name);
}

async function checkEndpoint(role, address, expected, { needsVideo, live, timeoutMs }) {
  if (!address) return { role, ok: false, reason: 'missing_endpoint' };
  const url = parseUrl(address, role === 'duplex' ? 'ws:' : 'http:');
  if (url && live && !isThisMachine(url)) return { role, ok: false, reason: 'not_on_gpu_host' };
  if (role !== 'duplex') return { role, ...await probeHttpModelEndpoint({ origin: address, expectedModelId: expected, timeoutMs }) };
  const probe = await probeRealtimeDuplexEndpoint({ wsUrl: address, modelId: expected, timeoutMs });
  if (!probe.ok) return { role, ...probe };
  const accepted = [...probe.capabilities.requiredInputModalities, ...probe.capabilities.optionalInputModalities];
  if (needsVideo && !['audio', 'video'].every(kind => accepted.includes(kind))) return { role, ...probe, ok: false, reason: 'missing_input_modality' };
  // vLLM-Omni repeats any requested model name in session.created. Only its model list shows what it serves.
  const list = expected ? await probeHttpModelEndpoint({ origin: 'http://' + url.host, expectedModelId: expected, timeoutMs }) : { ok: true };
  return { role, ...probe, ok: list.ok, modelIds: list.modelIds ?? [], reason: list.reason ?? '' };
}

async function checkBrowser(cdpHttpOrigin, timeoutMs) {
  const cdpOrigin = parseOrigin(cdpHttpOrigin);
  try {
    if (!cdpOrigin) refuse('cdp_unavailable');
    await discoverCdpPageWsUrl({ cdpHttpOrigin: cdpOrigin, timeoutMs });
    return { role: 'cdp', ok: true, cdpOrigin, reason: '' };
  } catch { return { role: 'cdp', ok: false, cdpOrigin, reason: 'cdp_unavailable' }; }
}

export async function preflightLiveTopology({ topology, endpoints, requireLiveGpu = true, runNvidiaSmi, timeoutMs = 5000 }) {
  const known = Object.hasOwn(TOPOLOGIES, topology), live = requireLiveGpu !== false, given = endpoints ?? {};
  // Endpoints beyond the topology's own are checked too, because somebody listed them on purpose.
  const roles = known ? Object.keys(FIELDS).filter(role => TOPOLOGIES[topology].includes(role) || given[FIELDS[role]]) : [];
  const options = { needsVideo: topology === 'minicpm_duplex', live, timeoutMs };
  const [gpu, ...rows] = await Promise.all([readGpu(runNvidiaSmi, timeoutMs),
    ...roles.map(role => checkEndpoint(role, given[FIELDS[role]], given.expectedModels?.[role] ?? '', options)),
    ...known && given.cdpOrigin ? [checkBrowser(given.cdpOrigin, timeoutMs)] : []]);
  const failures = rows.filter(row => !row.ok).map(({ role, reason }) => ({ role, reason }));
  if (!known) failures.unshift({ role: 'topology', reason: 'unknown_topology' });
  if (live && !(gpu.gpuVerified && gpu.totalMemoryMiB > 0)) failures.unshift({ role: 'gpu', reason: 'unverified_gpu_inventory' });
  else if (live && gpu.usedMemoryMiB < MIN_LOADED_MODEL_MIB) failures.unshift({ role: 'gpu', reason: 'no_model_on_gpu' });
  return freeze({ ok: !failures.length, topology: known ? topology : '', checkedAtIso: new Date().toISOString(),
    reason: failures[0]?.reason ?? '', gpu, endpoints: rows, failures });
}
