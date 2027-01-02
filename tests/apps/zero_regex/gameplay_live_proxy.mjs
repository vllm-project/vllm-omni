// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { createServer, request } from 'node:http';
import { createConnection } from 'node:net';

export const GENESIS_HASH = '0'.repeat(64);
export function sha256Hex(input) {
  return createHash('sha256').update(input).digest('hex');
}
function freeze(obj) {
  if (obj && typeof obj === 'object' && !Object.isFrozen(obj)) {
    for (const child of Object.values(obj)) freeze(child);
    Object.freeze(obj);
  }
  return obj;
}
function canonical(value) {
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']';
  return '{' + Object.keys(value).sort().map(k => JSON.stringify(k) + ':' + canonical(value[k])).join(',') + '}';
}
const redact = '[REDACTED]';
const hasSecret = (text, list) => list.some(s => typeof s === 'string' && s && text.includes(s));
const object = value => value && typeof value === 'object' && !Array.isArray(value);
function digestMedia(key, value) {
  if (['audio', 'video_frames', 'image_url'].includes(key) || (typeof value === 'string' && value.startsWith('data:'))) {
    return { sha256: sha256Hex(typeof value === 'string' ? value : JSON.stringify(value)) };
  }
  return value;
}
function frameUrl(v) {
  if (v.startsWith('data:')) return v;
  return 'data:image/' + (v.startsWith('/9j/') ? 'jpeg' : v.startsWith('UklGR') ? 'webp' : 'png') + ';base64,' + v;
}

export function summarizeWirePayload(rawBytesOrText, { direction, transport, path = '', forbiddenSecrets = [] } = {}) {
  const bytes = Buffer.from(rawBytesOrText), summary = {}, route = path.split('?')[0];
  const result = () => freeze({ byteLength: bytes.length, frameSha256: sha256Hex(bytes), summary, ...summary });
  let obj;
  try { obj = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes)); } catch { return result(); }
  if (!object(obj)) return result();
  const put = (key, text) => {
    if (typeof text !== 'string') return;
    if (hasSecret(text, forbiddenSecrets)) { summary[key] = redact; summary.redactedSecret = true; }
    else summary[key] = text;
  };
  const reply = value => {
    let raw, sensitive = false;
    function check(_, part) {
      if (typeof part === 'string' && hasSecret(part, forbiddenSecrets)) sensitive = true;
      return part;
    }
    try {
      raw = canonical(JSON.parse(JSON.stringify(value, (key, v) => {
        check(key, v);
        if (typeof v === 'string' && ['arguments', 'content'].includes(key)) {
          try {
            let media = false;
            const compact = JSON.stringify(JSON.parse(v), (name, part) => {
              const safe = digestMedia(name, check(name, part));
              if (safe !== part) media = true;
              return safe;
            });
            if (media) { summary.omitted = true; return compact; }
          } catch {} // Free-form text was checked directly.
        }
        return digestMedia(key, v);
      })));
    } catch { summary.omitted = true; return; }
    if (sensitive) { summary.modelRawReply = redact; summary.redactedSecret = true; }
    else put('modelRawReply', raw);
  };
  const client = direction !== 'server_to_client', server = direction !== 'client_to_server';
  if (route === '/v1/chat/completions' || (!route && transport !== 'ws')) {
    if (client && Array.isArray(obj.messages)) {
      put('modelId', obj.model);
      summary.imageDigests = [];
      for (const message of obj.messages) for (const item of Array.isArray(message?.content) ? message.content : []) {
        if (item?.type === 'input_audio') summary.hasInputAudio = true;
        if (item?.type === 'image_url' && typeof item.image_url?.url === 'string') {
          summary.imageDigests.push(sha256Hex(item.image_url.url));
        }
      }
    }
    const message = obj.choices?.[0]?.message;
    if (server && object(message)) {
      put('responseId', obj.id ?? ''); put('modelId', obj.model ?? '');
      put('callId', message.tool_calls?.[0]?.id ?? '');
      reply(message);
    }
  }
  if (route === '/v1/realtime' || (!route && transport !== 'http')) {
    put('duplexFrameType', obj.type);
    if (Array.isArray(obj.video_frames)) summary.videoFrameDigests = obj.video_frames.filter(v => typeof v === 'string').map(v => sha256Hex(frameUrl(v)));
    if (typeof obj.audio === 'string') {
      summary.audioChars = obj.audio.length;
      summary.audioSha256 = sha256Hex(obj.audio);
    }
    const item = obj.item;
    if (server && (obj.type === 'response.function_call_arguments.done' ||
        (['conversation.item.created', 'response.output_item.done'].includes(obj.type) && item?.type === 'function_call'))) {
      const name = obj.name ?? item?.name ?? '';
      put('responseId', obj.response_id ?? item?.id ?? ''); put('callId', obj.call_id ?? item?.call_id ?? '');
      put('toolName', name);
      reply({ function: { name, arguments: obj.arguments ?? item?.arguments ?? '' } });
    }
    if (client && obj.type === 'conversation.item.create' && item?.type === 'function_call_output') {
      put('callId', item.call_id ?? '');
      summary.outputSha256 = sha256Hex(String(item.output ?? ''));
    }
  }
  return result();
}

// Process arbitrary TCP cuts. Copy only the parsed header and unmask a private payload copy.
function frameReader(emit) {
  const header = Buffer.alloc(14);
  let got = 0, need = 2, remaining = null, pieces = [], fragments = [], initial = null;
  let fin, opcode, masked, opaque = false;
  function start() {
    const size = header[1] & 127;
    fin = !!(header[0] & 128); opcode = header[0] & 15;
    if (size === 127) {
      const length = header.readBigUInt64BE(2);
      if (length > BigInt(Number.MAX_SAFE_INTEGER)) throw new RangeError('Invalid frame length');
      remaining = Number(length);
    } else remaining = size === 126 ? header.readUInt16BE(2) : size;
    if (![0, 1, 2, 8, 9, 10].includes(opcode) || (opcode >= 8 && (!fin || remaining > 125))) throw new Error('Invalid frame');
    if (opcode < 8 && (opcode === 0) !== (initial !== null)) throw new Error('Invalid continuation');
    if (opcode < 8 && (header[0] & 112)) opaque = true;
  }
  function finish() {
    const bytes = Buffer.concat(pieces);
    if (masked) for (let i = 0; i < bytes.length; i++) bytes[i] ^= header[need - 4 + i % 4];
    if (opcode >= 8) emit(opcode, bytes);
    else {
      if (opcode) initial = opcode;
      fragments.push(bytes);
      if (fin) {
        emit(initial, fragments.length === 1 ? bytes : Buffer.concat(fragments), opaque);
        initial = null; fragments = []; opaque = false;
      }
    }
    remaining = null; pieces = []; got = 0; need = 2;
  }
  return chunk => {
    for (let i = 0; i < chunk.length;) {
      if (remaining === null) {
        const n = Math.min(need - got, chunk.length - i);
        chunk.copy(header, got, i, i + n); i += n; got += n;
        if (got < need) continue;
        if (need === 2) {
          const size = header[1] & 127;
          masked = !!(header[1] & 128);
          need += (size === 126 ? 2 : size === 127 ? 8 : 0) + (masked ? 4 : 0);
          if (got < need) continue;
        }
        start();
      }
      const n = Math.min(remaining, chunk.length - i);
      if (n) pieces.push(chunk.subarray(i, i + n));
      i += n; remaining -= n;
      if (!remaining) finish();
    }
  };
}

function target(origin, protocols) {
  const url = new URL(origin);
  if (!protocols.includes(url.protocol) || url.username || url.password || url.href !== url.origin + '/') {
    throw new TypeError('Expected a fixed upstream origin without credentials or a path');
  }
  return url;
}
const unbracket = host => host.startsWith('[') ? host.slice(1, -1) : host;
const toServer = 'client_to_server', toClient = 'server_to_client';
function body(message, done) {
  const chunks = [], size = Number(message.headers['content-length']);
  let received = 0, complete = false;
  const finish = () => {
    if (complete) return;
    complete = true;
    done(Buffer.concat(chunks, received));
    chunks.length = 0;
  };
  message.on('data', chunk => {
    received += chunk.length;
    chunks.push(chunk);
    // A Content-Length peer can process the last byte without waiting for the end callback.
    if (received === size) finish();
  });
  message.once('end', () => { if (message.complete) finish(); });
}

export async function createLiveWireTapProxy({
  upstreamOrigin, host = '127.0.0.1', port = 0, forbiddenSecrets = [],
  clock = () => ({ atMonoNs: Number(process.hrtime.bigint()), atIso: new Date().toISOString() }),
} = {}) {
  const upstream = target(upstreamOrigin, ['http:']), secrets = Array.from(forbiddenSecrets);
  const destination = { host: unbracket(upstream.hostname), port: Number(upstream.port || 80) };
  const events = [], sockets = new Set();
  let head = GENESIS_HASH, stream = 0, closing;
  function record(path, direction, payload, fields, opaque = false) {
    const transport = fields.opcode == null ? 'http' : 'ws';
    const { atMonoNs, atIso, clockDomain = 'local_monotonic' } = clock();
    const { frameSha256, byteLength, summary } = summarizeWirePayload(payload, { direction, transport, path, forbiddenSecrets: secrets });
    const route = path.split('?')[0];
    const event = { seq: events.length, atMonoNs: Number(atMonoNs), atIso, clockDomain, direction, transport,
      path: hasSecret(route, secrets) ? redact : route, statusCode: null, opcode: null, ...fields,
      byteLength, frameSha256, summary: opaque ? { omitted: true } : summary, prevEventSha256: head };
    head = sha256Hex(canonical(event));
    events.push(freeze({ ...event, eventSha256: head }));
    return event.seq;
  }
  function track(socket) {
    sockets.add(socket);
    socket.once('close', () => sockets.delete(socket));
    if (closing) socket.destroy();
  }
  function headers(req) {
    const fields = req.rawHeaders.slice();
    let found = false;
    for (let i = 0; i < fields.length; i += 2) {
      if (fields[i].toLowerCase() === 'host') { fields[i + 1] = upstream.host; found = true; }
    }
    if (!found) fields.push('Host', upstream.host);
    return fields;
  }
  const server = createServer((req, res) => {
    const path = req.url, method = req.method;
    let requestSeq, early;
    const fail = () => {
      if (res.headersSent) res.destroy();
      else if (!res.destroyed) res.writeHead(502, { Connection: 'close' }).end();
    };
    let outbound;
    try {
      outbound = request({ ...destination, path, method, headers: headers(req), agent: false }, incoming => {
        incoming.on('error', fail);
        res.sendDate = false;
        res.writeHead(incoming.statusCode, incoming.statusMessage, incoming.rawHeaders);
        body(incoming, data => {
          const commit = () => record(path, toClient, data, { method, requestSeq, statusCode: incoming.statusCode });
          if (requestSeq === undefined) early = commit;
          else commit();
        });
        incoming.pipe(res);
      });
    } catch { fail(); return; }
    outbound.on('socket', track);
    outbound.on('error', fail);
    req.on('error', () => outbound.destroy());
    res.on('close', () => { if (!res.writableFinished) outbound.destroy(); });
    body(req, data => { requestSeq = record(path, toServer, data, { method }); early?.(); });
    req.pipe(outbound);
  });
  server.on('connection', track);
  server.on('upgrade', (req, client, initial) => {
    if (req.headers.upgrade?.toLowerCase() !== 'websocket') return client.destroy();
    const remote = createConnection(destination), connectionId = ++stream;
    track(remote);
    const stop = () => { client.destroy(); remote.destroy(); };
    for (const socket of [client, remote]) {
      socket.on('error', stop);
      socket.on('close', () => {
        const peer = socket === client ? remote : client;
        if (!peer.destroyed) peer.end();
      });
    }
    const tap = direction => {
      const read = frameReader((opcode, bytes, opaque) => record(req.url, direction, bytes, { opcode, connectionId }, opaque));
      return bytes => { try { read(bytes); } catch { stop(); } };
    };
    const send = tap(toServer), receive = tap(toClient);
    const lines = [req.method + ' ' + req.url + ' HTTP/' + req.httpVersion], fields = headers(req);
    for (let i = 0; i < fields.length; i += 2) lines.push(fields[i] + ': ' + fields[i + 1]);
    remote.write(lines.join('\r\n') + '\r\n\r\n', 'latin1');
    if (initial.length) { send(initial); remote.write(initial); }
    let prefix = Buffer.alloc(0);
    function handshake(bytes) {
      prefix = Buffer.concat([prefix, bytes]);
      const end = prefix.indexOf('\r\n\r\n');
      if (end < 0) { if (prefix.length > 65536) stop(); return; }
      remote.off('data', handshake);
      if (prefix.subarray(0, end).toString('latin1').split(' ')[1] === '101') {
        receive(prefix.subarray(end + 4));
        // Record before the pipe can wake the client on another core.
        remote.prependListener('data', receive);
      }
      prefix = null;
    }
    client.on('data', send); remote.on('data', handshake);
    client.pipe(remote); remote.pipe(client);
  });
  server.listen(port, host);
  await once(server, 'listening');
  const address = server.address();
  const ip = address.family === 'IPv6' ? '[' + address.address + ']' : address.address;
  function close() {
    if (!closing) {
      closing = new Promise(resolve => server.close(resolve));
      for (const socket of sockets) socket.destroy();
    }
    return closing;
  }
  return Object.freeze({ listenOrigin: 'http://' + ip + ':' + address.port, port: address.port,
    getEvents: () => freeze(structuredClone(events)), getChainHead: () => head, close });
}

export async function probeUpstreamEnvelope({
  upstreamOrigin, gpuSnapshot = null, telemetrySource = null, verifiedGpuHost = false, vllmVersion = 'unreported', timeoutMs = 3000,
} = {}) {
  const origin = target(upstreamOrigin, ['http:', 'https:']);
  async function read(path) {
    const res = await fetch(new URL(path, origin), { redirect: 'error', signal: AbortSignal.timeout(timeoutMs) });
    if (!res.ok) { await res.body?.cancel(); throw new Error(path + ' returned HTTP ' + res.status); }
    return res.json();
  }
  const [catalog, capabilities] = await Promise.all([
    read('/v1/models'), read('/v1/realtime/capabilities').catch(() => null),
  ]);
  if (!Array.isArray(catalog?.data)) throw new TypeError('Expected a model catalog');
  const modelIds = catalog.data.map(m => m?.id).filter(id => typeof id === 'string');
  const host = unbracket(origin.hostname).toLowerCase();
  const loopback = ['localhost', 'localhost.', '::1', '::', '0.0.0.0'].includes(host) || host.startsWith('127.') ||
    host.endsWith('.localhost') || host.startsWith('::ffff:7f');
  let gpu = null;
  if (typeof gpuSnapshot?.gpuModel === 'string' && gpuSnapshot.gpuModel.trim() &&
      Number.isFinite(gpuSnapshot.vramTotalMiB) && gpuSnapshot.vramTotalMiB > 0) {
    const { gpuModel, vramUsedMiB, vramTotalMiB, driverVersion, cudaVersion } = gpuSnapshot;
    gpu = { gpuModel, vramTotalMiB };
    if (Number.isFinite(vramUsedMiB) && vramUsedMiB >= 0 && vramUsedMiB <= vramTotalMiB) gpu.vramUsedMiB = vramUsedMiB;
    if (typeof driverVersion === 'string') gpu.driverVersion = driverVersion;
    if (typeof cudaVersion === 'string') gpu.cudaVersion = cudaVersion;
  }
  // Hardware values alone cannot establish how or where they were measured.
  const localSmi = Boolean(gpu && telemetrySource === 'nvidia_smi');
  const measured = localSmi && (!loopback || verifiedGpuHost === true);
  const source = localSmi ? 'nvidia_smi' : gpuSnapshot != null || telemetrySource === 'custom_injected' ? 'custom_injected' : null;
  const originKind = measured ? 'live_gpu_upstream' : loopback && !gpu ? 'loopback_upstream' : 'unverified_upstream';
  return freeze({ upstreamOrigin: origin.origin, originKind, telemetrySource: source, vllmVersion, modelIds, models: modelIds, capabilities,
    gpuSnapshot: gpu, gpuModel: gpu?.gpuModel ?? null, vramUsedMiB: gpu?.vramUsedMiB ?? null, vramTotalMiB: gpu?.vramTotalMiB ?? null });
}
