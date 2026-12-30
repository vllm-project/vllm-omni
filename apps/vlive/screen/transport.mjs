// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

export const RATE = 16000;
export const PACKET = RATE / 5;
// Bound high-jitter playback to one and a half model units.
const MAX_SCREEN_BUFFER_MS = 1500;

export function endpoint(model, relay = false) {
  const url = new URL('ws://127.0.0.1:8091/v1/realtime');
  if (relay === true) url.port = '7874';
  url.search = new URLSearchParams({ model, duplex: '1', autostart: '0' });
  return url.href;
}

export function configure(model, instructions, interrupt = false) {
  return {
    type: 'session.update',
    session: {
      model, instructions, modalities: ['audio', 'text'], temperature: 0,
      input_audio_format: 'pcm16', audio: { input: { sample_rate_hz: RATE } },
      playback_commit_policy: 'ack_only',
      overlap_policy: interrupt ? 'barge_in_on_speech' : 'listen_only',
      turn_detection: interrupt ? { type: 'server_vad', interrupt_response: true, silence_duration_ms: 500 } : null,
      extra_body: {
        clock: 'input', slot_protocol: true, auto_response: true,
        sliding_window_mode: 'off', force_listen_count: 0, ls_speak_threshold: 0.3,
      },
    },
  };
}

export class InputClock {
  samples = 0;

  append(pcm, capture) {
    if (pcm.length !== PACKET) throw new Error('Unexpected microphone block size');
    const frame = this.samples % RATE === 0 && capture();
    this.samples += pcm.length;
    return {
      type: 'input_audio_buffer.append',
      format: 'pcm16', sample_rate_hz: RATE,
      audio: btoa(String.fromCharCode(...new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength))),
      ...(frame ? { video_frames: [frame] } : {}),
    };
  }
}

export function decodePCM(encoded) {
  const bytes = Uint8Array.from(atob(encoded), ch => ch.charCodeAt(0));
  if (!bytes.length || bytes.length % 2) throw new Error('Invalid audio block');
  const view = new DataView(bytes.buffer);
  return Float32Array.from({ length: bytes.length / 2 }, (_, i) => view.getInt16(2 * i, true) / 32768);
}

export class Playback {
  constructor(context, send, state) {
    this.context = context;
    this.send = send;
    this.state = state;
    this.sources = new Map();
    this.cancelled = new Set();
    this.cursor = 0;
    this.totals = new Map();
    this.underruns = 0;
    this.silence = 0;
  }

  speechStarted(enabled, response) {
    // An RMS onset can be reported even with turn_detection:null.
    if (enabled) this.interrupt(response);
  }

  push(event, screenReserveMs = 0) {
    const { response_id: id, item_id: item, sample_rate_hz: rate = 24000 } = event;
    if (this.cancelled.has(id) || !id || !item || !event.delta) return;
    if (event.format && event.format !== 'pcm16') throw new Error('Expected PCM16 audio');
    const samples = decodePCM(event.delta);
    const buffer = this.context.createBuffer(1, samples.length, rate);
    buffer.copyToChannel(samples, 0);
    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.context.destination);
    const first = !this.totals.has(item);
    const requested = Math.min(0.7, Math.max(0, Number(event.vlive_buffer_ms) || 0) / 1000);
    const deficit = this.context.currentTime - this.cursor;
    const screen = Math.max(0, Math.min(MAX_SCREEN_BUFFER_MS, screenReserveMs)) / 1000;
    let reserve = first ? Math.max(requested, screen) : 0;
    if (!first && deficit > 0.02) {
      this.underruns++;
      reserve = Math.min(0.3, Math.max(0.12, deficit * 0.5));
      this.silence += deficit + reserve;
    }
    const start = Math.max(this.context.currentTime + reserve, this.cursor);
    if (start - this.context.currentTime > 10) throw new Error('Speaker fell behind. Please reconnect.');
    const offset = this.totals.get(item) || 0;
    this.totals.set(item, offset + buffer.duration);
    this.cursor = start + buffer.duration;
    const record = { id, item, offset, start, duration: buffer.duration };
    this.sources.set(source, record);
    source.onended = () => {
      if (!this.sources.delete(source)) return;
      source.disconnect();
      this.ack(record, record.duration, false);
      if (!this.sources.size) this.state('playback-ended');
    };
    source.start(start);
    if (this.sources.size === 1) this.state('playback-started');
  }

  ack(record, seconds, truncate) {
    const played = Math.round((record.offset + seconds) * 1000);
    this.send({
      type: 'playback.ack', response_id: record.id, item_id: record.item,
      played_ms: played, committed_ms: played, ...(truncate ? { truncate: true } : {}),
    });
  }

  interrupt(id, report = true) {
    if (id) this.cancelled.add(id);
    const positions = new Map();
    for (const [source, rec] of this.sources) {
      if (id && id !== rec.id) continue;
      this.cancelled.add(rec.id);
      this.sources.delete(source);
      source.onended = null;
      source.stop();
      source.disconnect();
      const elapsed = this.context.currentTime - rec.start;
      if (elapsed >= 0 || !positions.has(rec.item)) {
        positions.set(rec.item, [rec, Math.min(rec.duration, Math.max(0, elapsed))]);
      }
    }
    if (!positions.size) return;
    if (report) for (const [record, secs] of positions.values()) this.ack(record, secs, true);
    this.cursor = Math.max(0, ...Array.from(this.sources.values(), r => r.start + r.duration));
    if (!this.sources.size) this.state('interrupted');
  }
}

// A single upstream carries both PCM and video. The loopback WebSocket's own
// queue can stay empty while SSH is backlogged. Track completed model units too.
export class MediaBudget {
  lastAck = 0;
  count = 0;
  times = new Map();
  delays = [];
  serial = 0;
  until = 0;
  sent(now = performance.now()) {
    this.times.set(++this.count, now);
    this.times.delete(this.count - 100);
  }
  processed(index, now = performance.now()) {
    if (!Number.isInteger(index) || index <= this.lastAck || index > this.count) return;
    this.lastAck = index;
    if (this.times.has(index)) {
      this.delays.push(now - this.times.get(index));
      if (this.delays.length > 10) this.delays.shift();
    }
    if (this.count - index >= 6) this.until = this.count + 20;
  }
  reserve() {
    // These delays include processing time. Their variation estimates jitter
    // across the full round trip, not the network RTT alone.
    // If more than three seconds of input are still outstanding, use the
    // relay's own hint. Adding another full unit would compound the backlog.
    if (this.count - this.lastAck > 15) return 0;
    if (this.delays.length < 3) return 950;
    const spread = Math.max(...this.delays) - Math.min(...this.delays);
    // Protect against a late unit beyond the small variation in listen ACKs.
    return Math.min(MAX_SCREEN_BUFFER_MS, 760 + 2.5 * spread);
  }

  next(queuedBytes) {
    const backlog = this.count - this.lastAck;
    const pressure = backlog >= 10 || this.count < this.until;
    if (queuedBytes > 32768 || (backlog >= 14 && ++this.serial % 2)) return 0;
    return pressure ? 14 * 1024 : 28 * 1024;
  }
}

export async function probeLink(fetchInfo) {
  try {
    const res = await fetchInfo('/link', { cache: 'no-store', signal: AbortSignal.timeout(3000) });
    if (!res.ok) return null;
    const info = await res.json();
    if (info?.protocol !== 1 || !['opus', 'opus-both', 'pcm'].includes(info.mode)) return null;
    return { mode: info.mode };
  } catch { return null; }
}
