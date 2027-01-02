// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Shared audio framing, VAD timing, and realtime server error helpers.

export const SAMPLE_RATE = 16_000;
export const CHUNK_MS = 32;
export const PAUSE = Array(22).fill(new ArrayBuffer(1024));
export const MAX_HOLD_MS = 3000;

const A_MINUTE = 60_000 / CHUNK_MS;
const SILENCE_MS = 500;
const SHORT_SILENCE_MS = 300;
const SESSION_FULL = 'The server cannot take more input in this session. Press Start for a new one.';

export const lastMinute = (sound) => sound.slice(-A_MINUTE);

// The silence after which the server takes a sentence as finished.
export const silenceOf = (task) => (task.startsEarly ? SHORT_SILENCE_MS : SILENCE_MS);

export const FATAL_ERRORS = {
  input_backpressure: SESSION_FULL,
  input_capacity_exceeded: SESSION_FULL,
  server_vad_unavailable: 'The server cannot detect speech. Install vLLM-Omni with the server-vad extra.',
};

export function errorOf(event) {
  if (typeof event.error === 'string') return { code: event.code, message: event.error };
  return { code: event.error?.code ?? event.code, message: event.error?.message ?? event.message };
}
