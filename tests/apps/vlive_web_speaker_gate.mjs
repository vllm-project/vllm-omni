// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Automated tests for Item 18 (Human Audio Resilience): Push-to-Talk (#mic-mode, #ptt-talk, #enroll-voice outside #settings),
// 3-second zero-dep 20-D target-speaker voiceprint (adult 130 Hz vs toddler 380 Hz vs -15 dB chatter vs 120 Hz street rumble),
// formant-matched unvoiced whisper soft-knee boost, pluggable neural embedding hook, and +750 ms incomplete-clause patience.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { Listening } from '../../apps/vlive/web/runtime/listening.mjs';
import { Recording } from '../../apps/vlive/web/runtime/recording.mjs';
import {
  extractVoiceFeatures,
  isIncompleteClause,
  PATIENT_PAUSE_MS,
  PTT_TAIL_MS,
  SpeakerGate,
  speakerGate,
  TARGET_WHISPER_RMS,
} from '../../apps/vlive/web/runtime/speaker_gate.mjs';
import { isUnfinished } from '../../apps/vlive/web/tasks/job/talk.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';

const SR = 16_000;
const FRAME = 512;

function rmsOf(buf) {
  const s = new Int16Array(buf);
  if (!s.length) return 0;
  let sum = 0;
  for (let i = 0; i < s.length; i += 1) sum += s[i] * s[i];
  return Math.sqrt(sum / s.length);
}

function makeHarmonic(f0, amp = 5500, phaseOffset = 0, len = FRAME) {
  const out = new Int16Array(len);
  for (let i = 0; i < len; i += 1) {
    const t = (i + phaseOffset) / SR;
    const v =
      0.5 * Math.sin(2 * Math.PI * f0 * t) +
      0.28 * Math.sin(4 * Math.PI * f0 * t) +
      0.14 * Math.sin(6 * Math.PI * f0 * t) +
      0.08 * Math.sin(8 * Math.PI * f0 * t);
    out[i] = Math.max(-32767, Math.min(32767, Math.round(amp * v)));
  }
  return out.buffer;
}

function biquadResonance(src, freq, bw) {
  const r = Math.exp((-Math.PI * bw) / SR);
  const a1 = -2 * r * Math.cos((2 * Math.PI * freq) / SR);
  const a2 = r * r;
  const g = 1 - r;
  const y = new Float32Array(src.length);
  let [y1, y2] = [0, 0];
  for (let i = 0; i < src.length; i += 1) {
    y[i] = g * src[i] - a1 * y1 - a2 * y2;
    [y2, y1] = [y1, y[i]];
  }
  return y;
}

function makeFormantSpeech({ f0 = 130, formants = [520, 1560, 2600], whispered = false, targetRms = 2400, len = FRAME, seed0 = 0x12345678 }) {
  const exc = new Float32Array(len);
  let seed = seed0 >>> 0;
  let prev = 0;
  for (let i = 0; i < len; i += 1) {
    if (whispered) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const w = (seed / 0xffffffff) * 2 - 1;
      exc[i] = w - 0.85 * prev;
      prev = w;
    } else {
      const t = i / SR;
      let v = 0;
      for (let k = 1; f0 * k < 4500; k += 1) v += (1 / k) * Math.sin(2 * Math.PI * f0 * k * t + k * 0.25);
      exc[i] = v;
    }
  }
  const [p1, p2, p3] = [biquadResonance(exc, formants[0], 90), biquadResonance(exc, formants[1], 130), biquadResonance(exc, formants[2], 180)];
  let sq = 0;
  const mix = new Float32Array(len);
  for (let i = 0; i < len; i += 1) {
    mix[i] = p1[i] + 0.75 * p2[i] + 0.5 * p3[i];
    sq += mix[i] * mix[i];
  }
  const scale = targetRms / (Math.sqrt(sq / len) || 1);
  return Int16Array.from(mix, (v) => Math.max(-32767, Math.min(32767, Math.round(v * scale)))).buffer;
}

function makeStreetRumble(amp = 480, len = FRAME) {
  const out = new Int16Array(len);
  for (let i = 0; i < len; i += 1) {
    const t = i / SR;
    out[i] = Math.round(amp * (0.72 * Math.sin(2 * Math.PI * 90 * t) + 0.28 * Math.sin(2 * Math.PI * 150 * t)));
  }
  return out.buffer;
}

const isHtmlSpace = (c) => c === ' ' || c === '\t' || c === '\n' || c === '\r';
function hasHtmlId(src, id) {
  for (const attr of [`id="${id}"`, `id='${id}'`]) {
    for (let pos = 0; ; ) {
      const idx = src.indexOf(attr, pos);
      if (idx === -1) break;
      if (idx === 0 || isHtmlSpace(src[idx - 1])) return true;
      pos = idx + attr.length;
    }
  }
  return false;
}

function extractFieldsetById(src, id) {
  const lower = src.toLowerCase();
  let pos = 0;
  while (pos < src.length) {
    const open = lower.indexOf('<fieldset', pos);
    if (open === -1) return '';
    const afterTag = lower[open + 9] ?? '';
    if (afterTag === '>' || isHtmlSpace(afterTag)) {
      const tagEnd = lower.indexOf('>', open + 9);
      if (tagEnd === -1) return '';
      const openTag = src.slice(open, tagEnd + 1);
      if (hasHtmlId(openTag, id)) {
        const close = lower.indexOf('</fieldset>', tagEnd + 1);
        return close === -1 ? '' : src.slice(tagEnd + 1, close);
      }
    }
    pos = open + 9;
  }
  return '';
}

test('UI controls sit outside <fieldset id="settings"> and defaults stay non-invasive', () => {
  const html = readFileSync(new URL('../../apps/vlive/web/index.html', import.meta.url), 'utf8');
  for (const id of ['mic-mode', 'ptt-talk', 'enroll-voice']) {
    assert.ok(hasHtmlId(html, id), `index.html must include #${id}`);
  }
  const settingsBody = extractFieldsetById(html, 'settings');
  assert.ok(settingsBody.length > 0, 'index.html must include <fieldset id="settings">');
  for (const id of ['mic-mode', 'ptt-talk', 'enroll-voice']) {
    assert.equal(hasHtmlId(settingsBody, id), false);
  }
  assert.equal(job.fixes.patientPause, false);
  assert.equal(speakerGate.mode, 'open');
  assert.equal(PTT_TAIL_MS, 200);
  assert.equal(PATIENT_PAUSE_MS, 750);
  assert.equal(TARGET_WHISPER_RMS, 1280);
});

test('Push-to-Talk blocks unheld room speech, fires instant barge-in on press, and pads 200ms tail on release', () => {
  const gate = new SpeakerGate();
  let starts = 0;
  const off = gate.onPttStart(() => {
    starts += 1;
  });
  gate.setMode('ptt');
  const frame = makeHarmonic(140, 6000);
  assert.equal(rmsOf(gate.processFrame(frame)), 0, 'unheld PTT must gate room chatter to 0 RMS');

  gate.setPttHeld(true);
  assert.equal(starts, 1);
  assert.ok(rmsOf(gate.processFrame(frame)) > 1500, 'held PTT must pass user speech');

  gate.setPttHeld(false);
  // 200ms tail @ 32ms/chunk = 7 tail chunks stay open, then frame 8 drops to 0 RMS
  for (let i = 0; i < 7; i += 1) {
    assert.ok(rmsOf(gate.processFrame(frame)) > 1500, `tail chunk ${i} must pass trailing consonant`);
  }
  assert.equal(rmsOf(gate.processFrame(frame)), 0, 'after 200ms tail, PTT must close back to 0 RMS');
  off();
  gate.reset();
});

test('PTT hold coalesces a 2.5s mid-sentence pause into one unbroken Recording sentence', async () => {
  speakerGate.reset();
  speakerGate.setMode('ptt');
  const notes = [];
  const clears = [];
  const rec = new Recording({ task: {}, screen: { question: '', values: {} }, continues: (soon) => soon });
  for (let i = 0; i < 400; i += 1) rec.add(makeHarmonic(130, 4000, i * FRAME));

  const listener = new Listening({
    screen: { heard() {} },
    task: { fixes: { patientPause: false } },
    send: (ev) => clears.push(ev),
    screenshot: () => '',
    note: (kind, fields) => {
      notes.push({ kind, ...fields });
      rec.remember(kind, fields);
    },
    ask: async () => '',
    recorded: () => rec.sentence,
    end() {},
  });

  try {
    speakerGate.setPttHeld(true);
    assert.equal(notes[0].kind, 'speech_started');
    assert.equal(notes[0].ptt, true, 'pressing PTT emits immediate speech_started for TTS barge-in');

    // First real VAD speech at 640ms..1920ms, followed by 2.5s pause and continuation at 4480ms..6400ms
    listener.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 640 });
    listener.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 1920 });
    assert.equal(notes.filter((n) => n.kind === 'speech_stopped').length, 0, 'held PTT must not cut turn during pause');

    listener.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 4480 });
    speakerGate.setPttHeld(false);
    listener.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 6400 });

    const stops = notes.filter((n) => n.kind === 'speech_stopped');
    assert.equal(stops.length, 1, 'entire PTT hold emits exactly one speech_stopped');
    assert.equal(clears.length, 1);
    assert.ok(rec.sentence.length > 150, `coalesced sentence must span from 640ms through 6400ms, got ${rec.sentence.length} chunks`);

    // Empty PTT tap & release without speaking resets status to `waiting` after PTT_TAIL_MS
    const beforeWaitCount = notes.filter((n) => n.kind === 'waiting').length;
    speakerGate.setPttHeld(true);
    speakerGate.setPttHeld(false);
    await new Promise((r) => setTimeout(r, PTT_TAIL_MS + 50));
    assert.equal(notes.filter((n) => n.kind === 'waiting').length, beforeWaitCount + 1, 'empty PTT tap emits waiting reset');
  } finally {
    listener.stop();
    speakerGate.reset();
  }
});

test('3s voiceprint passes 130Hz target speaker & whispers while rejecting 380Hz toddler, -15dB chatter, and 120Hz street rumble', () => {
  const gate = new SpeakerGate();
  const enrollClip = Array.from({ length: 95 }, (_, i) =>
    makeFormantSpeech({ f0: 130, formants: [520, 1560, 2600], targetRms: 2500, seed0: i + 1 }),
  );
  const profile = gate.enrollFrames(enrollClip, SR);
  assert.ok(gate.isEnrolled && profile.f0Mean > 120 && profile.f0Mean < 142, `expected ~130Hz F0, got ${profile?.f0Mean}`);

  const adultFrame = makeFormantSpeech({ f0: 134, formants: [520, 1560, 2600], targetRms: 2450 });
  const toddlerFrame = makeFormantSpeech({ f0: 380, formants: [860, 2350, 3600], targetRms: 2500 });
  const farFieldFrame = makeFormantSpeech({ f0: 132, formants: [520, 1560, 2600], targetRms: 410 }); // -15.7 dB
  const rumbleFrame = makeStreetRumble(480);
  const sameWhisper = makeFormantSpeech({ whispered: true, formants: [520, 1560, 2600], targetRms: 340 });

  assert.ok(rmsOf(gate.processFrame(adultFrame)) > 2000, 'enrolled adult voice must pass');
  assert.equal(rmsOf(gate.processFrame(toddlerFrame)), 0, '380Hz toddler voice must be rejected');
  assert.equal(rmsOf(gate.processFrame(farFieldFrame)), 0, '-15dB far-field room chatter must be rejected');
  assert.equal(rmsOf(gate.processFrame(rumbleFrame)), 0, 'low-frequency street rumble must be rejected');

  const boostedWhisperRms = rmsOf(gate.processFrame(sameWhisper));
  assert.ok(boostedWhisperRms >= 950, `enrolled user whisper must pass and boost >=950 RMS for barge-in, got ${boostedWhisperRms}`);

  const feat = extractVoiceFeatures(adultFrame, SR);
  assert.equal(feat.features.length, 20, 'voiceprint feature vector must be 20-D');

  for (let i = 0; i < 32; i += 1) gate.processFrame(adultFrame);
  const t0 = performance.now();
  for (let i = 0; i < 400; i += 1) gate.processFrame(adultFrame);
  const avgMs = (performance.now() - t0) / 400;
  assert.ok(avgMs < 5.0, `DSP gate must stay well below 32ms frame budget (<5ms), got ${avgMs.toFixed(3)}ms`);
});

test('pluggable neural speaker-embedding vector hook fuses cleanly with acoustic gate', () => {
  const gate = new SpeakerGate();
  const targetEmb = Float32Array.of(0.8, 0.6, 0.0, 0.0);
  const impostorEmb = Float32Array.of(0.0, 0.0, 0.8, 0.6);
  let currentEmb = targetEmb;
  gate.setEmbeddingHook(() => currentEmb);
  gate.enrollEmbedding(targetEmb);

  const frame = makeHarmonic(145, 5000);
  assert.ok(rmsOf(gate.processFrame(frame)) > 1500, 'matching neural embedding passes');
  currentEmb = impostorEmb;
  assert.equal(rmsOf(gate.processFrame(frame)), 0, 'orthogonal impostor neural embedding is gated to 0 RMS');
});

test('adaptive patience (+750ms) coalesces mid-clause pauses and detects incomplete EN/ZH clauses', async () => {
  speakerGate.reset();
  assert.equal(isIncompleteClause('Put the blue mug in the'), true);
  assert.equal(isIncompleteClause('Click on, um...'), true);
  assert.equal(isIncompleteClause('帮我把那个'), true);
  assert.equal(isIncompleteClause('Open the settings menu.'), false);
  assert.equal(isUnfinished('Put the blue mug in', false), false);
  assert.equal(isUnfinished('Put the blue mug in', true), true);
  assert.equal(isUnfinished('帮我把那封', true), true);
  assert.equal(isUnfinished('Sort the list by price.', true), false);

  const notes = [];
  const listener = new Listening({
    screen: { heard() {} },
    task: { fixes: { patientPause: true } },
    send() {},
    screenshot: () => '',
    note: (kind, fields) => notes.push({ kind, ...fields }),
    ask: async () => '',
    recorded: () => [],
    end() {},
  });

  try {
    listener.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 100 });
    listener.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 900 });
    assert.equal(notes.filter((n) => n.kind === 'speech_stopped').length, 0, 'patientPause holds speech_stopped');

    // Resume speaking after 200ms (< 750ms PATIENT_PAUSE_MS) -> coalesced!
    await new Promise((r) => setTimeout(r, 80));
    listener.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 1100 });
    assert.equal(notes.filter((n) => n.kind === 'speech_started').length, 1, 'resumed speech coalesces into active turn');

    listener.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 2100 });
    await new Promise((r) => setTimeout(r, PATIENT_PAUSE_MS + 70));
    const stops = notes.filter((n) => n.kind === 'speech_stopped');
    assert.equal(stops.length, 1);
    assert.equal(stops[0].ms, 2100);
  } finally {
    listener.stop();
    speakerGate.reset();
  }
});
