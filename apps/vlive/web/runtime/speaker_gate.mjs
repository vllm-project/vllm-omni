// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Push-to-talk gating, zero-dependency 20-D target-speaker voiceprint & unvoiced-whisper DSP gate,
// and adaptive incomplete-clause patience helpers.

import { CHUNK_MS, SAMPLE_RATE } from '../lib/protocol.mjs';
import { segmentWords, withoutShortForms } from '../lib/text.mjs';

export const [PTT_TAIL_MS, PATIENT_PAUSE_MS, TARGET_WHISPER_RMS] = [200, 750, 1280];

const [FFT_N, HALF, MEL_BANDS, CEP_DIM, WHISPER_MAX_GAIN, PTT_TAIL_CHUNKS] = [512, 256, 16, 13, 8.0, Math.ceil(PTT_TAIL_MS / CHUNK_MS)];
const HANN = Float32Array.from({ length: FFT_N }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (FFT_N - 1)));
const BIT_REV = Uint16Array.from({ length: FFT_N }, (_, i) => { let [x, r] = [i, 0]; for (let b = 0; b < 9; b += 1) [r, x] = [(r << 1) | (x & 1), x >> 1]; return r; });
const TW_RE = Float32Array.from({ length: HALF }, (_, k) => Math.cos((-2 * Math.PI * k) / FFT_N));
const TW_IM = Float32Array.from({ length: HALF }, (_, k) => Math.sin((-2 * Math.PI * k) / FFT_N));
const DCT = Float32Array.from({ length: CEP_DIM * MEL_BANDS }, (_, i) => Math.cos((Math.PI * Math.floor(i / MEL_BANDS) * ((i % MEL_BANDS) + 0.5)) / MEL_BANDS) / MEL_BANDS);
const [RE, IM, POW, RAW, LOG_MEL, CORR] = [new Float32Array(FFT_N), new Float32Array(FFT_N), new Float32Array(HALF + 1), new Float32Array(FFT_N), new Float32Array(MEL_BANDS), new Float32Array(360)];
const [CUM, melCache] = [new Float64Array(FFT_N + 1), new Map()];

function melBankFor(sr) {
  if (melCache.has(sr)) return melCache.get(sr);
  const [m0, m1] = [2595 * Math.log10(1 + 80 / 700), 2595 * Math.log10(1 + Math.min(7600, sr * 0.48) / 700)];
  const pts = Array.from({ length: MEL_BANDS + 2 }, (_, i) => Math.max(1, Math.min(HALF, Math.round((700 * (10 ** ((m0 + ((m1 - m0) * i) / (MEL_BANDS + 1)) / 2595) - 1) * FFT_N) / sr))));
  const bank = Array.from({ length: MEL_BANDS }, (_, m) => {
    const [l, c, r] = [pts[m], Math.max(pts[m] + 1, pts[m + 1]), Math.max(pts[m + 1] + 1, pts[m + 2])];
    return { start: l, w: Float32Array.from({ length: r - l + 1 }, (_, j) => (l + j <= c ? j / Math.max(1, c - l) : (r - l - j) / Math.max(1, r - c))) };
  });
  return (melCache.set(sr, bank), bank);
}

function fft512() {
  for (let len = 2; len <= FFT_N; len <<= 1) {
    for (let i = 0, half = len >> 1, step = FFT_N / len; i < FFT_N; i += len) {
      for (let j = 0; j < half; j += 1) {
        const [tw, u, v] = [j * step, i + j, i + j + half];
        const [tr, ti] = [RE[v] * TW_RE[tw] - IM[v] * TW_IM[tw], RE[v] * TW_IM[tw] + IM[v] * TW_RE[tw]];
        [RE[v], IM[v], RE[u], IM[u]] = [RE[u] - tr, IM[u] - ti, RE[u] + tr, IM[u] + ti];
      }
    }
  }
}

function estimatePitch(n, sr) {
  const [minLag, maxLag, startLag] = [Math.max(16, Math.floor(sr / 450)), Math.min(n - 16, Math.ceil(sr / 75), CORR.length - 2), Math.max(8, Math.floor(sr / 450) - 8)];
  for (let i = 0; i < n; i += 1) CUM[i + 1] = CUM[i] + RAW[i] * RAW[i];
  if (CUM[n] < 1e-8) return { f0: 0, voicing: 0 };
  let [pastZero, maxPeak, seenZero, best] = [false, 0, false, minLag];
  for (let tau = startLag; tau <= maxLag; tau += 1) {
    let sum = 0;
    for (let i = 0; i < n - tau; i += 2) sum += RAW[i] * RAW[i + tau];
    const r = (CORR[tau] = Math.min(1, (2 * sum) / (Math.sqrt(CUM[n - tau] * (CUM[n] - CUM[tau])) + 1e-12)));
    if (r <= 0) pastZero = true;
    if (pastZero && tau >= minLag && r > maxPeak) maxPeak = r;
  }
  if (maxPeak < 0.28) return { f0: 0, voicing: Math.max(0, maxPeak) };
  for (let tau = startLag; tau < maxLag; tau += 1) {
    if (CORR[tau] <= 0) seenZero = true;
    if (seenZero && tau >= minLag && CORR[tau] >= CORR[tau - 1] && CORR[tau] >= CORR[tau + 1] && CORR[tau] >= 0.88 * maxPeak) { best = tau; break; }
  }
  const [y0, y1, y2] = [CORR[best - 1], CORR[best], CORR[best + 1]];
  const den = 2 * (2 * y1 - y0 - y2);
  return { f0: sr / (best + (Math.abs(den) > 1e-6 ? Math.max(-0.5, Math.min(0.5, (y0 - y2) / den)) : 0)), voicing: Math.min(1, maxPeak) };
}

export function extractVoiceFeatures(pcm, sampleRate = SAMPLE_RATE) {
  const s = new Int16Array(pcm);
  const [n, lowMaxK, highMinK] = [Math.min(s.length, FFT_N), Math.floor((280 * FFT_N) / sampleRate), Math.ceil((1500 * FFT_N) / sampleRate)];
  let [sumSq, crossings, totE, lowE, highE, weightedK, accE, rollK] = [0, 0, 1e-12, 0, 0, 0, 0, HALF];
  IM.fill(0);
  for (let i = 0; i < FFT_N; i += 1) {
    const v = i < n ? s[i] : 0;
    if (i < n) { sumSq += v * v; if (i > 0 && (v >= 0) !== (s[i - 1] >= 0)) crossings += 1; }
    RE[BIT_REV[i]] = (RAW[i] = v / 32768) * HANN[i];
  }
  fft512();
  for (let k = 1; k <= HALF; k += 1) {
    const p = (POW[k] = RE[k] * RE[k] + IM[k] * IM[k]);
    totE += p; weightedK += k * p;
    if (k <= lowMaxK) lowE += p;
    if (k >= highMinK) highE += p;
  }
  for (let k = 1; k <= HALF; k += 1) if ((accE += POW[k]) >= 0.85 * totE) { rollK = k; break; }
  const bank = melBankFor(sampleRate);
  for (let m = 0; m < MEL_BANDS; m += 1) {
    let e = 1e-10;
    for (let j = 0; j < bank[m].w.length; j += 1) e += POW[bank[m].start + j] * bank[m].w[j];
    LOG_MEL[m] = Math.log(e);
  }
  const [{ f0, voicing }, rms, zcr] = [estimatePitch(n, sampleRate), s.length ? Math.sqrt(sumSq / s.length) : 0, n > 1 ? crossings / (n - 1) : 0];
  const [centroid, rolloff, highBandRatio, lowBandRatio, features] = [weightedK / (totE * HALF), rollK / HALF, highE / totE, lowE / totE, new Float32Array(20)];
  [features[0], features[1], features[15], features[16], features[17], features[18], features[19]] = [f0 / 500, voicing, centroid, rolloff, zcr, highBandRatio, lowBandRatio];
  for (let c = 0; c < CEP_DIM; c += 1) for (let m = 0; m < MEL_BANDS; m += 1) features[2 + c] += DCT[c * MEL_BANDS + m] * LOG_MEL[m];
  const isRumble = rms >= 60 && lowBandRatio > 0.97 && highBandRatio < 0.03;
  const isWhisper = !isRumble && rms >= 90 && voicing < 0.62 && lowBandRatio < 0.1 && highBandRatio >= 0.22 && zcr >= 0.12;
  return { features, rms, f0, voicing, centroid, rolloff, zcr, highBandRatio, lowBandRatio, isWhisper, isRumble };
}

function cosine(a, b) {
  let [dot, na, nb] = [0, 0, 0];
  for (let i = 0; i < a.length; i += 1) [dot, na, nb] = [dot + a[i] * b[i], na + a[i] * a[i], nb + b[i] * b[i]];
  return na > 1e-12 && nb > 1e-12 ? dot / Math.sqrt(na * nb) : 0;
}

function boostWhisper(pcm, rms) {
  const gain = Math.min(WHISPER_MAX_GAIN, TARGET_WHISPER_RMS / Math.max(rms, 1));
  return gain <= 1.05 ? pcm : Int16Array.from(new Int16Array(pcm), (v) => Math.round(32767 * Math.tanh((v * gain) / 32767))).buffer;
}

const TERMINAL_PUNCT = new Set(['.', '!', '?', '。', '！', '？', '؟', '।', '॥']);
const CONTINUATION_PUNCT = new Set(['…', ',', '，', '、', ':', '：', '—', '–']);
const TRAILING_QUOTE_CLOSERS = new Set(['"', "'", '”', '’', '」', '』', '》', '»', ')', ']']);

// Language-independent incomplete-clause detector using Unicode prosodic/sentence boundary punctuation & Intl.Segmenter.
export function isIncompleteClause(text, intent = null) {
  if (intent && typeof intent === 'object') {
    if (typeof intent.incomplete === 'boolean') return intent.incomplete;
    if (intent.action === 'stop' || intent.urgent === true) return false;
    if (intent.continuation === true) return true;
  }
  const cleaned = withoutShortForms(String(text ?? '')).trim();
  if (!cleaned) return false;
  if (cleaned.endsWith('..')) return true;
  let idx = cleaned.length - 1;
  while (idx >= 0 && TRAILING_QUOTE_CLOSERS.has(cleaned[idx])) idx -= 1;
  if (idx < 0) return false;
  const lastCh = cleaned[idx];
  if (CONTINUATION_PUNCT.has(lastCh)) return true;
  if (TERMINAL_PUNCT.has(lastCh)) return false;
  return segmentWords(cleaned).length >= 2;
}

export class SpeakerGate {
  #mode = 'open'; #pttHeld = false; #tailLeft = 0; #enrollLeft = 0;
  #enrollAcc = []; #profile = null; #embeddingHook = null; #pttStarts = new Set(); #listeners = [];
  get mode() { return this.#mode; }
  get pttHeld() { return this.#pttHeld; }
  get isPttOpen() { return this.#pttHeld || this.#tailLeft > 0; }
  get isEnrolled() { return Boolean(this.#profile); }
  get isEnrolling() { return this.#enrollLeft > 0; }
  get profile() { return this.#profile; }
  setMode(mode) { if (['open', 'ptt', 'patient'].includes(mode)) this.#mode = mode; if (this.#mode !== 'ptt') [this.#pttHeld, this.#tailLeft] = [false, 0]; }
  onPttStart(fn) { return (this.#pttStarts.add(fn), () => this.#pttStarts.delete(fn)); }
  registerListener(listener) { this.#listeners.push(new WeakRef(listener)); }
  setEmbeddingHook(fn) { this.#embeddingHook = typeof fn === 'function' ? fn : null; }
  startEnrollment(durationMs = 3000) { [this.#enrollAcc, this.#enrollLeft] = [[], Math.max(1, Math.ceil(durationMs / CHUNK_MS))]; }
  clearEnrollment() { [this.#enrollLeft, this.#enrollAcc, this.#profile] = [0, [], null]; }
  reset() { this.clearEnrollment(); [this.#embeddingHook, this.#pttHeld, this.#tailLeft, this.#mode] = [null, false, 0, 'open']; }
  enrollEmbedding(vec) { if (vec?.length) this.#profile = { ...(this.#profile ?? { f0Mean: 0, refRms: 800, hasFormants: false, meanVec: new Float32Array(20) }), embedding: Float32Array.from(vec) }; }
  setPttHeld(held) {
    const next = Boolean(held);
    if (next === this.#pttHeld) return;
    [this.#pttHeld, this.#tailLeft] = [next, PTT_TAIL_CHUNKS];
    if (next) for (const fn of this.#pttStarts) fn();
    this.#listeners = this.#listeners.filter((ref) => (ref.deref()?.onPttChange?.(next), Boolean(ref.deref())));
  }
  enrollFrames(frames, sampleRate = SAMPLE_RATE) {
    this.startEnrollment(frames.length * CHUNK_MS);
    for (const pcm of frames) this.processFrame(pcm, sampleRate);
    return (this.#enrollLeft > 0 && this.#finalize(), this.#profile);
  }
  #finalize() {
    const [items, meanVec, f0s, rmsList] = [this.#enrollAcc, new Float32Array(20), [], []];
    [this.#enrollLeft, this.#enrollAcc] = [0, []];
    if (!items.length) return;
    let embAcc = null;
    for (const it of items) {
      for (let j = 0; j < 20; j += 1) meanVec[j] += it.features[j] / items.length;
      if (it.voicing >= 0.28 && it.f0 > 0) f0s.push(it.f0);
      rmsList.push(it.rms);
      if (it.emb) { embAcc ??= new Float32Array(it.emb.length); for (let k = 0; k < it.emb.length; k += 1) embAcc[k] += it.emb[k] / items.length; }
    }
    f0s.sort((a, b) => a - b); rmsList.sort((a, b) => a - b);
    this.#profile = { meanVec, f0Mean: f0s[f0s.length >> 1] ?? 0, refRms: rmsList[rmsList.length >> 1] || 800, hasFormants: meanVec[18] >= 0.01, embedding: embAcc };
  }
  processFrame(pcm, sampleRate = SAMPLE_RATE) {
    const zero = () => new ArrayBuffer(pcm.byteLength);
    if (this.#mode === 'ptt' && !this.#pttHeld) return this.#tailLeft > 0 ? (this.#tailLeft -= 1, pcm) : zero();
    const info = extractVoiceFeatures(pcm, sampleRate);
    if (this.#enrollLeft > 0) {
      if (info.rms >= 220 && !info.isRumble) this.#enrollAcc.push({ ...info, emb: this.#embeddingHook ? this.#embeddingHook(pcm) : null });
      return ((this.#enrollLeft -= 1) === 0 && this.#finalize(), pcm);
    }
    if (info.isRumble) return zero();
    if (!this.#profile) return info.isWhisper ? boostWhisper(pcm, info.rms) : pcm;
    const p = this.#profile;
    if (p.embedding && this.#embeddingHook && cosine(this.#embeddingHook(pcm), p.embedding) < 0.6) return zero();
    if (info.isWhisper) return !p.hasFormants || cosine(info.features.subarray(4, 15), p.meanVec.subarray(4, 15)) >= 0.3 ? boostWhisper(pcm, info.rms) : zero();
    if (info.rms < 90 || 20 * Math.log10(Math.max(info.rms, 1) / Math.max(p.refRms, 1)) < -11.5) return zero();
    if (info.voicing >= 0.28 && info.f0 > 0 && p.f0Mean > 0 && ((p.f0Mean < 265 && info.f0 > 300) || Math.abs(Math.log2(info.f0 / p.f0Mean)) > 0.65)) return zero();
    return p.meanVec[1] > 0.1 && cosine(info.features.subarray(3, 15), p.meanVec.subarray(3, 15)) < 0.45 ? zero() : pcm;
  }
}

export const speakerGate = new SpeakerGate();
