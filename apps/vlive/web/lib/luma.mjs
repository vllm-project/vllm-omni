// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

export const [LUMA_SIDE, LUMA_CELLS] = [16, 256];
const valid = (a) => Array.isArray(a) && a.length === LUMA_CELLS;
const byte = (v) => Math.max(0, Math.min(255, Math.round(Number(v) || 0)));

export function lumaDigest(luma) {
  if (!valid(luma)) return '';
  let h = 2166136261;
  for (const v of luma) {
    h ^= ((Number(v) || 0) >> 2) & 0xff;
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h.toString(36);
}

export function isUniformLuma(luma, maxSpread = 2) {
  return !valid(luma) || Math.max(...luma) - Math.min(...luma) <= maxSpread;
}

function crop(width, height, { x = 0, y = 0, w = width, h = height }) {
  if (![x, y, w, h].every(Number.isFinite)) return null;
  const left = Math.max(0, x), top = Math.max(0, y);
  const right = Math.min(width, x + w), bottom = Math.min(height, y + h);
  return right > left && bottom > top ? [left, top, right - left, bottom - top] : null;
}

let canvas;
async function readImage(url, rect) {
  if (typeof Image !== 'function' || typeof document !== 'object') return null;
  const image = new Image();
  const loaded = await new Promise((resolve) => {
    image.onload = () => resolve(true);
    image.onerror = () => resolve(false);
    image.src = url;
  });
  if (!loaded) return null;
  const area = crop(image.naturalWidth || image.width, image.naturalHeight || image.height, rect);
  if (!area) return null;
  if (!canvas) {
    canvas = document.createElement('canvas');
    canvas.width = canvas.height = LUMA_SIDE;
  }
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.clearRect?.(0, 0, LUMA_SIDE, LUMA_SIDE);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(image, ...area, 0, 0, LUMA_SIDE, LUMA_SIDE);
  return ctx.getImageData(0, 0, LUMA_SIDE, LUMA_SIDE);
}

export async function extractLuma16x16(source, cropRect = null) {
  try {
    if (Array.isArray(source) || ArrayBuffer.isView(source)) {
      return source.length === LUMA_CELLS ? Array.from(source, byte) : null;
    }
    if (typeof source === 'string' && source.startsWith('data:image/')) {
      source = await readImage(source, cropRect ?? {});
      cropRect = null;
    }
    const { data, width, height } = source ?? {};
    if (![width, height].every((v) => Number.isSafeInteger(v) && v > 0)) return null;
    if (!(Array.isArray(data) || ArrayBuffer.isView(data)) || !(data.length >= width * height * 4)) return null;
    const rect = crop(width, height, cropRect ?? {});
    if (!rect) return null;
    const [x, y, w, h] = rect;
    return Array.from({ length: LUMA_CELLS }, (_, i) => {
      const px = Math.floor(x + ((i % LUMA_SIDE + 0.5) * w) / LUMA_SIDE);
      const py = Math.floor(y + ((Math.floor(i / LUMA_SIDE) + 0.5) * h) / LUMA_SIDE);
      const p = (py * width + px) * 4;
      return (77 * byte(data[p]) + 150 * byte(data[p + 1]) + 29 * byte(data[p + 2])) >> 8;
    });
  } catch {
    return null; // Decoding or reading a canvas can fail even after a successful load.
  }
}

export function diffCanvasLuma(before, after, { minCellDelta = 6, minChangedCells = 2, minMaxDelta = 16 } = {}) {
  let changedCells = 0, maxDelta = 0;
  const readable = valid(before) && valid(after);
  if (readable) {
    for (let i = 0; i < LUMA_CELLS; i++) {
      const d = Math.abs(after[i] - before[i]);
      if (d >= minCellDelta) changedCells++;
      maxDelta = Math.max(maxDelta, d);
    }
  }
  const mutated = readable && ((changedCells >= minChangedCells && maxDelta >= minCellDelta) || maxDelta >= minMaxDelta);
  const digest = mutated ? lumaDigest(after) : '';
  const prose = mutated ? `the page changed while waiting: visual frame updated #${digest}` : 'nothing changed';
  return { mutated, changedCells, maxDelta, digest, prose };
}

export function computeLumaMotion(before, after, options = {}) {
  const { mutated, changedCells } = diffCanvasLuma(before, after, options);
  const still = { mutated, changedCells, centroid: null, delta: [0, 0], activeRegion: 'none' };
  if (!mutated) return still;
  const gain = [0, 0, 0], loss = [0, 0, 0]; // weighted x, weighted y, total weight
  let left = false, right = false, top = false, bottom = false;
  for (let i = 0; i < LUMA_CELLS; i++) {
    const d = after[i] - before[i], weight = Math.abs(d);
    if (weight < (options.minCellDelta ?? 6)) continue;
    const x = i % LUMA_SIDE, y = Math.floor(i / LUMA_SIDE);
    const sum = d > 0 ? gain : loss;
    sum[0] += x * weight;
    sum[1] += y * weight;
    sum[2] += weight;
    left ||= x < 6; right ||= x > 9;
    top ||= y < 6; bottom ||= y > 9;
  }
  const total = gain[2] + loss[2];
  if (!total) return still;
  const round = (n) => Math.round(n * 10) / 10 || 0;
  const [cx, cy] = [0, 1].map((i) => round((gain[i] + loss[i]) / total));
  const delta = gain[2] && loss[2] ? [0, 1].map((i) => round(gain[i] / gain[2] - loss[i] / loss[2])) : [0, 0];
  let activeRegion = (cy < 8 ? 'top_' : 'bottom_') + (cx < 8 ? 'left' : 'right');
  if (changedCells > 40 && ((left && right) || (top && bottom))) activeRegion = 'wide';
  else if (cx >= 5 && cx <= 10 && cy >= 5 && cy <= 10) activeRegion = 'center';
  return { mutated, changedCells, centroid: [cx, cy], delta, activeRegion };
}
