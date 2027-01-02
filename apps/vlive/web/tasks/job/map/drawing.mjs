// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// The switch `map`, for a painted canvas drawing or board: pure 2D bounding-box topology, collinear road/corridor detection,
// and pixel luminance change detection (zero regexes, zero natural-language word lists).
import { bare, hasUnicodeDigit, normalizeTokens, segmentGraphemes, wordTokens } from '../../../lib/text.mjs';
import { drawings } from '../../../models/index.mjs';
import { isAboutPlace, isYou, namedIn, saysWhereIAm } from './order.mjs';
import { countLetters, goesFurther, hasUnspacedScript, isLetterGrapheme, jobTextOf, lowerWordList, waysIn } from './ways.mjs';

export const { askedOfOne, everyOne, HERE, KIND, NAMED, whichLook, WRITTEN } = drawings;

const isAsciiDigit = (c) => c >= '0' && c <= '9';
const isSpace = (c) => c === ' ' || c === '\t' || c === '\n' || c === '\r';
const QUESTION_MARKS = '?？؟¿;՞';
const OUTER_QUOTES = new Set(['"', "'", '“', '”']);
const NEG_KIND_WORDS = new Set(['none', 'nothing', 'no']);
const CSS_COLOURS = new Set([
  'red', 'orange', 'yellow', 'green', 'blue', 'purple', 'pink', 'brown', 'black', 'white', 'grey', 'gray',
]);

export function kindIn(answer) {
  let s = String(answer ?? '').trim();
  if (s.endsWith('.')) s = s.slice(0, -1);
  if (OUTER_QUOTES.has(s[0])) s = s.slice(1);
  if (OUTER_QUOTES.has(s.at(-1))) s = s.slice(0, -1);
  const glyphs = segmentGraphemes(s);
  if (glyphs.length < 2 || glyphs.length > 31 || !isLetterGrapheme(glyphs[0])) return '';
  if (!glyphs.every((g) => isLetterGrapheme(g) || g === ' ' || g === '-')) return '';
  const low = s.toLowerCase();
  return NEG_KIND_WORDS.has(lowerWordList(low)[0] ?? '') ? '' : low;
}

function extractJsonAskObject(raw) {
  const s = String(raw ?? '');
  const i = s.indexOf('{');
  const j = s.lastIndexOf('}');
  if (i >= 0 && j > i) {
    try {
      const parsed = JSON.parse(s.slice(i, j + 1));
      if (parsed && typeof parsed === 'object') return parsed;
    } catch { /* fall through */ }
  }
  const keyIdx = s.indexOf('"ask"');
  if (keyIdx < 0) return null;
  let cur = keyIdx + 5;
  while (cur < s.length && isSpace(s[cur])) cur += 1;
  if (s[cur++] !== ':') return null;
  while (cur < s.length && isSpace(s[cur])) cur += 1;
  if (s[cur] !== '"') return null;
  const end = s.indexOf('"', cur + 1);
  return end > cur ? { ask: s.slice(cur + 1, end).trim() } : null;
}

export function lookIn(answer) {
  const parsed = extractJsonAskObject(answer);
  const ask = typeof parsed?.ask === 'string' ? parsed.ask.trim() : '';
  if (!ask || parsed?.isColour === true || parsed?.isSpatial === true) return '';
  if (!QUESTION_MARKS.includes(ask.at(-1)) || isAboutPlace(parsed)) return '';
  const toks = lowerWordList(ask);
  if (!toks.length || CSS_COLOURS.has(toks.at(-1) ?? '')) return '';
  return ask;
}

export function isWhole(answer) {
  let s = String(answer ?? '').trimEnd();
  if (s.endsWith('```')) s = s.slice(0, -3).trimEnd();
  return s.endsWith(']');
}

export const isYes = (answer) => {
  const first = normalizeTokens(answer)[0];
  return first === 'yes' ? true : first === 'no' ? false : undefined;
};

export function parseBox4InText(src) {
  for (let open = src.indexOf('['); open >= 0; open = src.indexOf('[', open + 1)) {
    const close = src.indexOf(']', open + 1);
    if (close < 0) break;
    const parts = src.slice(open + 1, close).split(',');
    if (parts.length !== 4) continue;
    const nums = [];
    let ok = true;
    for (const raw of parts) {
      const t = raw.trim();
      if (!t || !isAsciiDigit(t[0]) || t.endsWith('.')) { ok = false; break; }
      let dots = 0;
      for (const ch of t) if (ch === '.') dots += 1; else if (!isAsciiDigit(ch)) { dots = 9; break; }
      if (dots > 1) { ok = false; break; }
      nums.push(Number(t));
    }
    if (ok && nums.length === 4) return nums;
  }
  return null;
}

function unescapeJsonLikeString(words) {
  try { return JSON.parse(`"${words}"`); } catch {
    let out = '';
    for (let i = 0; i < words.length; i += 1) out += words[i] === '\\' && i + 1 < words.length ? words[++i] : words[i];
    return out;
  }
}

function collapseSpaces(text) {
  let [out, inSpace] = ['', false];
  for (const ch of text) {
    if (isSpace(ch)) { if (!inSpace) out += ' '; inSpace = true; }
    else { out += ch; inSpace = false; }
  }
  return out.trim();
}

const ENTRY_NAME_KEYS = new Set(['text_content', 'label', 'text', 'name']);
function extractFlatObjects(raw) {
  const [src, entries] = [String(raw ?? ''), []];
  let [braceStart, quote] = [-1, ''];
  for (let i = 0; i < src.length; i += 1) {
    const ch = src[i];
    if (quote) { if (ch === '\\') i += 1; else if (ch === quote) quote = ''; continue; }
    if (ch === '"' || ch === "'") quote = ch;
    else if (ch === '{') braceStart = i;
    else if (ch === '}' && braceStart >= 0) { entries.push(src.slice(braceStart, i + 1)); braceStart = -1; }
  }
  return entries;
}

function parseEntryName(entry) {
  for (let i = 0; i < entry.length; i += 1) {
    const q = entry[i];
    if (q !== '"' && q !== "'") continue;
    const keyEnd = entry.indexOf(q, i + 1);
    if (keyEnd < 0) break;
    const key = entry.slice(i + 1, keyEnd);
    i = keyEnd;
    if (!ENTRY_NAME_KEYS.has(key)) continue;
    let cur = keyEnd + 1;
    while (cur < entry.length && isSpace(entry[cur])) cur += 1;
    if (entry[cur++] !== ':') continue;
    while (cur < entry.length && isSpace(entry[cur])) cur += 1;
    if (entry[cur] !== '"') continue;
    for (let end = cur + 1; end < entry.length; end += 1) {
      if (entry[end] === '\\') { end += 1; continue; }
      if (entry[end] === '"') return unescapeJsonLikeString(entry.slice(cur + 1, end));
    }
  }
  return '';
}

const [MOST_THINGS, NEAR, BESIDE_WORD] = [80, 0.02, 0.007];
const middle = ({ box: [left, top, right, bottom] }) => [(left + right) / 2, (top + bottom) / 2];
const isSame = (one, other) => bare(one) === bare(other) || one === other;
const isAt = (one, other, most) => middle(one).every((place, side) => Math.abs(place - middle(other)[side]) <= most);

export function thingsIn(answer) {
  const things = [];
  for (const entry of extractFlatObjects(answer)) {
    const box = parseBox4InText(entry)?.map((number) => number / 1000);
    const name = collapseSpaces(parseEntryName(entry));
    if (!box || !name || box.some((side) => side > 1) || box[2] < box[0] || box[3] < box[1]) continue;
    const one = { name, box };
    if (!things.some((other) => isSame(other.name, name) && isAt(one, other, NEAR))) things.push(one);
  }
  return things.length <= MOST_THINGS ? things : [];
}

function joined(things) {
  const left = things.toSorted((one, other) => one.box[0] - other.box[0]);
  const lines = [];
  while (left.length) {
    let one = left.shift();
    const next = () => left.findIndex(({ box }) => Math.abs(box[1] - one.box[1]) < 0.006 && Math.abs(box[3] - one.box[3]) < 0.006 && Math.abs(box[0] - one.box[2]) < BESIDE_WORD);
    for (let at = next(); at >= 0; at = next()) {
      const [{ name, box }] = left.splice(at, 1);
      one = { name: `${one.name} ${name}`, box: [one.box[0], one.box[1], box[2], box[3]] };
    }
    lines.push(one);
  }
  return lines;
}

const SIDES = {
  above: { faces: [0, 2], far: ([, from], [, to]) => from - to },
  below: { faces: [0, 2], far: ([, from], [, to]) => to - from },
  left: { faces: [1, 3], far: ([from], [to]) => from - to },
  right: { faces: [1, 3], far: ([from], [to]) => to - from },
};
const WAYS = { up: 'above', down: 'below', left: 'left', right: 'right' };

function nearest(one, side, things) {
  const { faces: [from, to], far } = SIDES[side];
  const share = ({ box }) => (Math.min(one.box[to], box[to]) - Math.max(one.box[from], box[from])) / Math.max(0.001, Math.min(one.box[to] - one.box[from], box[to] - box[from]));
  const away = (other) => far(middle(one), middle(other));
  return things.filter((other) => other !== one && share(other) > 0.34 && away(other) > 0.01).sort((a, b) => away(a) - away(b))[0];
}

const [PLACES, MARKED, INNER, LEAST_CHANGED] = [8, 4, 0.2, 0.15];
export function isAlikeLook(one, other, isClicked) {
  if (!one || one.length !== other?.length) return false;
  const side = Math.sqrt(one.length);
  const placeOf = (at) => Math.floor((at * PLACES) / side);
  const changed = one.flatMap((light, index) => (Math.abs(light - other[index]) > 6 ? [placeOf(index % side) + PLACES * placeOf(Math.floor(index / side))] : []));
  return new Set(changed).size <= (isClicked ? MARKED : 0);
}

export function changedIn(things, first, look) {
  if (!first || first.length !== look?.length) return [];
  const side = Math.sqrt(look.length);
  return things.filter(({ box: [left, top, right, bottom] }) => {
    const [edgeX, edgeY] = [INNER * (right - left), INNER * (bottom - top)];
    const [fromX, toX, fromY, toY] = [left + edgeX, right - edgeX, top + edgeY, bottom - edgeY].map((place) => Math.min(side - 1, Math.floor(place * side)));
    const lights = [];
    for (let y = fromY; y <= toY; y += 1) for (let x = fromX; x <= toX; x += 1) lights.push(Math.abs(first[y * side + x] - look[y * side + x]) > 6);
    return lights.filter(Boolean).length > LEAST_CHANGED * lights.length;
  });
}

export function mapOf(written, named, here = null) {
  const [all, others] = [joined(thingsIn(written)), thingsIn(named)];
  const you = all.filter((item) => isYou(item));
  const things = all.filter((one) => !you.includes(one));
  const twin = (one) => {
    const some = others.filter((other) => isSame(other.name, one.name));
    return some.length === 1 && things.filter((other) => isSame(other.name, one.name)).length === 1 ? some[0] : some.find((other) => isAt(one, other, 0.1));
  };
  const isPart = (one) => !twin(one) && things.some((other) => other !== one && isSame(other.name, one.name));
  const spots = things.filter((one) => !isPart(one));
  const beside = (one, side) => {
    const [there, same] = [nearest(one, side, spots), twin(one)];
    return there && (!same || isSame(nearest(same, side, others)?.name ?? '', there.name)) ? there : undefined;
  };
  return { things, you, here, beside, isPart, isNamed: (one) => Boolean(twin(one)) };
}

const [LEAST_THINGS, STRAIGHT, ALIKE, FULL, LEAST_READ, LEAST_IN_ROW] = [6, 0.3, 0.5, 0.7, 2, 3];
const heightOf = ({ box }) => box[3] - box[1];
const widthOf = ({ box }) => box[2] - box[0];
const median = (all) => all.toSorted((one, other) => one - other)[Math.floor(all.length / 2)];
const isLabel = ({ name }) => {
  const s = String(name ?? '');
  return (s.length === 1 && s >= 'A' && s <= 'Z') || (s.length >= 1 && s.length <= 3 && [...s].every(isAsciiDigit));
};
const isName = (name) => countLetters(name) >= 3 || (hasUnspacedScript(name) && countLetters(name) >= 2);

function linesOf(things, side, size) {
  const lines = [];
  for (const one of things.toSorted((a, b) => middle(a)[side] - middle(b)[side])) {
    const last = lines.at(-1);
    if (last && middle(one)[side] - median(last.map((each) => middle(each)[side])) < 0.5 * size) last.push(one);
    else lines.push([one]);
  }
  return lines;
}

function counted(found, from) {
  const labels = found.map((some) => some.filter(isLabel));
  const read = labels.flatMap((some, index) => (some.length === 1 ? [{ index, name: some[0].name }] : []));
  if (!labels.some(({ length }) => length)) return null;
  const isLetters = read.every(({ name }) => ![...name].every(isAsciiDigit));
  const valueOf = (name) => (isLetters ? name.charCodeAt(0) : Number(name));
  const [one, other] = read;
  const step = other ? (valueOf(other.name) - valueOf(one.name)) / (other.index - one.index) : 0;
  const names = found.map((_, index) => {
    const value = valueOf(one?.name ?? '0') + step * (index - (one?.index ?? 0));
    return isLetters ? String.fromCharCode(value) : String(value);
  });
  const isSure = read.length >= LEAST_READ && Math.abs(step) === 1 && read.every(({ index, name }) => names[index] === name) && names.every((name) => isLabel({ name }));
  return isSure ? names : found.map((_, index) => drawings.nthFrom(index + 1, from));
}

function onlyOnes(rows, nameOf) {
  return rows.flatMap(({ name, cells }) => {
    const known = cells.filter(({ is }) => is !== undefined);
    if (known.length < LEAST_IN_ROW || known.length < cells.filter(({ spot }) => spot).length) return [];
    return [true, false].flatMap((is) => {
      const some = known.filter((one) => one.is === is);
      return some.length === 1 ? [drawings.onlyOne(name, is, nameOf(some[0].column), some[0].text)] : [];
    });
  });
}

export function boardOf({ things, texts = [], kind, called, ask = '', cut = [] }) {
  if (things.length < LEAST_THINGS) return null;
  const [high, wide] = [median(things.map(heightOf)), median(things.map(widthOf))];
  const [rows, columns] = [linesOf(things, 1, high), linesOf(things, 0, wide)];
  const asideOf = (lines, side, size) => lines.flatMap((line) => line.filter((one) => Math.abs(middle(one)[side] - median(line.map((each) => middle(each)[side]))) > STRAIGHT * size));
  const isOdd = (one) => Math.abs(heightOf(one) - high) > ALIKE * high || Math.abs(widthOf(one) - wide) > ALIKE * wide;
  const odd = new Set([...things.filter(isOdd), ...asideOf(rows, 1, high), ...asideOf(columns, 0, wide)]);
  if (rows.length < 2 || columns.length < 2 || things.length < FULL * rows.length * columns.length || odd.size > things.length / 10) return null;
  const placeIn = (lines, one) => lines.findIndex((line) => line.includes(one));
  const at = new Map(things.map((one) => [`${placeIn(rows, one)} ${placeIn(columns, one)}`, one]));
  if (at.size !== things.length) return null;
  const edges = (lines, from, to) => lines.map((line) => [Math.min(...line.map(({ box }) => box[from])), Math.max(...line.map(({ box }) => box[to]))]);
  const [bands, stripes] = [edges(rows, 1, 3), edges(columns, 0, 2)];
  const words = texts.filter(({ name }) => wordTokens(name).length > 0);
  const isOwn = (one, { name, box: [left, top, right, bottom] }) => {
    const [x, y] = middle(one);
    return isName(one.name) && (name.includes(one.name) || (x > left && x < right && y > top - 0.4 * high && y < bottom + 0.4 * high));
  };
  if (things.filter((thing) => words.some((one) => isOwn(one, thing))).length >= things.length / 2) return null;
  const isIn = ([from, to], place) => place > from && place < to;
  const reach = (lines, idx) => [
    idx ? (lines[idx - 1][1] + lines[idx][0]) / 2 : lines[idx][0] - (lines[1][0] - lines[0][1]) / 2,
    idx < lines.length - 1 ? (lines[idx][1] + lines[idx + 1][0]) / 2 : lines[idx][1] + (lines[idx][0] - lines[idx - 1][1]) / 2,
  ];
  const beside = (one, lines, side) => lines.findIndex((line) => isIn(line, middle(one)[side]));
  const named = new Set();
  const namesOf = (lines, others, side) => {
    const [first, last] = [others[0][0], others.at(-1)[1]];
    for (const isBefore of [true, false]) {
      const found = lines.map((_, index) => words.filter((one) => beside(one, lines, side) === index && (isBefore ? middle(one)[1 - side] < first : middle(one)[1 - side] > last)));
      const isEach = found.every(({ length }) => length === 1) && new Set(found.map(([one]) => bare(one.name) || one.name)).size === lines.length;
      const names = isEach ? found.map(([one]) => one.name) : counted(found, side ? 'top' : 'left');
      if (!names) continue;
      found.flat().filter((one) => isEach || isLabel(one)).forEach((one) => named.add(one));
      return names;
    }
    return lines.map((_, index) => String(index + 1));
  };
  const [rowNames, columnNames, own] = [namesOf(bands, stripes, 1), namesOf(stripes, bands, 0), new Map()];
  for (const one of words.filter((each) => !named.has(each))) {
    const [row, column] = [bands, stripes].map((lines, side) => lines.findIndex((_, index) => isIn(reach(lines, index), middle(one)[1 - side])));
    const isAtRow = row >= 0 && middle(one)[1] > bands[row][0] - 0.25 * high && middle(one)[1] < bands[row][1] + 0.25 * high;
    const there = isAtRow && (isName(one.name) || hasUnicodeDigit(one.name)) && at.get(`${row} ${column}`);
    if (there) own.set(there, [...(own.get(there) ?? []), one.name]);
  }
  const between = bands.slice(1).map(([top], index) => {
    const isThere = (one) => !named.has(one) && ![...own.values()].flat().includes(one.name) && isIn([bands[index][1], top], middle(one)[1]) && isIn([stripes[0][0], stripes.at(-1)[1]], middle(one)[0]);
    return [...new Set(words.filter(isThere).map(({ name }) => name))].join(', ');
  });
  const cellOf = (row, column) => {
    const one = at.get(`${row} ${column}`);
    return { column, text: one ? [one.name, (own.get(one) ?? []).join(' ')].filter(Boolean).join('; ') : '', spot: one ? middle(one) : null, ...(one && { called: one.name, is: one.is }) };
  };
  const told = rowNames.map((name, row) => ({ name, out: '', cells: columnNames.map((_, column) => cellOf(row, column)) }));
  const isTold = Boolean(ask) && new Set(things.map(({ is }) => is)).size > 1;
  const lanes = between.map((text, index) => ({ above: rowNames[index], below: rowNames[index + 1], text })).filter(({ text }) => text);
  return {
    kind: 'board', name: drawings.manyIn(things.length, kind, called), of: '', now: '', out: '', cut, between: lanes,
    notes: [
      ...(cut.length ? [drawings.goesOn(cut)] : []),
      ...(isTold ? [drawings.inBrackets(kind, ask), ...onlyOnes(told, (col) => columnNames[col])] : []),
      ...lanes.map(({ above, below, text }) => drawings.laneBetween(above, below, text)),
      drawings.clickedByRow(kind),
    ],
    grid: {
      heads: [],
      columns: columnNames,
      rows: told.map((row) => ({ ...row, cells: row.cells.map(({ is, ...cell }) => ({ ...cell, text: isTold && is !== undefined ? drawings.answered(cell.text, is) : cell.text })) })),
    },
  };
}

function placeOfYou({ things, you, here, isNamed }) {
  if (!here && you.length !== 1) return undefined;
  const spot = here ?? middle(you[0]);
  const away = (one) => Math.hypot(...middle(one).map((place, side) => place - spot[side]));
  const some = things.filter(isNamed);
  const [first, second] = (some.length ? some : things).toSorted((one, other) => away(one) - away(other));
  return first && (!second || away(first) < 0.6 * away(second)) ? first : undefined;
}

// Pure 2D collinear repeated-label geometry detects roads/rivers/corridors language-agnostically without street-name wordlists.
function lineOf(name, things) {
  const all = things.filter((one) => isSame(one.name, name));
  if (all.length < 2 || !isName(name)) return null;
  const isLevel = (side) => all.every((one) => Math.abs(middle(one)[side] - middle(all[0])[side]) <= 0.03);
  const isLong = (side) => Math.max(...all.map((one) => middle(one)[side])) - Math.min(...all.map((one) => middle(one)[side])) > 0.3;
  return isLevel(1) && isLong(0) ? { name, isAcross: true, at: middle(all[0])[1] } : isLevel(0) && isLong(1) ? { name, isAcross: false, at: middle(all[0])[0] } : null;
}

const [ON_LINE, MOST_NAMED, MOST_STEPS] = [0.04, 3, 3];
const isOn = ({ isAcross, at }, spots) => spots.some((one) => Math.abs(middle(one)[isAcross ? 1 : 0] - at) < ON_LINE);

export function drawingFacts({ map, called }, job) {
  const { things, beside, isNamed, isPart } = map;
  const text = jobTextOf(job);
  if (!things.length || (!text && !(job && typeof job === 'object'))) return [];
  const [facts, places, said] = [[], things.map((one) => ({ one, text: one.name })), ` ${bare(text)} `];
  const inJob = namedIn(job, places).map(({ one }) => one).filter(({ name }) => !text || hasUnspacedScript(name) || said.includes(` ${bare(name)} `));
  const lines = [...new Set(inJob.map(({ name }) => name))].map((name) => lineOf(name, things)).filter(Boolean);
  const roads = [...new Set(things.map(({ name }) => name))].map((name) => lineOf(name, things)).filter(Boolean);
  const isRoad = ({ name }) => roads.some((road) => road.name === name);
  const spots = things.filter((one) => !isRoad(one) && !isPart(one)).map((one) => ({ ...one, isSure: isNamed(one) }));
  facts.push(...lines.map((line) => alongIt(line, spots)), crossing(lines, spots));
  const mine = saysWhereIAm(job) ? placeOfYou(map) : undefined;
  if (mine) facts.push(drawings.personAt(mine.name));
  const single = inJob.filter((one) => things.filter((other) => isSame(other.name, one.name)).length === 1);
  const ways = waysIn(job).map((way) => WAYS[way]);
  for (const one of (isAboutPlace(job) || single.length > 0 || Boolean(mine)) ? [...new Set([mine, ...single].filter(Boolean))].slice(0, MOST_NAMED) : []) {
    const sides = Object.keys(SIDES).map((side) => [side, beside(one, side)]);
    const over = (there) => {
      const [from, to] = [one, there].map((each) => middle(each)[1]);
      const between = roads.filter((road) => road.isAcross && !isOn(road, spots) && Math.min(from, to) < road.at && road.at < Math.max(from, to));
      return between.length === 1 && !isRoad(there) ? between[0].name : '';
    };
    const told = sides.filter(([, there]) => there).map(([side, there]) => drawings.besideIt(side, there.name, over(there)));
    if (ways.length === 1 && goesFurther(job)) {
      const [side] = ways;
      for (let [step, there] = [2, sides.find(([name]) => name === side)[1]]; step <= MOST_STEPS && there; step += 1) {
        there = beside(there, side);
        if (there) told.push(drawings.furtherOn(step, side, there.name));
      }
    }
    if (told.length) facts.push(drawings.around(one.name, told));
  }
  return facts.filter(Boolean).map((fact) => drawings.inDrawing(called, fact));
}

function sidesOf({ isAcross, at }, spots) {
  const [before, after] = isAcross ? ['above', 'below'] : ['left', 'right'];
  const across = isAcross ? 1 : 0;
  const along = (one, other) => middle(one)[1 - across] - middle(other)[1 - across];
  const on = (side, isThere) => {
    const some = spots.filter((one) => isThere(middle(one)[across]));
    const towards = side === before ? after : before;
    return some.filter((one) => !nearest(one, towards, some)).toSorted(along);
  };
  return { [before]: on(before, (place) => place < at), [after]: on(after, (place) => place > at) };
}

const namesIn = (some) => some.map(({ name }) => name);
function alongIt(line, spots) {
  if (isOn(line, spots.filter(({ isSure }) => isSure))) {
    const on = spots.filter((one) => one.isSure && isOn(line, [one])).toSorted((one, other) => middle(one)[line.isAcross ? 0 : 1] - middle(other)[line.isAcross ? 0 : 1]);
    return drawings.onLine(line.name, line.isAcross, namesIn(on));
  }
  const told = Object.entries(sidesOf(line, spots)).filter(([, some]) => some.length && some.every(({ isSure }) => isSure));
  return told.length ? drawings.alongLine(line.name, line.isAcross, told.map(([side, some]) => [side, namesIn(some)])) : '';
}

function crossing(lines, spots) {
  const [across, upright, ...more] = [lines.find(({ isAcross }) => isAcross), lines.find(({ isAcross }) => !isAcross), ...lines.slice(2)];
  if (!across || !upright || more.length) return '';
  const { above, below } = sidesOf(across, spots);
  const at = (some) => {
    const near = some.toSorted((one, other) => Math.abs(middle(one)[0] - upright.at) - Math.abs(middle(other)[0] - upright.at));
    const [first, second] = near;
    if (!first?.isSure) return '';
    const away = (one) => Math.abs(middle(one)[0] - upright.at);
    if (!second || away(first) < 0.5 * away(second)) return drawings.atCorner(first.name);
    const [left, right] = [near.find((one) => middle(one)[0] < upright.at), near.find((one) => middle(one)[0] > upright.at)];
    return left?.isSure && right?.isSure ? drawings.atCorner(left.name, right.name) : '';
  };
  const said = [[above, 'above'], [below, 'below']].map(([some, side]) => [side, at(some)]).filter(([, there]) => there);
  return said.length ? drawings.crossing(across.name, upright.name, said) : '';
}
