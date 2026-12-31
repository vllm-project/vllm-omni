// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex, zero-wordlist step prompt formatter (`moment`): the job, steps so far, controls in/out of sight, scroll reach, and verified page facts.
import { colourOf, detectWritingScripts, isWordGrapheme, normalizeTokens } from '../../lib/text.mjs';
import { moments } from '../../models/index.mjs';
import { formatDomFacts } from './dom_check.mjs';
import { factsOf, isShortRequest } from './facts/index.mjs';
import { closedEntry } from './facts/mail.mjs';
import { gridLines, gridsOn, inGrids, MOST_LETTERS } from './map/index.mjs';
import { aroundIt, inOrder, isAboutAmount, isAboutPlace, namedIn } from './map/order.mjs';
import { inTime } from './map/times.mjs';
import { countedBack, goesFromBottom, isAboutLack, isAboutRow, lacking } from './map/ways.mjs';
import { alike } from './spoken.mjs';
import { called, letterFor, marked } from './steps.mjs';
import { bare, isMarked } from './words.mjs';

const MOST_STEPS = 20;
const BESIDE_A_NAME = 3;
const QUOTE_DELIMS = [['"', '"'], ['“', '”'], ['「', '」'], ['«', '»']];

const isAsciiDigit = (c) => c >= '0' && c <= '9';
const isUnicodeLetter = (ch) => Boolean(ch) && (ch.toLowerCase() !== ch.toUpperCase() || (isWordGrapheme(ch) && detectWritingScripts(ch).size > 0 && !isAsciiDigit(ch)));
const isDrawing = ({ kind = '' }) => {
  const parts = String(kind ?? '').split(' ');
  return parts[0] === 'drawn' || parts.at(-1) === 'corners';
};

export function sanitizeDomPromptText(raw) {
  if (raw == null || raw === false) return raw;
  let out = '';
  for (const ch of String(raw)) {
    if (ch === '\r' || ch === '\n') out += ' ';
    else if (ch !== '"' && ch !== '“' && ch !== '”') out += ch;
  }
  return out;
}

function sanitizeDomNow(raw) {
  if (raw == null || raw === false) return raw;
  const s = String(raw);
  const q1 = s.indexOf(' "');
  if (q1 > 0 && s.endsWith('"')) {
    const head = sanitizeDomPromptText(s.slice(0, q1));
    const inner = sanitizeDomPromptText(s.slice(q1 + 2, -1));
    return `${head} "${inner}"`;
  }
  return sanitizeDomPromptText(s);
}

function extractQuotedTargets(text) {
  const [s, out] = [String(text ?? ''), []];
  for (let i = 0; i < s.length; ) {
    const pair = QUOTE_DELIMS.find(([open]) => s.startsWith(open, i));
    const end = pair ? s.indexOf(pair[1], i + pair[0].length) : -1;
    if (!pair || end === -1) { i += 1; continue; }
    if (end > i + pair[0].length) out.push(s.slice(i + pair[0].length, end));
    i = end + pair[1].length;
  }
  return out;
}

export function wantedIn(job, onlyQuoted = false) {
  void onlyQuoted;
  if (job && typeof job === 'object') {
    const refs = job.turnIntent?.references ?? job.references ?? [];
    const fromRefs = Array.isArray(refs) ? refs.map((r) => String(r?.anchorLabel ?? r?.hint ?? '').trim()).filter(Boolean) : [];
    const text = String(job.written ?? job.typed ?? job.asSaid ?? job.text ?? '');
    return [...new Set([...fromRefs, ...extractQuotedTargets(text)])];
  }
  return extractQuotedTargets(job);
}

const wordsIn = (text) => bare(text).split(' ').length;

function extractBelowDy(now) {
  const s = String(now ?? '');
  const idx = s.indexOf('more below (dy ');
  if (idx < 0) return '';
  let p = idx + 15;
  while (p < s.length && isAsciiDigit(s[p])) p += 1;
  return p > idx + 15 ? s.slice(idx + 15, p) : '';
}

const hasMoreAbove = (c) =>
  Boolean(c?.moreAbove) ||
  String(c?.now ?? '').split(', ').some((part) => {
    const toks = normalizeTokens(part);
    return toks.length === 2 && toks[0] === 'more' && toks[1] === 'above';
  });

const hasMoreBelow = (c) =>
  Boolean(c?.moreBelow || extractBelowDy(c?.now)) ||
  String(c?.now ?? '').split(', ').some((part) => {
    const toks = normalizeTokens(part);
    return toks[0] === 'more' && toks[1] === 'below';
  });

function reach(box, isOnly, fixes) {
  const down = extractBelowDy(box.now ?? '');
  const up = hasMoreAbove(box);
  const plain = isOnly ? moments.THE_PAGE : moments.scrollArea(box.tag ?? box.n, box.x, box.y);
  const cleanBoxName = sanitizeDomPromptText(box.name);
  const area = cleanBoxName ? moments.namedArea(cleanBoxName, !isOnly && marked(box.n, fixes)) : plain;
  return down ? moments.goesOnBelow(area, down, up) : moments.endsHere(area, up);
}

function around({ controls, job }, fixes) {
  const boxes = controls.filter(({ kind }) => kind === 'scroll area');
  const inner = controls.filter((c) => c.kind !== 'scroll area' && (hasMoreBelow(c) || hasMoreAbove(c)));
  const far = boxes.length
    ? boxes.map((box) => reach(box, boxes.length === 1, fixes)).join(' ')
    : inner.length
      ? ''
      : moments.NO_SCROLL;
  const drawing = fixes.point && controls.some(isDrawing) ? moments.FREE_PLACE : '';

  const texts =
    fixes.finds && controls.some(({ opens, value, now }) => opens || value === 'closed' || normalizeTokens(now ?? '')[0] === 'closed')
      ? controls.filter(({ n }) => !n).map(({ name }) => name)
      : [];
  const isPart = (text, name) => texts.includes(text) && wordsIn(text) > wordsIn(name) + BESIDE_A_NAME;
  const stands = (list, name) => list.some((text) => bare(text).includes(bare(name)) && !isPart(text, name));
  const missing = [...new Set(wantedIn(job, !boxes.length))].filter(
    (name) => !controls.some((one) => (one.n ? bare(one.name).includes(bare(name)) : stands([one.name], name))),
  );
  const written = controls.find((one) => one.drawn)?.drawn;
  const held = boxes.flatMap(({ holds }) => holds ?? []);
  const away = missing.filter((name) => (boxes.length || inner.length) && (!written || !boxes.length || stands(held, name)));
  const nowhere = missing.filter((name) => !away.includes(name) && written && !stands(written, name));
  const covered = missing.filter((name) => !away.includes(name) && !nowhere.includes(name));
  return [
    far,
    drawing,
    away.length && moments.outOfSight(away, fixes.letters),
    nowhere.length && moments.notThereYet(nowhere, boxes.length > 0),
    covered.length && moments.notInSight(covered, fixes.letters),
  ]
    .filter(Boolean)
    .join(' ');
}

function sanitizeBeside(beside) {
  if (!beside || typeof beside !== 'object') return beside;
  return Object.fromEntries(Object.entries(beside).map(([k, v]) => [k, sanitizeDomPromptText(v)]));
}

function line(one, fixes) {
  const { n, tag, now, opens, colour, out, x, y, w, h, down } = one;
  const round = (...place) => place.map(Math.round).join(',');
  const size =
    fixes.point && down !== undefined
      ? moments.fromTo(round(x - w / 2, y + ((down ? -1 : 1) * h) / 2), round(x + w / 2, y + ((down ? 1 : -1) * h) / 2))
      : moments.sized(w, h);
  const safeCtrl = {
    ...one,
    name: sanitizeDomPromptText(one.name),
    of: sanitizeDomPromptText(one.of),
    place: sanitizeDomPromptText(one.place),
    sign: sanitizeDomPromptText(one.sign),
  };
  const thing = called(safeCtrl);
  return moments.listLine({
    letter: n && (tag ?? n),
    thing,
    ...(fixes.map && {
      sign: !thing.startsWith(safeCtrl.sign) && safeCtrl.sign,
      beside: sanitizeBeside(one.beside),
      under: sanitizeDomPromptText(one.under),
      seat: one.seat,
    }),
    now: sanitizeDomNow(now),
    opens: fixes.opens && opens,
    colour: colour && (fixes.colour ? colourOf(colour).name : sanitizeDomPromptText(colour)),
    at: !out && `${x},${y}`,
    size: !out && isDrawing(one) && size,
  });
}

function withCards(some, fixes) {
  const done = new Set();
  return some.flatMap((one) => {
    const { inCard } = one;
    if (!inCard) return [one];
    if (done.has(inCard.id)) return [];
    const parts = some.filter((other) => other.inCard?.id === inCard.id);
    const isFirst = !done.has(`group ${inCard.group}`);
    done.add(inCard.id).add(`group ${inCard.group}`);
    const cleanTitle = sanitizeDomPromptText(inCard.title ?? '');
    const titleParts = String(inCard.title ?? '').split(': ');
    const said = parts
      .filter(({ n, name }) => n || !titleParts.includes(name))
      .map((part) =>
        part.n
          ? line({ ...part, place: '', of: part.name === part.of || part.of === inCard.title ? '' : part.of, out: part.out || 'here' }, fixes)
          : sanitizeDomPromptText(part.name),
      );
    return [{ told: (isFirst ? moments.cardsHead(inCard.count, sanitizeDomPromptText(inCard.layout)) : '') + moments.cardLine(sanitizeDomPromptText(inCard.at), cleanTitle, said) }];
  });
}

function headBeforePunct(name = '') {
  let cut = name.length;
  for (const ch of [',', ';', '(']) { const i = name.indexOf(ch); if (i >= 0 && i < cut) cut = i; }
  return name.slice(0, cut);
}

function placeFacts(controls, job) {
  const facts = [];
  const parts = Map.groupBy(controls.filter(({ inCard }) => inCard), ({ inCard }) => inCard.group);
  for (const group of parts.values()) {
    const cards = [...Map.groupBy(group, ({ inCard }) => inCard.id).values()].map((all) => {
      const { title, at, seat } = all[0].inCard;
      const safeTitle = sanitizeDomPromptText(title);
      return { title: safeTitle, text: safeTitle, words: all.map(({ name }) => sanitizeDomPromptText(name)).join(' · '), where: sanitizeDomPromptText(at), ...seat };
    });
    if (cards.length < 3 || cards.length < group[0].inCard.count) continue;
    const isInRows = cards.every(({ row }) => row !== undefined) && cards.some(({ row }) => row > 0);
    const size = { top: 0, rows: Math.max(...cards.map(({ row }) => row)) + 1, left: 0, columns: Math.max(...cards.map(({ column, wide = 1 }) => column + wide)) };
    const named = job && isInRows && (isAboutPlace(job) || isAboutRow(job)) ? namedIn(job, cards).slice(0, 2) : [];
    facts.push(...named.map((here) => moments.namedCard(here.where, here.title, aroundIt(here, cards, false, size, job))));
    const things = cards.map(({ words, title, where }) => ({ text: words, where: title || where }));
    if (!job || isAboutAmount(job)) facts.push(...inOrder(things), ...inTime(cards.map(({ words, where }) => ({ text: words, where }))));
    if (job && isAboutLack(job)) facts.push(lacking(things));
    if (job && isInRows) facts.push(...countedInRows(job, cards));
    const inLine = cards.toSorted((one, other) => parseInt(one.where, 10) - parseInt(other.where, 10)).map(({ title, where }) => title || where);
    const { layout = '' } = group[0].inCard;
    const isVertical = layout === 'from top to bottom';
    const isHorizontal = layout === 'from left to right';
    if (job && (isVertical || isHorizontal)) facts.push(...countedBack(job, isVertical ? inLine : [], isHorizontal ? inLine : []).map(moments.countedCards));
  }
  const areas = controls.filter(({ beside }) => beside);
  if (!job || isAboutAmount(job)) facts.push(...inOrder(areas.map(({ name }) => ({ text: sanitizeDomPromptText(name), where: sanitizeDomPromptText(headBeforePunct(name)) }))));
  return facts.filter(Boolean);
}

const MOST_LINES = 6;
function countedInRows(job, cards) {
  const lines = (one, other) => [...Map.groupBy(cards.toSorted((a, b) => a[one] - b[one] || a[other] - b[other]), (card) => card[one]).entries()];
  const told = (all, name, count) =>
    all.length > MOST_LINES ? [] : all.flatMap(([index, some]) => count(some.map(({ title, where }) => title || where)).map((fact) => moments.countedInLine(fact, name, index + 1)));
  const isFromBottom = goesFromBottom(job);
  return [...told(lines('row', 'column'), 'row', (names) => countedBack(job, [], names)), ...(isFromBottom ? told(lines('column', 'row'), 'column', (names) => countedBack(job, names, [])) : [])];
}

export const tilesOf = (controls) => controls.filter(({ n, kind, name, colour }) => n && kind === 'item' && !name && colour);

function tiles(controls) {
  const all = tilesOf(controls);
  const on = all.filter(isMarked);
  if (!on.length) return [];
  const off = all.filter((one) => !on.includes(one));
  const listed = (some) => some.map(({ tag, n, colour }) => [tag ?? letterFor(n), colourOf(colour).name]);
  return [moments.markedNow(listed(on), listed(off))];
}

function didNothing(entry) {
  const st = entry?.outcome?.status ?? entry?.driverReceipt?.status ?? entry?.receiptStatus;
  if (st) return st !== 'ok';
  const [first, second, third] = normalizeTokens(entry?.result ?? '');
  return first === 'nothing' || first === 'not' || first === 'refused' || (first === 'the' && second === 'page' && third === 'says');
}

function cleanReason(why = '') {
  const idx = why.indexOf('. So: ');
  let head = idx >= 0 ? why.slice(0, idx) : why;
  while (head.endsWith(' ') || head.endsWith('.')) head = head.slice(0, -1);
  return sanitizeDomPromptText(head);
}

function stepsSoFar(past, fixes, controls = [], latestObs = null) {
  const steps = [];
  for (const entry of past) {
    const { said, result, why } = entry;
    const last = steps.at(-1);
    if (last?.said === said && last.result === result) last.times += 1;
    else steps.push({ said, result, why, entry, times: 1 });
  }
  const shown = steps.slice(-MOST_STEPS);
  const reasons = shown.map(({ entry, why }) => (fixes.careful && why && !didNothing(entry) ? cleanReason(why) : ''));
  const told = shown.map(({ said, result, times }, index) => ({ said, result, times, why: reasons.indexOf(reasons[index]) === index ? reasons[index] : '' }));
  if (fixes.stateLedger && told.length) inTime.applyLedger?.(told, past?.executionGraph ?? past, latestObs ?? controls);
  return moments.stepsSoFar(told, steps.length > shown.length);
}

export const checked = ({ written, controls, seen, past, pairs, executionGraph = null, sessionHistory = null, scope = null, turnIntent = null }, fixes) =>
  fixes.check && written
    ? factsOf({
        job: written, controls, seen, past, pairs, more: fixes.finds, further: fixes.more, relational: Boolean(fixes.relational),
        executionGraph: executionGraph ?? past?.executionGraph ?? null,
        sessionHistory: sessionHistory ?? past?.sessionHistory ?? null,
        scope: scope ?? past?.scope ?? null,
        surfaceId: (scope ?? past?.scope)?.surfaceKey,
        turnIntent,
      }).map(({ text }) => text)
    : [];

export const namesOn = (controls) =>
  controls.flatMap(({ name, of, drawn, holds }) => [name, of, ...(drawn ?? []), ...(holds ?? [])]).filter(Boolean);

function replaceWholeWord(text, name, replacement) {
  if (!name) return text;
  let [out, cur] = ['', 0];
  for (let at = text.indexOf(name); at >= 0; at = text.indexOf(name, at + name.length)) {
    const prev = at > 0 ? text[at - 1] : '';
    const next = at + name.length < text.length ? text[at + name.length] : '';
    if (!isUnicodeLetter(prev) && !isUnicodeLetter(next)) {
      out += text.slice(cur, at) + replacement;
      cur = at + name.length;
    }
  }
  return out + text.slice(cur);
}

export const asSeen = (written, names) =>
  alike(written, names)
    .filter(([, there]) => there.length === 1)
    .reduce((text, [name, [first]]) => replaceWholeWord(text, name, first), written);

function hasLiveWatchControl(controls) {
  return controls.some((c) => {
    if (c.restless) return true;
    if (c.out) return false;
    if (c.disabled === true || c.busy === true) return true;
    if (c.kind === 'drawing' || c.kind === 'corners' || c.kind === 'progressbar' || c.kind === 'timer') return true;
    if (c.role === 'progressbar' || c.role === 'timer' || c.role === 'status') return true;
    return `${c.name ?? ''} ${c.now ?? ''}`.includes('°');
  });
}

export function moment({ job: rawJob, written = '', spoken = true, past, controls, seen, pairs, met = [], larger = '', drawn = [], board = null, note = '', executionGraph = null, sessionHistory = null, scope = null, latestObs = null, turnIntent = null }, fixes) {
  const asSaid = fixes.shortRequest && spoken && !past.length && written ? moments.unpackHeardWritten(rawJob, written) : '';
  const job = asSaid && isShortRequest(asSaid, written) ? moments.HEARD_SHORT(asSaid, written) : rawJob;
  const withBoard = board ? [...controls, board] : controls;
  const [grids, told] = fixes.map ? [gridsOn(withBoard), inGrids(controls)] : [[], new Set()];
  const numbered = (one) => (grids.length > 1 ? grids.indexOf(one) + 1 : 0);
  const room = { letters: MOST_LETTERS };
  const side = (place) =>
    withCards(withBoard.filter(({ kind, out, n }) => kind !== 'scroll area' && (out ?? '') === place && !(n && told.has(n))), fixes)
      .map((one) => one.told ?? (one.grid ? gridLines(one, controls, numbered(one), room, written) : line(one, fixes)))
      .join('\n');
  const [here, below, above] = [side(''), side('below'), side('above')];

  const names = namesOn(controls).map(sanitizeDomPromptText);
  const similar = fixes.alike && spoken && written ? alike(written, names) : [];
  const earlier =
    fixes.alike && fixes.met && spoken && written
      ? alike(written, [...names, ...[...(met ?? [])].map(sanitizeDomPromptText)]).filter(([name]) => !similar.some(([one]) => one === name))
      : [];
  const asOnPage = similar.length ? asSeen(written, names) : written;
  const facts = [
    ...(fixes.dragZoom && controls.some((c) => !c.out && ['slider', 'drawing', 'corners'].includes(c.kind ?? '')) ? [moments.dragZoomRule(fixes).trim()] : []),
    ...(fixes.liveWatch && (past?.some((p) => p?.said === 'wait') || hasLiveWatchControl(controls)) ? [moments.liveWatchRule(fixes)] : []),
    ...(fixes.begin ? [] : checked({ written, controls, seen, past, pairs, executionGraph, sessionHistory, scope, turnIntent }, fixes)),
    ...(fixes.closed && written ? closedEntry({ job: asOnPage, controls }) : []),
    ...similar.map(([name, there]) => moments.soundsAlike(name, there)),
    ...earlier.map(([name, there]) => moments.soundsAlike(name, there, true)),
    ...(fixes.marks ? tiles(controls) : []),
    ...(fixes.domCheck && written ? formatDomFacts({ job: written, controls, past }) : []),
  ];

  return moments.nextStep({
    job,
    steps: stepsSoFar(past, fixes, controls, latestObs),
    here,
    told: fixes.map ? [...placeFacts(controls, written), ...drawn] : [],
    below,
    above,
    around: around({ controls, job: asOnPage }, fixes),
    facts: fixes.multiTab && moments.hasMultiTabCue(written, past) ? [...facts, moments.MULTI_TAB_RULE] : facts,
    isWritten: Boolean(written),
    note,
    larger,
    hasLetters: fixes.letters,
  });
}
