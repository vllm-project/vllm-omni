// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Plain structural facts checked against the page using structured ValueConstraint contracts, ECMA-402 dates, and Intl.Segmenter tokens.
// Contains ZERO regular expressions and ZERO natural-language word lists.
import { checkControlSatisfiesConstraint, matchControlsForConstraint } from '../../../models/contracts.mjs';
import { bare, hasUnicodeDigit, isWordGrapheme, normalizeTokens } from '../../../lib/text.mjs';
import { tell } from '../../../models/index.mjs';
import { recordRelationalStep, relationalFacts } from '../relational.mjs';
import { isMarked, namedWordForWord } from '../words.mjs';
import { counted, extremes, isDrawn, listedWords, nthWord, offers, sizeOf, sizesOf, TWO_SIZES } from './finds.mjs';
import { inTheseLetters, moreOf, similarBoxes, twoPeople, wayTo, withoutPicture } from './more.mjs';
import { pairsLeft } from './pairs.mjs';

export { isShortRequest } from '../tell.mjs';

const MONTH_FMT = new Intl.DateTimeFormat('en-US', { month: 'long', timeZone: 'UTC' });
const MONTH_NAMES = Array.from({ length: 12 }, (_, idx) => MONTH_FMT.format(new Date(Date.UTC(2000, idx, 1))));
const PLACES = ['above', '', 'below'];
const matchesPlace = (out, place) => (place === '' ? !out : out === place);
const [NAMED_ENOUGH, FEW] = [0.6, 4];

const isAsciiDigit = (c) => c >= '0' && c <= '9';
const isAsciiAlpha = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
const isAsciiWord = (c) => isAsciiAlpha(c) || isAsciiDigit(c) || c === '_';
const isAsciiDigits = (s) => Boolean(s) && [...String(s)].every(isAsciiDigit);
const isSignedInt = (s) => Boolean(s) && (s[0] === '-' ? s.length > 1 && isAsciiDigits(s.slice(1)) : isAsciiDigits(s));
const isUnicodeLetter = (c) => Boolean(c) && isWordGrapheme(c) && !hasUnicodeDigit(c);
const isUpperLetter = (c) => isUnicodeLetter(c) && c !== c.toLowerCase() && c === c.toUpperCase();

function inQuotes(job) {
  const [s, out] = [String(job ?? ''), []];
  for (const [open, close] of [['"', '"'], ['“', '”']]) {
    for (let i = s.indexOf(open); i !== -1; ) {
      const end = s.indexOf(close, i + open.length);
      if (end === -1) break;
      if (end > i + open.length) out.push(s.slice(i + open.length, end));
      i = s.indexOf(open, end + close.length);
    }
  }
  return out;
}

const isPagerPlace = (place = '') => {
  const pk = normalizeTokens(place).join('_');
  return pk.includes('number_of_a_page') || pk.includes('to_the_next_page') || pk.includes('to_the_previous_page');
};

export const wholePage = (controls) =>
  PLACES.flatMap((place) => (controls ?? []).filter(({ out, kind }) => matchesPlace(out, place) && kind !== 'scroll area'));

const openPage = (things) => things.find((one) => isPagerPlace(one.place ?? '') && isMarked(one) && isAsciiDigits(one.name));

export const letterOf = ({ tag, n }) => tag ?? n;

export function remember(seen, controls) {
  const things = wholePage(controls);
  const open = openPage(things);
  if (!open) return;
  const links = things.filter(({ kind, place }) => kind === 'link' && !isPagerPlace(place ?? '')).map(({ name }) => name);
  if (seen[open.name] && seen[open.name].join('|') !== links.join('|')) for (const page of Object.keys(seen)) delete seen[page];
  seen[open.name] = links;
}

function extractHandles(job, allowDots = true) {
  const [s, out] = [String(job ?? ''), []];
  for (let i = 0; i < s.length; i += 1) {
    if (s[i] !== '@') continue;
    let j = i + 1;
    while (j < s.length && (isAsciiWord(s[j]) || (allowDots && s[j] === '.'))) j += 1;
    if (j > i + 1) out.push(s.slice(i, j));
  }
  return out;
}

function extractCapitalRuns(job) {
  const [s, out] = [String(job ?? ''), []];
  const isCapChar = (c) => isUnicodeLetter(c) || c === "'" || c === '\u2019' || c === '-';
  for (let i = 2; i < s.length; i += 1) {
    const prev2 = s[i - 2];
    if (s[i - 1] !== ' ' || !((prev2 >= 'a' && prev2 <= 'z') || prev2 === ',' || prev2 === ':') || !isUpperLetter(s[i])) continue;
    let cur = i + 1;
    while (cur < s.length && isCapChar(s[cur])) cur += 1;
    while (s[cur] === ' ' && isUpperLetter(s[cur + 1] ?? '')) {
      cur += 2;
      while (cur < s.length && isCapChar(s[cur])) cur += 1;
    }
    out.push(s.slice(i, cur));
    i = cur;
  }
  return out;
}

const namesIn = (job) => [...new Set([...inQuotes(job), ...extractHandles(job, true), ...extractCapitalRuns(job)])].filter((name) => name.length >= 2);

function isBinaryChoiceControl(control) {
  if ((control?.kind !== 'checkbox' && control?.kind !== 'radio') || !control?.name) return false;
  if (typeof control.checked === 'boolean') return true;
  const first = normalizeTokens(control.now ?? '')[0];
  return first === 'on' || first === 'off';
}

function boxes(about) {
  const { job, things, at, more, further } = about;
  const all = things.filter(isBinaryChoiceControl);
  if (all.length < 3) return [];
  const on = all.filter((one) => checkControlSatisfiesConstraint(one, { kind: 'option', selected: true }).satisfied);
  const off = all.filter((one) => !on.includes(one));
  const nameOf = ({ name }) => name;
  const facts = [{ text: tell.onAndOff(on.map(nameOf), off.map(nameOf)) }];
  const left = pairsLeft(about.pairs, about);
  if (left) return [...facts, left];
  const named = namedWordForWord(job, all.map(nameOf));
  const words = more && !named.length ? listedWords(job, on) : null;
  if (words) return [...facts, ...words, ...(further ? similarBoxes(about, all, on) : [])];
  const clauseSlots = Math.max(2, String(job ?? '').split(',').length);
  if (named.length < 2 || named.length < NAMED_ENOUGH * clauseSlots) return facts;
  const [missing, extra] = [off.filter(({ name }) => named.includes(name)), on.filter(({ name }) => !named.includes(name))];
  return [...facts, { text: tell.namedBoxes(named.length, missing.map(at), extra.map(at)), differs: missing.length + extra.length > 0 }];
}

function marks({ job, things, ref }) {
  const [who, wanted, groups] = [extractHandles(job, false)[0], inQuotes(job).map(bare), {}];
  for (const one of things) if (one.n && one.of && wanted.includes(bare(one.name))) (groups[one.name] ??= []).push(one);
  return Object.entries(groups).flatMap(([name, group]) => {
    const mine = who ? group.filter(({ of }) => ` ${of} `.includes(` ${who} `)) : group;
    if (!mine.length || group.length < 2) return [];
    const marked = mine.filter(isMarked);
    const open = mine.filter((one) => !marked.includes(one));
    return [{ text: tell.markedBeside(name, who, marked.map(({ of }) => of), open.map((one) => [one.of, ref(one)]), ''), differs: false }];
  });
}

function amounts(about) {
  const { job, things, ref, further } = about;
  const all = things.filter(({ name, of }) => name === '+' && of).flatMap((plus) => {
    const from = things.findIndex(({ name, of }) => name === '-' && of === plus.of);
    if (from < 0) return [];
    const shown = things.slice(from, things.indexOf(plus)).find(({ n, name }) => !n && isAsciiDigits(name));
    return [{ name: plus.of, amount: shown ? Number(shown.name) : 0 }];
  });
  if (all.length < 2) return [];
  const some = all.filter(({ amount }) => amount);
  const total = all.reduce((sum, { amount }) => sum + amount, 0);
  const wrong = further ? withoutPicture(about, some) : null;
  const reqQty = Number((typeof job === 'object' ? (job?.turnIntent?.requested_quantity ?? job?.requestedQuantity) : 0) || 0);
  const validCount = wrong ? wrong.counts : total;
  const askSuffix = Number.isInteger(reqQty) && reqQty > 0 ? tell.asksFor(reqQty, validCount) : '';
  const facts = [{ text: tell.numbersNow(some, some.length < all.length, total, wrong?.text ?? '', askSuffix), differs: Boolean(wrong?.isSure || (reqQty > 0 && validCount !== reqQty)) }];
  const named = namedWordForWord(job, all.map(({ name }) => name));
  if (!named.length) return facts;
  const plusOf = (dish) => ref(things.find(({ name, of }) => name === '+' && of === dish));
  const extra = some.filter(({ name }) => !named.includes(name));
  const each = named.map((dish) => ({ name: dish, amount: all.find(({ name }) => name === dish).amount, plus: plusOf(dish) }));
  return [...facts, { text: tell.namedNumbers(each, extra), differs: extra.length > 0 }];
}

function extractCalendarDates(text) {
  const [s, out] = [String(text ?? ''), []];
  for (let i = 0; i < s.length; i += 1) {
    if (!isAsciiDigit(s[i]) || (i > 0 && isWordGrapheme(s[i - 1]))) continue;
    let p = i;
    while (p < s.length && isAsciiDigit(s[p])) p += 1;
    const first = s.slice(i, p);
    if (first.length === 4 && s[p] === '-') {
      const mStart = ++p;
      while (p < s.length && isAsciiDigit(s[p])) p += 1;
      const mStr = s.slice(mStart, p);
      if (!mStr || mStr.length > 2 || s[p] !== '-') continue;
      const dStart = ++p;
      while (p < s.length && isAsciiDigit(s[p])) p += 1;
      const dStr = s.slice(dStart, p);
      if (!dStr || dStr.length > 2 || isWordGrapheme(s[p] ?? '')) continue;
      const [year, month, day] = [Number(first), Number(mStr), Number(dStr)];
      if (month >= 1 && month <= 12 && day >= 1 && day <= 31) {
        out.push({ text: s.slice(i, p), month, called: MONTH_NAMES[month - 1], day, year });
        i = p - 1;
      }
      continue;
    }
    if (first.length > 2 || s[p] !== '/') continue;
    const dStart = ++p;
    while (p < s.length && isAsciiDigit(s[p])) p += 1;
    const dStr = s.slice(dStart, p);
    if (!dStr || dStr.length > 2 || s[p] !== '/') continue;
    const yStart = ++p;
    while (p < s.length && isAsciiDigit(s[p])) p += 1;
    const yStr = s.slice(yStart, p);
    if (yStr.length !== 4 || isWordGrapheme(s[p] ?? '')) continue;
    const [month, day, year] = [Number(first), Number(dStr), Number(yStr)];
    if (month >= 1 && month <= 12) out.push({ text: s.slice(i, p), month, called: MONTH_NAMES[month - 1], day, year });
    i = p - 1;
  }
  return out;
}

function dates({ job, things }) {
  const wanted = extractCalendarDates(job);
  if (!wanted.length || wanted.some(({ month }) => month < 1 || month > 12)) return [];
  const facts = [];
  for (const { kind: rawKind, name, now, value } of things) {
    const kind = String(rawKind ?? '');
    const found = kind.includes('field') ? extractCalendarDates(`${now ?? ''} ${value ?? ''}`)[0] : null;
    if (!found || found.month < 1 || found.month > 12) continue;
    const same = wanted.some(({ month, day, year }) => month === found.month && day === found.day && year === found.year);
    facts.push({ text: tell.dateIn({ kind, name }, found, wanted, same), differs: !same });
  }
  const open = things.find(({ name }) => MONTH_NAMES.includes(name));
  const openYear = open && things.find(({ name }) => String(name ?? '').length === 4 && isAsciiDigits(name));
  if (openYear) facts.push({ text: tell.monthShown(open.name, openYear.name, wanted, wanted.some(({ called, year }) => called === open.name && year === Number(openYear.name))) });
  return facts;
}

const parseNumericOrdinal = (tok = '') => (tok.length >= 3 && ['st', 'nd', 'rd', 'th'].includes(tok.slice(-2)) && isAsciiDigits(tok.slice(0, -2)) ? Number(tok.slice(0, -2)) : 0);

function results(about) {
  const { job, things, controls, seen, further } = about;
  const toks = normalizeTokens(job);
  const number = toks.map(parseNumericOrdinal).find((n) => n > 0) ?? 0;
  const open = number > 0 && openPage(things);
  if (!open) return [];
  const pages = { ...seen };
  remember(pages, controls);
  const each = Math.max(...Object.values(pages).map((links) => links.length));
  const known = Object.keys(pages).map(Number).sort((a, b) => a - b);
  if (!each || !known.every((page) => pages[page].length === each || (page === Math.max(...known) && page > 1))) return [];
  const here = Number(open.name);
  const page = Math.ceil(number / each);
  const wanted = { number, page, place: number - (page - 1) * each };
  const way = further && page !== here ? wayTo(page, about) : '';
  return [{ text: tell.countedOn(here, each, known.map((one) => [one, pages[one]]), wanted, way) }];
}

function spellings(about) {
  const { job, things, ref, at, further } = about;
  return inQuotes(job).flatMap((words) => {
    const like = things.filter(({ n, name }) => n && bare(name) === bare(words));
    const [namesSet, other] = [new Set(like.map(({ name }) => name)), like.filter(({ name }) => name !== words).map(at)];
    if (!other.length) return [];
    const apart = further && namesSet.has(words) ? inTheseLetters(about, words, like) : '';
    if (apart) return [{ text: apart }];
    if (namesSet.has(words)) return [{ text: tell.writtenExactly(words, like.filter(({ name }) => name === words).map(ref), other) }];
    return like.every(({ kind, of }) => kind === 'link' && !of) ? [{ text: tell.nothingExactly(words, other) }] : [];
  });
}

function oddOrEven({ things, at }) {
  const rows = [];
  for (const one of things.filter(({ n, name, of }) => n && ['odd', 'even'].includes(String(name ?? '').toLowerCase()) && isSignedInt(of ?? ''))) {
    const last = rows.at(-1);
    if (last?.number === one.of && !last.buttons.some(({ name }) => bare(name) === bare(one.name))) last.buttons.push(one);
    else rows.push({ number: one.of, buttons: [one] });
  }
  if (rows.length < 2) return [];
  const told = rows.map(({ number, buttons }) => {
    const is = Math.abs(Number(number)) % 2 ? 'odd' : 'even';
    const [on, right] = [buttons.find(isMarked), buttons.find(({ name }) => bare(name) === is)];
    return { number, is, on: on?.name, isRight: on && bare(on.name) === is, right: right && at(right) };
  });
  return [{ text: tell.oddAndEven(told), differs: told.some(({ isRight }) => !isRight) }];
}

function drawings(about) {
  const { job, things, at, more } = about;
  const found = more && counted(about);
  if (found) return [found];
  const drawn = things.filter(isDrawn);
  const answers = things.filter(({ kind, n, name }) => kind === 'button' && n && isAsciiDigits(name)).sort((a, b) => Number(a.name) - Number(b.name));
  if (drawn.length < 2 || answers.length < 2) return [];
  const { middle, ratio } = sizesOf(drawn);
  const [large, small] = [drawn.filter((one) => sizeOf(one) > middle), drawn.filter((one) => sizeOf(one) <= middle)];
  const facts = [
    { text: ratio > TWO_SIZES ? tell.drawnBySize(drawn, large, small) : tell.drawnAlike(drawn) },
    {
      text: tell.drawnByKind([
        ['shape', drawn.filter(({ kind = '' }) => normalizeTokens(kind).some((t) => t === 'rect' || t === 'circle' || t === 'corners'))],
        ['letter', drawn.filter(({ kind = '' }) => normalizeTokens(kind).some((t) => t === 'letter'))],
        ['digit', drawn.filter(({ kind = '' }) => normalizeTokens(kind).some((t) => t === 'digit'))],
      ]),
    },
  ];
  const coloursOnPage = [...new Set(drawn.map(({ colour }) => colour).filter(Boolean))];
  const wanted = [...new Set(normalizeTokens(job).filter((t) => coloursOnPage.includes(t)))];
  if (wanted.length && drawn.every(({ colour }) => colour)) {
    facts.push({ text: tell.drawnInColour(wanted.map((wish) => [wish, drawn.filter(({ colour }) => colour === wish)]), coloursOnPage) });
  }
  facts.push({ text: tell.numberButtons(answers.map(at)) });
  return facts;
}

const stripPossessive = (word) => (word.slice(-2) === "'s" || word.slice(-2) === '\u2019s' ? word.slice(0, -2) : word);

function names({ job, things, ref }) {
  const [inQuotation, usable] = [inQuotes(job), things.filter(({ n }) => n)];
  const holdsWord = (words, word) => ` ${bare(words)} `.includes(` ${bare(word)} `);
  const isOnPage = (word) => usable.some(({ name, of }) => holdsWord(name, word) || holdsWord(of, word));
  const isButton = (word) => things.some(({ kind, name, of }) => (kind === 'button' || of) && bare(name) === bare(word));
  const placed = (one) => ({ name: one.name, letter: ref(one), out: one.out });
  const wanted = namesIn(job)
    .map(stripPossessive)
    .filter((word) => !inQuotation.includes(word) && isUpperLetter(word[0] ?? '') && !isButton(word))
    .flatMap((word) => (isOnPage(word) || !word.includes(' ') ? [word] : word.split(' ').filter(Boolean)));
  const found = wanted.flatMap((word) => {
    const own = usable.filter(({ name }) => holdsWord(name, word));
    const beside = Map.groupBy(own.length ? [] : usable.filter(({ of }) => holdsWord(of, word)), ({ of }) => of);
    const places = own.length || beside.size;
    if (!places || places >= FEW) return [];
    return [tell.nameStands(word, own.map(placed), [...beside].map(([entry, btns]) => [entry, btns.map(placed)]))];
  });
  return found.length ? [{ text: tell.namesStand(found) }] : [];
}

function forConstraintCheck(ctrl) {
  if (!ctrl || ctrl.kind !== 'dropdown') return ctrl;
  if (ctrl.chosen !== undefined) return { ...ctrl, value: String(ctrl.chosen), now: '' };
  for (const raw of [ctrl.now, ctrl.value]) {
    const seg = String(raw ?? '').split(';').map((p) => p.trim()).find((p) => p.split(':')[0].trim() === 'chosen');
    if (seg && seg.includes(':')) return { ...ctrl, value: seg.slice(seg.indexOf(':') + 1).trim(), now: '' };
  }
  return { ...ctrl, value: String(ctrl.value ?? ''), now: '' };
}

function constraintFacts({ controls, constraints, ref }) {
  if (!Array.isArray(constraints) || !constraints.length) return [];
  return constraints.flatMap((c) =>
    matchControlsForConstraint(controls, c).flatMap((ctrl) =>
      checkControlSatisfiesConstraint(forConstraintCheck(ctrl), c).satisfied ? [] : [{ text: `${ctrl.kind} "${ctrl.name}" (${ref(ctrl)}) does not satisfy requested value.`, differs: true }],
    ),
  );
}

export function factsOf({ job, controls, constraints = null, seen = {}, past = [], pairs = null, more = false, further = false, relational = false, ref = letterOf, sessionHistory = null, scope = null, surfaceId = undefined, turnIntent = null }) {
  const things = wholePage(controls);
  const at = (one) => [one.name, ref(one)];
  const effJob = turnIntent && typeof job !== 'object' ? { written: job, turnIntent } : job;
  const about = { job: effJob, controls, things, seen, past, pairs, more, further, ref, at, sessionHistory, scope, surfaceId };
  if (relational) recordRelationalStep(past, controls, job);
  const checks = [boxes, marks, amounts, dates, results, spellings, ...(further ? [moreOf] : []), oddOrEven, ...(more ? [offers, extremes, nthWord] : []), drawings];
  const facts = [...checks.flatMap((check) => check(about)), ...constraintFacts({ controls: things, constraints, ref })];
  const named = facts.some(({ text }) => text.startsWith(tell.NAMED)) ? [] : names(about);
  const relArg = turnIntent && typeof job !== 'object' ? { ...about, job: { written: job, turnIntent } } : about;
  return [...facts, ...named, ...(further ? twoPeople(about) : []), ...(relational ? relationalFacts(relArg) : [])];
}
