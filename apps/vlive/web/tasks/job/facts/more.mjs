// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Structural page facts: unopened collapsible sections/tabs, badge-picture ownership, case-variant disambiguation, and two-entry disambiguation.
// Zero-regex, zero-wordlist implementation using OutcomeIR, DOM control fields, and Unicode segmentation.
import { asOutcomeIR } from '../../../models/contracts.mjs';
import { bare, normalizeTokens, quoted, wordTokens } from '../../../lib/text.mjs';
import { tell } from '../../../models/index.mjs';
import { isMarked, namedWordForWord } from '../words.mjs';
import { wordsOf } from './finds.mjs';

const QUOTE_PAIRS = [['"', '"'], ['“', '”'], ['「', '」'], ['«', '»']];
const isAsciiDigits = (s) => Boolean(s) && [...String(s)].every((c) => c >= '0' && c <= '9');
const holds = (words, word) => ` ${bare(words)} `.includes(` ${bare(word)} `);
const beginsWith = (words, name) => `${bare(words)} `.startsWith(`${bare(name)} `);
const jobTextOf = (job) => (typeof job === 'string' ? job : String(job?.written ?? job?.typed ?? job?.asSaid ?? ''));

function extractQuotedNames(text) {
  const [s, out] = [String(text ?? ''), []];
  for (let i = 0; i < s.length; ) {
    const pair = QUOTE_PAIRS.find(([open]) => s.startsWith(open, i));
    const end = pair ? s.indexOf(pair[1], i + pair[0].length) : -1;
    if (!pair || end === -1) { i += 1; continue; }
    if (end > i + pair[0].length) out.push(s.slice(i + pair[0].length, end));
    i = end + pair[1].length;
  }
  return out;
}

function didChange(step) {
  if (!step || step.held) return false;
  if (step.outcome) return asOutcomeIR(step.outcome).changed;
  if (step.driverReceipt?.status) return step.driverReceipt.status === 'ok';
  const first = normalizeTokens(step.result ?? '')[0] ?? '';
  return Boolean(first && first !== 'nothing' && first !== 'refused');
}

function nameIn({ said = '' }) {
  if (normalizeTokens(said)[0] !== 'click') return '';
  const q1 = said.indexOf('"');
  const q2 = q1 !== -1 ? said.indexOf('"', q1 + 1) : -1;
  return q1 !== -1 && q2 > q1 ? said.slice(q1 + 1, q2) : '';
}

function ownerInSaid(said = '') {
  const q1 = said.indexOf('"');
  const q2 = q1 !== -1 ? said.indexOf('"', q1 + 1) : -1;
  const q3 = q2 !== -1 ? said.indexOf('"', q2 + 1) : -1;
  const q4 = q3 !== -1 ? said.indexOf('"', q3 + 1) : -1;
  return q3 !== -1 && q4 > q3 ? said.slice(q3 + 1, q4) : '';
}

const isClicked = (past, name, of) =>
  past.some((step) => didChange(step) && nameIn(step) === name && (!of || ownerInSaid(step.said) === of));

export function similarBoxes({ job, ref, at }, all, on) {
  const words = wordsOf(job) ?? [];
  const boxOf = (word) => all.find(({ name }) => bare(name) === bare(word));
  const here = words.filter(boxOf);
  const others = words.filter((word) => !boxOf(word));
  const off = here.filter((word) => !on.includes(boxOf(word)));
  const told = [];
  const lettered = (word) => [word, ref(boxOf(word))];
  if (here.length && (others.length || off.length)) told.push(tell.wordsAsBoxes(here.map(lettered), others));
  if (off.length) told.push(tell.stillOff(off));
  const over = on.length - words.length;
  if (words.length > 1 && over > 0) {
    const rest = on.filter((box) => !here.some((word) => boxOf(word) === box));
    told.push(tell.tooManyOn(over, rest.map(at)));
  }
  return told.length ? [{ text: told.join(' ') }] : [];
}

export function wayTo(page, { things, ref }) {
  const target = String(page);
  const link = things.find(({ n, kind, name, place, isPageNumber }) => n && name === target && (isPageNumber === true || (kind === 'link' && Boolean(place))));
  return link ? tell.opensPage(ref(link), page) : '';
}

const wasOpen = (past, name) =>
  isClicked(past, name) ||
  past.some(({ outcome }) => outcome?.toggledName === name) ||
  past.some((step) => didChange(step) && String(step.result ?? '').includes(`"${name}"`) && normalizeTokens(step.result ?? '').join('_').includes('is_no_longer_marked'));

export function inTheseLetters({ job, ref, at }, words, like) {
  if (job && typeof job === 'object' && job.turnIntent?.goal_kind === 'search') return '';
  const jobStr = jobTextOf(job);
  const hasRef = Boolean(
    jobStr.includes(quoted(words)) ||
    (job && typeof job === 'object' && (job.turnIntent?.references ?? job.references ?? []).some((r) => (r?.anchorLabel ?? r?.hint) === words)),
  );
  if (!hasRef) return '';
  const isSame = ({ name }) => name === words;
  return tell.inTheseLetters(words, like.filter(isSame).map(ref), like.filter((one) => !isSame(one)).map(at));
}

function notOpened({ job, controls, things, past, at }) {
  const jobStr = jobTextOf(job);
  const refTargets = job && typeof job === 'object'
    ? (job.turnIntent?.references ?? job.references ?? []).map((r) => String(r?.anchorLabel ?? r?.hint ?? '').trim()).filter(Boolean)
    : [];
  const candidates = [...new Set([...refTargets, ...extractQuotedNames(jobStr)])];
  if (!candidates.length) return [];
  const written = controls.flatMap((one) => [...(one.drawn ?? []), ...(one.holds ?? [])]);
  const usable = things.filter(({ n }) => n);
  const isThere = (name) =>
    written.includes(name) ||
    isClicked(past, name) ||
    usable.some((one) => one.name === name || (holds(one.name, name) && (one.kind !== 'link' || bare(one.name) !== bare(name))));
  const wanted = candidates.filter((name) => !isThere(name));
  if (!wanted.length) return [];
  const firstNow = (one) => normalizeTokens(one.now ?? '')[0];
  const closable = usable.filter((one) => one.opens === true || one.value === 'open' || one.value === 'closed' || firstNow(one) === 'open' || firstNow(one) === 'closed');
  const isInRow = (one) => closable.some((other) => other !== one && other.x === one.x && other.w === one.w);
  const sections = closable.filter((one) => isInRow(one) && one.value !== 'open' && firstNow(one) !== 'open' && (one.opens === true || one.value === 'closed' || firstNow(one) === 'closed'));
  const tabs = usable.filter(({ kind, name, place }) => kind === 'link' && isAsciiDigits(name) && !place);
  const others = tabs.some(isMarked) ? tabs.filter((tab) => !isMarked(tab)) : [];
  const shut = [...sections, ...others].filter(({ name }) => !wasOpen(past, name));
  if (shut.some((s) => candidates.includes(s.name))) return [];
  return shut.length ? [{ text: tell.notOpenedYet(wanted, shut.map(at)) }] : [];
}

function pictureOf({ job, things }) {
  const jobStr = jobTextOf(job);
  const pictures = things.filter(({ kind, name, of }) => kind === 'picture' && name && of);
  const negated = Boolean(
    job && typeof job === 'object' &&
    (job.turnIntent?.constraints ?? job.constraints ?? []).some((c) => c?.negated === true),
  );
  if (negated) return null;
  const allDishes = [...new Set(things.filter(({ name: s, of }) => s === '+' && of).map(({ of }) => of))];
  if (namedWordForWord(jobStr, allDishes).length) return null;
  const named = namedWordForWord(
    jobStr,
    pictures.filter(({ name, of }) => !holds(of, name)).map(({ name }) => name),
  );
  if (named.length !== 1) return null;
  const [name] = named;
  const [lowJob, lowName] = [jobStr.toLowerCase(), name.toLowerCase()];
  if (lowJob.includes(`${lowName}-`) || lowJob.includes(`-${lowName}`)) return null;
  return { name, at: [...new Set(pictures.filter((one) => one.name === name).map(({ of }) => of))] };
}

function pictures(about) {
  const { things, ref } = about;
  const picture = pictureOf(about);
  const plusOf = (dish) => things.find(({ n, name, of }) => n && name === '+' && of === dish);
  if (!picture?.at.every(plusOf)) return [];
  const { name, at } = picture;
  const isEverywhere = things.every(({ n, name: sign, of }) => !n || sign !== '+' || at.includes(of));
  const dishes = at.map((dish) => [dish, ref(plusOf(dish))]);
  return [{ text: tell.pictureAt(name, dishes, isEverywhere) }];
}

export function withoutPicture(about, some) {
  const { job, things, past, ref } = about;
  const picture = pictureOf(about);
  const wrong = picture ? some.filter(({ name }) => !picture.at.includes(name)) : [];
  const isNamed = namedWordForWord(jobTextOf(job), some.map(({ name }) => name)).length;
  if (!wrong.length || isNamed) return null;
  const counts = some.filter((one) => !wrong.includes(one)).reduce((sum, { amount }) => sum + amount, 0);
  const minusOf = (dish) => ref(things.find(({ name, of }) => name === '-' && of === dish));
  const again = wrong.filter(({ name }) => isClicked(past, '+', name)).map(({ name }) => [name, minusOf(name)]);
  const text = tell.orderedWithout(picture.name, wrong.map(({ name }) => name), counts, again);
  return { text, counts, isSure: again.length > 0 };
}

function howOften({ job, things, ref }) {
  const target = job && typeof job === 'object' ? String(job.countTarget ?? '').trim() : '';
  if (!target) return [];
  const exact = things.filter(({ name }) => bare(name) === bare(target));
  const partial = things.filter(({ name }) => bare(name) !== bare(target) && holds(name, target));
  if (exact.length < 2 || partial.length > 0) return [];
  const numFields = job.compareField === false ? [] : things.filter(({ n, kind }) => n && kind === 'number field');
  const f = numFields.length === 1 && numFields[0].value ? { kind: numFields[0].kind, letter: ref(numFields[0]), value: numFields[0].value } : null;
  return [{ text: tell.isThereTimes(target, exact.length, f), differs: Boolean(f && Number(f.value) !== exact.length) }];
}

function unaskedModal({ job, things, at }) {
  const isModal = Boolean((job && typeof job === 'object' && job.unaskedDialog === true) || things.some((c) => c?.isUnaskedDialog === true));
  if (!isModal) return [];
  const qCtrl = things.find((c) => c.kind === 'text' && [...String(c.name ?? '')].some((ch) => ch === '?' || ch === '？' || ch === '؟'));
  const btns = things.filter((c) => c.n && c.kind === 'button');
  if (!qCtrl || btns.length !== 2) return [];
  return [{ text: tell.asksUnasked(qCtrl.name, at(btns[0]), at(btns[1])) }];
}

export const moreOf = (about) => [notOpened, pictures, howOften, unaskedModal].flatMap((check) => check(about));

function leadingPersonOfEntry(entryName) {
  const s = String(entryName ?? '').trim();
  const space = s.indexOf(' ');
  return space > 0 ? s.slice(0, space) : s;
}

export function twoPeople({ job, things }) {
  if (job && typeof job === 'object' && job.twoPeopleCheck === false) return [];
  const refs = job && typeof job === 'object' ? (job.turnIntent?.references ?? job.references ?? []) : [];
  const jobStr = jobTextOf(job);
  if (!jobStr) return [];
  const owners = new Set(things.map(({ of }) => of));
  const entries = things.filter(({ n, name }) => n && name && owners.has(name)).map(({ name }) => name);
  if (entries.length < 2) return [];
  const isAsciiLetters = (s) => [...s].every((c) => (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'));
  const people = [...new Set(entries.map(leadingPersonOfEntry).filter((p) => p.length >= 3 || (p.length >= 2 && !isAsciiLetters(p))))];
  const hits = [];
  for (const person of people) {
    const idx = jobStr.indexOf(person);
    if (idx !== -1) hits.push({ person, idx, end: idx + person.length });
  }
  hits.sort((a, b) => a.idx - b.idx);
  for (let i = 0; i + 1 < hits.length; i += 1) {
    const [first, second] = [hits[i], hits[i + 1]];
    if (first.person === second.person) continue;
    if (refs.length >= 2 && refs.some((r) => bare(r?.anchorLabel ?? '') === bare(first.person)) && refs.some((r) => bare(r?.anchorLabel ?? '') === bare(second.person))) continue;
    const gap = jobStr.slice(first.end, second.idx);
    if (gap !== ' ') continue;
    if (entries.some((entry) => holds(entry, first.person) && holds(entry, second.person))) continue;
    if (entries.some((e) => beginsWith(e, first.person)) && entries.some((e) => beginsWith(e, second.person))) {
      return [{ text: tell.twoPeopleHere(first.person, second.person) }];
    }
  }
  return wordTokens(jobStr).length === 0 ? [] : [];
}
