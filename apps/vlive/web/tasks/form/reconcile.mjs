// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Multi-utterance, transcript, listed-name, and doubt reconciliation for the T-shirt order form.
import { detectWritingScripts, holds, oneEditAlike, plain } from '../../lib/text.mjs';
import { hasMore, isRather, onTheList } from './spelling.mjs';

export const QUESTIONS = { Name: null, City: null, Size: ['Small', 'Medium', 'Large'] };
export const TEXTS = Object.keys(QUESTIONS).filter((name) => !QUESTIONS[name]);

function hasUnspacedScript(text) {
  const scripts = detectWritingScripts(text);
  return scripts.has('Han') || scripts.has('Hiragana') || scripts.has('Katakana') || scripts.has('Thai');
}
const alike = (one, other) => {
  const [first, second] = [plain(one ?? ''), plain(other ?? '')];
  return Boolean(first && second) && (holds(first, second) || holds(second, first));
};
const isWord = (one, other) => Boolean(plain(one ?? '')) && plain(one) === plain(other ?? '');
const near = (one, other) => alike(one, other) || (Boolean(plain(one) && plain(other)) && oneEditAlike(plain(one), plain(other)));

// What counts for a field that has this value: a later sentence outdoes an earlier one, and the last size always counts.
function latest(form, name, value) {
  const reply = form.sentences.lastIndexOf(null);
  const values = form.sentences.slice(reply + 1).flatMap((one) => one[name] ?? []);
  const before = form.sentences.slice(0, reply + 1).filter((one) => one?.[name]);
  if (!values.length && before.at(-1)?.isClick && before.some((one) => alike(one[name], value))) return before.at(-1)[name];
  const isEarlier = values.slice(0, -1).some((one) => alike(one, value)) && !alike(values.at(-1), value);
  return values.length && (QUESTIONS[name] || isEarlier) ? values.at(-1) : value;
}

// Several sentences written down together can lose a value, or keep one that a later sentence has changed.
function gathered(form, written, alone) {
  const isElsewhere = (name, value) => form.order.some((other) => other !== name && alike(written[other], value));
  const own = (one) =>
    Object.fromEntries(form.order.filter((name) => plain(one[name] ?? '') && !isElsewhere(name, one[name])).map((name) => [name, one[name]]));
  form.sentences = alone.map((one) => one && { ...own(one), ...(one.isClick && { isClick: true }) });
  form.unsorted = alone.flatMap((one) => (one?.unclear ?? '').split(', ').filter(plain).map((word) => form.spelled(word)));
  const held = own(form.said);
  const heard = (name) => (plain(written[name] ?? '') ? written[name] : QUESTIONS[name] && held[name]);
  const latestPairs = form.order.filter(heard).map((name) => [name, latest(form, name, heard(name))]);
  return { ...written, ...held, ...Object.fromEntries(latestPairs), ...(form.step && { Size: form.step }) };
}

// “No, Chelsea is the city”, while the form has Chelsea as the name: then the other word is the name.
function exchanged(form, said) {
  const [there, here] =
    [TEXTS, TEXTS.toReversed()].find(([to, from]) => {
      const isFree = !plain(said[from] ?? '') && !(from in form.before);
      return isFree && isWord(said[to], form.values[from]) && !alike(said[to], form.before[to] ?? form.values[to]);
    }) ?? [];
  return there && { [here]: form.before[there] ?? form.values[there] };
}

// The page asked which of two words is the name. Once one of them has its field, the other one belongs into the other.
function leftOver(form, said) {
  const [there, here] =
    [TEXTS, TEXTS.toReversed()].find(([to, from]) => !plain(said[from] ?? '') && form.either.some((word) => alike(word, said[to]))) ?? [];
  return there && { [here]: form.spelled(form.either.find((word) => !alike(word, said[there]))) };
}

function spelledAll(form, said) {
  return { ...said, ...Object.fromEntries(TEXTS.map((name) => [name, form.spelled(said[name])])) };
}

function fromTheList(form, name, first, second, before) {
  const [one, other] = [first, second].map((heard) => onTheList(form.names, heard[name]));
  if (one === other) return one;
  const found = one ?? other;
  const without = one ? second : first;
  const elsewhere = TEXTS.filter((field) => field !== name).map((field) => without[field]);
  const isOpen = (one && other) || plain(without.unclear ?? '') || alike(first[name], second[name]);
  return isOpen || [...before, ...elsewhere].some((value) => alike(value, found)) ? null : found;
}

function sharesAnyScript(a, b) {
  for (const s of a) if (b.has(s)) return true;
  return false;
}

function recordScripts(rec) {
  const out = new Set();
  for (const field of TEXTS) for (const s of detectWritingScripts(rec?.[field] ?? '')) out.add(s);
  return out;
}

function isCrossScriptPair(first, second, one, other) {
  const [sOne, sOther] = [detectWritingScripts(one), detectWritingScripts(other)];
  if (sOne.size > 0 && sOther.size > 0) return !sharesAnyScript(sOne, sOther);
  const [rFirst, rSecond] = [recordScripts(first), recordScripts(second)];
  return rFirst.size > 0 && rSecond.size > 0 && !sharesAnyScript(rFirst, rSecond);
}

function doubt(name, first, second, held, said) {
  const [one, other] = [first[name] ?? '', second[name] ?? ''];
  if (alike(one, other) || isCrossScriptPair(first, second, one, other)) return null;
  if (plain(one) && plain(other)) return `Is the ${name.toLowerCase()} ${one} or ${other}?`;
  const [value, without] = plain(one) ? [one, second] : [other, first];
  const isKnown = [without.unclear, held[name], without === first && said[name]].some((known) => known && alike(known, value));
  if (!plain(value) || isKnown) return null;
  const isElsewhere = TEXTS.includes(name) && TEXTS.some((field) => field !== name && alike(without[field], value));
  return isElsewhere ? `Is ${value} the name or the city?` : `Is the ${name.toLowerCase()} ${value}?`;
}

function isCleared(form, name) {
  if (form.values[name] || !form.settled.has(name)) return false;
  const last = form.sentences.findLast((one) => one?.[name])?.[name];
  return !last || alike(last, form.before[name]) || (form.clearsLast && !form.sentences.at(-1)?.[name]);
}

function isMisplaced(form, name, said) {
  const value = form.values[name];
  return !near(value, said[name] ?? '') && TEXTS.some((other) => near(value, said[other] ?? ''));
}

function isListed(form, name, said) {
  return onTheList(form.names, said[name]) && !onTheList(form.names, form.values[name]);
}

function isTyped(form, name, said) {
  const value = form.values[name];
  const isSettled = form.settled.has(name) || form.confirmed[name] === value;
  const isRight = !isMisplaced(form, name, said) && !isListed(form, name, said);
  return Boolean(value) && TEXTS.includes(name) && isSettled && latest(form, name, value) === value && isRight;
}

function isHeard(form, value) {
  const has = hasUnspacedScript(value) ? (text, part) => text.includes(part) : holds;
  return form.transcripts.some((sentence) => has(plain(sentence), plain(value)));
}

function mayAdd(form, name, value, said) {
  const before = plain(form.replaced[name] ?? form.before[name] ?? form.values[name]);
  if (before === plain(value)) return true;
  const rest = plain(` ${plain(value)} `.replace(` ${plain(said[name])} `, ' '));
  const others = form.order
    .filter((other) => other !== name)
    .flatMap((other) => [said, ...form.sentences].map((one) => plain(one?.[other] ?? '')));
  if (others.some((other) => other && holds(rest, other))) return false;
  return (before && holds(plain(value), before)) || !isHeard(form, said[name]) || form.transcripts.some((sentence) => hasMore(value, said[name], sentence));
}

function isConfirmed(form, name, said) {
  const [value, written] = [form.values[name], said[name]];
  const typed = isTyped(form, name, said);
  if (typed && onTheList(form.names, value) && !onTheList(form.names, written)) return true;
  if (holds(plain(value), plain(written))) return mayAdd(form, name, value, said);
  if (form.asked.includes(name) && !isHeard(form, value)) return false;
  return typed ? !isRather(written, value, form.transcripts, true) : isRather(value, written, form.transcripts);
}

export function isNewValue(form, name, value) {
  return TEXTS.includes(name) && name in form.before && !alike(form.before[name], form.values[name]) && isSame(form.values[name], value);
}

export function isSame(one, other = '') {
  return Boolean(plain(other)) && (alike(one, other) || oneEditAlike(one, other));
}

export function isFixedValue(form, name, value) {
  const fixed = form.fixed[name];
  if (!fixed || !value || form.values[name] !== fixed) return false;
  return isWord(value, fixed) || !holds(plain(value), plain(fixed)) || !mayAdd(form, name, value, { ...form.said, [name]: fixed });
}

export function counted(form, opinions) {
  let last = '';
  form.step = '';
  return opinions.map((one) => {
    const { first, held, sizes } = one;
    const at = sizes ? QUESTIONS.Size.findIndex((size) => plain(size) === plain(last || (held?.Size ?? ''))) : -1;
    const stepSize = at < 0 ? null : QUESTIONS.Size[at + sizes] ?? QUESTIONS.Size[at];
    const size = stepSize ?? first?.Size ?? one.size ?? '';
    if (plain(size)) [last, form.step] = [size, stepSize ?? ''];
    return stepSize && first ? { ...one, first: { ...first, Size: stepSize } } : one;
  });
}

export function sorted(form, written, alone = []) {
  const all = gathered(form, written, alone);
  const words = (written.unclear ?? '').split(', ').filter(plain);
  const isSize = (word) => QUESTIONS.Size.some((size) => plain(size) === plain(word));
  const size = plain(all.Size ?? '') ? null : words.find(isSize);
  const said = { ...all, ...(size && { Size: size }), ...exchanged(form, all), ...leftOver(form, all) };
  const [one, other] = words.filter((word) => !isSize(word));
  const open = TEXTS.filter((name) => !plain(said[name] ?? ''));
  const isKnown = !other && TEXTS.some((name) => alike(one, said[name]));
  if (!one || !open.length || isKnown || open.some((name) => name in form.before)) return said;
  const empty = open.length > 1 ? open.filter((name) => !(form.before[name] ?? form.values[name])) : open;
  if (!other && empty.length === 1) return { ...said, [empty[0]]: form.spelled(one) };
  form.either = other ? [one, other] : [];
  return { ...said, question: other ? `Which one is the name, ${one} or ${other}?` : `Is ${one} the name or the city?` };
}

export function listed(form, written, opinions) {
  if (!written || !form.names.length) return { said: written, opinions };
  const said = { ...written };
  const instead = {};
  const named = [];
  const settled = opinions.map(({ first, second, held, ...more }) => {
    const both = [first, second].map((heard) => heard && spelledAll(form, heard));
    const before = [...TEXTS.map((name) => held?.[name]), ...named];
    for (const name of TEXTS) {
      const found = first && second && fromTheList(form, name, ...both, before);
      const isRepeated = [instead[name], said[name]].some((known) => near(written[name] ?? '', known ?? ''));
      const isAnswer = plain(more.reply?.[name] ?? '') && onTheList(form.names, more.again?.[name]) !== said[name];
      const isReplied = more.answers && plain(written[name] ?? '') && (isAnswer || !isRepeated);
      if (found) {
        for (const heard of both) heard[name] = found;
        said[name] = found;
        instead[name] = first[name];
      } else {
        const isAnother = [first, second].some((heard) => plain(heard?.[name] ?? '') && !alike(heard[name], said[name]));
        if (isReplied || plain(first?.[name] ?? '')) said[name] = written[name];
        if (isAnother) delete instead[name];
      }
    }
    named.push(...TEXTS.map((name) => both[0]?.[name]));
    return { ...more, held, first: both[0], second: both[1] };
  });
  return { said: spelledAll(form, said), opinions: settled };
}

export function weighed(form, said, opinions) {
  const doubts = new Map();
  const emptied = new Set();
  const known = {};
  const sentences = opinions.filter(({ first }) => !first?.isClick);
  form.clears = sentences.some(({ clears }) => clears !== false);
  form.clearsLast = sentences.at(-1)?.clears !== false;
  for (const { first, second, held = {}, answers, empties = [] } of opinions) {
    for (const [name, question] of doubts) if (question === answers) doubts.delete(name);
    for (const name of emptied) if (answers?.includes(name.toLowerCase())) emptied.delete(name);
    for (const name of form.order) {
      const value = (first ?? said)[name];
      const shown = [known[name], held[name], ...(answers ? form.either : [])];
      if (empties.includes(name) && (!plain(value ?? '') || shown.some((one) => isWord(value, one)))) {
        emptied.add(name);
        doubts.delete(name);
        continue;
      }
      if (!first) continue;
      const d = second && doubt(name, first, second, held, said);
      if (d) doubts.set(name, d);
      if (!plain(value ?? '')) continue;
      if (!d) doubts.delete(name);
      emptied.delete(name);
      known[name] = value;
    }
  }
  const wishes = opinions.filter(({ first }) => first?.send === 'yes');
  const send = wishes.length && wishes.every(({ second }) => second?.send === 'no') ? 'no' : said.send;
  const names = [...doubts.keys()];
  const open = Object.fromEntries([...names, ...emptied].map((name) => [name, '-']));
  const asks = names.length && { doubts: names, question: said.question ?? doubts.get(names[0]) };
  return { ...said, send, ...open, ...asks, ...(emptied.size && { emptied: [...emptied] }) };
}

export function lacks(form, said) {
  return form.order.flatMap((name) => {
    if (said.emptied?.includes(name) && !form.clicked?.[name]) return form.values[name] ? [[name, '']] : [];
    if (isCleared(form, name)) return [];
    const wanted = plain(form.clicked?.[name] ?? said[name] ?? '');
    const value = QUESTIONS[name] ? QUESTIONS[name].find((option) => plain(option) === wanted) : said[name];
    const isDoubted = form.transcripts && doubts(form, said).includes(name);
    const isShown = () => (isDoubted ? isConfirmed(form, name, said) : isTyped(form, name, said) || holds(plain(form.values[name]), wanted));
    if (!wanted || !value || isShown()) return [];
    return form.order.some((other) => !plain(said[other] ?? '') && isWord(value, form.values[other])) ? [] : [[name, value]];
  });
}

export function doubts(form, said) {
  const isOther = (name) => plain(said[name] ?? '') && !isWord(said[name], form.values[name]);
  return TEXTS.filter((name) => form.values[name] && isOther(name) && !isMisplaced(form, name, said) && !isListed(form, name, said));
}

export function unsure(form, said) {
  if (!form.transcripts?.some(Boolean)) return undefined;
  const isKnown = (value) => onTheList(form.names, value) || isHeard(form, value);
  const isOpen = (name) => !form.asked.includes(name) && !near(form.values[name], said[name]);
  return doubts(form, said).find((name) => isOpen(name) && !isKnown(form.values[name]) && !isKnown(said[name]));
}

export function transcribed(form, transcripts, said) {
  form.transcripts = transcripts.slice(transcripts.lastIndexOf(null) + 1);
  const right = doubts(form, said).filter((name) => isConfirmed(form, name, said));
  Object.assign(form.confirmed, Object.fromEntries(right.map((name) => [name, form.values[name]])));
}

export function fillSure(form, said, putAndSettle) {
  const heard = (name) => (form.values[name] ? form.transcripts.slice(-1) : form.transcripts);
  const isHeardIn = ([name, value]) => value && heard(name).some((sentence) => holds(plain(sentence), plain(value)));
  const isUnclear = ([, value]) => holds(plain(said.unclear ?? ''), plain(value));
  const sure = form.transcripts ? lacks(form, said).filter((pair) => isHeardIn(pair) && !isUnclear(pair)) : [];
  if (!sure.length) return [];
  form.replaced = { ...Object.fromEntries(sure.map(([name]) => [name, form.before[name] ?? form.values[name]])), ...form.replaced };
  putAndSettle(sure);
  for (const held of [form.confirmed, form.fixed]) Object.assign(held, Object.fromEntries(sure));
  return sure;
}

export function unheard(form, said) {
  if (plain(said.unclear ?? '')) return [];
  const isEmptied = (name) => !form.values[name] && form.clears && form.sentences.some((one) => !one?.isClick);
  const isUnsorted = (name) => TEXTS.includes(name) && form.unsorted.some((word) => isSame(word, form.values[name]));
  const isSaid = (name) => isUnsorted(name) || form.sentences.some((one) => alike(one?.[name], form.values[name]));
  const isHeardField = (name) => plain(said[name] ?? '') || said.doubts?.includes(name) || isSaid(name) || isEmptied(name);
  return Object.entries(form.before).filter(([name]) => !isHeardField(name));
}

export function differs(form, said) {
  const isMadeUp = (name) => name in form.before && form.sentences.length && !form.sentences.some((one) => !one || alike(one[name], form.values[name]));
  const isOpen = (name) =>
    name !== form.answered && form.values[name] && !QUESTIONS[name] && !isMadeUp(name) && latest(form, name, form.values[name]) === form.values[name];
  const open = lacks(form, said).flatMap(([name, value]) => (value && isOpen(name) ? [name] : []));
  const gives = (one, name) => plain(said[name] ?? '') && alike(one?.[name], said[name]);
  const isBoth = open.length === 1 && form.sentences.some((one) => TEXTS.every((name) => gives(one, name)));
  return isBoth ? [...open, ...TEXTS.filter((name) => !open.includes(name) && form.before[name] && isNewValue(form, name, said[name]))] : open;
}

export function isMoved(form, name, field, value) {
  return field !== name && isWord(value, form.values[name]);
}

export function changed(form, name, said, { field, value: heard }) {
  const value = TEXTS.includes(field) ? form.spelled(heard) : heard;
  const isMisheard = field === name && onTheList(form.names, said[name]) && !onTheList(form.names, value) && !alike(said[name], value);
  const isSure = TEXTS.includes(field) && !said.doubts?.includes(field);
  const isOther = field && (isMoved(form, name, field, value) || (field !== name && isNewValue(form, field, value)));
  const kept = isOther ? {} : { [name]: form.values[name] };
  return { ...said, ...kept, ...(isSure && { [field]: isMisheard ? said[name] : value }) };
}
