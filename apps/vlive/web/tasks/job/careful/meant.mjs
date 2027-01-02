// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// The switch `careful` (zero regular expressions, zero natural-language word lists):
// target-name disambiguation, ExecutionGraph/OutcomeIR repeat detection, and dropdown option verification.
import { createScopedControlKey } from '../../../lib/records.mjs';
import { bare, detectWritingScripts, editDistance, hasUnicodeDigit, holds, isWordGrapheme, normalizeTokens, oneEditAlike, plain, quoted, wordTokens } from '../../../lib/text.mjs';
import { asOutcomeIR, asValueConstraint, checkControlSatisfiesConstraint, matchControlsForConstraint } from '../../../models/contracts.mjs';
import { reply } from '../../../models/index.mjs';
import { isAboutPlace } from '../map/order.mjs';
import { earlyTellRedirect } from '../navigate.mjs';
import { placeOf } from '../replies.mjs';
import { called, told } from '../steps.mjs';
const [findIntentConstraintViolation, isStateUndoActive] = [() => null, () => false];
const findDoneConstraintViolation = (controls, job, parseDd, isPh) => {
  const cs = Array.isArray(job?.constraints) && job.constraints.length ? job.constraints : null;
  if (!cs) return null;
  for (const raw of cs) {
    const c = asValueConstraint(raw);
    for (const one of matchControlsForConstraint(controls, c)) {
      const st = one.kind === 'dropdown' ? parseDd(one) : null;
      if (!checkControlSatisfiesConstraint(st ? { ...one, value: st.chosen, now: '' } : one, c).satisfied) {
        const alt = c.negated && st ? st.options?.find((o) => o !== st.chosen && !isPh(o)) : '';
        return { mismatch: true, control: one, expected: c.negated ? (alt || `not ${c.textValue || c.targetLabel}`) : String(c.textValue || c.numberValue || ''), actual: st ? st.chosen : String(one.value || one.now || 'off') };
      }
    }
  }
  return { mismatch: false, handled: true };
};
import { contentOf, parseTurnIntent } from '../words.mjs';
import { parseDropdownState, TAKES_BACK, wantsTwice } from './index.mjs';

const WORD_SEG = new Intl.Segmenter('und', { granularity: 'word' });
const CLAUSE_PUNCTS = new Set([',', ';', '.', '!', '?', '，', '；', '。', '！', '？', '、']);
const SEARCH_GLYPHS = new Set(['🔍', '🔎', '⌕']);
const WORKED_GLYPHS = ['✓', '✔', '☑'];
const LEAD_ON_SIGNS = ['+', '−', '-', '<', '>', '»', '«', '›', '‹', '→', '←'];
const WIRE_CLICK_KINDS = new Set(['button', 'link', 'item', 'checkbox']);
const MOST_NEW = 4;

const isExecGraph = (g) => Boolean(g && typeof g.decisions === 'function' && typeof g.deriveOperationEvidence === 'function');
const pickExecGraph = (...holders) => holders.map((h) => (isExecGraph(h) ? h : isExecGraph(h?.executionGraph) ? h.executionGraph : null)).find(Boolean) ?? null;
const isAsciiDigits = (s) => Boolean(s) && [...String(s)].every((c) => c >= '0' && c <= '9');
const isSpace = (c) => c === ' ' || c === '\t' || c === '\n' || c === '\r';
const lower = (text) => String(text ?? '').toLowerCase();
const wordsOf = (text) => wordTokens(lower(text));
const ownerOf = (one) => one?.of || one?.cell?.row || one?.inCard?.title || '';
const refOf = ({ tag, n }) => tag ?? n;
const hasUnspacedCjkScript = (text) => { const s = detectWritingScripts(text); return s.has('Han') || s.has('Hiragana') || s.has('Katakana'); };
const isContentWord = (w) => Boolean(w) && !isAsciiDigits(w) && (w.length >= 3 || !detectWritingScripts(w).has('Latin'));

function nameOf(text) {
  const s = String(text ?? '');
  let cut = s.length;
  for (const ch of [';', '(', '\n']) { const idx = s.indexOf(ch); if (idx !== -1 && idx < cut) cut = idx; }
  for (let i = 0; i + 1 < cut; i += 1) {
    if ((s[i] === ':' && isSpace(s[i + 1])) || (isSpace(s[i]) && ['·', '|', '–', '—'].includes(s[i + 1]) && isSpace(s[i + 2] ?? ''))) { cut = i; break; }
  }
  return s.slice(0, cut).trim();
}

const withoutMarks = (word) => plain(String(word ?? '').toUpperCase().toLowerCase()).replaceAll(' ', '');

const isAlike = (a, b) => withoutMarks(a) === withoutMarks(b);
const refMatchesName = (job, name) => {
  const refs = Array.isArray(job?.turnIntent?.references) ? job.turnIntent.references : (Array.isArray(job?.references) ? job.references : []);
  const target = withoutMarks(name);
  return Boolean(target) && refs.some((r) => withoutMarks(r?.anchorLabel ?? r?.hint ?? '') === target);
};

function shared(text, name) {
  if (typeof text === 'object' && refMatchesName(text, name)) return Math.max(1, wordsOf(name).length);
  const s = jobTextOf(text);
  if (hasUnspacedCjkScript(name)) { const signs = [...name].filter(isWordGrapheme); return signs.slice(1).filter((sign, index) => s.includes(signs[index] + sign)).length; }
  const [said, textHasCjk] = [wordsOf(s), hasUnspacedCjkScript(s)];
  return wordsOf(name).filter((w) => isContentWord(w) && (said.some((o) => isAlike(w, o)) || (textHasCjk && lower(s).includes(w)))).length;
}

export function speaksOf(text, name) {
  if (typeof text === 'object' && refMatchesName(text, name)) return true;
  const s = jobTextOf(text);
  if (hasUnspacedCjkScript(name)) {
    const signs = [...name].filter(isWordGrapheme);
    if (signs.length < 2) return s.includes(name);
    const pairs = signs.slice(1).map((sign, index) => signs[index] + sign);
    return pairs.filter((pair) => s.includes(pair)).length >= pairs.length / 2;
  }
  const [words, said, textHasCjk] = [wordsOf(name).filter(isContentWord), wordsOf(s), hasUnspacedCjkScript(s)];
  const found = words.filter((w) => said.some((o) => isAlike(w, o)) || (textHasCjk && lower(s).includes(w)));
  return !words.length || found.length >= Math.min(2, words.length / 2);
}

export function almostIn(job, name) {
  if (typeof job === 'object' && refMatchesName(job, name)) return '';
  const jobStr = jobTextOf(job);
  if (hasUnspacedCjkScript(name)) {
    const [signs, said] = [[...name], [...jobStr]];
    if (signs.length < 4 || jobStr.includes(name)) return '';
    for (let from = 0; from + signs.length <= said.length; from += 1) {
      const there = said.slice(from, from + signs.length);
      const other = signs.flatMap((sign, index) => (sign === there[index] ? [] : [index]));
      if (other.length > 0 && other.at(-1) - other[0] === other.length - 1 && other.length <= (signs.length - 1) / 2 && other.every((i) => hasUnspacedCjkScript(there[i]))) return there.join('');
    }
    return '';
  }
  const [words, said] = [wordsOf(name), wordsOf(jobStr)];
  if (words.length < 2 || words.length > 7) return '';
  const windows = Array.from({ length: Math.max(0, said.length - words.length + 1) }, (_, from) => said.slice(from, from + words.length));
  const differing = (there) => there.flatMap((word, index) => (isAlike(word, words[index]) ? [] : [index]));
  if (windows.some((there) => !differing(there).length)) return '';
  const found = windows.find((there) => {
    const other = differing(there);
    const rep = other.length === 1 ? there[other[0]] : '';
    return Boolean(rep) && !isAsciiDigits(rep) && (rep.length >= 4 || !detectWritingScripts(rep).has('Latin')) && words.some((w, idx) => !other.includes(idx) && isContentWord(w));
  });
  return found?.join(' ') ?? '';
}

function isOtherName(name, almost) {
  if (hasUnspacedCjkScript(name)) return true;
  const [words, said] = [wordsOf(name), wordsOf(almost)];
  const at = words.findIndex((word, index) => !isAlike(word, said[index]));
  return at >= 0 && at < words.length - 1;
}

function splitJobClauses(job) {
  const parts = [];
  let cur = '';
  for (const ch of String(job ?? '')) if (CLAUSE_PUNCTS.has(ch)) { if (cur.trim()) parts.push(cur.trim()); cur = ''; } else cur += ch;
  if (cur.trim()) parts.push(cur.trim());
  return parts;
}

const jobTextOf = (job) => (typeof job === 'string' ? job : String(job?.written || job?.typed || job?.asSaid || ''));
const jobIntentOf = (job) => (job && typeof job === 'object' ? parseTurnIntent(job.turnIntent ?? job.intentIr?.turnIntent ?? job) : null);

export function notMeant(step, controls, job) {
  const target = controls.find(({ n }) => n && n === step.on);
  const [jobText, ti] = [jobTextOf(job), jobIntentOf(job)];
  if (!target || (!jobText && !ti && !job?.constraints?.length) || (step.do !== 'click' && step.do !== 'type')) return undefined;
  const owner = nameOf(ownerOf(target));
  const others = owner ? controls.filter((one) => one.n && one.n !== target.n && one.kind === target.kind && one.name === target.name && ownerOf(one) && nameOf(ownerOf(one)) !== owner) : [];
  const name = others.length ? owner : owner ? '' : nameOf(target.name);
  const own = others.length ? reply.isForAnother(target.name, target.kind, name) : reply.isAnother(name || owner || target.kind);
  const formatNotMeant = (why, fits) => ({ isAway: !fits.length, why: reply.notMeant(own, why, fits.slice(0, 3).map((one) => [nameOf(ownerOf(one)) || one.name, refOf(one)])) });
  const violation = job && typeof job === 'object' ? findIntentConstraintViolation(step, target, job) : null;
  if (violation) return formatNotMeant(reply.jobSays(violation.expected), others.filter((one) => !findIntentConstraintViolation(step, one, job)));
  if (!name || !jobText) return undefined;
  const almost = splitJobClauses(jobText).filter((part) => !isAboutPlace(part)).map((part) => almostIn(part, name)).find(Boolean) ?? '';
  if (almost) {
    const fits = (others.length ? others : controls.filter(({ n }) => n)).filter((one) => lower(nameOf(others.length ? ownerOf(one) : one.name)) === almost);
    if (fits.length || (owner && isOtherName(name, almost))) return formatNotMeant(reply.jobSays(almost), fits);
  }
  const isBest = (text) => shared(text, name) > 0 && !others.some((one) => shared(text, nameOf(ownerOf(one))) > shared(text, name));
  if (!others.length || [jobText, step.why ?? ''].some((text) => speaksOf(text, name) || isBest(text))) return undefined;
  const named = (text) => others.filter((one) => speaksOf(text, nameOf(ownerOf(one))));
  return formatNotMeant(reply.NOBODY_NAMES, named(jobText).length ? named(jobText) : named(step.why ?? ''));
}

function readQuoteAt(src, pos) {
  for (const [open, close] of [['"', '"'], ['“', '”']]) {
    const end = src.startsWith(open, pos) ? src.indexOf(close, pos + open.length) : -1;
    if (end > pos + open.length) return { value: src.slice(pos + open.length, end), nextPos: end + close.length };
  }
  return null;
}

function extractSaidClickPairs(why) {
  const [src, spans, pairs] = [String(why ?? ''), [], []];
  for (const p of WORD_SEG.segment(src)) if (p.isWordLike && p.segment !== '_') spans.push({ low: p.segment.toLowerCase(), start: p.index, end: p.index + p.segment.length });
  for (let i = 0; i < spans.length; i += 1) {
    if (spans[i].low !== 'click') continue;
    let p = i;
    while (spans[p + 1] && !WIRE_CLICK_KINDS.has(spans[p + 1].low) && src.slice(spans[p].end, spans[p + 1].start) === ' ' && spans[p + 1].low.length <= 3) p += 1;
    if (WIRE_CLICK_KINDS.has(spans[p + 1]?.low) && src.slice(spans[p].end, spans[p + 1].start) === ' ') p += 1;
    const firstQ = src[spans[p].end] === ' ' ? readQuoteAt(src, spans[p].end + 1) : null;
    if (!firstQ || src[firstQ.nextPos] !== ' ') continue;
    let pos = firstQ.nextPos + 1;
    for (const pk of WIRE_CLICK_KINDS) if (src.slice(pos, pos + pk.length + 1).toLowerCase() === `${pk} `) { pos += pk.length + 1; break; }
    const secondQ = src.slice(pos, pos + 4).toLowerCase() === 'for ' ? readQuoteAt(src, pos + 4) : null;
    if (secondQ) pairs.push([firstQ.value, secondQ.value]);
  }
  return pairs;
}

const isSame = (one, other) => lower(nameOf(one)) === lower(nameOf(other));

export function notSaid(step, controls) {
  const [target, named] = [controls.find(({ n }) => n && n === step.on), extractSaidClickPairs(step?.why ?? '')];
  const owner = ownerOf(target);
  if (step.do !== 'click' || !target?.name || !owner || named.length !== 1) return '';
  const [name, of] = named[0];
  if (isSame(name, target.name) && isSame(of, owner)) return '';
  const fits = controls.filter((one) => one.n && isSame(one.name, name) && isSame(ownerOf(one), of));
  return fits.length === 1 ? reply.saidAnother(name, of, refOf(fits[0]), refOf(target), target.name, nameOf(owner)) : (!fits.length && isSame(of, owner) ? reply.saidOldName(name, of, target.name) : '');
}

function findSoPositions(src) {
  const out = [];
  for (let at = src.indexOf(':'); at >= 2; at = src.indexOf(':', at + 1)) {
    if (src.slice(at - 2, at) === 'So' && (at === 2 || !isWordGrapheme(src[at - 3])) && src[at + 1] === ' ') out.push(at - 2);
  }
  return out;
}

const hasClickPrefix = (s = '', pos = 0) => s.slice(pos, pos + 6) === 'click ';

function stripSoSuffix(text) {
  const s = String(text ?? '').split('{')[0];
  const pos = findSoPositions(s)[0];
  if (pos === undefined) return s;
  if (pos === 0) return '';
  return s.slice(pos - 2, pos) === '. ' ? s.slice(0, pos - 2) : s[pos - 1] === ' ' ? s.slice(0, pos - 1) : s.slice(0, pos);
}

const reasonOf = (why) => bare(stripSoSuffix(why));

export function isCopy(answer, past, step = '') {
  const [line, did] = [String(answer ?? '').split('{')[0], past.filter(({ held, why }) => !held && why)];
  return did.some(({ said, why }) => {
    const soSaid = ['So:', said].join(' ');
    return line.includes(soSaid) || (placeOf(said) === placeOf(step) && reasonOf(why).length > 20 && reasonOf(line) === reasonOf(why));
  });
}

function isSingleKindForClick(said = '') {
  const q1 = hasClickPrefix(said) ? said.indexOf(' "') : -1;
  const q2 = q1 > 6 && !said.slice(6, q1).includes(' ') ? said.indexOf('"', q1 + 2) : -1;
  return q2 !== -1 && said.startsWith(' for "', q2 + 1);
}

function extractCopiedClick(why = '') {
  const src = String(why);
  let start = hasClickPrefix(src) ? 0 : -1;
  for (const idx of findSoPositions(src)) if (start === -1 && hasClickPrefix(src, idx + 4)) start = idx + 4;
  if (start === -1) return '';
  const tail = src.slice(start), paren = tail.indexOf('('), raw = (paren === -1 ? tail : tail.slice(0, paren)).trimEnd();
  const forIdx = isSingleKindForClick(raw) ? raw.indexOf('" for "') : -1;
  return forIdx !== -1 && raw.indexOf('"', forIdx + 7) !== -1 ? raw : '';
}

export function isCopied(step, said, past) {
  const before = extractCopiedClick(step?.why ?? '');
  if (!before || !isSingleKindForClick(said) || placeOf(said) === placeOf(before)) return '';
  return past.some(({ said: other, held }) => !held && other === before) ? reply.isCopied(before, said) : '';
}

const isSearchControl = (c) => Boolean(c && (c.type === 'search' || c.role === 'searchbox' || c.kind === 'search field' || c.enter === 'shows'));

export function isStillHere(step, controls, link) {
  const target = controls.find(({ n }) => n && n === step.on);
  if (!link || (step.do !== 'click' && step.do !== 'type') || !target || target.n === link.n || (target.name && target.name === link.name)) return '';
  return isSearchControl(target) ? '' : reply.goThereFirst(refOf(link), called(link));
}

function isSearchSubmitButton(one) {
  const kind = String(one?.kind ?? '');
  if (!kind.includes('button') && !kind.includes('item')) return false;
  const raw = String(one.name || one.of || '').trim();
  return one.formRole === 'search' || SEARCH_GLYPHS.has(raw);
}

export function asEnter(step, controls) {
  const target = step?.do === 'click' && controls.find(({ n }) => n && n === step.on);
  const isTextOrSearch = target?.kind === 'text field' || target?.kind === 'search field';
  const enterSearches = target?.enter ? target.enter === 'shows' : isSearchControl(target);
  const focused = target?.isFocused === true || String(target?.now ?? '').split(';')[0].trim() === 'has the cursor';
  if (!isTextOrSearch || !enterSearches || !focused || !contentOf(target)) return step;
  const tokens = normalizeTokens(step.why ?? '');
  return !controls.some((one) => one.n && one !== target && isSearchSubmitButton(one)) && tokens.includes('enter')
    ? { do: 'key', key: 'Enter', why: step.why }
    : step;
}

function parseClickedSaid(said = '') {
  const q1 = hasClickPrefix(said) ? said.indexOf(' "') : -1, q2 = q1 > 5 ? said.indexOf('"', q1 + 2) : -1;
  if (q1 <= 5 || q2 === -1) return null;
  const q3 = said.startsWith(' for "', q2 + 1) ? said.indexOf('"', q2 + 7) : -1;
  return [said, said.slice(q1 + 2, q2), q3 !== -1 ? said.slice(q2 + 7, q3) : undefined];
}

function inSight(result) {
  const out = [];
  for (const seg of String(result ?? '').split(';')) {
    let slice = '';
    for (let col = seg.indexOf(':'); col > 0; col = seg.indexOf(':', col + 1)) {
      if (normalizeTokens(seg.slice(0, col)).slice(-3).join('_') === 'in_sight_now') { slice = seg.slice(col + 1); break; }
    }
    if (!slice) continue;
    for (let i = slice.indexOf('"'); i !== -1; ) {
      const end = slice.indexOf('"', i + 1);
      if (end === -1) break;
      out.push(slice.slice(i + 1, end));
      i = slice.indexOf('"', end + 1);
    }
  }
  return out;
}

const isRenamed = (result, name) => {
  const needle = ['it_is_called', quoted(name), 'now'].join(' ').replaceAll('_', ' ');
  return String(result ?? '').includes(needle);
};
const cameIn = (result, name) => inSight(result).includes(name) || isRenamed(result, name);

export function cameInstead(step, controls, past, job = '') {
  const target = controls.find(({ n }) => n && n === step.on);
  const [, ti] = [jobTextOf(job), jobIntentOf(job)];
  if (step.do !== 'click' || !target?.name || ti?.authorized_delete || wantsTwice(job)) return undefined;
  const owner = nameOf(ownerOf(target));
  const last = past.findLast(({ said, result, held, from }) => {
    const [, name, of] = parseClickedSaid(said) ?? [];
    if (held || !name || name === target.name || !cameIn(result, target.name)) return false;
    return of && owner ? nameOf(of) === owner : Boolean(from && Math.abs(from[1] - target.y) < 8 && Math.abs(from[0] - target.x) < 60);
  });
  if (!last) return undefined;
  const [, before] = parseClickedSaid(last.said);
  const isLeft = (one) => one.n && one.name === before && (owner ? nameOf(ownerOf(one)) === owner : last.from && Math.hypot(one.x - last.from[0], one.y - last.from[1]) < 120);
  if (!isRenamed(last.result, target.name) && controls.some(isLeft)) return undefined;
  const [old, now] = [wordsOf(before), wordsOf(target.name)];
  const isTurned = TAKES_BACK.test(target);
  const isInPlaceRename = isRenamed(last.result, target.name) && !hasUnicodeDigit(target.name) && !isLeadOnLabel(target.name);
  const other = old.findIndex((word, index) => word !== now[index]);
  const isPair = old.length >= 3 && old.length === now.length && other > 0 && !hasUnicodeDigit(old[other] + now[other]) && old.every((w, i) => i === other || w === now[i]);
  if (!isTurned && !isInPlaceRename && !isPair) return undefined;
  const noHijack = isStateUndoActive(past);
  return { isTurned: noHijack ? false : isTurned, stateUndoHold: noHijack && isTurned, why: reply.cameInstead(target.name, before, isTurned) };
}

const isLeadOnLabel = (label = '') => { const s = String(label).trim(); return Boolean(s) && LEAD_ON_SIGNS.some((sign) => s === sign || s.startsWith(sign) || s.endsWith(sign)); };
const isWorkedGlyph = (words = '') => WORKED_GLYPHS.some((m) => String(words).includes(m));

function workedAlreadyFromGraph(step, graph, job) {
  if (wantsTwice(job) || (typeof step === 'object' && step?.do !== 'click')) return undefined;
  const obs = graph.latestObservation?.() ?? null;
  let [targetKey, stepCtrl] = [typeof step === 'object' ? (step.targetKey || step.targetSpec?.targetKey || '') : '', null];
  if (!targetKey && typeof step === 'object' && step?.on !== undefined && obs) {
    stepCtrl = (obs.controls ?? []).find((c) => c && (c.n === step.on || c.tag === step.on || c.id === step.on)) ?? null;
    if (stepCtrl) targetKey = createScopedControlKey({ envInstanceId: obs.envInstanceId, surfaceKey: obs.surfaceKey, docGeneration: obs.docGeneration, localControlId: stepCtrl.id ?? stepCtrl.tag ?? stepCtrl.n });
  }
  const matchedDec = targetKey ? graph.decisions().findLast((d) => d.verdict === 'authorized' && !d.operation?.isAdditive && d.operation?.targetKey === targetKey) : null;
  if (!matchedDec) return undefined;
  const ev = graph.deriveOperationEvidence(matchedDec.operationId);
  if (!ev.dispatches.length || ev.receipt?.status !== 'ok' || ev.causalNotices.some((n) => n.kind === 'error')) return undefined;
  const ctrl = stepCtrl ?? (ev.sourceObs?.controls ?? []).find((c) => String(c?.id ?? c?.tag ?? c?.n) === String(matchedDec.operation?.targetSpec?.localControlId ?? ''));
  if (isLeadOnLabel(ctrl?.name ?? '')) return undefined;
  const ack = ev.causalNotices.find((n) => (n.kind === 'ack' || n.kind === 'delivery') && n.text);
  return ack ? reply.workedAlready(ack.text) : undefined;
}

export function workedAlready(said, past, job = '') {
  const graph = pickExecGraph(past, job);
  if (graph && (typeof said === 'object' || !Array.isArray(past))) return workedAlreadyFromGraph(said, graph, job);
  const last = Array.isArray(past) ? past.findLast(({ held }) => !held) : null;
  if (!last || typeof said !== 'string' || !hasClickPrefix(said) || placeOf(last.said) !== placeOf(said) || wantsTwice(job)) return undefined;
  const out = last.outcome ? asOutcomeIR(last.outcome) : null;
  if (out && (!out.changed || out.code === 'REFUSED' || out.code === 'NO_CHANGE' || out.code === 'UNSUPPORTED' || Boolean(out.refusedReason))) return undefined;
  if (isLeadOnLabel(parseClickedSaid(said)?.[1] ?? '')) return undefined;
  const news = inSight(last.result);
  const sign = (news.length <= MOST_NEW && news.find(isWorkedGlyph)) || (out?.code === 'OK' && out.currentValue ? out.currentValue : '');
  return sign ? reply.workedAlready(sign) : undefined;
}

const isPlaceholderOption = (name, ctrl = null) => !normalizeTokens(name).length || Boolean(Array.isArray(ctrl?.options) && ctrl.options.length > 0 && String(ctrl.options[0] ?? '').trim() === String(name ?? '').trim());

export function notChosen(controlsOrObs, job, past = []) {
  const obs = controlsOrObs?.recordType === 'observation' ? controlsOrObs : null;
  const [controls, graph] = [obs ? (obs.controls ?? []) : (Array.isArray(controlsOrObs) ? controlsOrObs : []), pickExecGraph(past, job)];
  const verdict = findDoneConstraintViolation(controls, job, parseDropdownState, isPlaceholderOption, { obs, graph });
  if (verdict) return verdict.mismatch ? reply.otherChosen(verdict.expected, called(verdict.control), verdict.actual) : '';
  const jobText = jobTextOf(job);
  const ti = jobIntentOf(job);
  if (!jobText || ti?.constraints?.some((c) => c?.negated)) return '';
  const wasChosen = (name) => {
    const typeLead = ['type', quoted(name), 'into', ''].join(' ');
    return graph
      ? graph.decisions().some((d) => d.verdict === 'authorized' && d.operation?.actionKind === 'type' && d.operation?.step?.text === name && graph.deriveOperationEvidence(d.operationId).receipt?.status === 'ok')
      : Array.isArray(past) && past.some(({ said = '', held }) => !held && said.slice(0, typeLead.length) === typeLead);
  };
  const jobWords = wordsOf(jobText).join(' ');
  for (const one of controls) {
    const state = one.n ? parseDropdownState(one) : null;
    if (!state?.options?.length) continue;
    const { chosen, options } = state;
    const isSaid = (name) => (hasUnspacedCjkScript(name) ? [...name].length > 1 && jobText.includes(name) : wordsOf(name).length > 0 && holds(jobWords, wordsOf(name).join(' ')));
    const said = options.filter((name) => name !== chosen && !isPlaceholderOption(name) && isSaid(name));
    if (said.length !== 1 || isSaid(chosen) || chosen.includes(said[0]) || wasChosen(said[0])) continue;
    if (!([one.name, one.of].some((name) => name && speaksOf(jobText, name)) && (isPlaceholderOption(chosen) || said[0].length > 2 || !detectWritingScripts(said[0]).has('Latin')))) continue;
    return reply.otherChosen(said[0], called(one), chosen);
  }
  return '';
}

const IN_WORDS_VERBS = new Set(['click', 'type', 'press', 'scroll']);
const isInWordsCommandStart = (s = '') => { const first = s.split(' ')[0]; return Boolean(s.includes(' ')) && (IN_WORDS_VERBS.has(first) || first === 'say'); };

function extractInWordsCommand(line) {
  let [cmdStart, whyEnd] = [-1, 0];
  for (const idx of findSoPositions(line)) if (isInWordsCommandStart(line.slice(idx + 4))) [cmdStart, whyEnd] = [idx + 4, idx];
  if (cmdStart === -1 && isInWordsCommandStart(line)) cmdStart = 0;
  if (cmdStart === -1) return null;
  let words = line.slice(cmdStart);
  for (const suffix of ['(the page', '(nothing']) { const sIdx = words.indexOf(suffix); if (sIdx !== -1) words = words.slice(0, sIdx).trimEnd(); }
  if (words.endsWith('.')) words = words.slice(0, -1);
  return { words, why: line.slice(0, whyEnd).trimEnd().slice(0, 240) };
}

export function inWords(answer, controls, fixes) {
  const parsed = extractInWordsCommand(String(answer ?? '').trim().split('\n').at(-1).trim());
  if (!parsed?.words) return null;
  const { words, why } = parsed;
  if (words === told({ do: 'done' }, controls, fixes)) return { do: 'done', why };
  const mid = words.startsWith('type "') ? words.lastIndexOf('" into ') : -1;
  const [text, into] = mid >= 6 ? [words.slice(6, mid), words.slice(mid + 7)] : [];
  const some = controls.filter((one) => one.n && (into ? called(one) === into : told({ do: 'click', on: one.n }, controls, fixes) === words));
  return some.length !== 1 ? null : (into ? { do: 'type', on: some[0].n, text, why } : { do: 'click', on: some[0].n, why });
}

export const tellRedirectFor = (jobText, controls, past, toldText) => { const hit = earlyTellRedirect(jobText, controls, past, toldText); return hit ? reply.openFirstToRead(hit.letter, hit.label) : ''; };
