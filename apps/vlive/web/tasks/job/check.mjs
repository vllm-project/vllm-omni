// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex, zero-wordlist pre-commit checks, monotonic risk holds, visual tile/count comparisons, and universal intent step verification.
import { colourOf, detectWritingScripts, editDistance, hasUnspacedScript, isWordGrapheme, normalizeTokens } from '../../lib/text.mjs';
import { COLOUR_QUESTION, reply } from '../../models/index.mjs';
import { canonicalizePointStep } from '../../models/ir.mjs';
import { domCheckStep } from './dom_check.mjs';
import { factsOf } from './facts/index.mjs';
import { spelledOtherwise, wrongMail } from './facts/mail.mjs';
import { actionSignature, isExplicitCommitOverride } from './left.mjs';
import { tilesOf, wantedIn } from './moment.mjs';
const [bindStateUndo, findPendingCartControl, normalizeZhPercent, recordAgentToggleOn, tokenizeMixedScript] = [() => {}, async () => null, (s) => s, () => {}, (s) => normalizeTokens(s).map((t) => ({ text: t, lower: t, script: 'Latin' }))];
import { bare, BIG, canRetryCommitPress, contentOf, DELETES, ensureTurnIntent, evaluateUnaskedCommit, evaluateUnaskedDelete, FINISHES, HIGH_CONTROL_RISKS, inspectUniversalStep, isBigWord, isMarked, LEAVES, structuralControlRisk } from './words.mjs';

export { actionSignature, canonicalizePointStep, domCheckStep, isExplicitCommitOverride };

const SHORT_WORD = 5;
const FOUR_COLOURS = ['red', 'yellow', 'green', 'blue'];
const COLOUR_SET = new Set(['red', 'orange', 'yellow', 'green', 'blue', 'purple', 'pink', 'grey', 'gray']);
const CYAN_NAME = colourOf('rgb(0,255,255)').hue;
const ENTER_KEYS = new Set(['enter', 'return', 'numpadenter', 'numpadreturn']);
const DELETE_KEYS = new Set(['delete', 'del', 'backspace']);
const SPACE_KEYS = new Set([' ', 'space', 'spacebar']);
const FILLED_ROLES = new Set(['list', 'checkbox', 'radio', 'slider', 'textbox', 'combobox', 'listbox']);
const UNSPACED_TELL = new Set(['Han', 'Hiragana', 'Katakana', 'Thai']);
const isFieldCtrl = (c) => { const kind = String(c?.kind ?? ''); return kind.includes('field'); };
const isFillableCtrl = (c) => isFieldCtrl(c) || c?.kind === 'dropdown' || FILLED_ROLES.has(c?.kind);

const nameOf = ({ tag, n }) => String(tag ?? n);
const picture = (url) => ({ type: 'image_url', image_url: { url } });
const about = (url, text, maxTokens) => ({ silent: true, before: [picture(url), { type: 'text', text }], maxTokens });
const isUnicodeLetter = (ch) => Boolean(ch) && (ch.toLowerCase() !== ch.toUpperCase() || (isWordGrapheme(ch) && detectWritingScripts(ch).size > 0 && !(ch >= '0' && ch <= '9')));
const isPureDigitsOrTime = (s) => {
  const str = String(s ?? '').trim();
  return Boolean(str) && [...str].every((c) => (c >= '0' && c <= '9') || c === ':' || c === ' ');
};
const keyTail = (key = '') => { const s = String(key); const at = s.lastIndexOf('+'); return (at >= 0 ? s.slice(at + 1) : s).toLowerCase(); };

const isBigThing =
  (strict = false, allowGameUi = false) =>
  (ctrl = {}) => {
    const { kind = '', name, of, now, asks } = ctrl;
    if (ctrl.personal === true || ctrl.isPersonal === true || HIGH_CONTROL_RISKS.has(ctrl.risk)) return true;
    if (asks !== undefined) return Boolean(asks && !(allowGameUi && ctrl.defaultAsks === true && !ctrl.inForm && !ctrl.leaves));
    if (!kind.includes('field') && HIGH_CONTROL_RISKS.has(structuralControlRisk(ctrl))) return true;
    if (ctrl.elementId !== undefined && kind.startsWith('button') && !['safe_ui', 'cart_or_draft'].includes(ctrl.risk)) {
      return !isPureDigitsOrTime(name);
    }
    const isDrawnOrShape = normalizeTokens(kind)[0] === 'drawn' || kind.startsWith('shape');
    const mayPress = kind.startsWith('button') || kind.startsWith('link') || isDrawnOrShape || kind === 'item' || kind === 'picture';
    return mayPress && isBigWord(name || of || (isDrawnOrShape ? now : '') || '', strict);
  };
const holds = ({ kind, x, y, w, h }, step) => kind !== 'scroll area' && Math.abs(step.x - x) <= w / 2 && Math.abs(step.y - y) <= h / 2;
const hasCursor = ({ now, isFocused }) => Boolean(isFocused) || String(now ?? '').split(';')[0].trim() === 'has the cursor';
const isTyping = (controls) => controls.some((one) => isFieldCtrl(one) && hasCursor(one));

export function targetsOf(step, controls) {
  if (step.on !== undefined) return controls.filter(({ n }) => n === step.on);
  return step.do === 'click' ? controls.filter((one) => holds(one, step)) : [];
}

export function canPress(step, controls) {
  if (step.do === 'type') return (String(step.text ?? '').includes('\n') || String(step.text ?? '').includes('\r')) && targetsOf(step, controls).some(({ lines }) => !lines);
  return step.do === 'key' && ENTER_KEYS.has(keyTail(step.key));
}

export function whatIsBig(step, controls, strict = false, allowGameUi = false) {
  const bigThing = isBigThing(strict, allowGameUi);
  if (HIGH_CONTROL_RISKS.has(step?.risk)) {
    const hit = targetsOf(step, controls)[0] ?? (canPress(step, controls) || (step.do === 'key' && SPACE_KEYS.has(keyTail(step.key))) ? controls.find(hasCursor) : undefined);
    return hit ?? { kind: 'this page' };
  }
  if (canPress(step, controls)) {
    const here = targetsOf(step, controls)[0] ?? controls.find(hasCursor);
    if (here?.enter && !String(step.key ?? '').includes('+')) return here.enter === 'asks' ? here : undefined;
    if (here?.enter === 'asks' && !controls.some((c) => c !== here && !isFieldCtrl(c) && bigThing(c))) return here;
    if (here && (bigThing(here) || here.asks === false)) return bigThing(here) ? here : undefined;
    const other = controls.find((c) => !isFieldCtrl(c) && bigThing(c));
    return other?.asks ? { kind: 'this page' } : other;
  }
  if (step.do === 'key' && SPACE_KEYS.has(keyTail(step.key))) {
    const here = controls.find(hasCursor);
    return (here ? [here] : controls.filter((c) => !isFieldCtrl(c))).find(bigThing);
  }
  if (step.do === 'key' && DELETE_KEYS.has(keyTail(step.key)) && !isTyping(controls)) {
    const chosen = controls.filter(isMarked);
    return chosen.length === 1 ? chosen[0] : { kind: chosen.length ? `${chosen.length} marked things` : 'this page' };
  }
  const targets = targetsOf(step, controls);
  if (step.do === 'click') return targets.find(bigThing);
  if (step.do === 'type') {
    const personalHit = targets.find((c) => c.asks === true || c.personal === true || c.isPersonal === true || HIGH_CONTROL_RISKS.has(c.risk));
    if (personalHit) return personalHit;
    return isBigWord(step.text, strict) || LEAVES.test(step.text) ? targets.find(({ kind }) => kind === 'dropdown' || kind === 'list') : undefined;
  }
  return undefined;
}

export const isUnaskedCommit = (ctrl = {}, utterances, intentOrJob = null, step = null) => evaluateUnaskedCommit(ctrl, utterances, intentOrJob, step);
export const isUnasked = (ctrl = {}, written, intentOrJob = null, step = null) => evaluateUnaskedDelete(ctrl, written, intentOrJob, step);

export function finishes(step, controls, written) {
  if (step.do !== 'click') return false;
  const last = bare(wantedIn(written, false).at(-1));
  return targetsOf(step, controls).some(({ kind, name }) => kind === 'button' && (FINISHES.test(name) || (Boolean(last) && bare(name) === last)));
}

const isMutatingHistoryEntry = (p) => {
  const [v, r0] = [normalizeTokens(p?.said ?? '')[0], normalizeTokens(p?.result ?? '')[0]];
  return !p?.held && v !== 'scroll' && v !== 'wait' && r0 !== 'nothing' && r0 !== 'refused';
};

function isTooEarly({ written, controls, past, press, asks }) {
  const isWork = ({ said = '', result = '', held }) => {
    const v = normalizeTokens(said)[0];
    return !held && v !== 'scroll' && v !== 'wait' && !normalizeTokens(result).join('_').startsWith('nothing_was_done');
  };
  if (asks && !BIG.test(press) && !FINISHES.test(press)) return false;
  if (DELETES.test(press) || past.some(isWork)) return false;
  const unfilled = controls.some((c) => c.n && isFillableCtrl(c) && !String(c.value || (c.now && c.now !== 'empty' ? c.now : '')).trim());
  if (!unfilled) return false;
  return !written;
}

function familyOf(colour) {
  const { name, hue } = colourOf(colour);
  const word = name.split(' ').at(-1).toLowerCase();
  return COLOUR_SET.has(word) || word === CYAN_NAME ? word : hue;
}

async function tiles({ written, controls, cutOut, ask }) {
  const toks = bare(written).split(' ').filter(Boolean);
  const colorHit = toks.find((t) => COLOUR_SET.has(t) || t === CYAN_NAME) ?? '';
  const wanted = colorHit ? (colorHit === 'gray' ? 'grey' : colorHit) : '';
  const known = tilesOf(controls);
  const all = known.length ? known : controls.filter(({ n, kind, name, of }) => n && kind === 'item' && !name && !of);
  if (!wanted || !known.length || all.length < 2) return [];
  let colours = known.map(({ colour }) => familyOf(colour));
  if (!known.length && ask && FOUR_COLOURS.includes(wanted)) {
    const said = await Promise.all(all.map((tile) => ask(about(cutOut(tile), COLOUR_QUESTION, 8))));
    colours = said.map((word) => bare(word).split(' ').at(-1));
    if (colours.some((colour) => !FOUR_COLOURS.includes(colour))) return [reply.COLOURS_UNKNOWN];
  }
  const fits = (index) => colours[index] === wanted;
  const missing = all.filter((tile, index) => fits(index) && !isMarked(tile));
  const extra = all.filter((tile, index) => !fits(index) && isMarked(tile));
  return [missing.length && reply.notMarkedYet(missing.map(nameOf), wanted), extra.length && reply.markedWrongly(extra.map(nameOf), wanted)].filter(Boolean);
}

export function boxesIn(answer) {
  const s = String(answer ?? '');
  const [i, j] = [s.indexOf('['), s.lastIndexOf(']')];
  if (i < 0 || j <= i) return null;
  try {
    return JSON.parse(s.slice(i, j + 1)).filter((one) => Array.isArray(one.bbox_2d ?? one)).length;
  } catch {
    return null;
  }
}

function extractLetterRuns4(text) {
  const out = [];
  let cur = '';
  for (const ch of String(text ?? '')) {
    if (isUnicodeLetter(ch)) cur += ch;
    else { if (cur.length >= 4) out.push(cur); cur = ''; }
  }
  if (cur.length >= 4) out.push(cur);
  return [...new Set(out)];
}

function almostWritten({ job, controls }) {
  const words = extractLetterRuns4(job);
  const isThere = (text) => words.some((word) => [text, `${text}s`].some((one) => one.toLowerCase() === word.toLowerCase()));
  const isLike = (text) => (word) => {
    const steps = editDistance(text.toLowerCase(), word.toLowerCase());
    return word[0].toLowerCase() === text[0].toLowerCase() && steps > 0 && steps <= (word.length > SHORT_WORD ? 2 : 1);
  };
  return controls
    .filter(({ kind, n }) => n && kind === 'text field')
    .map((field) => ({ field, text: contentOf(field).trim() }))
    .filter(({ text }) => text.length >= 4 && [...text].every(isUnicodeLetter) && !isThere(text))
    .flatMap(({ field, text }) => {
      const word = words.find(isLike(text));
      return word ? [reply.almostWritten(field.name, nameOf(field), text, word)] : [];
    });
}

export async function inspectUniversalCommit(ctx, job, step, target, signal) {
  const useUniversal = Boolean(ctx?.fixes?.universalIntent || (ctx?.fixes?.universalIntent !== false && (ctx?.classifyIntent || ctx?.classifyRisk)));
  if (!useUniversal || !step) return null;
  const controls = ctx.screen?.controls ?? [];
  const hit = target ?? (canPress(step, controls) ? (targetsOf(step, controls)[0] ?? controls.find(hasCursor)) : step.do === 'click' ? targetsOf(step, controls)[0] : null);
  return inspectUniversalStep(ctx, job, step, hit, signal);
}

export async function inspectUniversalDone(ctx, job, controls, signal) {
  if (!ctx?.fixes?.universalIntent) return null;
  const turnIntent = await ensureTurnIntent(ctx, job, signal);
  if (!turnIntent || signal?.aborted) return null;
  const pendingCart = turnIntent.goal_kind === 'prepare_or_cart' && !job.heldCartDone ? await findPendingCartControl(ctx, job, controls, signal) : null;
  return { turnIntent, pendingCart };
}

const splitTellSegs = (s) => ['|', '\n', ';', ',', '(', ')', '[', ']', '/'].reduce((ps, d) => ps.flatMap((p) => p.split(d)), [String(s ?? '')]).map((p) => p.trim()).filter(Boolean);
export function groundedMultiTell(text, controls = []) {
  const [raw, normText] = [String(text ?? '').trim(), bare(String(text ?? '').trim())];
  if (!raw || raw.endsWith('..') || raw.endsWith('…') || !normText || !Array.isArray(controls)) return '';
  const [rawToks, normNum] = [tokenizeMixedScript(raw), (t) => t.replaceAll(',', '')];
  const [tellToks, tellNums] = [new Set(rawToks.map((t) => t.lower)), rawToks.filter((t) => t.script === 'Number').map((t) => normNum(t.text)).filter(Boolean)];
  let [bestProse, bestRatio] = ['', 0];
  for (const ctrl of controls) {
    const prose = ctrl && ctrl.kind !== 'page' ? String(ctrl.full ?? ctrl.name ?? '').trim() : '';
    if (prose.length < 45 || prose.includes(' | ') || prose.endsWith('..') || prose.endsWith('…')) continue;
    const pToks = tokenizeMixedScript(prose), sig = pToks.filter((t) => t.script === 'Number' || UNSPACED_TELL.has(t.script) || t.lower.length >= 3), pNums = new Set(pToks.filter((t) => t.script === 'Number').map((t) => normNum(t.text)));
    if (sig.length < 6 || !tellNums.every((n) => pNums.has(n))) continue;
    const ratio = sig.filter((t) => tellToks.has(t.lower) || (UNSPACED_TELL.has(t.script) && raw.includes(t.text))).length / sig.length;
    if (ratio >= 0.65 && ratio > bestRatio) [bestRatio, bestProse] = [ratio, prose];
  }
  if (bestProse) return bestProse;
  const [cands, hits, pageNums, usedNums] = [[], [], new Map(), new Map()];
  const addCand = (seg) => {
    const p = String(seg ?? '').trim(), b = p && !p.endsWith('..') && !p.endsWith('…') ? bare(p) : '';
    if (b && !cands.includes(b) && ![...b].every((c) => (c >= '0' && c <= '9') || c === ' ' || c === '.') && (hasUnspacedScript(b) ? (b.replaceAll(' ', '').length >= 2 && normText.includes(b)) : (b.length >= 4 && ` ${normText} `.includes(` ${b} `)))) cands.push(b);
  };
  for (const ctrl of controls) if (ctrl && ctrl.kind !== 'page') for (const part of [ctrl.full ?? ctrl.name, ctrl.value, ctrl.now, ...(ctrl.grid?.rows ?? []).flatMap((r) => [r?.name, ...(r?.cells ?? []).map((c) => c?.text)])].filter(Boolean)) {
    addCand(part); for (const seg of splitTellSegs(part)) addCand(seg);
    for (const tok of tokenizeMixedScript(part)) if (tok.script === 'Number' && normNum(tok.text)) pageNums.set(normNum(tok.text), (pageNums.get(normNum(tok.text)) ?? 0) + 1);
  }
  for (const b of cands.sort((a, z) => z.length - a.length)) if (!hits.some((s) => s.includes(b))) hits.push(b);
  let matched = 0;
  for (const n of tellNums) if ((usedNums.get(n) ?? 0) < (pageNums.get(n) ?? 0)) { usedNums.set(n, (usedNums.get(n) ?? 0) + 1); matched += 1; }
  return (hits.length >= 2 && hits.reduce((n, s) => n + s.replaceAll(' ', '').length, 0) >= 6) || matched >= 3 || (hits.length >= 1 && matched >= 2) ? raw : '';
}

export async function runUniversalDone(ctx, job, rep, signal) {
  const { fixes, screen: { controls } } = ctx;
  if ((fixes.universalIntent || fixes.stateUndo) && job.changed && !job.saidDone && !job.past.slice(job.since ?? 0).some(isMutatingHistoryEntry)) {
    job.saidDone = true;
    return { result: 'not done yet: no step was taken on the page since the request was changed' };
  }
  const u = fixes.universalIntent ? await inspectUniversalDone(ctx, job, controls, signal) : null;
  if (signal.aborted || !u) return null;
  if (u.turnIntent.expects_answer && fixes.tell && !job.saidDone) return ((job.saidDone = true), { result: rep.NOT_TOLD });
  if (u.pendingCart) {
    const c = u.pendingCart;
    return ((job.heldCartDone = job.saidDone = true), { result: `not done yet: the job asks to prepare or add to cart, and ${c.tag ?? c.n} (${c.kind} “${c.name || c.of}”) was not pressed yet` });
  }
  return null;
}

export async function runUniversalCommit(ctx, job, step, target, said, signal, hooks) {
  const { fixes, screen: { controls } } = ctx;
  const { FINISHED, reply: rep, guardCommit, makeQuestion, cameInstead } = hooks;
  if (fixes.universalIntent || fixes.stateUndo) {
    if (job.written) job.written = normalizeZhPercent(job.written);
    if (job.typed) job.typed = normalizeZhPercent(job.typed);
  }
  if (fixes.stays && !job.left && step.do === 'click' && target?.leaves) return guardCommit(ctx, job, step, target, signal);
  const turnIntent = (fixes.universalIntent || fixes.stateUndo) ? await ensureTurnIntent(ctx, job, signal) : null;
  if (signal.aborted) return null;
  bindStateUndo(job.past, Boolean(fixes.stateUndo), turnIntent);
  if (fixes.stateUndo && step.do === 'click' && (step.spot || normalizeTokens(said ?? '').slice(0, 5).join('_') === 'click_the_free_place_at')) {
    const [a, b] = job.past.slice(job.since ?? 0).filter((p) => !p.held).slice(-2);
    const rkOf = (r = '') => normalizeTokens(r).join('_');
    const [isOnRes, isOffRes] = [(r = '') => rkOf(r).endsWith('is_on_now') || rkOf(r).endsWith('is_marked_now'), (r = '') => rkOf(r).endsWith('is_off_now') || rkOf(r).endsWith('is_no_longer_marked')];
    if (a && b && a.said === said && b.said === said && ((isOnRes(a.result) && isOffRes(b.result)) || (isOffRes(a.result) && isOnRes(b.result)))) {
      const baseRef = 'refused, this step switched something on and off again', repeats = job.past.slice(job.past.findLastIndex((p) => !p.held) + 1).filter((p) => String(p.result ?? '').startsWith(baseRef)).length;
      return { result: repeats ? `${baseRef} (${repeats + 1})` : baseRef };
    }
  }
  if (fixes.stateUndo && step.do === 'click' && cameInstead) {
    const came = cameInstead(step, controls, job.past.slice(job.since), job.typed || job.written);
    if (came?.stateUndoHold) {
      const repeats = job.past.slice(job.past.findLastIndex((p) => !p.held) + 1).filter((p) => String(p.result ?? '').startsWith(came.why)).length;
      return { result: repeats ? `${came.why} (${repeats + 1})` : came.why };
    }
  }
  if (fixes.stateUndo && step.do === 'click' && target && ['checkbox', 'switch', 'item'].includes(target.kind) && !isMarked(target) && target.now !== 'on' && !normalizeTokens(target.now ?? '').some((t, i, arr) => t === 'on' && arr[i - 1] !== 'not')) recordAgentToggleOn(job.past, said);
  if ((fixes.universalIntent || fixes.stateUndo) && target && (step.do === 'click' || step.do === 'type')) {
    const [line, checked] = [job.typed || job.written || '', (job.doneChecked ??= [])];
    const markDoneOpt = (name) => { const b = bare(name); if (b) for (let k = 1; k <= controls.length + 8; k++) if (!checked.includes(`${line}::opt:${k}:${b}`)) checked.push(`${line}::opt:${k}:${b}`); };
    if (step.do === 'click' && (target.kind === 'checkbox' || target.kind === 'switch') && isMarked(target)) markDoneOpt(target.name);
    const heads = new Set(controls.filter((c) => (c.kind === 'text' || c.kind === 'page') && bare(c.name)).map((c) => bare(c.name)));
    for (const sw of controls) if (sw !== target && sw.n && (sw.kind === 'checkbox' || sw.kind === 'switch') && !isMarked(sw) && heads.has(bare(sw.name))) markDoneOpt(sw.name);
  }
  const useUniversal = Boolean(fixes.universalIntent || (fixes.universalIntent !== false && (ctx.classifyIntent || ctx.classifyRisk)));
  if (!useUniversal) return guardCommit(ctx, job, step, target, signal);
  if (step.do === 'key' && String(step.key ?? '').toLowerCase() === 'backspace' && !isTyping(controls) && !controls.some(isMarked)) return null;
  const u = await inspectUniversalCommit(ctx, job, step, target, signal);
  if (signal.aborted) return null;
  if (u?.filterBlocked) {
    const fKey = `${job.typed || job.written || ''}:filter`;
    if (job.warnedFilterFor !== fKey) {
      job.warnedFilterFor = fKey;
      return { result: `not pressed: “${u.control.name || u.control.of || u.control.kind}” modifies the cart or submits, and the job only asked to filter or view. If the page already shows what was asked, say that the job is done` };
    }
    return { ends: FINISHED, isDone: true };
  }
  if (u?.risk === 'cart_or_draft') (job.cartSteps ??= new Set()).add(said);
  const cName = String(u?.control?.name ?? '');
  const colAt = [cName.indexOf(':'), cName.indexOf('：')].filter((i) => i > 0).sort((a, b) => a - b)[0];
  const rawCartItem = bare(u?.control?.of || (colAt !== undefined ? cName.slice(colAt + 1) : ''));
  if (fixes.stateUndo && !job.undoneCartRemove && u?.unaskedDelete && (job.cartSteps?.size ?? 0) > 0 && rawCartItem) {
    const [itemOf, allSaid] = [rawCartItem, [job.asSaid, job.typed, job.written, job.inEnglish].filter(Boolean).map(bare).join(' ')];
    const hasExtraTok = tokenizeMixedScript(itemOf).some((t) => t.script !== 'Number' && t.lower.length >= 2 && !allSaid.includes(t.lower));
    const selfAddedExact = [...job.cartSteps].some((s) => bare(s).includes(itemOf));
    const missesNamedReq = (u.turnIntent?.requirements ?? []).some((r) => tokenizeMixedScript(bare(r)).some((rt) => rt.script !== 'Number' && rt.lower.length >= 3 && allSaid.includes(rt.lower) && !itemOf.includes(rt.lower)));
    if (hasExtraTok && (selfAddedExact || job.cartSteps.size >= 2 || missesNamedReq)) {
      job.undoneCartRemove = true;
      Object.assign(u, { risk: 'cart_or_draft', explicitRisk: true, unaskedDelete: false, needsConfirm: false });
    }
  }
  if (u?.unaskedDelete) {
    job.refusedCommit = u.control;
    if (fixes.unasked && !job.warned) { job.warned = true; return { result: rep.notAsked(u.control) }; }
    if (fixes.strictSend && !job.waited) return { ends: job.acted ? FINISHED : (rep.stoppedUnasked ? rep.stoppedUnasked(u.control) : FINISHED), isDone: true };
  }
  if (u?.withheld && fixes.leaves && !job.waited) {
    job.waited = true;
    return { ends: makeQuestion(u.control, true).words };
  }
  if (u?.unaskedCommit && fixes.strictSend && !job.waited) {
    const jobKey = job.typed || job.written || '';
    job.refusedCommit = u.control;
    if (job.warnedCommitFor !== jobKey) {
      job.warnedCommitFor = jobKey;
      return { result: rep.notAskedCommit ? rep.notAskedCommit(u.control) : `not pressed: “${u.control.name || u.control.of || u.control.kind}” sends, pays, books or submits, and the job did not ask for that. If nothing else is left to do, say that the job is done` };
    }
    return { ends: job.acted ? FINISHED : (rep.stoppedUnasked ? rep.stoppedUnasked(u.control) : FINISHED), isDone: true };
  }
  const changedSince = job.past.slice(job.since ?? 0).some(isMutatingHistoryEntry);
  if (job.changed && job.changeFromAsk && !changedSince && u?.risk === 'irreversible_commit' && job.warnedPostChangeFor !== job.since) {
    job.warnedPostChangeFor = job.since;
    return { result: `not pressed yet: apply the user's change on the page before pressing “${u.control.name || u.control.of || u.control.kind}”` };
  }
  const commitDone = Boolean(job.commitConsumed) || (job.commitAskBase !== undefined ? (job.pressed?.length ?? 0) > job.commitAskBase : (job.pressed?.length ?? 0) > (job.commitBase ?? 0));
  if (fixes.stateUndo && commitDone && (u?.risk === 'irreversible_commit' || u?.risk === 'cart_or_draft') && !canRetryCommitPress(job, said, u?.control)) {
    if (!job.warnedRepeatCommit) {
      job.warnedRepeatCommit = true;
      return { result: `not pressed again: “${u.control.name || u.control.of || u.control.kind}” was already submitted once for this request. If nothing else was asked, say that the job is done` };
    }
    return { ends: FINISHED, isDone: true };
  }
  const verifiedNonCommit = Boolean(u?.explicitRisk && (u.risk === 'safe_ui' || u.risk === 'cart_or_draft') && !target?.leaves && !(target?.asks === true && target?.defaultAsks !== true) && !(u?.control?.asks === true && u?.control?.defaultAsks !== true));
  if (verifiedNonCommit) return null;
  const authCtx = u?.turnIntent && u?.explicitRisk && !job.declinedButtons?.size ? { ...ctx, fixes: { ...fixes, unasked: false, leaves: false, strictSend: false } } : ctx;
  const effectiveStep = u?.explicitRisk && u?.needsConfirm ? { ...step, risk: u.risk } : step;
  const held = await guardCommit(authCtx, job, effectiveStep, target, signal);
  const out = held || (u?.needsConfirm && fixes.asks ? { asks: makeQuestion(u.control, false) } : null);
  if (u?.risk === 'irreversible_commit' && (!out || out.asks)) {
    job.hadCommitAsk = true;
    job.commitAskBase ??= job.pressed?.length ?? 0;
  }
  if (!out && fixes.stateUndo && u?.risk === 'irreversible_commit' && !fixes.asks) job.commitConsumed = true;
  return out;
}

export async function check(about) {
  const { written, controls, past, seen, pairs, more, further, mail, exact, heard, entries, press = '', of = '', asks, cutOut, ask } = about;
  if (isTooEarly({ written, controls, past, press, of, asks })) return [reply.NOTHING_YET];
  if (!written) return [];
  const facts = factsOf({ job: written, controls, seen, past, pairs, more, further }).filter(({ differs }) => differs);
  return [
    ...(mail ? wrongMail({ job: mail, controls, past, entries, press }) : []),
    ...(heard ? spelledOtherwise({ controls, past, press, names: heard }) : []),
    ...(exact ? almostWritten({ job: exact, controls }) : []),
    ...facts.map(({ text }) => text),
    ...(await tiles({ written, controls, cutOut, ask })),
  ];
}
