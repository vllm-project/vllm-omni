// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex, zero-wordlist pre-step gating, misclick/careful guards, pre-submit checks, and sanitized confirmation questions.
import { areConfirmSigsEquivalent, deepCloneFreeze, sanitizeObservationControls } from '../../lib/observation_store.mjs';
import { extractNumbers, normalizeTokens } from '../../lib/text.mjs';
import { authorizeOperation } from './action_kernel.mjs';
import * as careful from './careful/index.mjs';
import * as meant from './careful/meant.mjs';
import * as check from './check.mjs';
import { bindStepPlanSource } from './drawing_session.mjs';
import { addressOf } from './facts/mail.mjs';
import { isLeft } from './left.mjs';
import { asThing } from './map/index.mjs';
import { isConfirmSourceSame, judgePage, openParts } from './questions.mjs';
import * as reply from './replies.mjs';
import { missing } from './spoken.mjs';
import { aimed, normalizeActionStep, read, resolveNavProtectedCommit, told, unsaid } from './steps.mjs';
import { hasQuestionMark, inFull, inOwnWords, wantsAnswer, wantsAnswerToo, wantsStep } from './tell.mjs';
import { maybeTranslateStep } from './translate.mjs';
import { bare, HIGH_CONTROL_RISKS, isTerseBlockedByIntent, parseTurnIntent, queryControlRiskInfo, resolveQuestionIntent } from './words.mjs';

const FINISHED = 'Done, as far as I can see. Please look at the page.';
export const STUCK = 'I am stuck. The last steps did nothing. Please tell me what to do next.';
const CURRENCY_CODES = new Set(Intl.supportedValuesOf('currency'));
const CURRENCY_CHARS = new Set([...'$€£¥₹₽₩₪₫₴₦₱₲₵₸₺₼₾₿']);
const BATCH_TYPE_KINDS = new Set(['text field', 'number field', 'date field', 'time field', 'slider', 'dropdown', 'list']);
const BATCH_CLICK_KINDS = new Set(['checkbox', 'radio button']);

const isAsciiDigit = (c) => c >= '0' && c <= '9';
const isAsciiDigits = (s) => Boolean(s) && [...String(s)].every(isAsciiDigit);
const isCurrencyChar = (ch) => {
  const cp = ch.codePointAt(0) ?? 0;
  return CURRENCY_CHARS.has(ch) || cp === 0x00a2 || cp === 0x00a4 || (cp >= 0x20a0 && cp <= 0x20cf);
};
const hasMoney = (s) => [...String(s ?? '')].some(isCurrencyChar) || normalizeTokens(String(s ?? '')).some((t) => CURRENCY_CODES.has(t.toUpperCase()) || t === 'rmb');
const cleanQuoteLabel = (v) => String(v ?? '').replaceAll('“', "'").replaceAll('”', "'").replaceAll('"', "'").replaceAll('\r', ' ').replaceAll('\n', ' ').replaceAll('\t', ' ').split(' ').filter(Boolean).join(' ');
const isHeldFor = (past, why) => past.slice(past.findLastIndex(({ held }) => !held) + 1).some(({ result }) => result === why);

export function isQuestion(line, fixes = {}, job = null) {
  const byIntent = resolveQuestionIntent(line, job);
  if (typeof byIntent === 'boolean') return byIntent;
  const text = typeof line === 'string' ? line : String(line?.written || line?.typed || '');
  return fixes?.careful ? wantsAnswerToo(text) : wantsAnswer(text);
}
export const elsewhereNote = (link) => careful.isElsewhere(link);
export const normalizeCarefulStep = async (aim, controls, ctx, job, signal) => {
  const base = ctx?.fixes?.careful || !ctx ? meant.asEnter(careful.asChoice(aim, controls), controls) : aim;
  return ctx ? maybeTranslateStep(base, controls, ctx, job, signal) : base;
};

export function parseModelStep(answer, controls, past, fixes) {
  const rawOp = !fixes.dragZoom && read(answer, { ...fixes, dragZoom: true }, controls);
  if (rawOp?.do === 'drag' || rawOp?.do === 'zoom') return { step: { ...rawOp, unsupported: true, blockedReason: `nothing was done: ${rawOp.do} is not supported here` }, extra: [], copied: false };
  const step = read(answer, fixes, controls) ?? (fixes.careful ? meant.inWords(answer, controls, fixes) : null);
  const copied = fixes.careful && meant.isCopy(answer, past, step ? told(step, controls, fixes) : '');
  const extra = fixes.batch && step ? rememberBatch(step, read.all(answer, fixes, controls).slice(1)) : [];
  return { step, extra, copied };
}

const EXTRA_STEPS = new WeakMap();
const rememberBatch = (step, extra) => (EXTRA_STEPS.set(step, extra), extra);
const isComplexLineForTerse = (line) => hasQuestionMark(line) || [...line].some(isCurrencyChar) || extractNumbers(line).length >= 2 || [',', ';', '，', '；', '\n'].some((d) => line.includes(d));

export function isAdaptiveTerseTurn(job, controls = []) {
  if (isTerseBlockedByIntent(job)) return false;
  const past = job?.past ?? [];
  if (past.length) {
    const last = past.at(-1), code = last?.outcome?.code ?? '', toks = normalizeTokens(last?.result ?? ''), rk = toks.join('_');
    if (last?.held || last?.outcome?.changed === false || code === 'REFUSED' || code === 'NO_CHANGE' || toks[0] === 'refused' || rk.startsWith('nothing_was_done') || rk.startsWith('nothing_changed') || rk.startsWith('not_done_yet')) return false;
  }
  if (controls?.some((c) => c?.kind === 'slider')) return false;
  const line = String(job?.typed || job?.written || '').trim();
  return !line || !isComplexLineForTerse(line);
}

export function isBatchableStep(step, controls, written = '') {
  if (!step || typeof step.on !== 'number') return false;
  const target = aimed(controls, step);
  if (!target || target.out || target.leaves || target.opens || target.asks) return false;
  if (check.whatIsBig(step, controls) || check.finishes(step, controls, written)) return false;
  return step.do === 'type' ? (BATCH_TYPE_KINDS.has(target.kind) && !check.canPress(step, controls)) : (step.do === 'click' && BATCH_CLICK_KINDS.has(target.kind));
}

const isBatchStopResult = (result = '') => {
  const toks = normalizeTokens(result), rk = toks.join('_');
  return rk.startsWith('nothing_was_done') || rk.endsWith('is_open_now') || rk.includes('url_changed') || rk.includes('in_sight_now') || rk.includes('window_lies_over') || rk.includes('the_page_says') || toks.some((t) => t === 'dialog' || t.slice(0, 7) === 'navigat');
};

export function canContinueBatch(prevStep, prevResult, nextStep, controls, usedIds, written = '') {
  if (!prevResult || prevResult.over) return false;
  const rcpt = prevResult.receipt ?? null;
  if (rcpt) {
    if (rcpt.status !== 'ok' || rcpt.code === 'NAVIGATED' || rcpt.stateDelta?.urlChanged) return false;
    if (!rcpt.stateDelta?.structured && isBatchStopResult(prevResult.result ?? '')) return false;
  } else if (isBatchStopResult(prevResult.result ?? '')) return false;
  return isBatchableStep(prevStep, controls, written) && isBatchableStep(nextStep, controls, written) && !usedIds.has(nextStep.on);
}

export function applyOptimisticStep(controls, step) {
  const target = step && aimed(controls, step);
  if (!target) return controls;
  return controls.map((c) => {
    if (step.do === 'type' && c.n === step.on) return { ...c, value: step.text, now: step.text || 'empty' };
    if (step.do === 'click' && target.kind === 'checkbox' && c.n === step.on) return { ...c, now: c.now === 'on' ? 'off' : 'on' };
    if (step.do === 'click' && target.kind === 'radio button') {
      if (c.n === step.on) return { ...c, now: 'on' };
      if (target.of && c.kind === 'radio button' && c.of === target.of) return { ...c, now: 'off' };
    }
    return c;
  });
}

Object.assign(parseModelStep, { extraOf: (step) => (step && EXTRA_STEPS.get(step)) ?? [], canContinue: canContinueBatch, optimistic: applyOptimisticStep, isSimpleTerse: isAdaptiveTerseTurn });

const buttonOf = (step, controls, { kind = '', name, of }) => (step.do === 'click' || kind.startsWith('button') || kind.startsWith('link') ? (name || of || '') : (check.canPress(step, controls) ? 'Submit' : (step.text ?? step.key)));

function hasClockTime(raw) {
  const s = String(raw ?? '');
  if (!s || hasMoney(s)) return false;
  for (let i = 0; i < s.length; i += 1) {
    if (s[i] !== ':' || !isAsciiDigit(s[i - 1] ?? '')) continue;
    const hStart = isAsciiDigit(s[i - 2] ?? '') ? i - 2 : i - 1;
    if (isAsciiDigit(s[hStart - 1] ?? '')) continue;
    const mm = s.slice(i + 1, i + 3);
    if (mm.length !== 2 || !isAsciiDigits(mm) || Number(mm) > 59) continue;
    let end = i + 3;
    if (s[end] === ':') {
      const ss = s.slice(end + 1, end + 3);
      if (ss.length !== 2 || !isAsciiDigits(ss) || Number(ss) > 59) continue;
      end += 3;
    }
    if (!isAsciiDigit(s[end] ?? '') && Number(s.slice(hStart, i)) <= 23) return true;
  }
  return false;
}

function isPureCounterTick(a, b) {
  if (!a || !b || a.kind !== 'text' || b.kind !== 'text') return false;
  const [sa, sb] = [String(a.name ?? a.now ?? a.value ?? '').trim(), String(b.name ?? b.now ?? b.value ?? '').trim()];
  return isAsciiDigits(sa) && isAsciiDigits(sb) && !hasMoney(sa) && !hasMoney(sb) && Math.abs(Number(sa) - Number(sb)) <= 8;
}

function restlessClockIds(before, after, pressed) {
  const [beforeById, afterById, restless] = [new Map((before ?? []).filter((c) => c?.id != null).map((c) => [c.id, c])), new Map((after ?? []).filter((c) => c?.id != null).map((c) => [c.id, c])), new Set()];
  for (const [id, bCtrl] of beforeById) {
    const aCtrl = afterById.get(id);
    if (!aCtrl || id === pressed || (!bCtrl.restless && !aCtrl.restless) || bCtrl.kind !== 'text' || aCtrl.kind !== 'text') continue;
    const [bText, aText] = [`${bCtrl.name ?? ''} ${bCtrl.now ?? ''} ${bCtrl.value ?? ''}`, `${aCtrl.name ?? ''} ${aCtrl.now ?? ''} ${aCtrl.value ?? ''}`];
    if (!hasMoney(bText) && !hasMoney(aText) && ((hasClockTime(bText) && hasClockTime(aText)) || isPureCounterTick(bCtrl, aCtrl))) restless.add(id);
  }
  return restless;
}
export function isSame(before, after, pressed) {
  const restless = restlessClockIds(before, after, pressed);
  if (!areConfirmSigsEquivalent(before, after, restless, pressed)) return false;
  const row = before.find(({ id }) => id === pressed)?.cell?.row;
  const inCells = ({ rows }) => rows.map(({ name, cells }) => [name, ...cells.map(({ text, restless: isMoving }) => (isMoving && name !== row && hasClockTime(text) ? '' : text))]);
  const [was, is] = [before, after].map((controls) => JSON.stringify(controls.filter(({ id }) => !restless.has(id)).map(({ n, kind, name, of, now, value, full, textSig, formSig, confirmSig, cell, grid }) => [n, kind, name, of, now, value, full, textSig, formSig, kind === 'page' ? '' : confirmSig, cell, grid && inCells(grid)])));
  return was === is && isConfirmSourceSame(before);
}

function doubted(controls, job, step, said, fixes = {}) {
  const { past, doubted: seenDoubted, elsewhere, askedAt } = job, lately = past.slice(job.since), line = job.written || job.typed;
  const [demand, place] = [careful.demanded(lately, said), reply.placeOf(said)];
  if (demand && !isHeldFor(past, demand)) return demand;
  const link = askedAt === past.length && !seenDoubted.includes(elsewhere) ? elsewhere : null;
  const still = seenDoubted.includes(place) ? '' : meant.isStillHere(step, controls, link);
  if (still) { seenDoubted.push(link); job.isAway = false; return still; }
  if (seenDoubted.includes(place)) return '';
  const jobArg = job.turnIntent || job.constraints ? job : line, other = meant.notMeant(step, controls, jobArg);
  const isAcross = meant.isCopied(step, said, past) || meant.notSaid(step, controls) || careful.saysAlready(step, said) || (job.acted && careful.hasAllThere(step, controls));
  const skipWorked = Boolean(aimed(controls, step)?.asks && fixes.strictSend);
  const why = other?.why || isAcross || meant.cameInstead(step, controls, lately, jobArg)?.why || (!skipWorked && meant.workedAlready(said, lately, jobArg)) || careful.takesAway(step, controls, line);
  if (!why) return '';
  seenDoubted.push(place); job.isAway = Boolean(other?.isAway);
  return why;
}

function unopened(controls, job, step) {
  const { why, key } = careful.notHere(step, controls, job.past) ?? {};
  if (!why || job.unopened.includes(key)) return '';
  return (job.unopened.push(key), why);
}

const guardUniversalDone = (ctx, job, _about, signal) => ((ctx.fixes.universalIntent || ctx.fixes.stateUndo) ? check.runUniversalDone(ctx, job, reply, signal) : null);

async function guardUniversalCommit(ctx, job, step, target, said, signal) {
  const hasHook = Boolean(ctx.fixes.universalIntent !== false && (ctx.classifyIntent || ctx.classifyRisk));
  if (!ctx.fixes.universalIntent && !ctx.fixes.stateUndo && !hasHook) return guardCommit(ctx, job, step, target, signal);
  const res = await check.runUniversalCommit(ctx, job, step, target, said, signal, { FINISHED, reply, guardCommit, cameInstead: meant.cameInstead, makeQuestion: (ctrl, isTheirs) => question(ctx, job, step, ctrl, [], isTheirs) });
  if (res || signal.aborted) return res;
  const commitCtrl = resolveNavProtectedCommit(step, target, ctx.screen.controls ?? [], check.canPress, check.targetsOf);
  if (!commitCtrl) return null;
  const ti = parseTurnIntent(job?.turnIntent ?? job?.intentIr?.turnIntent);
  if (ti?.withholds_commit === true && ctx.fixes.leaves && !job.waited) return ((job.waited = true), { ends: question(ctx, job, step, commitCtrl, [], true).words, code: 'withholds_commit' });
  if (ti && ti.authorized_commit !== 'submit_or_pay' && !ti.authorized_delete && ctx.fixes.strictSend && !job.waited) {
    const jobKey = job.typed || job.written || '';
    job.refusedCommit = commitCtrl;
    return job.warnedCommitFor !== jobKey ? ((job.warnedCommitFor = jobKey), { result: reply.notAskedCommit(commitCtrl) }) : { ends: job.acted ? FINISHED : reply.stoppedUnasked(commitCtrl), isDone: true };
  }
  return ctx.fixes.asks ? { asks: question(ctx, job, step, commitCtrl, [], false) } : null;
}

async function checked(ctx, job, { name, of, asks }, signal) {
  const { screen, fixes } = ctx, ask = async (parts) => (await ctx.put(parts, signal)) ?? '';
  const reasons = await check.check({
    ...job, press: name || of, of, asks, more: fixes.finds, further: fixes.more,
    mail: fixes.whom && (job.typed || !fixes.alike ? job.written : ctx.asSeen(job.written, [...ctx.namesOn(screen.controls), ...(fixes.met ? job.met : [])])),
    exact: fixes.almost ? job.typed : '', heard: fixes.spelled && !job.typed ? [...job.met] : null,
    controls: screen.controls, cutOut: (one) => screen.cutOut(one), wholePage: (width) => screen.wholePage(width), ask: fixes.looks ? ask : null,
  });
  if (!signal.aborted) ctx.note('checked', { reasons });
  return reasons;
}

export function question(ctx, job, step, big, reasons = [], isTheirs = false) {
  const { past = [], pressed = [] } = job ?? {}, controls = ctx?.screen?.controls ?? [], fixes = ctx?.fixes ?? {};
  const target = big || check.targetsOf(step, controls)[0] || { kind: 'button', name: 'Submit' };
  const [kind, name, of, rowLabel, where] = [cleanQuoteLabel(target.kind), cleanQuoteLabel(target.name), cleanQuoteLabel(target.of), cleanQuoteLabel(target.cell?.row), cleanQuoteLabel(target.where)];
  const doubts = reasons.length ? `I am not sure about this: ${reasons.map(cleanQuoteLabel).join(' ')} ` : '';
  const isIn = target.cell ? ` in row “${rowLabel}”` : where ? ` in ${where}` : '';
  const thing = `“${name || of || kind}”${name && of ? ` for “${of}”` : isIn}`;
  const isChoice = step.do === 'type' && (target.kind === 'dropdown' || target.kind === 'list');
  const isTypedValue = step.do === 'type' && typeof step.text === 'string' && !step.text.includes('\n') && !step.text.includes('\r');
  const what = step.do === 'click' ? thing : `“${cleanQuoteLabel(isChoice || isTypedValue ? step.text : (step.key ?? 'Enter'))}” for ${thing}`;
  const { whom } = (fixes.whom && addressOf({ controls, past, press: target.name || target.of || '' })) || {};
  const safeWhom = cleanQuoteLabel(whom), to = safeWhom ? `It goes to “${safeWhom}”. ` : '';
  const filledIn = fixes.unsaid ? unsaid(job, controls).filter(({ words }) => words !== whom) : [];
  const made = filledIn.map((one) => `I filled in “${cleanQuoteLabel(one.words)}”${one.name ? ` for “${cleanQuoteLabel(one.name)}”` : ''}. `).join('');
  const about = to + what, times = pressed.filter((one) => one === about).length;
  const again = times ? `This was already ${isChoice ? 'chosen' : 'pressed'} ${times === 1 ? 'once' : `${times} times`}. ` : '';
  const asks = isTheirs ? `I stopped before ${what}, as you said.` : `Say yes if ${what} should be ${isChoice ? 'chosen' : 'pressed'}`;
  const frozenControls = sanitizeObservationControls(controls);
  return {
    step: deepCloneFreeze(step), about, buttonKey: check.actionSignature(step, target), targetOf: target?.of || '',
    ownerContext: normalizeTokens(target?.of || target?.cell?.row || '').join(' '),
    confirmSig: String(frozenControls?.[0]?.confirmSig ?? controls?.[0]?.confirmSig ?? ''),
    words: `${again}${doubts}${to}${made}${asks}`, heard: [], controls: frozenControls,
    pressed: target?.id, pressedControl: target ? deepCloneFreeze(target) : null,
  };
}

async function guardDone(ctx, job, step, about, signal) {
  const { fixes, screen: { controls } } = ctx;
  job.doneAnswer = typeof step?.text === 'string' ? step.text.trim() : '';
  if (step?.failed === true) return ((job.doneFailed = true), { ends: job.doneAnswer ? inOwnWords(job.doneAnswer) : 'I could not complete the request on this page.', isDone: false });
  const isUntold = Boolean(fixes.tell && !job.doneAnswer && isQuestion(job.written, fixes, job));
  const missingPage = fixes.careful && unopened(controls, job, step);
  if (missingPage) return { result: missingPage };
  const refusal = (fixes.careful || fixes.doneCheck) && careful.notTriedAgain(job.past);
  if (refusal && !job.refused.includes(refusal.place)) return (job.refused.push(refusal.place), (job.saidDone = true), { result: refusal.why });
  const unsaved = (fixes.careful || fixes.doneCheck) && job.acted && !job.unsaved && careful.notSaved(controls);
  if (unsaved) return ((job.unsaved = job.saidDone = true), { result: unsaved });
  if (fixes.doneCheck) {
    const openWhy = careful.checkBeforeDone(job, controls);
    if (openWhy) return ((job.saidDone = true), { result: openWhy });
  }
  const other = (fixes.careful || fixes.doneCheck) && !job.unchosen && meant.notChosen(controls, job.turnIntent || job.constraints ? job : (job.written || job.typed), job.past.slice(job.since));
  if (other) return ((job.unchosen = job.saidDone = true), { result: other });
  if (fixes.careful && job.acted && !(isUntold && !job.saidDone) && !(job.openTold.length && job.past.at(-1)?.held)) {
    const open = await openParts(ctx, job, signal);
    if (signal.aborted) return null;
    if (open) {
      job.saidDone = true;
      const isNew = open.some((part) => !job.openTold.includes(part));
      return (job.openTold.push(...open), isNew ? { result: careful.isStillOpen(open) } : { ends: FINISHED, isDone: true });
    }
  }
  const universalDone = (fixes.universalIntent || fixes.stateUndo) ? await guardUniversalDone(ctx, job, about, signal) : null;
  if (signal.aborted) return null;
  if (universalDone) return universalDone;
  if (fixes.careful && job.acted && !isUntold && !job.judged) {
    job.judged = true;
    const amiss = await judgePage(ctx, job, signal);
    if (signal.aborted) return null;
    if (amiss) return ((job.saidDone = true), { result: amiss });
    if (job.listed) return { ends: FINISHED, isDone: true };
  }
  if (job.refusedCommit && !job.acted) return { ends: reply.stoppedUnasked(job.refusedCommit), isDone: true };
  if (job.doneAnswer && (job.acted || isQuestion(job.written, fixes, job))) return { ends: inFull(job.doneAnswer, controls, fixes) || inOwnWords(job.doneAnswer), isDone: true };
  const didWork = job.past.some(({ held, result = '', said = '' }) => {
    const v = normalizeTokens(said)[0];
    return !held && v !== 'scroll' && v !== 'wait' && !normalizeTokens(result).join('_').startsWith('nothing_was_done');
  });
  const alreadySat = !job.acted && Boolean(job?.executionGraph && (job?.currentIntent?.goalKind === 'state_value' || (job?.currentIntent?.constraints?.length ?? 0) > 0) && job.executionGraph.verifyGoal?.({ intent: job.currentIntent, latestObs: job.latestObs })?.status === 'ALREADY_SATISFIED');
  if (fixes.doneCheck && !fixes.careful && didWork && !isUntold && !careful.shouldKeepSure(job)) return { ends: job.doneAnswer ? (inFull(job.doneAnswer, controls, fixes) || inOwnWords(job.doneAnswer)) : FINISHED, isDone: true };
  if (fixes.doneCheck && !job.acted && !alreadySat && !isUntold && !job.saidDone) return ((job.saidDone = true), { result: reply.NOTHING_DONE });
  if ((fixes.sure || isUntold) && !job.saidDone) return ((job.saidDone = true), { result: [isUntold && reply.NOT_TOLD, fixes.sure && reply.isAllDone(about, fixes, fixes.careful && job.judged)].filter(Boolean).join('; ') });
  if (fixes.empty && !fixes.sure && !job.acted && !alreadySat && !job.saidDone) return ((job.saidDone = true), { result: reply.NOTHING_DONE });
  return { ends: job.doneAnswer ? (inFull(job.doneAnswer, controls, fixes) || inOwnWords(job.doneAnswer)) : FINISHED, isDone: true };
}

function guardTell(ctx, job, step, about) {
  const { fixes, screen: { controls } } = ctx, rawTell = String(step?.text ?? '').trim();
  if (!rawTell || resolveQuestionIntent(job.written, job) === false) return { result: reply.UNREADABLE };
  const words = inFull(rawTell, controls, fixes);
  const names = missing(job.written, [...job.met, ...controls.flatMap(({ now, full }) => [now, full])]);
  const isEarly = !job.acted && wantsStep(job.written);
  const navRedirect = fixes.navigateFirst && !job.acted ? meant.tellRedirectFor(job.written, controls, job.past, rawTell) : '';
  const reasons = { nowhere: !words && reply.NOT_THERE, nobody: names.length && reply.nobodyBy(names), cut: Boolean(words && (words.endsWith('..') || words.endsWith('…'))) && reply.CUT_OFF, nav: navRedirect, early: isEarly && reply.isRestDone(about, fixes) };
  const why = Object.keys(reasons).find((one) => reasons[one] && !job.told.includes(one));
  const multiWords = !words && fixes.universalIntent ? check.groundedMultiTell(rawTell, controls) : '';
  const realWhy = multiWords ? Object.keys(reasons).find((one) => one !== 'nowhere' && reasons[one] && !job.told.includes(one)) : why;
  if (realWhy) return ((job.told = [...job.told, realWhy]), { result: reasons[realWhy] });
  return { ends: words || multiWords || inOwnWords(rawTell), isDone: true };
}

async function guardCommit(ctx, job, step, target, signal) {
  const { fixes, screen: { controls } } = ctx;
  if (fixes.asks && step.do === 'type' && target?.asks === true && !target?.personal && !target?.isPersonal) return { asks: question(ctx, job, step, target, []) };
  if (fixes.stays && !job.left && step.do === 'click' && target?.leaves) return ((job.left = true), { result: reply.leaving(target) });
  let big = fixes.asks && check.whatIsBig(step, step.goal || step.spot ? [...controls, asThing(step)] : controls, Boolean(fixes.strictSend), Boolean(fixes.gamePlay && job?.gameplay?.isActive?.(controls, job.__lastGameSample)));
  if (!big && fixes.asks && step.do === 'click' && target?.kind === 'link' && !target.leaves && !normalizeTokens(target.place ?? '').join('_').includes('number_of_a_page')) {
    const askText = typeof job?.askModelText === 'function' ? job.askModelText : (typeof ctx?.job?.askModelText === 'function' ? ctx.job.askModelText : null);
    if ((fixes.universalIntent || typeof ctx?.classifyRisk === 'function' || askText) && bare(job.typed || job.written || '') !== 'the job') {
      const runner = typeof ctx?.classifyRisk === 'function' || !askText ? ctx : (req, sig) => askText(req, sig);
      const info = await queryControlRiskInfo(runner, job, target, step, signal);
      if (signal?.aborted) return null;
      if (info.explicit && HIGH_CONTROL_RISKS.has(info.risk)) big = target;
    }
  }
  if (big && fixes.unasked && !job.warned && check.isUnasked(big, job.written, job, step)) return ((job.warned = true), (job.refusedCommit = big), { result: reply.notAsked(big) });
  const last = fixes.submit && (big || (check.finishes(step, controls, job.written) && check.targetsOf(step, controls)[0]));
  const buttonName = last ? buttonOf(step, controls, last) : '';
  const strictTexts = fixes.strictSend ? [...new Set([job.written, job.inEnglish, ...(job.rawUtterances ?? [])].filter(Boolean))] : [job.written, job.inEnglish];
  const latest = fixes.strictSend ? job.rawUtterances?.at(-1) || job.written : '';
  if (fixes.strictSend && last && job.declinedButtons?.has(check.actionSignature(step, last))) return { result: reply.declinedBefore(last) };
  const reasons = last ? await checked(ctx, job, last, signal) : [];
  if (signal.aborted) return null;
  if (reasons.length && fixes.mends && !job.checked) return ((job.checked = true), { result: reply.notPressed(reasons) });
  const parsedTi = parseTurnIntent(job?.turnIntent ?? job?.intentIr?.turnIntent);
  const isTheirs = (words) => isLeft(words, buttonName, Boolean(fixes.strictSend), job);
  const overridden = fixes.strictSend && (job.waited || (!parsedTi && check.isExplicitCommitOverride(latest, buttonName)));
  if (last && fixes.leaves && !job.waited && !overridden && (parsedTi ? parsedTi.withholds_commit === true : strictTexts.some(isTheirs))) return ((job.waited = true), { ends: question(ctx, job, step, big, reasons, true).words, code: 'withholds_commit' });
  const jobKey = job.typed || job.written || '';
  if (fixes.strictSend && big && !job.waited && check.isUnaskedCommit(big, strictTexts, job, step)) {
    job.refusedCommit = big;
    return job.warnedCommitFor !== jobKey ? ((job.warnedCommitFor = jobKey), { result: reply.notAskedCommit(big) }) : { ends: job.acted ? FINISHED : reply.stoppedUnasked(big), isDone: true };
  }
  return big || reasons.length ? { asks: question(ctx, job, step, big, reasons) } : null;
}

export async function heldStep(ctx, job, rawStep, said, signal) {
  const { fixes, screen: { controls } } = ctx, about = { controls, past: job.past };
  if (!rawStep) return { result: reply.UNREADABLE };
  const step = normalizeActionStep(rawStep);
  check.canonicalizePointStep(step, controls, true);
  if (step.blockedReason) return { result: step.blockedReason };
  if (step.do === 'done') return guardDone(ctx, job, { ...rawStep, ...step }, about, signal);
  if (step.do === 'tell') return guardTell(ctx, job, step, about);
  const doubt = fixes.careful && (doubted(controls, job, step, said, fixes) || unopened(controls, job, step));
  if (doubt) return { result: doubt };
  if (fixes.domCheck) {
    const checkedDom = check.domCheckStep(job.typed || job.written, controls, step);
    if (checkedDom) return { result: checkedDom.result };
  }
  const [target, lately, jobArg] = [aimed(controls, step), job.past.slice(job.since), job.turnIntent || job.constraints ? job : (job.typed || job.written)];
  const isOpen = job.past.slice(job.past.findLastIndex(({ held }) => !held) + 1).some(({ result }) => normalizeTokens(result).join('_').startsWith('not_done_yet'));
  if (fixes.careful) {
    const came = !isOpen && meant.cameInstead(step, controls, lately, jobArg);
    if (came?.isTurned) return { result: came.why };
    const back = careful.takesBack(job.past, step, said, jobArg, target);
    if (back && (!isHeldFor(job.past, back.why) || (back.isSure && !isOpen))) return { result: back.why };
  }
  if (fixes.doneCheck && !fixes.careful) {
    const came = !isOpen && meant.cameInstead(step, controls, lately, jobArg);
    if (came?.isTurned) return { result: came.why };
    const backDone = careful.takesBack(job.past, step, said, jobArg, target);
    if (backDone && (!isHeldFor(job.past, backDone.why) || (backDone.isSure && !isOpen))) return { result: backDone.why };
    const doneAlready = !(target?.asks && fixes.strictSend) && meant.workedAlready(said, lately, jobArg);
    if (doneAlready && !isHeldFor(job.past, doneAlready)) return { result: doneAlready };
  }
  const { isToggled, isOn } = fixes.careful && step.spot && !careful.wantsTwice(jobArg) ? careful.marksAt(lately, step, said) : {};
  if (isToggled && isOn && !isOpen) return { result: 'nothing was done: that spot was already switched on; if nothing else is left to do, say that the job is done' };
  if (fixes.twice && !isToggled && reply.isInVain(lately, said, fixes)) return fixes.stuck && step.do !== 'wait' && reply.isStuck(lately, said) ? { ends: STUCK } : { result: reply.refused(step, about, fixes) };
  if (step.unsupported || step.do === 'drag' || step.do === 'zoom') {
    const ops = ctx.screen?.supportedOps?.(fixes) ?? ctx.task?.supportedOps?.(fixes);
    if (step.unsupported || (ops ? !ops.includes(step.do) : !fixes.dragZoom)) return { result: step.blockedReason || `nothing was done: ${step.do} is not supported here` };
  }
  if (reply.isSurfaceStep(step) || (fixes.multiTab && step.do === 'click')) {
    const heldSurface = reply.guardSurfaceOrCrossSiteStep(ctx, job, step, target);
    if (heldSurface !== undefined) return heldSurface;
  }
  if (typeof step.on === 'string') return { result: reply.notListed(step.on, controls) + (fixes.careful ? careful.stoodOn([step.on], job.past, controls) : '') };
  return guardUniversalCommit(ctx, job, step, target, said, signal);
}

function appendHeldAskQuestion(ctx, job, step, target, controls, extra = {}) {
  const q = question({ ...ctx, screen: { ...ctx.screen, controls } }, job, step, target, [], false);
  const [graph, obs] = [job?.executionGraph, job?.latestObs];
  const proposal = graph?.appendProposal?.({ turnId: `${job.jobId}:r${job.taskRevision}`, intentId: job.currentIntent?.intentId, sourceObsId: obs?.obsId, proposedStep: step, said: told(step, controls, ctx.fixes) });
  const qId = String(extra.questionId || `q_${proposal?.proposalId || Date.now()}`);
  const dec = proposal && graph?.appendDecision?.(authorizeOperation({ proposal, intent: job.currentIntent, observation: obs, graph, requiresApproval: true, questionId: qId, taskRevision: job.taskRevision, screen: ctx.screen, fixes: ctx.fixes }));
  const reqScope = extra.requiredCommitScope || (dec?.operation?.isCommit !== false ? 'submit_or_pay' : 'cart_or_draft');
  const binding = dec?.approvalBinding ? Object.freeze({ ...dec.approvalBinding, questionId: qId, requiredCommitScope: reqScope }) : (extra.fallbackBinding ?? null);
  return (job.asks = Object.freeze({ ...q, ...(extra.authorizedCrossOrigin && { authorizedCrossOrigin: true }), questionId: qId, approvalBinding: binding, requiredCommitScope: reqScope }));
}

export function bindDuplexHeldQuestion(curJob, ctx, out, noteFn = null) {
  if (!curJob || curJob.asks || out?.status !== 'held' || ctx?.fixes?.asks === false) return null;
  const dec = curJob.executionGraph?.decisions?.().findLast((d) => d.verdict === 'held');
  const controls = curJob.latestObs?.controls ?? sanitizeObservationControls(ctx?.screen?.controls ?? []);
  const step = dec?.operation?.step ? { ...dec.operation.step } : { do: 'click' };
  const lid = String(dec?.operation?.targetSpec?.localControlId ?? step.on ?? '');
  const target = controls.find((c) => c && [String(c.id ?? ''), String(c.tag ?? ''), String(c.n ?? '')].includes(lid)) ?? aimed(controls, step) ?? { kind: 'button', name: 'Submit', asks: true };
  const q = question({ ...ctx, screen: { ...ctx.screen, controls } }, curJob, step, target, [], false);
  const qId = String(dec?.approvalBinding?.questionId || q.questionId || `q_${dec?.decisionId || Date.now()}`);
  const reqScope = dec?.operation?.isCommit !== false ? 'submit_or_pay' : 'cart_or_draft';
  curJob.asks = Object.freeze({ ...q, questionId: qId, approvalBinding: dec?.approvalBinding ? Object.freeze({ ...dec.approvalBinding, questionId: qId, requiredCommitScope: reqScope }) : null, requiredCommitScope: reqScope });
  return (noteFn?.('waiting', { ending: curJob.asks.words }), curJob.asks);
}

export function resolveAgreedYesOrReask(ctx, job, asked, controls) {
  if (!asked || !isConfirmSourceSame(asked.controls)) return { agreedYes: null, reaskWords: '' };
  const [liveSig, restless] = [String(controls?.[0]?.confirmSig ?? ''), restlessClockIds(asked.controls, controls, asked.pressed)];
  const sigOk = !asked.confirmSig || (Boolean(liveSig) && areConfirmSigsEquivalent(asked.controls, controls, restless, asked.pressed, asked.confirmSig, liveSig));
  if (sigOk && isSame(asked.controls, controls, asked.pressed)) {
    const agreedYes = liveSig && asked.confirmSig && liveSig !== asked.confirmSig ? Object.freeze({ ...asked, confirmSig: liveSig, ...(asked.approvalBinding && { approvalBinding: Object.freeze({ ...asked.approvalBinding, confirmSig: liveSig }) }) }) : asked;
    return { agreedYes, reaskWords: '' };
  }
  const step = { ...(asked.step ?? {}) };
  const liveTarget = controls.find((c) => (asked.pressed != null && c.id === asked.pressed) || (step.on != null && c.n === step.on)) ?? aimed(controls, step);
  if (!liveTarget || ctx?.fixes?.asks === false) return { agreedYes: null, reaskWords: '' };
  return { agreedYes: null, reaskWords: appendHeldAskQuestion(ctx, job, step, liveTarget, controls, { authorizedCrossOrigin: asked.authorizedCrossOrigin, requiredCommitScope: asked.requiredCommitScope }).words };
}

export const stampConfirmedDriverStep = (screen, job, step, agreedYes, index) => {
  if (!agreedYes || index !== 0) return step;
  const stamped = { ...step, ...(agreedYes.confirmSig && !step?.__expectedConfirmSig && { __expectedConfirmSig: agreedYes.confirmSig }), ...(agreedYes.authorizedCrossOrigin && { __authorizedCrossOrigin: true }) };
  return bindStepPlanSource(screen, job, stamped, agreedYes.source);
};

export const isStaleOrInterceptedOutcome = (outcome, receipt) => Boolean(
  outcome?.code === 'STALE_CONFIRM_STATE' || outcome?.code === 'INTERCEPTED_COMMIT' ||
  outcome?.driverReceipt?.code === 'STALE_CONFIRM_STATE' || outcome?.driverReceipt?.code === 'INTERCEPTED_COMMIT' ||
  outcome?.approvalStale === true || outcome?.driverReceipt?.approvalStale === true || receipt?.stateDelta?.approvalStale === true ||
  outcome?.interceptedCommit === true || outcome?.driverReceipt?.interceptedCommit === true || receipt?.stateDelta?.interceptedCommit === true,
);

export function reaskAfterInterceptOrMismatch(ctx, job, step, auth, outcome, receipt, controls, agreedYes = null) {
  const [ab, db] = [agreedYes?.approvalBinding, auth?.decision?.approvalBinding];
  if (ab && db && ((ab.surfaceKey && db.surfaceKey && ab.surfaceKey !== db.surfaceKey) || (ab.envInstanceId && db.envInstanceId && ab.envInstanceId !== db.envInstanceId))) return '';
  const mismatch = Boolean(agreedYes && auth?.decision?.verdict === 'refused' && auth?.decision?.reason === 'approval_binding_mismatch');
  if ((!mismatch && !isStaleOrInterceptedOutcome(outcome, receipt)) || ctx?.fixes?.asks === false) return '';
  const dr = outcome?.driverReceipt ?? null;
  const target = outcome?.interceptedControl ?? dr?.interceptedControl ?? controls.find((c) => (agreedYes?.pressed != null && c.id === agreedYes.pressed) || (step?.on != null && c.n === step.on)) ?? aimed(controls, step) ?? { kind: 'button', name: outcome?.interceptedLabel || dr?.interceptedLabel || 'Submit', asks: true };
  return appendHeldAskQuestion(ctx, job, normalizeActionStep(step), target, controls, { authorizedCrossOrigin: agreedYes?.authorizedCrossOrigin, requiredCommitScope: agreedYes?.requiredCommitScope || 'submit_or_pay', fallbackBinding: auth?.decision?.approvalBinding ?? null }).words;
}
