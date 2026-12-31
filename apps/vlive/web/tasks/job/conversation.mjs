// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Mid-job speech, standing projection, and typed confirmation handling with zero natural-language word lists and script-accurate language routing.
import { isConfirmedTurnIntent } from '../../lib/intent_cues.mjs';
import { VERIFICATION_STATUS } from '../../lib/records.mjs';
import { agreement, dictating, joined, moments, talk, translating, writeDown as writeDownPrompt } from '../../models/index.mjs';
import { recordConfirmationIntent } from './execution_graph.mjs';
const [fastFirstListen, fastFirstWritten] = [async () => '', async () => ({ asSaid: '', written: '', inEnglish: '' })];
import { bindDuplexHeldQuestion } from './guard.mjs';
import { detectWritingScripts, digits, inferLanguageFromScripts, isChineseScript, isOtherScript, isSameLanguage } from './spoken.mjs';
import { normalizeActionStep, told } from './steps.mjs';
import { goesOn, hasTrailingContinuationPunct, isUnfinished, pointsBack } from './talk.mjs';
import { normalizeCodeSwitchedWritten } from './universal_intent.mjs';
import { mapTurnActToTalkKind, parseTurnIntent, queryTurnIntent, withPriorTurnContext } from './words.mjs';

const MOST_TOKENS = 220;
const STOPPED = 'I stopped. Say “go on”, or what to do instead.';
export const NO_ANSWER = 'I stopped here because no answer came. Please say it again.';

const text = (words) => ({ type: 'text', text: words });

function isStepJson(raw) {
  const s = String(raw ?? '');
  const i = s.indexOf('{');
  return i >= 0 && s.slice(i + 1).trimStart().startsWith('"');
}

// A yes grants only its own scope: `cart_or_draft` never approves a pending `submit_or_pay` question (`presets-06`),
// while an unmodified confirmation reply with `authorized_commit: 'none'` is accepted when unambiguous (`N13`).
const isTurnIntentConfirmed = (ti, asks = null) => isConfirmedTurnIntent(ti, asks?.requiredCommitScope || 'submit_or_pay');

function offlineWireBoolean(typed) {
  let s = String(typed ?? '').trim().toLowerCase();
  while (s.length && (s.endsWith('.') || s.endsWith('!'))) s = s.slice(0, -1).trim();
  return s === 'yes' ? true : s === 'no' ? false : null;
}

export function describeStopWithPriorCommit(graph, hasOpenQuestion = false, prefix = 'I stopped') {
  if (hasOpenQuestion || !graph) return '';
  const decisions = typeof graph.decisions === 'function' ? graph.decisions() : [];
  const active = typeof graph.activeAttempts === 'function' ? graph.activeAttempts() : [];
  const commitDecs = decisions.filter((d) => d?.verdict === 'authorized' && d?.operation?.isCommit);
  if (!commitDecs.length) return '';
  const dispatches = typeof graph.dispatches === 'function' ? graph.dispatches() : [];
  const receipts = typeof graph.receipts === 'function' ? graph.receipts() : [];
  const opIds = new Set(commitDecs.map((d) => d.operationId));
  const decIds = new Set(commitDecs.map((d) => d.decisionId));
  const commitDisps = dispatches.filter((d) => opIds.has(d.operationId) || decIds.has(d.decisionId));
  const hasActive = active.some((a) => opIds.has(a?.operationId) || decIds.has(a?.decisionId));
  if (!commitDisps.length && !hasActive) return '';
  const effRcpts = commitDisps.map((d) =>
    (typeof graph.deriveAttemptEvidence === 'function' ? graph.deriveAttemptEvidence(d.attemptId)?.receipt : null)
    ?? receipts.findLast((r) => (d.attemptId && r.attemptId === d.attemptId) || (!d.attemptId && r.operationId === d.operationId))
    ?? null,
  );
  const hasOk = effRcpts.some((r) => r?.status === 'ok');
  const hasUnresolved = hasActive || effRcpts.some((r) => !r || r.status === 'unknown' || r.status === 'pending');
  if (hasUnresolved) return `${prefix}, though an earlier button may already have been pressed. Please check the page.`;
  return hasOk ? `${prefix}, though an earlier button had already been pressed. Please check the page.` : '';
}

export function buildAgentStanding(job, endedText) {
  if (!job) return null;
  const isPlainDone = job.ending === endedText || job.ending === 'Done, as far as I can see. Please look at the page.';
  const vStatus = job.verification?.status ?? '';
  const unv = [VERIFICATION_STATUS.CONFIRMED_FAILURE, VERIFICATION_STATUS.UNKNOWN, VERIFICATION_STATUS.ATTEMPTED_UNVERIFIED, VERIFICATION_STATUS.REFUSED].includes(vStatus);
  const submitted = job.pressed.length || unv ? [] : (job.executionGraph?.decisions() ?? []).filter((d) => d.verdict === 'authorized' && d.operation?.isCommit).flatMap((d) => {
    const ev = job.executionGraph.deriveOperationEvidence(d.operationId);
    return ev.dispatches.length && ev.receipt?.status === 'ok' ? [`${d.operation.said || d.operation.actionKind} (${ev.receipt.stateDelta?.prose || ev.receipt.code})`] : [];
  });
  const metaList = Array.isArray(job.pressedMeta) ? job.pressedMeta : [];
  const pressed = job.pressed.map((about, idx) => {
    const st = metaList[idx]?.status ?? '';
    if (st === 'refused' || st === 'noop') return `${about} (nothing changed)`;
    if (st === 'unknown' || unv) return `${about} (it is not known whether this was done)`;
    return `${about} (the page changed)`;
  });
  return {
    job: job.typed || job.written || job.asSaid || '', state: job.state, ending: job.ending, verificationStatus: vStatus,
    question: job.asks?.words ?? '', answer: job.state === 'done' && job.ending && !isPlainDone ? job.ending : '',
    steps: job.past.map(({ said, result }) => `${said} (${result})`), pressed, submitted, waited: Boolean(job.waited),
  };
}

export function carryPressedToNextJob(prevJob, nextJob) {
  if (prevJob?.pressed?.length && prevJob.state !== 'done' && nextJob) {
    nextJob.pressed = [...prevJob.pressed];
    if (Array.isArray(prevJob.pressedMeta)) nextJob.pressedMeta = [...prevJob.pressedMeta];
  }
  return nextJob;
}

export const formatNoAnswerEnding = (job, noAnswerText) =>
  job?.pressed?.length ? `I stopped here because no answer came after pressing ${job.pressed.at(-1)}. Please check the page before trying again.` : noAnswerText;

export function resolveFinalizeWithFailedTurn(job, rawEnding, endedText, finalizeFn) {
  const res = finalizeFn(job, rawEnding, endedText);
  const graph = job?.executionGraph;
  const isPlainEnded = res?.ending === endedText || res?.ending === 'Done, as far as I can see. Please look at the page.';
  if (!graph || !isPlainEnded) return res;
  const failedOnly = typeof graph.hasFailedOnlyTurn === 'function'
    ? graph.hasFailedOnlyTurn()
    : (graph.dispatches().length > 0 && graph.receipts().length > 0 && !graph.receipts().some((r) => r.status === 'ok'));
  if (!failedOnly) return res;
  const v = job.verification;
  const msg = v?.message && v.status !== VERIFICATION_STATUS.CONFIRMED_SUCCESS && v.status !== VERIFICATION_STATUS.ALREADY_SATISFIED
    ? v.message
    : 'The requested action could not be completed.';
  return { ending: msg, state: 'halted' };
}

export function recordBurstSubsteps(ctx, job, burstOut, controls, fixes, noteFn) {
  let added = 0;
  for (const item of Array.isArray(burstOut?.results) ? burstOut.results : []) {
    if (!item?.step) continue;
    const subSaid = item.decision?.operation?.said || told(item.step, controls, fixes);
    if (item.aborted) {
      if (item.decision?.verdict === 'held' && item.decision?.reason === 'awaiting_authorization' && fixes?.asks !== false) {
        const q = bindDuplexHeldQuestion(job, ctx, { status: 'held', reason: 'awaiting_authorization' });
        if (q) return { added, askWords: q.words };
      }
      const resText = `nothing was done: ${item.decision?.reason || 'blocked'}`;
      job.past.push({ said: subSaid, result: resText, held: true }); noteFn?.('held', { does: `${subSaid} (${resText})` }); added += 1; break;
    }
    const [resText, held] = [String(item.outcome?.result ?? 'the page changed'), ['refused', 'held', 'hold'].includes(item.outcome?.receiptStatus)];
    if (!held) job.acted ||= ['click', 'type', 'key', 'hover'].includes(item.step.do);
    job.past.push({ said: subSaid, result: resText, held }); noteFn?.(held ? 'held' : 'step', { does: `${subSaid} (${resText})` }); added += 1;
  }
  return { added, askWords: '' };
}

export function recordDuplexActOutcome(ctx, job, call, out, controls, fixes, noteFn) {
  const askedQ = bindDuplexHeldQuestion(job, ctx, out, noteFn);
  const raw = typeof call?.argsJson === 'string' ? (() => { try { return JSON.parse(call.argsJson); } catch { return null; } })() : (call?.arguments ?? call);
  const step = raw?.do ? normalizeActionStep({ ...raw, ...(raw.k !== undefined && { key: raw.k }), ...(raw.ms !== undefined && { holdMs: raw.ms }), ...(raw.btn !== undefined && { button: raw.btn }) }) : null;
  if (step && !askedQ && out?.result !== 'aborted') {
    const [said, held, res] = [told(step, controls ?? [], fixes), out?.ok === false || out?.status === 'refused' || out?.status === 'held', String(out?.result ?? out?.status ?? 'ok')];
    if (!held) job.acted ||= ['click', 'type', 'key', 'hover', 'drag'].includes(step.do);
    job.past.push({ said, result: res, held }); noteFn?.(held ? 'held' : 'step', { does: `${said} (${res})` });
  }
  return askedQ;
}

export function routeSpokenScript(asSaid = '', inEnglish = asSaid) {
  const [own, english] = [digits(asSaid), digits(inEnglish)];
  const scripts = detectWritingScripts(asSaid || own);
  const lang = inferLanguageFromScripts(asSaid || own, 'und');
  const isChinese = isChineseScript(own);
  const hasNonLatinNonZh = [...scripts].some((s) => s !== 'Latin' && s !== 'Han') || (scripts.has('Han') && !isChinese);
  const isOne = own === english || isChinese || (!hasNonLatinNonZh && isSameLanguage(own, english));
  const resolvedLang = lang !== 'und' ? lang : isOne ? 'en' : 'und';
  return { own, english, language: resolvedLang, isChinese, isOne };
}

export const asWritten = (asSaid = '', written = asSaid, inEnglish = written) => ({ asSaid, written, inEnglish });
const withTyped = (words, typed) => asWritten(...Object.values(words).map((one) => [one, typed].filter(Boolean).join(' ')));

const situation = ({ asSaid, asks, state, past, midAside }, { typed, continued }) => {
  const isNew = state === 'running' && continued && !asks && !past.length;
  return { job: asSaid || moments.UNWRITTEN, asked: asks?.words, state: isNew ? 'new' : state, typed, midAside };
};

const asAudio = ({ sound }) => ({ sound, silent: !sound.length });

function noted(ctx, [asSaid, inEnglish = asSaid], signal) {
  const { own, english, isOne } = routeSpokenScript(asSaid, inEnglish);
  const baseWritten = isOne ? own : english;
  const written = (ctx.fixes?.universalIntent || ctx.fixes?.stateUndo) ? normalizeCodeSwitchedWritten(baseWritten, english) : baseWritten;
  if (!signal.aborted) ctx.note('written', { words: asSaid, digits: written });
  return asWritten(isOne || !asSaid ? written : asSaid, written, english);
}

async function written(ctx, sound, signal) {
  if (ctx.fixes?.fastFirst) {
    return fastFirstWritten(ctx, sound, signal, { dictating, translating, writeDownPrompt, talk, moments, isOtherScript, digits, noted, MOST_TOKENS });
  }
  const ask = async ({ read: readAs = String, ...question }) => {
    const answer = await ctx.put({ ...question, sound, maxTokens: MOST_TOKENS }, signal);
    return answer && !isStepJson(answer) ? readAs(answer).trim() : '';
  };
  if (!ctx.fixes.tongue) return noted(ctx, [await ask({ after: [text(writeDownPrompt('English'))] })], signal);
  return noted(ctx, await Promise.all([ask(dictating()), ask(translating)]), signal);
}

export async function writeDown(ctx, job, signal) {
  const words = job.typed ? asWritten(job.typed) : await written(ctx, job.sound, signal);
  if (!signal.aborted) {
    const { language } = routeSpokenScript(words.asSaid || words.written, words.inEnglish || words.written);
    Object.assign(job, words, { language });
    if (job.sound?.__mgTurnIntent) job.turnIntent ??= job.sound.__mgTurnIntent;
    const list = (job.rawUtterances ??= []);
    for (const one of [words.asSaid, words.written, words.inEnglish]) if (one && !list.includes(one)) list.push(one);
  }
}

export async function agreed(ctx, asked, typed, signal, extra = {}) {
  const hasClassifier = typeof ctx?.classifyIntent === 'function';
  const canPut = typeof ctx?.put === 'function' && ctx?.hasChat !== false;
  const useIntent = hasClassifier || (canPut && Boolean(ctx?.fixes?.universalIntent));
  if (typed !== undefined && String(typed).trim()) {
    const cleanTyped = String(typed).trim();
    const wireBool = !hasClassifier ? offlineWireBoolean(cleanTyped) : null;
    if (wireBool !== null) return wireBool;
    if (useIntent) {
      const ti = await queryTurnIntent(ctx, cleanTyped, { state: 'confirm', asked: asked?.words, priorJob: extra?.priorJob, extended: Boolean(ctx?.fixes?.universalIntent) }, signal);
      if (ti) {
        if (extra?.said) extra.said.turnIntent = ti;
        ctx?.note?.('agreed', { answer: ti.turn_act });
        return isTurnIntentConfirmed(ti, asked);
      }
    }
    if (!canPut) return false;
    const reqScope = asked?.requiredCommitScope || 'submit_or_pay';
    const { instructions, ...parts } = agreement.question({ asked: asked?.words ?? '', typed: cleanTyped });
    const answer = await ctx.put({ silent: true, instructions, requiredCommitScope: reqScope, ...parts }, signal);
    const directTi = parseTurnIntent(answer);
    if (directTi) {
      if (extra?.said) extra.said.turnIntent = directTi;
      ctx?.note?.('agreed', { answer });
      return isTurnIntentConfirmed(directTi, asked);
    }
    const choice = typeof agreement.read === 'function' ? agreement.read(answer, { requiredCommitScope: asked?.requiredCommitScope }) : answer?.trim();
    ctx?.note?.('agreed', { answer });
    if (choice === 'yes') return true;
    if (choice === 'not_yes') return false;
    const talkKind = typeof talk?.read === 'function' ? talk.read(answer) : undefined;
    if (talkKind === 'go_on') return true;
    if (talkKind && extra?.said) extra.said.preReadTalk = answer;
    return false;
  }
  const spokenText = asked?.transcript || extra?.said?.transcript || '';
  if (spokenText && (useIntent || canPut)) {
    const ti = await queryTurnIntent(ctx, spokenText, { state: 'confirm', asked: asked?.words, priorJob: extra?.priorJob, extended: Boolean(ctx?.fixes?.universalIntent) }, signal);
    if (ti) {
      if (extra?.said) extra.said.turnIntent = ti;
      ctx?.note?.('agreed', { answer: ti.turn_act });
      return isTurnIntentConfirmed(ti, asked);
    }
  }
  if (!canPut) return false;
  const reqScope = asked?.requiredCommitScope || 'submit_or_pay';
  const { instructions, ...parts } = agreement.question({ asked: asked?.words ?? '' });
  const answer = await ctx.put({ sound: asked?.heard ?? [], instructions, requiredCommitScope: reqScope, ...parts }, signal);
  const directTi = parseTurnIntent(answer);
  if (directTi) {
    if (extra?.said) extra.said.turnIntent = directTi;
    ctx?.note?.('agreed', { answer });
    return isTurnIntentConfirmed(directTi, asked);
  }
  const choice = typeof agreement.read === 'function' ? agreement.read(answer, { requiredCommitScope: asked?.requiredCommitScope }) : answer?.trim();
  ctx?.note?.('agreed', { answer });
  if (choice === 'yes') return true;
  if (choice === 'not_yes' || !answer) return false;
  const talkKind = typeof talk?.read === 'function' ? talk.read(answer) : undefined;
  if (talkKind === 'go_on') return true;
  if (talkKind && extra?.said) { extra.said.preReadTalk = answer; return false; }
  if (!useIntent) return false;
  const ti = await queryTurnIntent(ctx, answer, { state: 'confirm', asked: asked?.words, priorJob: extra?.priorJob, extended: Boolean(ctx?.fixes?.universalIntent) }, signal);
  if (ti && extra?.said) extra.said.turnIntent = ti;
  return isTurnIntentConfirmed(ti, asked);
}

async function meant(ctx, job, said, signal) {
  if (!job.written) await writeDown(ctx, job, signal);
  if (signal.aborted) return undefined;
  if (said.turnIntent || ((ctx.fixes?.universalIntent || typeof ctx?.classifyIntent === 'function') && (said.typed || said.transcript))) {
    const ti = said.turnIntent ?? (await queryTurnIntent(ctx, said.typed || said.transcript, { state: job.asks ? 'confirm' : job.state, asked: job.asks?.words, priorJob: job.written, extended: Boolean(ctx.fixes?.universalIntent) }, signal));
    said.turnIntent = ti;
    const contradictedConfirm = Boolean(ti?.turn_act === 'confirm_yes' && (ti.withholds_commit || ti.uncertain || ti.confirmed === false || ti.stopBeforeCommit));
    const mapped = contradictedConfirm ? (ti.uncertain ? 'else' : (job.asks ? 'stop' : 'change')) : mapTurnActToTalkKind(ti, job);
    if (mapped) {
      if (!signal.aborted) ctx.note('talk', { wants: mapped, text: ti.turn_act });
      return mapped;
    }
  }
  let answer = said.preReadTalk;
  if (answer !== undefined) delete said.preReadTalk;
  else answer = await ctx.put({ ...talk.question(situation(job, said)), ...asAudio(said) }, signal);
  const kind = talk.read(answer);
  if (!signal.aborted) ctx.note('talk', { wants: kind, text: answer });
  if ((ctx.fixes?.universalIntent || ctx.fixes?.stateUndo) && kind === 'go_on' && !job.asks && job.state === 'done' && (said.typed || said.sound?.length)) {
    return 'change';
  }
  return kind === 'else' && said.continued && talk.isToPage(answer) ? 'change' : kind;
}

async function changed(ctx, job, said, signal) {
  const ask = async (asSaid) => {
    const question = joined.question({ ...situation({ ...job, asSaid }, said), state: job.state });
    const raw = (await ctx.put({ ...question, ...asAudio(said) }, signal))?.trim() ?? '';
    if (raw && !isStepJson(raw)) return raw;
    const delta = String(said.typed || said.transcript || said.sound?.__mgTranscript || '').trim();
    return delta && !isStepJson(delta) ? `${asSaid} (${delta})`.trim() : '';
  };
  return noted(ctx, await Promise.all([...new Set([job.asSaid, job.written])].map(ask)), signal);
}

function rest(job, ending, isStop = false) {
  Object.assign(job, { state: isStop || ending === STOPPED ? 'stopped' : 'halted', ending, asks: null });
  return ending;
}

export async function listen(ctx, job, said, signal) {
  const { asks, state } = job;
  if (asks) {
    const yes = !(said.typed && said.sound.length) && (await agreed(ctx, asks, said.typed, signal, { priorJob: job.written, said }));
    if (signal.aborted) return '';
    if (yes) {
      if (said.turnIntent) recordConfirmationIntent(job, said.turnIntent);
      [job.asks, job.isLast] = [null, false];
      ctx.clearSaid();
      return ctx.work(job, signal, { asked: asks });
    }
  }
  if (ctx.fixes?.fastFirst && !asks && !job.written && !job.past?.length) {
    return fastFirstListen(ctx, job, said, signal, { written, meant, rest, asWritten, STOPPED, NO_ANSWER });
  }
  const whole = said.continued && !said.typed && !job.changed ? [...job.sound, ...said.sound] : null;
  const [heardKind, words] = await Promise.all([meant(ctx, job, said, signal), whole ? written(ctx, whole, signal) : asWritten()]);
  const fullIntent = said.turnIntent ?? undefined;
  const trimmedFirst = String(job.written ?? '').trim();
  const closedFirst = ['.', '!', '?', '。', '！', '？'].includes(trimmedFirst.at(-1)) ? trimmedFirst : `${trimmedFirst}.`;
  const stopContinues = fullIntent
    ? goesOn(job.written, words.written, fullIntent)
    : goesOn(hasTrailingContinuationPunct(job.written) ? job.written : closedFirst, words.written);
  const isApart = heardKind === 'stop' ? !stopContinues : heardKind === 'else' && !isUnfinished(job.written);
  const isPart = said.continued && Boolean(heardKind) && !isApart;
  const controlNames = ctx.fixes.midAside ? ctx.namesOn(ctx.screen.controls ?? []) : [];
  const rescued = ctx.fixes.midAside && heardKind === 'else' && !said.continued && talk.isAdditionToPage(job.lastTalk, { utterance: said.typed, controlNames });
  const forcedAside = ctx.fixes.midAside && !said.continued && said.typed && talk.isRoomAside(said.typed, controlNames);
  let kind = forcedAside ? 'else' : isPart || rescued ? 'change' : heardKind;
  const isMixed = Boolean(said.typed && said.sound.length);
  const heard = kind === 'new' && said.sound.length ? await written(ctx, said.sound, signal) : asWritten();
  const itself = kind === 'new' ? withTyped(heard, said.typed) : asWritten();
  if (!said.turnIntent && pointsBack(itself)) kind = 'change';
  const isUnwritten = kind === 'change' && !job.written && !said.typed;
  const both = whole ?? (isUnwritten ? [...job.sound, ...said.sound] : null);
  if (kind === 'change' && !job.written && said.typed) kind = 'new';
  const now = kind === 'change' && !both ? await changed(ctx, job, said, signal) : words;
  if (signal.aborted) return '';
  if (ctx.fixes.strictSend && asks?.buttonKey) {
    const switchedRow = kind === 'change' && Boolean(asks.targetOf) && !String(now.written || said.typed || '').toLowerCase().includes(asks.targetOf.toLowerCase());
    if (kind === 'stop' || switchedRow) (job.declinedButtons ??= new Set()).add(asks.buttonKey);
  }
  ctx.clearSaid();
  job.isLast = kind === 'change' || (kind === 'else' && said.continued);
  const clearAskHeard = () => { if (job.asks?.heard?.length) job.asks = Object.freeze({ ...job.asks, heard: Object.freeze([]) }); };
  switch (kind) {
    case 'stop':
      return state === 'done' ? job.ending : rest(job, describeStopWithPriorCommit(job.executionGraph, Boolean(asks), 'I stopped') || STOPPED, true);
    case 'else':
      return asks ? ((ctx.fixes.midAside && clearAskHeard()), job.asks.words) : state === 'running' ? ctx.work(job, signal, { resumed: true }) : job.ending;
    case 'go_on':
      if (asks) clearAskHeard();
      if (asks || state === 'done') return asks ? job.asks.words : job.ending;
      job.since = job.past.length;
      return ctx.work(job, signal);
    case 'change':
      if (both) job.sound = both;
      else if (!now.written) return rest(job, NO_ANSWER);
      else {
        if (said.typed) (job.rawUtterances ??= []).push(said.typed);
        if (asks?.buttonKey && !asks.targetOf) job.declinedButtons?.delete(asks.buttonKey);
        if (job.typed || said.typed) Object.assign(job, { typed: now.asSaid, sound: [] });
        else job.sound = [...job.sound, ...said.sound];
        Object.assign(job, { asks: null, changed: true, since: job.past.length });
      }
      Object.assign(job, { turnIntent: undefined, turnIntentFor: undefined, commitConsumed: false, warnedRepeatCommit: false, hadCommitAsk: false, commitAskBase: undefined, undoneCartRemove: false, changeFromAsk: Boolean(asks), warnedPostChangeFor: -1, commitBase: job.pressed?.length ?? 0 });
      return ctx.start(job, signal, now);
    case 'new': {
      const ti = ctx.fixes?.universalIntent && job.written && itself.written
        ? (said.turnIntent ?? (await queryTurnIntent(ctx, itself.asSaid || itself.written, { state: 'new', priorJob: job.written, inEnglish: itself.inEnglish, extended: true }, signal)))
        : said.turnIntent;
      if (signal.aborted) return '';
      const nextWords = ti?.references_prior_turn && job.written ? withPriorTurnContext(itself, job.written) : itself;
      const fresh = ctx.replaceJob(isMixed || nextWords !== itself ? (said.typed || isMixed ? nextWords.asSaid : '') : said.typed, isMixed ? [] : said.sound);
      if (ti) Object.assign(fresh, { turnIntent: ti, turnIntentFor: nextWords.asSaid || nextWords.written, priorWritten: job.written });
      return ctx.start(fresh, signal, nextWords);
    }
    default:
      return rest(job, NO_ANSWER);
  }
}
