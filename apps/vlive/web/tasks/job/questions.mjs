// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Side questions asked between browser-job steps: similar-word pairing (`pairs`),
// page location (`careful`), open parts (`careful`), and completion judgement (`careful`).
const [ffBindFindDeps, ffPairAndFind, ffShouldAbortAfterBarrier, ffShouldConcise] = [() => {}, async () => false, () => false, () => false];
import { normalizeTokens } from '../../lib/text.mjs';
import { whichParts } from '../../models/index.mjs';
import { isEachDone, isMade, isMissing, isSecond, isUnmade, linkIn, openIn, partsIn, whereDone, whichIsTrue } from './careful/index.mjs';
import { pairing, pairsIn } from './facts/pairs.mjs';
import { navHintFor, shouldAskWhere } from './navigate.mjs';

export { navHintFor };

const MOST_TOKENS = 220;
const MOST_WHEN_ASKED = 300;
const text = (words) => ({ type: 'text', text: words });
const picture = (url) => ({ type: 'image_url', image_url: { url } });

// Whether all of the open page was looked through since the last other step, and where the job is done wasn't asked since then.
const isScrollStep = (entry) => entry?.step?.do === 'scroll' || normalizeTokens(entry?.said ?? '')[0] === 'scroll';
const isPageScroll = (entry) => (entry?.step ? entry.step.do === 'scroll' && !entry.step.on : normalizeTokens(entry?.said ?? '').slice(-3).join('_') === 'in_the_page');
const hitScrollEnd = (entry) => entry?.outcome?.code === 'SCROLL_AT_BOUND' || entry?.driverReceipt?.code === 'SCROLL_AT_BOUND' || normalizeTokens(entry?.result ?? '').slice(-4).join('_') === 'the_end_is_reached';
const beforeScrolls = ({ past }) => past.findLastIndex((entry) => !isScrollStep(entry));
export const isAllSeen = (job) =>
  beforeScrolls(job) < job.past.length - 1 &&
  isPageScroll(job.past.at(-1)) &&
  hitScrollEnd(job.past.at(-1)) &&
  job.askedAfter !== beforeScrolls(job);

ffBindFindDeps({ pairing, pairsIn, whereDone, linkIn, beforeScrolls, isAllSeen, MOST_TOKENS });
Object.assign(pairWords, { shouldSkip: ffShouldAbortAfterBarrier, isConcise: ffShouldConcise });
// Has the model say once which words are similar, if the job is about that.
export async function pairWords(ctx, job, signal) {
  if (pairWords.shouldSkip(job) || (await ffPairAndFind(ctx, job, signal, { pairing, pairsIn, whereDone, linkIn, beforeScrolls, isAllSeen, MOST_TOKENS }))) return;
  const { controls } = ctx.screen;
  const question = pairing(job, controls);
  if (!question) return;
  const answer = await ctx.put({ silent: true, before: [text(question)], maxTokens: MOST_TOKENS }, signal);
  if (signal.aborted) return;
  job.pairs = pairsIn(answer, job, controls);
  ctx.note('pairs', { pairs: job.pairs, text: answer });
}

// Has the model say on which page the job is done.
export async function findPage(ctx, job, signal) {
  const { controls } = ctx.screen;
  const line = job.typed || job.written;
  if (!line) return;
  job.isAway = false;
  if (ctx.fixes.navigateFirst && !shouldAskWhere(line, controls, job.past)) {
    job.elsewhere = null;
    return;
  }
  const question = whereDone(ctx.inWriting(job), controls);
  if (!question) return;
  const shot = ctx.fixes.navigateFirst && ctx.screen.shown ? [picture(ctx.screen.shown())] : [];
  const answer = await ctx.put({ silent: true, before: [...shot, text(question)], maxTokens: MOST_TOKENS }, signal);
  if (signal.aborted) return;
  Object.assign(job, { elsewhere: linkIn(answer, controls) ?? null, askedAt: job.past.length, ...(job.past.length && { askedAfter: beforeScrolls(job) }) });
  ctx.note('where', { page: job.elsewhere?.name ?? '', text: answer });
}

// Has the model say which parts of the job are still open. Undefined for a job with one part, and when it doesn't say.
export async function openParts(ctx, job, signal) {
  const line = job.typed || job.written;
  if (!line) return undefined;
  const ask = (question) => ctx.put({ silent: true, before: [text(question)], maxTokens: MOST_WHEN_ASKED }, signal);
  if (job.listed !== line) {
    const listed = await ask(whichParts(line));
    if (signal.aborted || listed === undefined) return undefined;
    Object.assign(job, { parts: partsIn(listed), listed: line });
  }
  if (job.parts.length < 2) return undefined;
  const answer = await ask(isEachDone(ctx.inWriting(job), job.parts));
  if (signal.aborted) return undefined;
  const open = openIn(answer, job.parts);
  ctx.note('open', { open: open?.join('; '), text: answer });
  return open;
}

// What the steps have made of the page, asked in two ways. Empty unless both of them say that something is missing or wrong.
export async function judgePage(ctx, job, signal) {
  if (!job.typed && !job.written) return '';
  const now = ctx.inWriting(job);
  const ask = (question) => ctx.put({ silent: true, before: [text(question)], maxTokens: MOST_WHEN_ASKED }, signal);
  const made = await ask(isMade(now));
  const isAmiss = !signal.aborted && isUnmade(made) && isSecond(await ask(whichIsTrue(now)));
  ctx.note('judged', { isAmiss, text: made });
  return isAmiss ? isMissing(made) : '';
}
export { isConfirmSourceSame } from './plan_source.mjs';
