// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Canvas/drawing inspection cache, close-up fan-out, and step placement for the `map` switch.
import { drawings, reply } from '../../models/index.mjs';
import {
  askedOfOne, boardOf as buildBoard, changedIn, drawingFacts, everyOne, HERE, isAlikeLook,
  isWhole, isYes, KIND, kindIn, lookIn, mapOf, NAMED, thingsIn, whichLook, WRITTEN,
} from './map/drawing.mjs';
import { isNowhere, locating, placed, spotIn } from './map/index.mjs';
import { isAboutPlace, saysWhereIAm } from './map/order.mjs';
import { takeLiveWatchStep } from './live_watch.mjs';

const [MOST_TOKENS, MOST_IN_DRAWING, DRAWING_TIMEOUT_MS] = [220, 1800, 90_000];
const [MOST_DRAWINGS, MOST_CLOSE_UPS, AT_ONCE] = [5, 120, 12];
const NO_THINGS = { things: [], kind: '' };

const text = (words) => ({ type: 'text', text: words });
const picture = (url) => ({ type: 'image_url', image_url: { url } });
const withoutLetter = ({ on, ...step }) => step;

// The things of the drawing that can be seen now, as a board, if it was looked at since the page was read.
export function boardOf(job, controls) {
  return job.board?.controls === controls ? job.board : { board: null };
}
boardOf.takeLiveWatch = takeLiveWatchStep;

// Where a step goes to that names a cell, some words or something in a drawing. `why` says why it goes nowhere.
export async function placedStep(ctx, job, wish, signal) {
  const { controls, cells = [] } = ctx.screen;
  const { board, drawing: painted } = boardOf(job, controls);
  const { step = wish, goal, find, spot: known, why } = placed(wish, board ? [...controls, board] : controls, cells);
  if (known) return { step: { ...withoutLetter(step), spot: { what: known.what, name: painted.name }, ...ctx.screen.drawing(painted).placeOf(known.at) } };
  if (!find) return { step: { ...step, ...(goal && { goal }) }, why };
  const { drawing, what } = find;
  const { url, placeOf } = ctx.screen.drawing(drawing);
  const ask = (inNumbers) => ctx.put({ silent: true, before: [picture(url), text(locating(what, inNumbers))], maxTokens: MOST_TOKENS }, signal);
  let answer = await ask(false);
  if (!signal.aborted && !spotIn(answer) && !isNowhere(answer)) answer = await ask(true);
  const spot = spotIn(answer);
  if (!signal.aborted) ctx.note('spot', { what, text: answer });
  const told = { ...withoutLetter(step), spot: { what, name: drawing.name } };
  if (!spot) return { step: told, why: reply.notInDrawing(what) };
  return { step: { ...told, ...placeOf(spot) } };
}

// Every thing of the kind that a drawing shows many of. If the job tells them apart by more than colour and place, each of them is looked
// at by itself for that.
async function things(ctx, job, drawing, ask, signal) {
  const { screen } = ctx;
  const kind = kindIn(await ask(KIND, MOST_TOKENS));
  if (!kind || signal.aborted) return NO_THINGS;
  const answer = await ask(everyOne(kind), MOST_IN_DRAWING);
  // A list that broke off leaves out things that stand there.
  const found = isWhole(answer) ? thingsIn(answer) : [];
  if (signal.aborted || !buildBoard({ things: found, kind })) return NO_THINGS;
  const wanted = lookIn(await ctx.put({ silent: true, before: [text(whichLook(job.typed || job.written, kind))], maxTokens: MOST_TOKENS }, signal));
  if (!wanted || signal.aborted || job.closeUps + found.length > MOST_CLOSE_UPS) return { things: found, kind };
  job.closeUps += found.length;
  const { placeOf } = screen.drawing(drawing);
  const lookAt = async (one) => {
    const [left, top, right, bottom] = one.box;
    const alone = screen.closeUp(placeOf([left, top]), placeOf([right, bottom]));
    return { ...one, is: isYes(await ctx.put({ silent: true, before: [picture(alone), text(askedOfOne(wanted))], maxTokens: MOST_TOKENS }, signal)) };
  };
  const seen = [];
  for (let from = 0; from < found.length && !signal.aborted; from += AT_ONCE) seen.push(...(await Promise.all(found.slice(from, from + AT_ONCE).map(lookAt))));
  if (signal.aborted) return NO_THINGS;
  ctx.note('looked', { text: `${wanted} ${seen.map(({ is }) => (is ? 'yes' : 'no')).join(' ')}` });
  return { things: seen, kind, ask: wanted };
}

// Has the model write down once what stands in a drawing that is only painted: names if the job is about places in it, and things
// without a name that stand in rows, as a board.
export async function drawFacts(ctx, job, drawing, signal) {
  const line = job.typed || job.written;
  job.board = null;
  if (!drawing || !line) return [];
  const { url, look } = ctx.screen.drawing(drawing);
  const called = drawing.tag ?? String(drawing.n);
  const isClicked = Boolean(job.past.findLast(({ held }) => !held)?.at);
  let known = job.drawn.find((one) => one.url === url) ?? job.drawn.findLast((one) => isAlikeLook(one.look, look, isClicked));
  // Too much has changed step by step to still go by what was seen at first.
  if (known?.things.length && changedIn(known.things, known.first, look).length > known.things.length / 2) known = undefined;
  // With the next mark it is compared with how it looks now.
  if (known) Object.assign(known, { url, look });
  if (!known) {
    if (job.drawn.length >= MOST_DRAWINGS) return [];
    const ask = (question, maxTokens) => ctx.put({ silent: true, before: [picture(url), text(question)], maxTokens, patience: DRAWING_TIMEOUT_MS }, signal);
    const isPlaces = isAboutPlace(job);
    const found = things(ctx, job, drawing, ask, signal).catch(() => NO_THINGS);
    const isWorthIt = isPlaces || (await found).things.length > 0;
    const [written, named, listed] = await Promise.all([isWorthIt && !signal.aborted ? ask(WRITTEN, MOST_IN_DRAWING) : '', isPlaces ? ask(NAMED, MOST_IN_DRAWING) : '', found]);
    if (signal.aborted) return [];
    const isBoard = Boolean(buildBoard({ ...listed, texts: thingsIn(written), called }));
    // Where the person is stands there as a label or a colour. Asked plainly first, since a place always comes when one is asked for.
    const isThere = !isBoard && isPlaces && saysWhereIAm(job) ? await ask(locating(HERE), MOST_TOKENS) : '';
    const here = isThere && !isNowhere(isThere) && !signal.aborted ? spotIn(await ask(locating(HERE, true), MOST_TOKENS)) : null;
    if (signal.aborted) return [];
    known = { url, look, first: look, ...(isBoard ? listed : NO_THINGS), texts: thingsIn(written), map: mapOf(written, named, here) };
    job.drawn.push(known);
    ctx.note('drawn', { names: (isBoard ? listed.things : known.map.things).map(({ name }) => name).join(', '), text: `${written}\n${named}` });
  }
  if (known.things.length) {
    const changed = changedIn(known.things, known.first, look);
    const now = known.things.map((one) => (changed.includes(one) ? { ...one, name: drawings.changedSince(one.name), is: undefined } : one));
    job.board = { board: buildBoard({ ...known, things: now, called, cut: drawing.cut }), drawing, controls: ctx.screen.controls };
    return [];
  }
  return isAboutPlace(job) ? drawingFacts({ map: known.map, called }, job) : [];
}
export const bindAgentPlanSource = () => {};
export const bindStepPlanSource = Object.assign((_s, _j, step) => step, { capture: () => null });
