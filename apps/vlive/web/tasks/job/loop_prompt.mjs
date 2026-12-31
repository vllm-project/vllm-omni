// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Slice-1 planner request and moment assembly helpers for `tasks/job/loop.mjs`,
// gating `[NOW, BEFORE]` frames and `ir.gameState` strictly on `fixes.gamePlay && job.gameplay.isActive(...)` (`P1`).
import { isSensitiveControl, sanitizeObservationControls, syncPermissionEpoch } from '../../lib/observation_store.mjs';
import { begun, examples, moments, rules } from '../../models/index.mjs';
import { buildAgentStanding } from './conversation.mjs';
import { bindStepPlanSource, boardOf, drawFacts } from './drawing_session.mjs';
import { elsewhereNote, isQuestion } from './guard.mjs';
import { drawingsOn, mapExamples, mapRules } from './map/index.mjs';
import { checked, moment, namesOn } from './moment.mjs';
import { navHintFor, pairWords } from './questions.mjs';
import { aimed } from './steps.mjs';
import { resolveQuestionIntent } from './tell.mjs';

export { buildAgentStanding };
export const textPart = (words) => ({ type: 'text', text: words });
export const picturePart = (url) => ({ type: 'image_url', image_url: { url } });

export function safeStepWhy(step, controls) {
  const foc = controls?.find((c) => c && c.n !== 0 && (c.isFocused === true || c.focused === true || String(c.now ?? '').split(';')[0].trim() === 'has the cursor'));
  const t = aimed(controls, step) ?? ((step?.do === 'key' || step?.do === 'hotkey') ? foc : null);
  if (!t || !(t.redacted || isSensitiveControl(t))) return step?.why;
  let why = String(step?.why ?? '');
  if (step?.text) why = why.replaceAll(String(step.text), '[REDACTED]');
  if ((step?.do === 'key' || step?.do === 'hotkey') && step?.key) why = why.replaceAll(String(step.key), '[REDACTED]');
  return why;
}

export const stepsOf = (job, sessionHistory = null, scope = null) => {
  const { past, isBare, since = 0, episodicGraph, executionGraph } = job;
  const gpActive = Boolean(job.gameplay?.isActive?.(job.latestObs?.controls ?? [], job.__lastGameSample));
  return Object.assign(isBare ? past.map(({ why, ...step }) => step) : [...past], {
    turnSince: since, ...(episodicGraph && { episodicGraph }), ...(executionGraph && { executionGraph }),
    ...(sessionHistory && { sessionHistory }), ...(scope && { scope }),
    ...(gpActive && { gameplay: job.gameplay, gameSample: job.__lastGameSample, gameState: job.gameState }),
  });
};

export const readScopeOf = (screen, job) => ({
  envInstanceId: String(screen?.envInstanceId ?? screen?.source?.envInstanceId ?? 'web:default'),
  surfaceKey: String(screen?.surfaceKey ?? screen?.source?.surfaceKey ?? screen?.source?.surfaceId ?? 'tab:active'),
  docGeneration: Number(screen?.docGeneration ?? screen?.source?.docGeneration ?? screen?.source?.windowGeneration ?? job?.latestObs?.docGeneration ?? 1) || 1,
  taskRevision: Number(job?.taskRevision ?? 1) || 1,
});

export function buildInWritingPrompt({ screen, fixes, sessionHistory, job }) {
  const [scope, controls] = [readScopeOf(screen, job), job.latestObs?.controls ?? sanitizeObservationControls(screen.controls ?? [])];
  const [past, line] = [stepsOf(job, sessionHistory, scope), job.typed || job.written];
  const effFixes = fixes?.gamePlay && !job?.gameplay?.isActive?.(controls, job.__lastGameSample) ? { ...fixes, gamePlay: false } : fixes;
  return moment({ job: line, written: line, spoken: false, past, controls, seen: job.seen, met: job.met, pairs: job.pairs, board: boardOf(job, controls).board, executionGraph: job.executionGraph, sessionHistory, scope, latestObs: job.latestObs }, effFixes);
}

export async function buildPlannerRequest({ screen, task, sessionHistory, graph, ctxForControls, job, signal, sanitizedControls = null, maxTokens = 220 }) {
  const capturePermissionEpoch = syncPermissionEpoch(screen);
  const [plannedSource, plannedScope] = [bindStepPlanSource.capture(screen, job), readScopeOf(screen, job)];
  job.__plannedScope = plannedScope;
  const controls = sanitizedControls ?? job.latestObs?.controls ?? sanitizeObservationControls(screen.controls ?? []);
  const rawFixes = task.fixes;
  const gameActive = Boolean(rawFixes?.gamePlay && job?.gameplay?.isActive?.(controls, job.__lastGameSample));
  const fixes = !gameActive && rawFixes?.gamePlay ? { ...rawFixes, gamePlay: false } : rawFixes;
  const { seen, met, pairs, typed, asSaid, written } = job;
  const [inWriting, said] = [job.changed ? moments.HEARD_AND_CHANGED : moments.HEARD_AND_WRITTEN, moments.inEnglish(asSaid, written)];
  const gameSilent = Boolean(gameActive && written);
  const line = typed || (gameSilent ? said : (written && (fixes.shown || job.changed) ? inWriting(said) : moments.HEARD));
  const isAccessDenied = screen?.coverage === 'access_denied' || job?.latestObs?.coverage === 'access_denied';
  const [drawing] = !isAccessDenied && fixes.map ? drawingsOn(controls).filter(({ out, isTold }) => !out && !isTold).sort((a, b) => b.w * b.h - a.w * a.h) : [];
  const [larger, drawn] = [drawing ? (drawing.tag ?? String(drawing.n)) : '', await drawFacts(ctxForControls(controls), job, drawing, signal)];
  if (signal.aborted) return null;
  const [screenshotUrl, drawExtra] = isAccessDenied ? ['', []] : [typeof screen.shown === 'function' ? (screen.shown() || '') : '', drawing ? [screen.drawing(drawing).url] : []];
  let [extraImages, gameExtras] = [drawExtra, null];
  if (gameActive) {
    const [frameObsId, viewKey] = [String(job.latestObs?.frame?.obsId || job.latestObs?.obsId || ''), typeof screen.viewSignature === 'function' ? screen.viewSignature() : '640x480'];
    const rec = job.gameplay.recordObservation({ frameUrl: screenshotUrl, frameObsId, viewKey, sample: job.__lastGameSample ?? null, controls });
    [job.__gameplayStateSig, job.lastVisualDigest, job.gameState] = [rec.gameplayStateSig, rec.visualDigest, rec.gameState];
    extraImages = [...(rec.extraImages ?? []), ...drawExtra];
    const coordinateTransform = typeof screen.coordinateTransform === 'function' ? screen.coordinateTransform(frameObsId) : undefined;
    gameExtras = { gameState: rec.gameState, ...(frameObsId && { frameObsId }), ...(coordinateTransform && { coordinateTransform }) };
  }
  const past = stepsOf(job, sessionHistory, plannedScope);
  const { board } = boardOf(job, controls);
  const shown = board ? [...controls.filter((one) => one !== drawing), board] : controls;
  const note = job.elsewhere && job.askedAt === past.length ? elsewhereNote(job.elsewhere) : fixes.navigateFirst ? navHintFor(typed || written, controls, past) : '';
  const now = moment({ job: line, written, spoken: !typed, past, controls, seen, met, pairs, larger, drawn, board, note, executionGraph: job.executionGraph, sessionHistory, scope: plannedScope, latestObs: job.latestObs, turnIntent: job.turnIntent ?? null }, fixes);
  for (const name of namesOn(controls)) met.add(name);
  const supportedOps = typeof screen.supportedOps === 'function' ? screen.supportedOps(fixes) : (typeof task.supportedOps === 'function' ? task.supportedOps(fixes, controls) : undefined);
  const coverage = screen?.coverage || job?.latestObs?.coverage || 'full';
  const ir = {
    jobText: typed || written || asSaid || '', asSaid: line, spoken: !typed, language: job.language || '',
    coverage, capturePermissionEpoch, sound: job.sound ?? [], screenshotUrl, extraImages, controls, cells: screen.cells ?? [], past,
    turnIntent: job.turnIntent ?? null, supportedOps, fixes, ...(gameExtras ?? {}),
  };
  if (gameActive && !isAccessDenied && typeof graph?.scheduleHint === 'function') {
    const h = job.gameplay.nextHintSignal(signal);
    graph.scheduleHint({ ir, screen, signal: h.signal, generation: h.generation, onHint: (txt, gen) => job.gameplay?.setMacroHint?.(txt, gen) });
  }
  const allowTell = Boolean(fixes.tell && resolveQuestionIntent(written, job) !== false);
  const silent = Boolean(typed || gameSilent);
  const effIr = silent ? { ...ir, sound: [], silent: true } : ir;
  const parts = {
    sound: silent ? [] : job.sound, ir: effIr, capturePermissionEpoch, graphRole: 'planner', directPlan: true,
    instructions: rules(fixes, allowTell, fixes.map ? mapRules(shown) : '') + examples(fixes, fixes.map ? mapExamples(shown) : [], shown),
    after: [...(screenshotUrl ? [picturePart(screenshotUrl)] : []), ...extraImages.filter(Boolean).map(picturePart), textPart(now)], maxTokens,
  };
  const begins = fixes.begin ? begun(checked({ written, controls, seen, past, pairs, executionGraph: job.executionGraph, sessionHistory, scope: plannedScope, turnIntent: job.turnIntent ?? null }, fixes), past) : '';
  const request = { ...parts, silent, ...(begins && { begins }), ...(pairWords.isConcise?.(fixes, job, past, written, isQuestion) && { conciseAction: true }) };
  return { request, ir: effIr, controls, past, plannedSource };
}
