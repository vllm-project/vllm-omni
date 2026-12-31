// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { computeLumaMotion, diffCanvasLuma, isUniformLuma, lumaDigest } from '../../lib/luma.mjs';
import { normalizeGameKeySpec } from '../../lib/game_keys.mjs';

export const [MAX_GAME_LEASE_STEPS, MAX_GAME_STALL_STEPS, REALTIME_FRAME_TTL_MS] = [200, 10, 2000];

export function hasActiveGameSurface(controls = [], sample = null) {
  if (sample?.active === true) return true;
  if (sample?.active === false) return false;
  return Array.isArray(controls) && controls.some((c) => {
    if (!c) return false;
    if (c.n === 0 && c.kind === 'page' && (c.primaryGameRect || (Array.isArray(c.gameHud) && c.gameHud.length))) return true;
    return !c.out && (c.kind === 'board' ||
      (c.kind === 'drawing' && c.isCanvas === true && c.w >= 120 && c.h >= 120));
  });
}

export function moveSignatureOf(step = {}) {
  const { do: action, on, key, x, y, button, toOn } = step ?? {};
  if (action === 'key' || action === 'hotkey') return 'key:' + String(key ?? '').trim();
  if (action === 'click') return `click:${button || 'left'}:${on ?? `${Math.round(x ?? 0)},${Math.round(y ?? 0)}`}`;
  if (action === 'drag') return `drag:${on ?? ''}->${toOn ?? ''}`;
  return `${action || 'step'}:${on ?? ''}`;
}

const list = (value) => Array.isArray(value) ? value : [];
const boardOf = (sample) => sample?.boardSig || list(sample?.boardLines).join('\n');
const blank = (s) => s?.uniformReadback ?? (s?.luma16x16 != null && isUniformLuma(s.luma16x16));
const pixels = (s) => s?.uniformReadback ? null : s?.luma16x16 ?? null;
function describe(sample, controls) {
  const board = list(sample?.boardLines);
  const hud = Array.isArray(sample?.gameHud) ? sample.gameHud : list(list(controls).find((c) => c?.n === 0)?.gameHud);
  const luma = pixels(sample), digest = lumaDigest(luma);
  return { board, hud, luma, digest, stateSig: `${boardOf(sample)}|${digest}|${hud.join('|')}` };
}
export const gameStateSigOf = (sample, controls = []) => describe(sample, controls).stateSig;

function parseStep(call) {
  const args = typeof call?.argsJson === 'string' ? JSON.parse(call.argsJson) : (call?.arguments ?? call);
  if (!args || typeof args.do !== 'string' || !args.do.trim()) return null;
  const step = { do: args.do };
  const fields = { on: 'on', x: 'x', y: 'y', k: 'key', ms: 'holdMs', btn: 'button', to: 'to', text: 'text' };
  for (const [from, to] of Object.entries(fields)) if (args[from] !== undefined) step[to] = args[from];
  return step;
}

export function createGameplayTracker({
  fixes = {}, screen = null, sampleSurface = null, authorizeStep = null, executeStep = null, abortStep = null,
  nowFn = () => Date.now(), sleepFn = (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
} = {}) {
  let tempo = 'turn_based', tempoOverride = '', idleMotionHits = 0, visualSensing = 'in_page';
  const frames = [], blockedMovesByState = new Map(), visitedSigs = new Set();
  let lastViewKey = '', currentStateSig = '', lastVisualChanged = false;
  let macroHint = '', hintAbort = null, hintGen = 0, authority = 'none', generation = 0;
  let leaseSteps = 0, stallSteps = 0, lastHudSig = '';

  async function decisionFor(step, i, ctx = null) {
    const decision = await authorizeStep?.(step, i, ctx);
    if (decision && decision.verdict !== 'authorized') return decision;
    // The host policy can narrow the key allowlist, never expand it.
    if (step.do === 'key' || step.do === 'hotkey') {
      const key = normalizeGameKeySpec(step.key, { gameSurfaceActive: fixes?.gamePlay === true });
      if (!key.ok) return { verdict: 'refused', reason: key.reason };
    }
    if (typeof executeStep !== 'function') return { verdict: 'refused', reason: 'missing step executor' };
    return null;
  }

  return {
    isActive(controls = [], sample = null) {
      return Boolean(fixes?.gamePlay) && hasActiveGameSurface(controls, sample);
    },
    claimAuthority(source) {
      if (source !== 'http_loop' && source !== 'duplex_act') return false;
      if (authority !== 'none' && authority !== source) return false;
      authority = source;
      return true;
    },
    releaseAuthority(source) {
      if (!source || authority === source) authority = 'none';
    },
    get authoritySource() { return authority; },
    overrideTempo(next) {
      tempoOverride = (next === 'real_time' || next === 'turn_based') ? next : '';
      return this.tempo;
    },
    get tempo() { return tempoOverride || tempo; },

    async probeTempo({ signal = null, hasCdp = false } = {}) {
      const started = generation;
      const stopped = () => signal?.aborted || generation !== started;
      if (typeof sampleSurface !== 'function' || stopped()) return this.tempo;
      const first = await sampleSurface();
      if (!first?.active || stopped()) return this.tempo;
      if (blank(first)) {
        visualSensing = hasCdp ? 'cdp' : 'degraded';
        return this.tempo;
      }
      const before = pixels(first)?.slice();
      await sleepFn(180);
      if (stopped()) return this.tempo;
      const second = await sampleSurface();
      if (!second || second.active === false || stopped()) return this.tempo;
      if (blank(second)) {
        visualSensing = hasCdp ? 'cdp' : 'degraded';
        return this.tempo;
      }
      visualSensing = 'in_page';
      const diff = diffCanvasLuma(before, pixels(second), { minCellDelta: 8, minChangedCells: 3, minMaxDelta: 16 });
      if (diff.mutated) {
        idleMotionHits++;
        tempo = 'real_time';
      } else if (!idleMotionHits) tempo = 'turn_based';
      return this.tempo;
    },

    async settleAfterAction({ signal = null } = {}) {
      if (this.tempo === 'real_time' || typeof sampleSurface !== 'function') return null;
      const started = generation;
      let last = null, previousBoard, previousDigest;
      for (let i = 0; i < 4 && !signal?.aborted && generation === started; i++) {
        await sleepFn(80);
        if (signal?.aborted || generation !== started) break;
        const sample = await sampleSurface();
        if (!sample) {
          previousBoard = previousDigest = undefined;
          continue;
        }
        const board = boardOf(sample), digest = lumaDigest(pixels(sample));
        last = sample;
        if (board === previousBoard && digest === previousDigest) break;
        previousBoard = board;
        previousDigest = digest;
      }
      return last;
    },

    recordObservation({ frameUrl = '', frameObsId = '', viewKey = '640x480', sample = null, controls = [] } = {}) {
      if (viewKey !== lastViewKey) {
        if (lastViewKey) lastVisualChanged = false;
        if (frames[0]) frames[0].luma = null;
        lastViewKey = viewKey;
      }
      const { board, hud, luma, digest, stateSig } = describe(sample, controls);
      const prev = frames[0];
      const motion = prev?.viewKey === viewKey && prev.luma && luma ? computeLumaMotion(prev.luma, luma) : null;
      if (frameUrl && (frameUrl !== prev?.url || frameObsId !== prev?.obsId)) {
        frames.unshift({ url: frameUrl, obsId: frameObsId, viewKey, luma: digest ? luma.slice() : null, digest, at: nowFn() });
        if (frames.length > 3) frames.pop();
      }
      currentStateSig = stateSig;
      const active = this.isActive(controls, sample);
      const blocked = this.tempo === 'turn_based' ? [...(blockedMovesByState.get(stateSig) ?? [])] : [];
      const gameState = Object.freeze({ active, tempo: this.tempo, board, hud, lastVisualChanged, visualSensing,
        visualMotion: motion, blockedOnCurrentState: blocked, macroHint });
      return {
        screenshotUrl: frameUrl, extraImages: active && frames[1]?.url ? [frames[1].url] : [],
        frameObsId, gameplayStateSig: stateSig, visualDigest: digest, gameState,
      };
    },

    isMoveBlocked(step, stateSig = currentStateSig) {
      const sig = moveSignatureOf(step);
      const hit = Boolean(this.tempo === 'turn_based' && stateSig && blockedMovesByState.get(stateSig)?.has(sig));
      return { blocked: hit, reason: hit ? 'blocked_on_unchanged_game_state' : '',
        prose: hit ? `nothing changed: ${sig} already produced no change on this exact board state; choose a different move` : '' };
    },

    resolveStepOutcome(step, raw = {}, before = null, after = null) {
      const domChanged = boardOf(before) !== boardOf(after) || raw?.changed === true || raw?.stateDelta?.domMutated === true || raw?.receiptStatus === 'ok';
      const blind = before?.uniformReadback || after?.uniformReadback ||
        (visualSensing !== 'in_page' && (blank(before) || blank(after)));
      const diff = blind ? { mutated: false } : diffCanvasLuma(pixels(before), pixels(after));
      lastVisualChanged = diff.mutated;
      if (['refused', 'held', 'hold', 'unknown'].includes(raw?.receiptStatus) || raw?.dispatched === false) return raw;
      if (step?.sessionReset === true || raw?.sessionReset === true || (step?.do === 'click' && (step?.on != null || step?.targetId != null) && boardOf(before) !== boardOf(after))) idleMotionHits = 0;
      if (domChanged) return raw;
      if (diff.mutated) {
        return { ...raw, result: diff.prose, receiptStatus: 'ok', code: 'OK', changed: true,
          stateDelta: { ...raw?.stateDelta, domMutated: false, visualMutated: true, visualDigest: diff.digest } };
      }
      if (this.tempo !== 'turn_based' || !['key', 'click', 'drag'].includes(step?.do)) return raw;
      // A failed canvas read is not evidence of a wall. A DOM board stands on its own.
      if (!boardOf(before) && (before || after)) {
        if (blind || (blank(before) && blank(after))) return raw;
        if (!lumaDigest(pixels(before)) || !lumaDigest(pixels(after))) return raw;
      }
      if (!currentStateSig && before) currentStateSig = describe(before).stateSig;
      if (!currentStateSig || currentStateSig === '||') return raw;
      const sig = moveSignatureOf(step);
      const moves = blockedMovesByState.get(currentStateSig) ?? new Set();
      moves.add(sig);
      blockedMovesByState.set(currentStateSig, moves);
      if (blockedMovesByState.size > 64) blockedMovesByState.delete(blockedMovesByState.keys().next().value);
      return { ...raw, result: `nothing changed (${sig} is blocked on this state; blocked: [${[...moves].join(', ')}])` };
    },

    checkLease({ stateSig = currentStateSig, hud = [], actionDelta = false, stuckText = 'I am stuck.', moreLeftFn = null } = {}) {
      leaseSteps++;
      const hudSig = Array.isArray(hud) ? hud.join('|') : String(hud ?? '');
      const hudAdvanced = Boolean(hudSig && hudSig !== lastHudSig);
      if (hudSig) lastHudSig = hudSig;
      // A video can keep changing after the player has lost control.
      const progressed = hudAdvanced || (this.tempo === 'real_time' ? actionDelta : stateSig && !visitedSigs.has(stateSig));
      if (progressed) {
        if (stateSig) visitedSigs.add(stateSig);
        stallSteps = 0;
      } else stallSteps++;
      if (stallSteps >= MAX_GAME_STALL_STEPS) return { halt: true, reason: 'stalled', ending: stuckText, leaseSteps, stallSteps };
      if (leaseSteps >= MAX_GAME_LEASE_STEPS) {
        const ending = typeof moreLeftFn === 'function' ? moreLeftFn(leaseSteps)
          : `I stopped here after ${leaseSteps} steps. Please say what is left to do.`;
        return { halt: true, reason: 'lease_cap', ending, leaseSteps, stallSteps };
      }
      return { halt: false, reason: '', ending: '', leaseSteps, stallSteps };
    },

    async runBurst(rawSteps = [], {
      signal = null, singleUseObservation = false, getDocGeneration = () => 0, releaseHeldInputs = null, stepCtx = null,
    } = {}) {
      const steps = list(rawSteps).slice(0, singleUseObservation ? 1 : 3), results = [];
      const cappedBySingleUse = singleUseObservation && list(rawSteps).length > 1;
      const temporaryOwner = authority === 'none';
      const started = generation, startDoc = getDocGeneration();
      const stopped = () => signal?.aborted || started !== generation ||
        authority !== 'http_loop' || getDocGeneration() !== startDoc;
      if (!this.claimAuthority('http_loop')) return { executed: 0, cappedBySingleUse, results };
      let complete = false;
      try {
        for (const [i, step] of steps.entries()) {
          if (stopped() || !step || !['key', 'hover', 'click'].includes(step.do) || step.on != null) break;
          if (i > 0) {
            const snap = await sampleSurface?.();
            if ((snap?.dialogCount ?? 0) > 0 || stopped()) break;
          }
          const ctx = { ...(stepCtx ?? {}), source: stepCtx?.source || 'http_loop', responseSignal: signal, dispatch: null };
          try {
            const decision = await decisionFor(step, i, ctx);
            if (decision && decision.verdict !== 'authorized') {
              results.push({ step, decision, aborted: true });
              break;
            }
            if (stopped()) break;
            const outcome = await executeStep(step, i, ctx);
            results.push({ step, outcome });
            if (stopped() || ['refused', 'held', 'hold'].includes(outcome?.receiptStatus)) break;
            if (step.afterMs > 0 && i + 1 < steps.length) await sleepFn(Math.min(300, Number(step.afterMs) || 0));
            complete = i + 1 === steps.length;
          } finally {
            if (ctx.dispatch) await abortStep?.(ctx);
          }
        }
      } finally {
        if (temporaryOwner && generation === started) this.releaseAuthority('http_loop');
        if (signal?.aborted || (!complete && steps.length)) await releaseHeldInputs?.();
      }
      return { executed: results.length, cappedBySingleUse, results };
    },

    async handleDuplexActCall(call = {}, { signal = null, releaseHeldInputs = null, stepCtx = null } = {}) {
      const refused = (result) => ({ ok: false, status: 'refused', result });
      if (!this.claimAuthority('duplex_act')) return refused('another planner owns this tab');
      const started = generation;
      const stopped = () => signal?.aborted || generation !== started || authority !== 'duplex_act';
      const ctx = { ...(stepCtx ?? {}), source: stepCtx?.source || 'duplex_act', responseSignal: signal, dispatch: null };
      let failed = false;
      try {
        let step;
        try { step = parseStep(call); } catch { return refused('invalid tool json'); }
        if (!step) return refused('invalid tool json');
        if (stopped()) return refused('aborted');
        const decision = await decisionFor(step, 0, ctx);
        if (decision && decision.verdict !== 'authorized') {
          return { ok: false, status: decision.verdict, reason: decision.reason, result: decision.reason };
        }
        if (stopped()) return refused('aborted');
        const reading = await sampleSurface?.();
        if (stopped()) return refused('aborted');
        // An in-page sampler can refill the same arrays on every read.
        const before = reading && {
          ...reading, luma16x16: pixels(reading)?.slice?.(),
          boardLines: list(reading.boardLines).slice(), gameHud: list(reading.gameHud).slice(),
        };
        if (before) currentStateSig = describe(before).stateSig;
        const raw = await executeStep(step, 0, ctx);
        if (stopped()) return refused('aborted');
        let after = await this.settleAfterAction({ signal });
        if (after == null && !stopped()) after = await sampleSurface?.();
        if (stopped()) return refused('aborted');
        const out = this.resolveStepOutcome(step, raw, before, after);
        await ctx.onResolvedOutcome?.(out);
        const { gameState } = this.recordObservation({ sample: after });
        return { ok: out?.receiptStatus !== 'refused', status: out?.receiptStatus || 'ok',
          result: String(out?.result ?? 'ok'), tempo: this.tempo, board: gameState.board,
          hud: gameState.hud, blocked: gameState.blockedOnCurrentState };
      } catch (error) {
        failed = true;
        throw error;
      } finally {
        if (ctx.dispatch) await abortStep?.(ctx);
        if (failed || stopped()) await releaseHeldInputs?.();
      }
    },

    setMacroHint(text, gen = hintGen) {
      if (gen === hintGen && !hintAbort?.signal.aborted) macroHint = String(text ?? '').trim().slice(0, 160);
    },
    nextHintSignal(parentSignal) {
      hintAbort?.abort();
      const controller = new AbortController();
      hintAbort = controller;
      hintGen++;
      if (parentSignal?.aborted) controller.abort(parentSignal.reason);
      else parentSignal?.addEventListener('abort', () => controller.abort(parentSignal.reason),
        { once: true, signal: controller.signal });
      return { signal: controller.signal, generation: hintGen };
    },
    async stop(releaseHeldInputs = null) {
      generation++;
      frames.length = 0;
      hintGen++;
      hintAbort?.abort();
      hintAbort = null;
      authority = 'none';
      await releaseHeldInputs?.();
    },
  };
}
