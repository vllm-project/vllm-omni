// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Scoped observation provenance (`(envInstanceId, surfaceKey, docGeneration)` + `screen.source`) TOCTOU confirmation
// & dispatch guard, `approvalBinding` lifecycle/invalidation, desktop `look`/`act` bridge, and `screen.interrupt()`.
import { registerGraphHook } from '../../lib/records.mjs';

const STEP_SOURCE = new WeakMap();
const STEP_SCOPE = new WeakMap();
const OBS_PLANNED_CTX = new WeakMap();
const PENDING_CONFIRM_BY_CONTROLS = new WeakMap();
const CONSUMED_SOURCES = new WeakSet();
const CONSUMED_OBS_BY_SCREEN = new WeakMap();
const AGENT_STATE = new WeakMap();
const SCREEN_GUARD_CTX = new WeakMap();
const IN_FLIGHT_STEPS = new WeakSet();

const isEphemeralSourceKey = (k) =>
  k === 'obsId' || k === 'observationId' || k === 'observation_id' ||
  k === 'capturedAtNs' || k === 'captured_at_ns' || k === 'hasImage' ||
  k === 'singleUse' || k === 'desktopAct' || k === 'actionId' || k === 'action_id';

let actionSeq = 0;
const nextActionId = () => `act-${++actionSeq}-${Date.now().toString(36)}`;

function getConsumedObsSet(screen) {
  if (!screen || typeof screen !== 'object') return null;
  let set = CONSUMED_OBS_BY_SCREEN.get(screen);
  if (!set) { set = new Set(); CONSUMED_OBS_BY_SCREEN.set(screen, set); }
  return set;
}

export function readScreenScope(screen, job = null) {
  const src = screen?.source && typeof screen.source === 'object' ? screen.source : null;
  return Object.freeze({
    envInstanceId: String(screen?.envInstanceId ?? src?.envInstanceId ?? 'web:default'),
    surfaceKey: String(screen?.surfaceKey ?? src?.surfaceKey ?? src?.surfaceId ?? 'tab:active'),
    docGeneration: Number(screen?.docGeneration ?? src?.docGeneration ?? src?.windowGeneration ?? 0) || 0,
    taskRevision: Number(job?.taskRevision ?? src?.taskRevision ?? 0) || 0,
  });
}

export function createApprovalBinding(spec = {}) {
  const scope = spec.requiredCommitScope;
  return Object.freeze({
    operationId: String(spec.operationId ?? ''), targetKey: spec.invalidated ? '__invalidated__' : String(spec.targetKey ?? ''),
    confirmSig: String(spec.confirmSig ?? ''), ownerContext: String(spec.ownerContext ?? ''), questionId: String(spec.questionId ?? ''),
    requiredCommitScope: scope == null ? '' : (typeof scope === 'object' ? scope : String(scope)),
    ...(spec.approved !== undefined && { approved: Boolean(spec.approved) }),
    recipient: String(spec.recipient ?? ''), content: String(spec.content ?? ''), amount: String(spec.amount ?? ''),
    envInstanceId: String(spec.envInstanceId ?? 'web:default'), surfaceKey: String(spec.surfaceKey ?? 'tab:active'),
    docGeneration: Number(spec.docGeneration ?? 0) || 0, taskRevision: Number(spec.taskRevision ?? 0) || 0,
    invalidated: Boolean(spec.invalidated), invalidReason: String(spec.invalidReason ?? ''),
  });
}

export function validateApprovalBinding(priorBinding, current = {}) {
  const fail = (reason) => Object.freeze({ ok: false, reason });
  if (!priorBinding || typeof priorBinding !== 'object') return fail('missing_approval_binding');
  if (priorBinding.approved === false) return fail('approval_denied');
  if (priorBinding.invalidated === true || priorBinding.targetKey === '__invalidated__') return fail(priorBinding.invalidReason || 'approval_invalidated');
  if (current.surfaceKey !== undefined && String(priorBinding.surfaceKey ?? '') !== String(current.surfaceKey ?? '')) return fail('surface_changed');
  if (priorBinding.envInstanceId && current.envInstanceId && String(priorBinding.envInstanceId) !== String(current.envInstanceId)) return fail('env_changed');
  if (priorBinding.docGeneration !== undefined && current.docGeneration !== undefined && Number(priorBinding.docGeneration) !== Number(current.docGeneration)) return fail('doc_generation_changed');
  if (current.taskRevision !== undefined && Number(priorBinding.taskRevision ?? 0) !== Number(current.taskRevision ?? 0)) return fail('task_revision_changed');
  if (current.targetKey !== undefined && String(priorBinding.targetKey ?? '') !== String(current.targetKey ?? '')) return fail('target_changed');
  if (current.ownerContext !== undefined && String(priorBinding.ownerContext ?? '') !== String(current.ownerContext ?? '')) return fail('owner_context_changed');
  if (current.confirmSig !== undefined && String(priorBinding.confirmSig ?? '') !== String(current.confirmSig ?? '')) return fail('confirm_sig_changed');
  if (current.questionId !== undefined && String(priorBinding.questionId ?? '') !== String(current.questionId ?? '')) return fail('question_changed');
  if (current.requiredCommitScope !== undefined && priorBinding.requiredCommitScope && priorBinding.requiredCommitScope !== current.requiredCommitScope && !(priorBinding.requiredCommitScope === 'submit_or_pay' && current.requiredCommitScope === 'cart_or_draft')) return fail('commit_scope_changed');
  if (current.recipient !== undefined && String(priorBinding.recipient ?? '') !== String(current.recipient ?? '')) return fail('recipient_changed');
  if (current.amount !== undefined && String(priorBinding.amount ?? '') !== String(current.amount ?? '')) return fail('amount_changed');
  if (current.content !== undefined && String(priorBinding.content ?? '') !== String(current.content ?? '')) return fail('content_changed');
  return Object.freeze({ ok: true, reason: 'ok' });
}

export function invalidateJobApproval(job, reason = 'state_changed') {
  if (!job || typeof job !== 'object') return null;
  const prev = job.asks?.approvalBinding ?? job.__psApproval ?? {};
  const invalidated = createApprovalBinding({ ...prev, invalidated: true, invalidReason: reason });
  job.__psApproval = invalidated;
  if (job.asks && typeof job.asks === 'object') {
    if (job.asks.controls && typeof job.asks.controls === 'object') PENDING_CONFIRM_BY_CONTROLS.delete(job.asks.controls);
    job.asks = Object.isFrozen(job.asks) ? Object.freeze({ ...job.asks, approvalBinding: invalidated }) : { ...job.asks, approvalBinding: invalidated };
  }
  return invalidated;
}

function isSourceConsumed(screen, planSource) {
  if (!planSource || typeof planSource !== 'object' || !isSingleUseSource(screen, planSource)) return false;
  if (CONSUMED_SOURCES.has(planSource)) return true;
  const obsId = planSource.observationId ?? planSource.observation_id;
  return obsId !== undefined && Boolean(CONSUMED_OBS_BY_SCREEN.get(screen)?.has(obsId));
}

function markSourceConsumed(screen, planSource) {
  if (!planSource || typeof planSource !== 'object' || !isSingleUseSource(screen, planSource)) return;
  CONSUMED_SOURCES.add(planSource);
  const obsId = planSource.observationId ?? planSource.observation_id, set = obsId !== undefined ? getConsumedObsSet(screen) : null;
  if (set) { if (set.size >= 128) set.delete(set.values().next().value); set.add(obsId); }
}

export function extractLookPlanSource(raw) {
  if (!raw || typeof raw !== 'object') return undefined;
  const [obsId, capNs, winId, winGen, taskRev] = [
    raw.observation_id ?? raw.observationId, raw.captured_at_ns ?? raw.capturedAtNs,
    raw.window_id ?? raw.windowId, raw.window_generation ?? raw.windowGeneration, raw.task_revision ?? raw.taskRevision,
  ];
  const [envId, surfKey, docGen] = [
    raw.env_instance_id ?? raw.envInstanceId, raw.surface_key ?? raw.surfaceKey, raw.doc_generation ?? raw.docGeneration,
  ];
  const hasDesktopKeys = [obsId, winId, winGen, taskRev, capNs].some((v) => v !== undefined);
  const hasScopedKeys = [envId, surfKey, docGen].some((v) => v !== undefined);
  const hasExplicitSource = raw.source !== undefined && raw.source !== null;
  if (!hasDesktopKeys && !hasScopedKeys && !hasExplicitSource) return undefined;
  const base = hasExplicitSource && typeof raw.source === 'object' ? { ...raw.source } : hasExplicitSource ? { value: raw.source } : {};
  for (const [k, v] of [['observationId', obsId], ['capturedAtNs', capNs], ['windowId', winId], ['windowGeneration', winGen], ['taskRevision', taskRev], ['envInstanceId', envId], ['surfaceKey', surfKey], ['docGeneration', docGen], ['surfaceId', raw.surfaceId], ['revision', raw.revision]]) {
    if (v !== undefined) base[k] = v;
  }
  if (hasDesktopKeys) {
    base.desktopAct = true;
    if (base.singleUse === undefined) base.singleUse = raw.singleUse ?? true;
  } else if (raw.singleUse !== undefined && base.singleUse === undefined) {
    base.singleUse = raw.singleUse;
  }
  return Object.freeze(base);
}

function isDesktopActSource(planSource) {
  if (!planSource || typeof planSource !== 'object') return false;
  return (
    planSource.desktopAct === true || planSource.observation_id !== undefined ||
    planSource.window_generation !== undefined || planSource.windowGeneration !== undefined ||
    planSource.task_revision !== undefined || planSource.taskRevision !== undefined
  );
}

export function attachActPlanSource(step, planSource) {
  if (!step || typeof step !== 'object' || !isDesktopActSource(planSource)) return step;
  const [obsId, taskRev, winId, winGen] = [
    planSource.observationId ?? planSource.observation_id, planSource.taskRevision ?? planSource.task_revision,
    planSource.windowId ?? planSource.window_id, planSource.windowGeneration ?? planSource.window_generation,
  ];
  const existingActionId = typeof step.action_id === 'string' && step.action_id.length > 0 ? step.action_id : null;
  return {
    ...step,
    action_id: existingActionId ?? nextActionId(),
    ...(obsId !== undefined && { observation_id: obsId }),
    ...(taskRev !== undefined && { task_revision: taskRev }),
    ...(winId !== undefined && { window_id: winId }),
    ...(winGen !== undefined && { window_generation: winGen }),
  };
}

async function runBeforeLookInterrupt(screen) {
  const g = SCREEN_GUARD_CTX.get(screen);
  if (!g) return;
  const { agent, getJob, state } = g;
  if (state.pendingInterrupt) {
    const p = state.pendingInterrupt;
    state.pendingInterrupt = null;
    await p;
  }
  if (state.awaitingAsk) {
    const { job: heldJob } = state.awaitingAsk;
    const curJob = typeof getJob === 'function' ? getJob() : null;
    const isTalk = Boolean(agent?.task?.fixes?.talk);
    const isYesConfirm = curJob === heldJob && curJob?.asks === null && curJob?.state === 'running' && !(isTalk && curJob?.isLast);
    state.awaitingAsk = null;
    if (!isYesConfirm) {
      invalidateJobApproval(heldJob, 'turn_interrupted');
      await interruptPlanSource(screen);
    }
  }
}

export function installJobScreenPlanSource(JobScreen) {
  const proto = JobScreen?.prototype;
  if (!proto) return;
  if (typeof proto.interrupt !== 'function') {
    proto.interrupt = function interrupt() {
      return typeof globalThis.tabCall?.interrupt === 'function' ? globalThis.tabCall.interrupt() : undefined;
    };
  }
  const origLook = proto.look;
  if (typeof origLook === 'function' && !origLook.__psProtoLook) {
    const lookWithSource = async function lookWithPlanSource(...args) {
      await runBeforeLookInterrupt(this);
      let rawLookPromise;
      const prevTabCall = globalThis.tabCall;
      if (typeof prevTabCall === 'function') {
        const tap = (method, ...callArgs) => {
          const res = prevTabCall(method, ...callArgs);
          if (method === 'look' && rawLookPromise === undefined) rawLookPromise = Promise.resolve(res);
          return res;
        };
        if (typeof prevTabCall.interrupt === 'function') tap.interrupt = prevTabCall.interrupt;
        globalThis.tabCall = tap;
      }
      let out;
      try { out = origLook.apply(this, args); } finally {
        if (typeof prevTabCall === 'function' && globalThis.tabCall !== prevTabCall) globalThis.tabCall = prevTabCall;
      }
      const [res, raw] = await Promise.all([out, rawLookPromise]);
      this.source = extractLookPlanSource(raw);
      return res;
    };
    Object.defineProperty(lookWithSource, '__psProtoLook', { value: true });
    proto.look = lookWithSource;
  }

  const origTake = proto.take;
  if (typeof origTake === 'function' && !origTake.__psProtoTake) {
    const takeWithSource = async function takeWithPlanSource(step, planSource) {
      const hasPinnedObs = step && typeof step === 'object' && (step.frameObsId != null || step.obsId != null || step.observationId != null || step.observation_id != null);
      const canUseLiveSameWindow = !hasPinnedObs && planSource && planSource.singleUse === false && this.source && isSamePlanSource(planSource, this.source);
      const effectiveSource = canUseLiveSameWindow ? this.source : (planSource !== undefined ? planSource : this.source);
      return origTake.call(this, attachActPlanSource(step, effectiveSource));
    };
    Object.defineProperty(takeWithSource, '__psProtoTake', { value: true });
    proto.take = takeWithSource;
  }
}

export function readScreenPlanSource(screen) {
  const raw = screen?.source;
  if (raw === undefined || raw === null) return null;
  return typeof raw !== 'object' ? { value: raw } : { ...raw };
}

export function isSingleUseSource(screen, planSource = null) {
  const src = planSource ?? readScreenPlanSource(screen);
  return Boolean(src?.singleUse || screen?.singleUseObservation);
}

const sameSourceValue = (a, b) => (Array.isArray(a) && Array.isArray(b) ? a.length === b.length && a.every((v, i) => Object.is(v, b[i])) : Object.is(a, b));

export function isSamePlanSource(planned, current) {
  if (planned === null || planned === undefined) return true;
  if (current === null || current === undefined) return false;
  if (planned.expired === true || current.expired === true || CONSUMED_SOURCES.has(planned)) return false;
  const continuityKeys = Object.keys(planned).filter((k) => !isEphemeralSourceKey(k) && planned[k] !== undefined);
  if (continuityKeys.length > 0) return continuityKeys.every((k) => sameSourceValue(planned[k], current[k]));
  const [pObs, cObs] = [planned.observationId ?? planned.observation_id, current.observationId ?? current.observation_id];
  return pObs !== undefined || cObs !== undefined ? Object.is(pObs, cObs) : true;
}

export function interruptPlanSource(screen) {
  if (screen && typeof screen === 'object') CONSUMED_OBS_BY_SCREEN.delete(screen);
  return typeof screen?.interrupt === 'function' ? screen.interrupt() : undefined;
}

function attachJobGraphBridge(job, agent = null, screen = null) {
  if (!job || typeof job !== 'object') return;
  const scope = screen ? readScreenScope(screen, job) : null;
  if (Array.isArray(job.past)) {
    if (job.executionGraph) Object.defineProperty(job.past, 'executionGraph', { value: job.executionGraph, configurable: true });
    if (agent?.sessionHistory) Object.defineProperty(job.past, 'sessionHistory', { value: agent.sessionHistory, configurable: true });
    if (scope) Object.defineProperty(job.past, 'scope', { value: scope, configurable: true });
  }
  const ep = job.episodicGraph ?? agent?.episodicGraph;
  if (ep && typeof ep === 'object') {
    if (job.executionGraph) Object.defineProperty(ep, '__execGraph', { value: job.executionGraph, configurable: true, writable: true });
    if (agent?.sessionHistory) Object.defineProperty(ep, '__sessionHistory', { value: agent.sessionHistory, configurable: true, writable: true });
    if (scope) Object.defineProperty(ep, '__activeScope', { value: scope, configurable: true, writable: true });
  }
}

function validatePlannedScope(screen, job = null, step = null, explicitSource = undefined) {
  const planSource = explicitSource !== undefined
    ? explicitSource
    : (step && typeof step === 'object' && STEP_SOURCE.get(step)) ?? job?.__psPlanned?.source ?? readScreenPlanSource(screen);
  const plannedScope = (step && typeof step === 'object' && STEP_SCOPE.get(step)) ?? job?.__psPlanned?.scope ?? null;
  if (plannedScope) {
    const liveScope = readScreenScope(screen, job);
    if (plannedScope.envInstanceId !== liveScope.envInstanceId || plannedScope.surfaceKey !== liveScope.surfaceKey || plannedScope.docGeneration !== liveScope.docGeneration || (job && plannedScope.taskRevision !== liveScope.taskRevision)) {
      return { ok: false, planSource, reason: 'observation source changed before action' };
    }
  }
  if (planSource !== null && planSource !== undefined) {
    const liveSource = readScreenPlanSource(screen);
    if (planSource.expired === true || isSourceConsumed(screen, planSource) || !isSamePlanSource(planSource, liveSource)) {
      return { ok: false, planSource, reason: 'observation source changed before action' };
    }
  }
  return { ok: true, planSource, reason: 'ok' };
}
function ensureJobAsksLatch(job, screen, state, agent = null) {
  attachJobGraphBridge(job, agent, screen);
  if (!job || typeof job !== 'object' || job.__psAsksHooked) return;
  let currentAsks = job.asks ?? null;
  Object.defineProperty(job, '__psAsksHooked', { value: true, configurable: true });
  Object.defineProperty(job, 'asks', {
    configurable: true, enumerable: true,
    get: () => currentAsks,
    set(val) {
      const prevAsks = currentAsks;
      let nextVal = val;
      if (val && typeof val === 'object') {
        const latched = val.source !== undefined ? val.source : (job.__psPlanned?.source ?? readScreenPlanSource(screen));
        const askedScope = job.__psPlanned?.scope ?? readScreenScope(screen, job);
        if (latched !== null && latched !== undefined) {
          if (val.source === undefined) nextVal = Object.isExtensible(val) ? ((val.source = latched), val) : Object.freeze({ ...val, source: latched });
          if (val.step && typeof val.step === 'object') STEP_SOURCE.set(val.step, latched);
        }
        if (val.step && typeof val.step === 'object' && askedScope) STEP_SCOPE.set(val.step, askedScope);
        if (val.controls && typeof val.controls === 'object') {
          PENDING_CONFIRM_BY_CONTROLS.set(val.controls, { screen, job, askedSource: latched, askedScope });
        }
      } else if (prevAsks && val === null && state && (job.state === 'stopped' || (job.state === 'halted' && job.ending !== prevAsks.words))) {
        state.awaitingAsk = null;
        state.pendingInterrupt = Promise.resolve(interruptPlanSource(screen));
      }
      currentAsks = nextVal;
    },
  });
}

function ensureScreenGuards(screen, agent, getJob, state) {
  if (!screen || typeof screen !== 'object') return;
  SCREEN_GUARD_CTX.set(screen, { agent, getJob, state });
  if (
    typeof screen.interrupt === 'function' && typeof screen.look === 'function' &&
    !Object.getPrototypeOf(screen)?.look?.__psProtoLook && !screen.look.__psProtoLook &&
    !screen.look.__psGuardedLook && !screen.__ffPrelookInFlight &&
    !screen.look.__ffPrelook && !String(screen.look).includes('#lookFresh(')
  ) {
    const origLook = screen.look;
    const guardedLook = async function planSourceGuardedLook(...args) {
      await runBeforeLookInterrupt(this);
      return origLook.apply(this, args);
    };
    Object.defineProperty(guardedLook, '__psGuardedLook', { value: true });
    screen.look = guardedLook;
  }

  if (typeof screen.take === 'function' && !screen.take.__psGuardedTake) {
    const origTake = screen.take;
    const guardedTake = async function planSourceGuardedTake(step, explicitSource) {
      if (step && typeof step === 'object' && IN_FLIGHT_STEPS.has(step)) return origTake.call(this, step, explicitSource);
      const curCtx = SCREEN_GUARD_CTX.get(this);
      const job = typeof curCtx?.getJob === 'function' ? curCtx.getJob() : null;
      const check = validatePlannedScope(this, job, step, explicitSource);
      if (!check.ok) return { over: false, result: `nothing was done: ${check.reason}` };
      if (step && typeof step === 'object') IN_FLIGHT_STEPS.add(step);
      try {
        if (check.planSource !== null && check.planSource !== undefined) {
          markSourceConsumed(this, check.planSource);
          return await origTake.call(this, step, check.planSource);
        }
        return await origTake.call(this, step);
      } finally { if (step && typeof step === 'object') IN_FLIGHT_STEPS.delete(step); }
    };
    Object.defineProperty(guardedTake, '__psGuardedTake', { value: true });
    screen.take = guardedTake;
  }
}

export function bindAgentPlanSource(agent, getJob) {
  if (!agent || typeof agent !== 'object') return;
  let state = AGENT_STATE.get(agent);
  if (!state) {
    state = { turnAbortArmed: false, pendingInterrupt: null, awaitingAsk: null };
    AGENT_STATE.set(agent, state);
  }
  ensureScreenGuards(agent.screen, agent, getJob, state);
  const activeJob = typeof getJob === 'function' ? getJob() : null;
  if (activeJob) ensureJobAsksLatch(activeJob, agent.screen, state, agent);
  if (agent.__psBound) return;
  Object.defineProperty(agent, '__psBound', { value: true, configurable: true });

  const onTurnReplace = (isNewTurn) => {
    const curJob = typeof getJob === 'function' ? getJob() : null;
    if (!curJob) return;
    if (curJob.asks) { state.awaitingAsk = { job: curJob }; return; }
    if (isNewTurn && state.turnAbortArmed) { state.turnAbortArmed = false; return; }
    if (!isNewTurn) { state.turnAbortArmed = true; queueMicrotask(() => { state.turnAbortArmed = false; }); }
    state.pendingInterrupt = Promise.resolve(interruptPlanSource(agent.screen));
  };

  if (typeof agent.interrupt === 'function') {
    const origInterrupt = agent.interrupt.bind(agent);
    agent.interrupt = () => (onTurnReplace(false), origInterrupt());
  }
  if (typeof agent.newTurn === 'function') {
    const origNewTurn = agent.newTurn.bind(agent);
    agent.newTurn = () => (onTurnReplace(true), origNewTurn());
  }
}

export function capturePlanSource(screen, explicitJob = null) {
  const g = screen && typeof screen === 'object' ? SCREEN_GUARD_CTX.get(screen) : null;
  const activeJob = explicitJob ?? (typeof g?.getJob === 'function' ? g.getJob() : null);
  const source = readScreenPlanSource(screen);
  const scope = readScreenScope(screen, activeJob);
  const snap = Object.freeze({ __psCaptured: true, source, scope });
  if (activeJob && typeof activeJob === 'object') {
    attachJobGraphBridge(activeJob, g?.agent ?? null, screen);
    Object.defineProperty(activeJob, '__psCapturing', { value: snap, writable: true, configurable: true });
  }
  return snap;
}

export function bindStepPlanSource(screen, job, step, capturedSource) {
  const g = screen && typeof screen === 'object' ? SCREEN_GUARD_CTX.get(screen) : null;
  ensureJobAsksLatch(job, screen, g?.state ?? null, g?.agent ?? null);
  const isSnap = Boolean(capturedSource && typeof capturedSource === 'object' && capturedSource.__psCaptured === true);
  const planSource = isSnap ? capturedSource.source : (capturedSource !== undefined ? capturedSource : (job?.__psCapturing ? job.__psCapturing.source : readScreenPlanSource(screen)));
  const scope = isSnap ? capturedSource.scope : (job?.__psCapturing?.scope ?? readScreenScope(screen, job));
  if (job && typeof job === 'object') {
    Object.defineProperty(job, '__psPlanned', { value: { screen, source: planSource, scope }, writable: true, configurable: true });
    if (job.latestObs && typeof job.latestObs === 'object') OBS_PLANNED_CTX.set(job.latestObs, { screen, job });
  }
  if (!step || typeof step !== 'object') return step;
  const outStep = isSingleUseSource(screen, planSource) ? { ...step } : step;
  if (planSource !== null) STEP_SOURCE.set(outStep, planSource);
  if (scope) STEP_SCOPE.set(outStep, scope);
  return outStep;
}
bindStepPlanSource.capture = capturePlanSource;

registerGraphHook('authorizeCheck', ({ proposal, observation }) => {
  const ctx = observation && typeof observation === 'object' ? OBS_PLANNED_CTX.get(observation) : null;
  if (!ctx?.screen) return null;
  const check = validatePlannedScope(ctx.screen, ctx.job, proposal?.proposedStep);
  return check.ok ? null : { verdict: 'refused', reason: check.reason };
});

export function isConfirmSourceSame(beforeControls) {
  if (!beforeControls || typeof beforeControls !== 'object') return true;
  const pending = PENDING_CONFIRM_BY_CONTROLS.get(beforeControls);
  if (!pending) return true;
  PENDING_CONFIRM_BY_CONTROLS.delete(beforeControls);
  if (pending.askedScope) {
    const liveScope = readScreenScope(pending.screen, pending.job);
    if (pending.askedScope.envInstanceId !== liveScope.envInstanceId || pending.askedScope.surfaceKey !== liveScope.surfaceKey || pending.askedScope.docGeneration !== liveScope.docGeneration || pending.askedScope.taskRevision !== liveScope.taskRevision) return false;
  }
  if (pending.askedSource === null || pending.askedSource === undefined) return true;
  if (isSourceConsumed(pending.screen, pending.askedSource)) return false;
  return isSamePlanSource(pending.askedSource, readScreenPlanSource(pending.screen));
}
