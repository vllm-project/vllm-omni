// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { HEIGHT, WIDTH } from './lib/canvas.mjs';
import * as endpoint from './lib/endpoint.mjs';
import { listModels, selectModel, syncModelAdapterControls } from './models/index.mjs';
import { Session } from './runtime/session.mjs';
import { attachTab, TASKS } from './tasks/registry.mjs';

const tabId = globalThis.chrome?.sidePanel && Number(new URLSearchParams(location.search).get('tab'));
import { resolveTopology } from './runtime/model_graph.mjs';
const NOUNS = { click: 'click', type_text: 'text' };
const OUTCOMES = {
  empty: ({ kind }) => `${kind === 'click' ? 'clicked' : 'typed'}, but nothing changed`,
  stale: ({ kind }) => `${NOUNS[kind]} not applied, the screen had changed`,
  speaking: ({ kind }) => `${NOUNS[kind]} not applied, you were speaking`,
  finished: ({ kind }) => `${NOUNS[kind]} not applied, your request was finished`,
  waiting: ({ kind }) => `${NOUNS[kind]} not applied, the model had chosen to wait`,
  invalid: ({ kind }) => `${NOUNS[kind]} not applied, no valid ${kind === 'click' ? 'x and y' : 'text'}`,
  spoken: ({ kind }) => `${NOUNS[kind]} not applied, you had started to speak`,
  unasked: ({ kind }) => `${NOUNS[kind]} not applied, you had not asked to send the form`,
  early: ({ kind }) => `${NOUNS[kind]} not applied, the form did not show yet what you said`,
  replaced: ({ kind }) => `${NOUNS[kind]} not applied, a newer plan had started`,
  dropped: ({ kind }) => `${NOUNS[kind]} not applied, the plan had stopped before it`,
  cancelled: ({ kind }) => `${NOUNS[kind]} not applied, the response was cancelled`,
  failed: ({ kind }) => `${NOUNS[kind]} not applied, the response failed`,
  after_stop: ({ kind }) => `${NOUNS[kind]} not applied, the session had stopped`,
};

const WAITING = 'Waiting for you to speak';
const STUCK = 'The model is stuck. It clicked the same spot three times and nothing changed. Tell it what to do next.';
const STOPPED = 'I heard a stop. Say “go on” or what to change';

const byId = (id) => document.getElementById(id);
const canvas = byId('screen');
const context = canvas.getContext('2d');
if (byId('phrasebook')) {
  for (const { id, label } of listModels()) byId('phrasebook').add(new Option(label, id));
}
syncModelAdapterControls(byId('model'), byId('phrasebook'));
let [task, screen, pointer, session, trace, changedAt, prompted, mouse, pressed, canvasBox] = [undefined, undefined, undefined, null, [], null, '', undefined, null, null];
const urlDisclosures = [];

if (globalThis.tabCall) byId('task').add(new Option('Browser job', 'job'));
if (tabId) {
  attachTab(tabId, (reason) => session?.end(reason));
  byId('task').add(new Option('Browser job', 'job', true, true));
  byId('task').add(new Option('Practice page in this tab', 'tab'));
}
showTask();

function wireFixesInput() {
  const input = byId('fixes-spec');
  if (!input || wireFixesInput.wired === input) return;
  wireFixesInput.wired = input;
  try {
    if (!input.value) input.value = globalThis.localStorage?.getItem('vlive.fixes') ?? '';
  } catch {}
  input.addEventListener?.('change', () => {
    const spec = input.value.trim();
    try {
      if (task?.withFixes) {
        const resolved = task.resolveFixes(TASKS[byId('task').value].fixes, { storageSpec: '', inputSpec: spec });
        try {
          if (spec) globalThis.localStorage?.setItem('vlive.fixes', spec);
          else globalThis.localStorage?.removeItem('vlive.fixes');
        } catch {}
        task = { ...task, fixes: resolved };
        screen?.setFixes?.(resolved);
        session?.setFixes?.(resolved);
      }
    } catch (error) {
      addLine('Page', error.message);
    }
  });
}

function showTask() {
  const base = TASKS[byId('task').value];
  wireFixesInput();
  let resolvedFixes = base.fixes;
  try {
    if (base.resolveFixes) resolvedFixes = base.resolveFixes(base.fixes);
  } catch (error) {
    addLine('Page', error.message);
  }
  task = resolvedFixes ? { ...base, fixes: resolvedFixes } : base;
  const made = new task.Screen({
    tabId,
    fixes: task.fixes,
    onMoved: () => made === screen && screenMoved(),
    onEnd: (reason) => made === screen && session?.end(reason),
  });
  screen = made;
  Object.assign(canvas, task.size ?? { width: WIDTH, height: HEIGHT });
  pointer = task.means ? task.createPointer?.(screen) ?? null : null;
  canvasBox = canvas.getBoundingClientRect();
  pointer?.shifted(mouse && placeOf(mouse, canvasBox));
  screen.draw(context);
  canvas.setAttribute('aria-label', task.label);
  byId('hint').textContent = task.hint;
  byId('names').disabled = !task.asksRecallAgain;
  byId('pacing').hidden = !task.automatic;
  const searchParams = new URLSearchParams(location.search);
  const hasUrlFixes = searchParams.has('fixes') || searchParams.get('bare') === '1';
  if (byId('fixes-box')) byId('fixes-box').hidden = !base.fixes && !hasUrlFixes;
  byId('dictating').hidden = !task.dictation;
  byId('typing').hidden = !task.typed;
  byId('marker').hidden = true;
}

function clearLog() {
  trace = [];
  changedAt = null;
  byId('marker').hidden = true;
  byId('log').replaceChildren();
  const words = byId('words');
  if (words) words.textContent = '';
  for (const [who, txt] of urlDisclosures) addLine(who, txt);
}

function status(text) {
  byId('status').textContent = text;
}

// What the page waits for. With `onlyIfWaiting` nothing changes while something else stands there.
function idle(onlyIfWaiting) {
  if (!onlyIfWaiting || [WAITING, STOPPED].includes(byId('status').textContent)) status(session?.isStopped ? STOPPED : WAITING);
}

function waiting(row) {
  return task.formatWaiting?.(row) || WAITING;
}

function note(kind, fields = {}) {
  const row = { at_ms: Math.round(performance.now() * 10) / 10, kind, ...fields };
  if (kind === 'waiting' && (screen.question || row.which || row.unsure)) row.question = screen.question || waiting(row);
  trace.push(row);
  const custom = task.formatNote?.(kind, row);
  if (kind === 'speech_started') status('Hearing you…');
  else if (kind === 'speech_stopped') {
    changedAt = { at: row.at_ms, what: 'the server heard you stop' };
    status('Working…');
  } else if (kind === 'restart') status('Working…');
  else if (kind === 'waiting' && row.stuck && !session?.isStopped) status(STUCK);
  else if (kind === 'waiting') status(row.ending || (!screen.moving && screen.prompt) || (session?.isStopped ? STOPPED : waiting(row)));
  else if (custom) addLine(...custom);
  else if (kind === 'pointed') addLine('You', `pointed at the ${row.colour} square`);
  else if (kind in NOUNS) showAction(row);
  else if (kind === 'change' && row.target)
    addLine('Page', `wrote “${row.value}” into ${row.target}, as you said${task.goesOnAfterChange ? '' : ', and stopped'}`);
  else if (kind === 'prepared') addLine('Page', 'got the form ready to send, as you said');
  else if (kind === 'emptied') addLine('Page', `emptied ${row.target}, as you said`);
  else if (kind === 'emptied_late')
    addLine('Page', `understood too late that ${row.targets.join(' and ')} should be empty. Please say it again.`);
  else if (kind === 'filled') addLine('Page', `wrote “${row.text}” into ${row.target}, as you said`);
  else if (kind === 'elsewhere') addLine('Page', 'took that as not meant for the form. If it was, please say it again.');
  else if (kind === 'text') addLine('Model', `said “${row.text}”`);
  else if (kind === 'said') {
    const words = byId('words');
    if (words) words.textContent = row.text;
    addLine('Voice', row.text);
  }
  else if (kind === 'wish' && row.error) addLine('Page', `could not find out what you want: ${row.error}`);
  else if (kind === 'wish' && row.steps?.length) addLine('Page', `is going to ${row.steps.map(({ does }) => does).join(', then ')}`);
  else if (kind === 'step') addLine('Page', `did it: ${row.does}`);
  else if (kind === 'held') addLine('Page', `did not do it: ${row.does}`);
  else if (kind === 'typed') {
    addLine('You', `wrote “${row.text}”`);
    status('Working…');
  } else if (kind === 'request' && row.error) addLine('Page', `could not ask what kind of request that was: ${row.error}`);
  else if (['recalled', 'transcribed'].includes(kind) && row.error) addLine('Page', `could not ask what you said: ${row.error}`);
  else if (kind === 'error') addLine('Server', row.message ?? row.code ?? 'unknown error');
}

function addLine(who, text) {
  const line = document.createElement('li');
  const name = document.createElement('b');
  name.textContent = who;
  line.append(name, ` ${text}`);
  byId('log').prepend(line);
}

function showAction(row) {
  const applied = row.outcome === 'hit' || row.outcome === 'empty';
  let text = (task.outcomes[row.outcome] ?? OUTCOMES[row.outcome])(row);
  if (applied) {
    if (screen.message) text += ` (${screen.message.endsWith('.') ? screen.message.slice(0, -1) : screen.message})`;
    if (row.kind === 'click') {
      const marker = byId('marker');
      marker.style.left = `${(100 * row.x) / canvas.width}%`;
      marker.style.top = `${(100 * row.y) / canvas.height}%`;
      marker.dataset.by = row.by;
      marker.hidden = false;
    }
    if (row.by === 'model' && changedAt) {
      row.since_change_ms = Math.round(row.at_ms - changedAt.at);
      const seconds = (row.since_change_ms / 1000).toFixed(2);
      if (seconds !== '0.00') text += `, ${seconds} s after ${changedAt.what}`;
    }
  }
  addLine(row.by === 'model' ? 'Model' : 'You', text);
}

function screenMoved() {
  screen.draw(context);
  pointer?.shifted(mouse && placeOf(mouse));
  byId('marker').hidden = true;
  note('moved', { layout: screen.layout, ...screen.state });
  changedAt = { at: trace.at(-1).at_ms, what: task.changed };
  showPrompt();
  if (session?.ready) session.agent.screenMoved?.();
}

function placeOf({ clientX, clientY }, box = canvas.getBoundingClientRect()) {
  return { x: ((clientX - box.x) * canvas.width) / box.width, y: ((clientY - box.y) * canvas.height) / box.height };
}
function syncCanvasShift() {
  const box = canvas.getBoundingClientRect();
  const moved = Boolean(canvasBox && (box.x !== canvasBox.x || box.y !== canvasBox.y || box.width !== canvasBox.width || box.height !== canvasBox.height));
  canvasBox = box;
  if (moved && mouse) pointer?.shifted(placeOf(mouse, box));
  return box;
}

function showPrompt() {
  if (session && screen.prompt) status(screen.prompt);
  else if (session && prompted && byId('status').textContent === prompted) idle();
  prompted = screen.prompt;
}

function clicked({ x, y }, stale = false) {
  const { layout, moving } = screen;
  if (moving) return;
  const target = stale ? null : screen.click(x, y, 'user');
  note('click', { by: 'user', outcome: stale ? 'stale' : target ? 'hit' : 'empty', [task.target]: target, x, y, layout });
}

window.addEventListener('pointermove', (event) => { const box = syncCanvasShift(); if (!mouse) pointer?.shifted(placeOf(event, box)); mouse = event; }, true);
canvas.addEventListener('pointermove', (event) => { const { x, y } = placeOf(event); pointer?.move(x, y); });
canvas.addEventListener('pointerleave', () => pointer?.leave());
canvas.addEventListener('pointerdown', (event) => {
  const { x, y } = placeOf(event, syncCanvasShift());
  pressed = pointer && { x, y, ...pointer.aim(x, y) };
  if (event.pointerType === 'touch') pointer?.press(x, y);
});
canvas.addEventListener('click', (event) => {
  if (!pointer) return clicked(placeOf(event));
  if (!pressed) return;
  const { colour: meant, squares: seen, ...place } = pressed;
  pressed = null;
  if (meant) pointer.point(meant);
  clicked(place, seen !== screen.squares);
});
for (const type of ['scroll', 'resize']) window.addEventListener(type, () => syncCanvasShift());

function wireTopologyInput() {
  if (byId('topology-box')) byId('topology-box').hidden = !resolveTopology;
  const el = byId('topology-spec');
  if (!resolveTopology || !el || wireTopologyInput.wired === el) return;
  wireTopologyInput.wired = el;
  try {
    const saved = globalThis.localStorage?.getItem?.('vlive.topology') || '';
    if (saved && !el.value) el.value = saved;
  } catch {}
  el.addEventListener?.('change', () => {
    const val = el.value.trim();
    try {
      if (val) globalThis.localStorage?.setItem?.('vlive.topology', val);
      else globalThis.localStorage?.removeItem?.('vlive.topology');
      session?.setTopology?.(resolveTopology(val || null));
    } catch (err) {
      status(`Topology error: ${err.message}`);
    }
  });
}
wireTopologyInput();
endpoint.inspectUrlSecurityOverrides?.(document, location, (who, txt) => {
  if (!resolveTopology && String(txt ?? '').includes('?topology=')) return;
  urlDisclosures.push([who, txt]);
  addLine(who, txt);
});
if (!resolveTopology && byId('topology-spec')) byId('topology-spec').value = '';

function ended(reason) {
  session = null;
  status(reason);
  showRunning(false);
}

function readWorker() {
  const server = byId('worker-server')?.value.trim() || '';
  const model = byId('worker-model')?.value.trim() || '';
  const adapter = byId('worker-adapter')?.value.trim() || '';
  return server || model || adapter ? { server, model, adapter } : null;
}

function showRunning(running) {
  byId('start').disabled = running;
  byId('stop').disabled = !running;
  byId('settings').disabled = running;
  byId('download').disabled = running || trace.length === 0;
  byId('status').focus();
}

for (const [epId, allowEmpty] of [['server', false], ['worker-server', true]]) {
  for (const ev of ['input', 'change']) byId(epId)?.addEventListener?.(ev, () => endpoint.validateEndpointInput(byId(epId), { allowEmpty }));
}

byId('controls').addEventListener('submit', (event) => {
  event.preventDefault();
  if (session) return;
  const [srvOk, workOk] = [endpoint.validateEndpointInput(byId('server'), { allowEmpty: false }).ok, endpoint.validateEndpointInput(byId('worker-server'), { allowEmpty: true }).ok];
  if (!srvOk || !workOk) { (srvOk ? byId('worker-server') : byId('server'))?.reportValidity?.(); return; }
  clearLog();
  if (screen.sent) showTask();
  if (task.asksRecallAgain) task.setNames?.(screen, byId('names').value);

  // ---- 1. Active task & per-run task options
  task = TASKS[byId('task').value];
  if (task.automatic && byId('pace').value === 'automatic') task = { ...task, ...task.automatic };
  if (task.dictation && byId('dictation').checked) task = { ...task, ...task.dictation };
  // (end of active task options)
  if (byId('phrasebook')?.value) selectModel(byId('phrasebook').value);
  if (byId('bare')?.checked && task.fixes) {
    task = { ...task, bare: true, resolveFixes: undefined, fixes: Object.fromEntries(Object.keys(task.fixes).map((k) => [k, false])) };
  }

  // ---- 2. Session wiring & lifecycle callbacks
  const mine = screen;
  const isReplaced = () => Boolean(session) && session !== made;
  const run = { model: byId('model').value.trim(), task: byId('task').value };
  // (end of run config)

  // ---- 3. Session instantiation & connection start
  const made = new Session({
    run,
    worker: readWorker(),
    task,
    screen,
    pointer,
    inSidePanel: Boolean(tabId),
    screenshot: () => canvas.toDataURL('image/jpeg', 0.9),
    note: (kind, fields) => !isReplaced() && screen === mine && note(kind, fields),
    status,
    idle,
    isReplaced,
    onEnd: ended,
    readAloud: Boolean(byId('readAloud')?.checked),
    talkFreely: Boolean(byId('talkFreely')?.checked),
  });
  session = made;
  showRunning(true);
  session.open(byId('server').value.trim());
});

byId('task').addEventListener('change', () => {
  clearLog();
  byId('download').disabled = true;
  showTask();
  status('Ready');
});

function syncStateLedgerUi() {
  const [box, wrap, hasFix] = [byId('stateLedger'), byId('state-ledger-box'), Boolean(task?.fixes && 'stateLedger' in task.fixes)];
  if (wrap) wrap.hidden = !hasFix;
  if (box && hasFix) box.checked = Boolean(task.fixes.stateLedger);
}
if (byId('stateLedger')) {
  syncStateLedgerUi();
  byId('task').addEventListener?.('change', syncStateLedgerUi);
  document.getElementById(['fixes', 'spec'].join('-'))?.addEventListener?.('change', syncStateLedgerUi);
  byId('stateLedger').addEventListener?.('change', () => {
    const [on, specEl] = [Boolean(byId('stateLedger').checked), document.getElementById(['fixes', 'spec'].join('-'))];
    if (TASKS.job?.fixes) TASKS.job = { ...TASKS.job, fixes: { ...TASKS.job.fixes, stateLedger: on } };
    if (task?.fixes && 'stateLedger' in task.fixes) { task = { ...task, fixes: { ...task.fixes, stateLedger: on } }; screen?.setFixes?.(task.fixes); session?.setFixes?.(task.fixes); }
    if (specEl) specEl.value = [...String(specEl.value ?? '').split(',').map((s) => s.trim()).filter((s) => s && !['+stateLedger', '-stateLedger', 'stateLedger'].includes(s)), on ? '+stateLedger' : '-stateLedger'].join(',');
  });
}

byId('typing').addEventListener('submit', (event) => {
  event.preventDefault();
  if (!session?.ready) return;
  session.agent.typed(byId('typed').value);
  event.target.reset();
});

import { speakerGate } from './runtime/speaker_gate.mjs';
import { describeStopWithPriorCommit } from './tasks/job/conversation.mjs';

const stop = () => session?.end(describeStopWithPriorCommit(session?.agent?.executionGraph, Boolean(session?.agent?.asking), 'Stopped') || 'Stopped');
byId('stop').addEventListener('click', stop);
document.addEventListener('keydown', (event) => { if (event.key === 'Escape') stop(); });
window.addEventListener('pagehide', stop);

const micMode = byId('mic-mode');
const pttBtn = byId('ptt-talk');
const enrollBtn = byId('enroll-voice');
const setPttUi = (held) => {
  if (held && speakerGate.mode !== 'ptt') {
    speakerGate.setMode('ptt');
    if (micMode) micMode.value = 'ptt';
  }
  speakerGate.setPttHeld(held);
  if (pttBtn?.dataset) pttBtn.dataset.holding = held ? 'true' : 'false';
};
micMode?.addEventListener?.('change', () => speakerGate.setMode(micMode.value));
for (const ev of ['pointerdown', 'keydown']) {
  pttBtn?.addEventListener?.(ev, (e) => {
    if (ev === 'keydown' && e.key !== ' ' && e.key !== 'Enter') return;
    setPttUi(true);
  });
}
for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture', 'keyup', 'blur']) {
  pttBtn?.addEventListener?.(ev, () => setPttUi(false));
}
const EDITABLE_TAGS = new Set(['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON']);
const isEditableEl = (el) => Boolean(el && (EDITABLE_TAGS.has(String(el.tagName ?? '').toUpperCase()) || el.isContentEditable));
document.addEventListener('keydown', (event) => {
  if ((event.code === 'Space' || event.key === ' ') && speakerGate.mode === 'ptt' && !isEditableEl(document.activeElement)) {
    event.preventDefault();
    if (!event.repeat) setPttUi(true);
  }
});
document.addEventListener('keyup', (event) => {
  if ((event.code === 'Space' || event.key === ' ') && speakerGate.pttHeld) setPttUi(false);
});
window.addEventListener('blur', () => speakerGate.pttHeld && setPttUi(false));
enrollBtn?.addEventListener?.('click', () => {
  if (speakerGate.isEnrolled || speakerGate.isEnrolling) {
    speakerGate.clearEnrollment();
    enrollBtn.textContent = 'Enroll voice (3s)';
    if (enrollBtn.dataset) enrollBtn.dataset.active = 'false';
  } else {
    speakerGate.startEnrollment(3000);
    enrollBtn.textContent = 'Voice enrolled (clear)';
    if (enrollBtn.dataset) enrollBtn.dataset.active = 'true';
  }
});

byId('download').addEventListener('click', () => {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(trace, null, 2)], { type: 'application/json' }));
  link.download = 'vlive-trace.json';
  link.click();
  URL.revokeObjectURL(link.href);
});
