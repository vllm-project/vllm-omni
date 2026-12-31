// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { afterEach, test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

import {
  activeModel,
  argumentsOf,
  clicking,
  DEFAULT_MINICPM_MODEL,
  DEFAULT_QWEN_MODEL,
  dictating,
  inferAdapterForModel,
  isMiniCpmModelId,
  listModels,
  modelFor,
  parseMiniCpmXmlToolCall,
  parseRequest,
  question,
  recalling,
  registerModel,
  requestQuestion,
  resolveAdapterForModel,
  selectModel,
  stopping,
  stripThinkingBlocks,
  syncModelAdapterControls,
  translating,
} from '../../apps/vlive/web/models/index.mjs';
import * as modelsIndex from '../../apps/vlive/web/models/index.mjs';
import { Questions } from '../../apps/vlive/web/runtime/transport.mjs';
import { Agent as JobAgent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(HERE, '../../apps/vlive/web');

afterEach(() => {
  selectModel('qwen_omni');
});

test('models/index.mjs registers qwen_omni and minicpm_o, and zero files outside models/ mention specific model adapters', () => {
  const ids = listModels().map((m) => m.id);
  assert.ok(ids.includes('qwen_omni'));
  assert.ok(ids.includes('minicpm_o'));

  const walk = (dir) =>
    readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
      const full = path.join(dir, e.name);
      return e.isDirectory() ? walk(full) : [full];
    });
  const outsideModels = walk(WEB_DIR).filter((f) => {
    const rel = path.relative(WEB_DIR, f);
    return !rel.startsWith('models/') && (rel.endsWith('.mjs') || rel.endsWith('.html'));
  });
  const isWordChar = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c === '_';
  const hasWholeWord = (src, word) => {
    for (let pos = 0; ; ) {
      const idx = src.indexOf(word, pos);
      if (idx === -1) return false;
      if (!isWordChar(src[idx - 1] ?? '') && !isWordChar(src[idx + word.length] ?? '')) return true;
      pos = idx + word.length;
    }
  };
  for (const file of outsideModels) {
    const src = readFileSync(file, 'utf8');
    assert.ok(
      !hasWholeWord(src, 'qwen_omni') && !hasWholeWord(src, 'minicpm_o'),
      `${path.relative(WEB_DIR, file)} must not reference a specific model adapter`,
    );
  }
});

test('selectModel dynamically updates ALL phrasebook exports (including translating, dictating, recalling) and modelFor isolates worker builders', () => {
  const qwenTranslate = translating.after[0].text;
  selectModel('minicpm_o');
  assert.equal(activeModel().id, 'minicpm_o');
  assert.notEqual(translating.after[0].text, qwenTranslate, 'translating object binding must switch dynamically');
  assert.ok(translating.after[0].text.includes('Translate the spoken audio into plain English'));
  assert.ok(dictating('English').after[0].text.includes('Transcribe the spoken English audio verbatim'));

  // modelFor('qwen_omni') builds Qwen XML requests without mutating the active minicpm_o model
  const isolatedQwen = modelFor('qwen_omni');
  assert.equal(activeModel().id, 'minicpm_o');
  const qwenBody = isolatedQwen.requestQuestion(clicking, 'Qwen/Qwen3-Omni-30B-A3B-Instruct', [new ArrayBuffer(320)], 16000);
  assert.ok(qwenBody.messages[0].content.includes('<tools>'));

  selectModel('qwen_omni');
  assert.equal(translating.after[0].text, qwenTranslate, 'switching back to qwen_omni restores Qwen translating');
});

test('MiniCPM-o adapter builds native OpenAI JSON tools without Qwen XML, vLLM regex, logprobs, or continue_final_message', () => {
  selectModel('minicpm_o');
  const pcm = [new ArrayBuffer(320)];
  const body = requestQuestion(clicking, 'openbmb/MiniCPM-o-5_5', pcm, 16000);
  assert.ok(Array.isArray(body.tools) && body.tools.length === 1, 'should emit OpenAI tools array');
  assert.equal(body.tools[0].function.name, 'request');
  assert.ok(!body.messages[0].content.includes('<tools>') && !body.messages[0].content.includes('<tool_call>'), 'must not inject Qwen XML tags');
  assert.equal(body.structured_outputs, undefined);
  assert.equal(body.logprobs, undefined);

  const stopBody = requestQuestion(stopping, 'openbmb/MiniCPM-o-5_5', pcm, 16000);
  assert.equal(stopBody.continue_final_message, undefined);
  assert.deepEqual(body.chat_template_kwargs, { enable_thinking: false });
  assert.deepEqual(stopBody.chat_template_kwargs, { enable_thinking: false });
  assert.equal(stopBody.messages.at(-1).role, 'user');
  assert.ok(stopBody.messages.at(-1).content.at(-1).text.includes('Begin your answer with:'));

  assert.deepEqual(
    parseRequest(clicking, '{"name": "request", "arguments": {"kind": "number_of_clicks_request", "times": 3}}'),
    { kind: 'number', times: 3 },
  );
  assert.deepEqual(argumentsOf('```json\n{"steps": [{"press": "Friday"}]}\n```'), { steps: [{ press: 'Friday' }] });
});

test('Bug #6 fix: recalling.instructions evaluates navigator.language per request, and >65 KB WAV audio encodes without stack overflow', () => {
  const prevDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  try {
    Object.defineProperty(globalThis, 'navigator', { value: { language: 'en-US' }, configurable: true, writable: true });
    assert.ok(!recalling.instructions.includes('赵雷'));
    Object.defineProperty(globalThis, 'navigator', { value: { language: 'zh-CN' }, configurable: true, writable: true });
    assert.ok(recalling.instructions.includes('赵雷'), 'Chinese locale must dynamically enable native-script instruction');
    Object.defineProperty(globalThis, 'navigator', { value: { language: 'en-GB' }, configurable: true, writable: true });
    assert.ok(!recalling.instructions.includes('赵雷'));
  } finally {
    if (prevDesc) Object.defineProperty(globalThis, 'navigator', prevDesc);
    else delete globalThis.navigator;
  }

  // >65 KB PCM audio buffer (200 KB) must not throw RangeError: Maximum call stack size exceeded
  const largePcm = [new Uint8Array(200_000).fill(7).buffer];
  const encoded = requestQuestion(clicking, 'Qwen/Qwen3-Omni-30B-A3B-Instruct', largePcm, 16000);
  const wavB64 = encoded.messages[0].role === 'system' ? encoded.messages[1].content[0].input_audio.data : '';
  assert.ok(wavB64.length > 260_000, '200 KB WAV payload should encode cleanly to base64');
});

test('Questions.answer handles native OpenAI message.tool_calls when message.content is null', async () => {
  selectModel('minicpm_o');
  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = async () => ({
      ok: true,
      async json() {
        return {
          choices: [
            {
              message: {
                role: 'assistant',
                content: null,
                tool_calls: [{ id: 'tc_1', type: 'function', function: { name: 'request', arguments: '{"kind":"stop_request"}' } }],
              },
            },
          ],
        };
      },
    });
    const q = new Questions('openbmb/MiniCPM-o-5_5');
    q.connect(new URL('ws://localhost:8091/v1/realtime'));
    const res = await q.answer(clicking, [new ArrayBuffer(320)], new AbortController().signal);
    assert.deepEqual(res, { kind: 'stop' });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('registerModel plugs in a pretend model end-to-end and main.mjs populates #phrasebook once without duplicating on task change', async () => {
  const base = activeModel();
  let calledPretendRules = false;
  registerModel('pretend_model', {
    label: 'Pretend test model',
    calls: {
      toolOf: ({ name = 'request', kinds }) => ({ type: 'function', function: { name, parameters: { kinds: Object.keys(kinds) } } }),
      tools: (t) => t,
      answers: () => null,
      parseCall: (text) => JSON.parse(text).arguments ?? JSON.parse(text),
      argumentsOf: (text) => JSON.parse(text),
    },
    capabilities: { nativeTools: true, structuredJson: false, continueFinalMessage: false, logprobs: false, duplexTools: false },
    words: {
      ...base.words,
      rules: () => {
        calledPretendRules = true;
        return 'PRETEND_RULES_ONLY';
      },
      examples: () => '',
    },
  });
  selectModel('pretend_model');

  const asks = [];
  const took = [];
  const screen = {
    controls: [],
    cells: [],
    heard() {},
    async look() {
      screen.controls = [{ n: 1, tag: 'A', id: 1, kind: 'button', name: 'Open', of: '', now: '', value: '', place: '', out: '', x: 50, y: 50, w: 40, h: 20 }];
    },
    async take(step) {
      took.push(step);
      return { over: false, result: 'the page changed: opened' };
    },
    shown: () => 'data:shown',
    cutOut: () => 'data:cut',
    wholePage: () => 'data:page',
    closeUp: () => 'data:close',
    drawing: () => ({ url: 'data:d', look: Array(16).fill(1), placeOf: ([x, y]) => ({ x, y }) }),
  };

  let turn = 0;
  const agent = new JobAgent({
    screen,
    task: { ...job, fixes: { ...job.fixes, check: false, finds: false, more: false, pairs: false, sure: false } },
    note() {},
    recorded: () => [],
    ask: async (parts) => {
      asks.push(question('pretend-1', parts, [], 16000));
      turn += 1;
      return turn === 1 ? 'Clicking A.\n{"do": "click", "on": "A"}' : 'Finished.\n{"do": "done"}';
    },
  });

  await agent.typed('Click Open');
  assert.equal(calledPretendRules, true);
  assert.equal(asks[0].messages[0].content, 'PRETEND_RULES_ONLY');
  assert.equal(took.length, 1);

  // Portable self-contained DOM harness verifying CRITICAL BUG 1 fix:
  // #phrasebook populates once at init, switching #task does not duplicate options, and !screen.sent does not reset screen.
  selectModel('qwen_omni');
  const prevGlobals = {
    window: globalThis.window,
    document: globalThis.document,
    location: globalThis.location,
    Option: globalThis.Option,
  };
  try {
    const els = new Map();
    const makeEl = (id) => ({
      id,
      value: id === 'task' ? 'squares' : id === 'pace' ? 'normal' : id === 'server' ? 'ws://localhost:8091' : 'Qwen/Qwen3-Omni-30B-A3B-Instruct',
      checked: false,
      disabled: false,
      hidden: false,
      textContent: '',
      style: {},
      dataset: {},
      options: [],
      listeners: {},
      add(opt) {
        this.options.push(opt);
        if (!this.value || this.options.length === 1) this.value = opt.value;
      },
      addEventListener(type, fn) {
        (this.listeners[type] ??= []).push(fn);
      },
      emit(type, extra = {}) {
        for (const fn of this.listeners[type] ?? []) fn({ type, target: this, preventDefault() {}, ...extra });
      },
      replaceChildren() {},
      prepend() {},
      setAttribute() {},
      focus() {},
      reset() {},
      getBoundingClientRect: () => ({ x: 0, y: 0, width: 640, height: 480 }),
      getContext: () => new Proxy({}, { get: () => () => ({ width: 10 }) }),
      toDataURL: () => 'data:image/jpeg;base64,AAAA',
    });
    globalThis.Option = function Option(text, value) {
      this.text = text;
      this.value = value;
    };
    globalThis.location = { search: '', origin: 'http://localhost:8091' };
    globalThis.window = { addEventListener() {} };
    globalThis.document = {
      getElementById: (id) => {
        if (!els.has(id)) els.set(id, makeEl(id));
        return els.get(id);
      },
      createElement: (tag) => makeEl(tag),
      addEventListener() {},
    };
    await import(`${pathToFileURL(path.join(WEB_DIR, 'main.mjs')).href}?t=${Date.now()}`);
    const initialCount = els.get('phrasebook').options.length;
    assert.ok(initialCount >= 2, '#phrasebook must populate once on init');
    els.get('task').value = 'form';
    els.get('task').emit('change');
    els.get('task').value = 'squares';
    els.get('task').emit('change');
    assert.equal(els.get('phrasebook').options.length, initialCount, 'switching tasks must NOT duplicate #phrasebook options');
    els.get('phrasebook').value = 'minicpm_o';
    els.get('phrasebook').emit('change');
    assert.equal(activeModel().id, 'minicpm_o', '#phrasebook change event switches active model');
    assert.equal(els.get('model').value, DEFAULT_MINICPM_MODEL, '#phrasebook selecting minicpm_o auto-fills openbmb/MiniCPM-o-5_5');
  } finally {
    for (const [k, v] of Object.entries(prevGlobals)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
    selectModel('qwen_omni');
  }
});

test('openbmb/MiniCPM-o-5_5 <think> stripping, minicpm4_xml <tool_call> parsing, UI model/adapter sync, and ModelGraph auto-inference', async () => {
  assert.equal(DEFAULT_MINICPM_MODEL, 'openbmb/MiniCPM-o-5_5');
  assert.equal(isMiniCpmModelId('openbmb/MiniCPM-o-5_5-AWQ'), true);
  assert.equal(isMiniCpmModelId('Qwen/Qwen3-Omni-30B-A3B-Instruct'), false);
  assert.equal(inferAdapterForModel('openbmb/MiniCPM-o-5_5-GPTQ'), 'minicpm_o');
  assert.equal(inferAdapterForModel('allenai/molmoweb2_9B'), 'molmoweb2');
  assert.equal(inferAdapterForModel('openai/whisper-large-v3-turbo'), 'fast_asr');
  assert.equal(inferAdapterForModel('Qwen/Qwen3-Omni-30B-A3B-Instruct'), 'qwen_omni');
  assert.equal(resolveAdapterForModel('openbmb/MiniCPM-o-5_5').id, 'minicpm_o');

  // Zero-regex <think> stripping across closed, multiple, orphan-close, and unclosed blocks
  assert.equal(stripThinkingBlocks('<think>internal reasoning</think>\n{"kind":"stop_request"}'), '{"kind":"stop_request"}');
  assert.equal(stripThinkingBlocks('<THINK>a</THINK> <think>b</think>Hello'), 'Hello');
  assert.equal(stripThinkingBlocks('prefill thought</think>\nDone'), 'Done');
  assert.equal(stripThinkingBlocks('Answer first <think>truncated'), 'Answer first');

  // Zero-regex minicpm4_xml parser: both <function=name> and <function name="name"> + self-closing + coercion
  assert.deepEqual(
    parseMiniCpmXmlToolCall(
      '<think>count clicks</think>\n<tool_call>\n<function=request>\n<parameter=kind>number_of_clicks_request</parameter>\n<parameter=times>4</parameter>\n</function>\n</tool_call>',
    ),
    { name: 'request', arguments: { kind: 'number_of_clicks_request', times: 4 } },
  );
  assert.deepEqual(
    parseMiniCpmXmlToolCall(
      '<tool_call><function name="click"><parameter name="coordinate">[320, 240]</parameter><parameter name="zip">02138</parameter></function></tool_call>',
    ),
    { name: 'click', arguments: { coordinate: [320, 240], zip: '02138' } },
  );
  assert.deepEqual(parseMiniCpmXmlToolCall('<tool_call><function name="wait"/></tool_call>'), { name: 'wait', arguments: {} });
  assert.deepEqual(
    parseMiniCpmXmlToolCall('<tool_call><function name="click"><param name="targetId">2</param></function></tool_call>'),
    { name: 'click', arguments: { targetId: 2 } },
  );

  // End-to-end minicpm_o parseRequest & argumentsOf on <think> + minicpm4_xml wire text
  selectModel('minicpm_o');
  assert.deepEqual(
    parseRequest(
      clicking,
      '<think>three clicks</think><tool_call><function=request><parameter=kind>number_of_clicks_request</parameter><parameter=times>3</parameter></function></tool_call>',
    ),
    { kind: 'number', times: 3 },
  );
  assert.equal(
    parseRequest(
      stopping,
      '<think>user said stop</think><tool_call><function name="request"><parameter name="kind">stop_request</parameter><parameter name="whom">the person filling out the form.</parameter><parameter name="wants">to stop.</parameter></function></tool_call>',
    ).kind,
    'stop',
  );
  assert.deepEqual(
    argumentsOf('<think>plan</think><tool_call><function name="steps"><parameter name="steps">[{&quot;press&quot;:&quot;Friday&quot;}]</parameter></function></tool_call>'),
    { steps: [{ press: 'Friday' }] },
  );
  selectModel('qwen_omni');
  assert.equal(requestQuestion(clicking, DEFAULT_QWEN_MODEL, [new ArrayBuffer(320)], 16000).chat_template_kwargs, undefined);

  // Bidirectional syncModelAdapterControls (#model <-> #phrasebook)
  const makeCtrl = (value, opts = []) => ({
    value,
    options: opts.map((v) => ({ value: v })),
    listeners: {},
    addEventListener(ev, fn) { (this.listeners[ev] ??= []).push(fn); },
    emit(ev) { for (const fn of this.listeners[ev] ?? []) fn(); },
  });
  const modelEl = makeCtrl(DEFAULT_QWEN_MODEL);
  const adapterEl = makeCtrl('qwen_omni', ['qwen_omni', 'minicpm_o']);
  syncModelAdapterControls(modelEl, adapterEl);
  modelEl.value = 'openbmb/MiniCPM-o-5_5-AWQ';
  modelEl.emit('input');
  assert.equal(adapterEl.value, 'minicpm_o');
  assert.equal(activeModel().id, 'minicpm_o');
  adapterEl.emit('change');
  assert.equal(modelEl.value, 'openbmb/MiniCPM-o-5_5-AWQ', 'must not overwrite custom -AWQ model ID');
  adapterEl.value = 'qwen_omni';
  adapterEl.emit('change');
  assert.equal(activeModel().id, 'qwen_omni');

  // Optional Slice-2 ModelGraph & minicpmRoleCodec verification
  const mgMod = await import('../../apps/vlive/web/runtime/model_graph.mjs').catch(() => null);
  if (mgMod && typeof modelsIndex.encodeRole === 'function') {
    assert.equal(mgMod.parseEndpointSpec('http://127.0.0.1:8098/openbmb/MiniCPM-o-5_5').adapter, 'minicpm_o');
    const encoded = modelsIndex.encodeRole('minicpm_o', 'planner', { jobText: 'Open settings', controls: [] });
    assert.equal(encoded.model, DEFAULT_MINICPM_MODEL);
    assert.deepEqual(encoded.chat_template_kwargs, { enable_thinking: false });
    const decoded = modelsIndex.decodeRole(
      'minicpm_o',
      'planner',
      '<think>click button 2</think><tool_call><function=click><parameter=targetId>2</parameter></function></tool_call>',
      { controls: [{ n: 2, kind: 'button', name: 'Settings', x: 100, y: 80, w: 60, h: 24 }] },
    );
    assert.deepEqual([decoded.op, decoded.targetId], ['click', 2]);

    let seenReq = null;
    const g = mgMod.createModelGraph({
      roles: {
        planner: {
          model: 'openbmb/MiniCPM-o-5_5',
          ask: async (req) => {
            seenReq = req;
            return '<think>ok</think><tool_call><function name="click"><parameter name="targetId">1</parameter></function></tool_call>';
          },
        },
      },
    });
    const plan = await g.run('planner', modelsIndex.asObservation({
      jobText: 'Click Go',
      controls: [{ n: 1, kind: 'button', name: 'Go', x: 40, y: 40, w: 50, h: 24 }],
      screenshotUrl: 'data:image/jpeg;base64,AA==',
    }));
    assert.deepEqual(seenReq?.chat_template_kwargs, { enable_thinking: false });
    assert.deepEqual([plan.op, plan.targetId], ['click', 1]);
  }
});
