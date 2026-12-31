// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex test suite for Territory 2 (`models/` + `runtime/`):
// Enforced by `tools/check_zero_regex.mjs` to contain ZERO regex literals and ZERO `RegExp` constructors.
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { afterEach, test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { asOutcomeIR } from '../../../apps/vlive/web/models/contracts.mjs';
import * as modelsIdx from '../../../apps/vlive/web/models/index.mjs';
import {
  agreeing,
  agreement,
  argumentsOf,
  begun,
  belonging,
  canonicalizePointStep,
  changing,
  clicking,
  dictating,
  drawings,
  entering,
  examples,
  finishing,
  halting,
  leadsOf,
  modelFor,
  moments,
  parseRequest,
  pointing,
  question,
  reallyStopping,
  recalling,
  recallingAgain,
  replying,
  requestQuestion,
  rules,
  selectModel,
  sending,
  stopping,
  tables,
  talk,
  translating,
} from '../../../apps/vlive/web/models/index.mjs';
import { extractToolCallBlocks, functionTool, parseCall } from '../../../apps/vlive/web/models/qwen_omni/calls.mjs';
import { dateIn, drawnAs } from '../../../apps/vlive/web/models/qwen_omni/facts.mjs';
import { withOffers } from '../../../apps/vlive/web/models/qwen_omni/replies.mjs';
import { createDictationCommandClassifier, dictatedIn } from '../../../apps/vlive/web/runtime/dictation.mjs';
import { isIncompleteClause } from '../../../apps/vlive/web/runtime/speaker_gate.mjs';
import { parseText } from '../../../apps/vlive/web/runtime/steps.mjs';
import { Questions } from '../../../apps/vlive/web/runtime/transport.mjs';
import { inPieces, SILENCE } from '../../../apps/vlive/web/runtime/voice.mjs';
import { isShort } from '../../../apps/vlive/web/runtime/voice_player.mjs';
import { checkClaimLines, checkVoiceTruth, detectLanguage, plainSteps, wordsOf, workedSteps } from '../../../apps/vlive/web/runtime/voice_truth.mjs';
import { auditZeroRegex } from '../../../tools/check_zero_regex.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');

function listMjsFiles(relDir) {
  const abs = path.join(ROOT, relDir);
  const out = [];
  for (const entry of readdirSync(abs, { withFileTypes: true })) {
    const childRel = `${relDir}/${entry.name}`;
    if (entry.isDirectory()) out.push(...listMjsFiles(childRel));
    else if (entry.name.endsWith('.mjs')) out.push(childRel);
  }
  return out.sort();
}

afterEach(() => {
  selectModel('qwen_omni');
});

test('all models/ and runtime/ files have 0 regexes, 0 outbound structured_outputs.regex senders, <= 450 lines, and acyclic layer imports', () => {
  const report = auditZeroRegex(ROOT);
  assert.equal(report.totals.outboundRegexSenders, 0);
  assert.equal(report.totals.zeroRegexSuiteSites, 0);
  assert.deepEqual(report.outboundSenders, []);

  const modelFiles = listMjsFiles('apps/vlive/web/models');
  const runtimeFiles = listMjsFiles('apps/vlive/web/runtime');
  assert.equal(modelFiles.length >= 25, true);
  assert.equal(runtimeFiles.length >= 15, true);

  for (const rel of [...modelFiles, ...runtimeFiles]) {
    assert.equal(report.byFile.get(rel), 0, `${rel} must contain 0 regex sites`);
    const src = readFileSync(path.join(ROOT, rel), 'utf8');
    const lineCount = src.endsWith('\n') ? src.split('\n').length - 1 : src.split('\n').length;
    assert.equal(lineCount <= 450, true, `${rel} has ${lineCount} lines (must be <= 450)`);
    assert.equal(src.includes('/tasks/'), false, `${rel} must never import from tasks/`);
    if (rel.startsWith('apps/vlive/web/models/')) {
      assert.equal(src.includes('/runtime/'), false, `${rel} must never import from runtime/`);
    }
  }

  // DFS intra-layer & cross-layer import cycle check across all apps/vlive/web/*.mjs modules (0 circular imports).
  const allWebMjs = listMjsFiles('apps/vlive/web');
  const edges = new Map();
  for (const rel of allWebMjs) {
    const src = readFileSync(path.join(ROOT, rel), 'utf8');
    const deps = [];
    for (const line of src.split('\n')) {
      const fromIdx = line.indexOf(' from ');
      if (fromIdx === -1 && !line.trimStart().startsWith('import ')) continue;
      for (const q of ["'", '"']) {
        const s = line.lastIndexOf(q, line.length - 2);
        const e = line.lastIndexOf(q);
        if (s >= 0 && e > s) {
          const spec = line.slice(s + 1, e);
          if (spec.startsWith('.')) {
            const targetRel = path.posix.normalize(path.posix.join(path.posix.dirname(rel), spec));
            if (targetRel.endsWith('.mjs')) deps.push(targetRel);
          }
          break;
        }
      }
    }
    edges.set(rel, deps);
  }
  const [state, stack, cycles] = [new Map(), [], []];
  function visit(node) {
    state.set(node, 1);
    stack.push(node);
    for (const dep of edges.get(node) ?? []) {
      const st = state.get(dep) ?? 0;
      if (st === 1) cycles.push([...stack.slice(stack.indexOf(dep)), dep].join(' -> '));
      else if (st === 0 && edges.has(dep)) visit(dep);
    }
    stack.pop();
    state.set(node, 2);
  }
  for (const rel of allWebMjs) if (!state.has(rel)) visit(rel);
  assert.deepEqual(cycles, [], `Expected 0 circular imports across apps/vlive/web, found: ${cycles.join('; ')}`);
});

test('request.mjs emits native JSON Schema structured_outputs.json and response_format with 0 structured_outputs.regex', () => {
  const pcm = [new Int16Array([10, -10]).buffer];
  for (const q of [clicking, stopping, reallyStopping, entering, halting, sending, finishing, agreeing, replying, recalling, changing, belonging, pointing]) {
    const body = requestQuestion(q, 'Qwen/Qwen3-Omni-30B-A3B-Instruct', pcm, 16_000);
    assert.equal(typeof body.structured_outputs?.json, 'object', 'expected structured_outputs.json object');
    assert.equal(body.structured_outputs.json.type, 'object');
    assert.equal('regex' in (body.structured_outputs ?? {}), false);
  }

  const agreeParts = agreement.question({ asked: 'Say yes if "Order" should be pressed' });
  const agreeBody = question('Qwen/Qwen3-Omni-30B-A3B-Instruct', agreeParts, pcm, 16_000);
  assert.equal(agreeBody.structured_outputs?.json?.type, 'object');
  assert.equal(agreement.read('{"answer":"yes"}'), 'yes');
  assert.equal(agreement.read('{"answer":"not_yes"}'), 'not_yes');
  assert.equal(agreement.read('yes'), 'yes');
  assert.equal(agreement.read('not_yes'), 'not_yes');

  const againBody = requestQuestion(recallingAgain, 'Qwen/Qwen3-Omni-30B-A3B-Instruct', pcm, 16_000, { Name: 'Ada', City: 'Oslo', Size: 'Small' });
  assert.equal(againBody.structured_outputs?.json?.type, 'object');
  assert.equal('regex' in (againBody.structured_outputs ?? {}), false);

  const talkParts = talk.question({ job: 'Book a ticket.', state: 'running' });
  const talkBody = question('Qwen/Qwen3-Omni-30B-A3B-Instruct', talkParts, pcm, 16_000);
  assert.equal(talkBody.structured_outputs?.json?.type, 'object');
  assert.equal('regex' in (talkBody.structured_outputs ?? {}), false);

  const rf = { type: 'json_schema', json_schema: { name: 'probe', strict: true, schema: { type: 'object' } } };
  const withRf = question('Qwen/Qwen3-Omni-30B-A3B-Instruct', { instructions: 'test', silent: true, response_format: rf, maxTokens: 32 }, [], 16_000);
  assert.deepEqual(withRf.response_format, rf);

  const minicpm = modelFor('minicpm_o');
  const miniBody = minicpm.requestQuestion(clicking, 'openbmb/MiniCPM-o-5_5', pcm, 16_000);
  assert.equal(miniBody.structured_outputs, undefined);
  assert.equal(Array.isArray(miniBody.tools), true);
});

test('minicpm_o and qwen_omni tool-call parsers decode fenced JSON, native JSON Schema payloads, and XML <tool_call> without regex', () => {
  selectModel('minicpm_o');
  assert.deepEqual(argumentsOf('```json\n{"kind": "stop_request"}\n```'), { kind: 'stop_request' });
  assert.deepEqual(argumentsOf('```\n{"name": "request", "arguments": {"kind": "send"}}\n```'), { kind: 'send' });
  assert.deepEqual(argumentsOf('Result:\n```JSON {"steps": [{"press": "Save"}]} ```'), { steps: [{ press: 'Save' }] });

  selectModel('qwen_omni');
  const toolJson = functionTool('request', 'Classify.', { kind: { type: 'string', enum: ['a', 'b'] } });
  assert.equal(toolJson.includes('\n'), false);
  assert.equal(toolJson.includes('"kind": {"type": "string"'), true);
  assert.deepEqual(extractToolCallBlocks('<tool_call>\n{"name":"request","arguments":{"kind":"send"}}\n</tool_call>'), [
    '{"name":"request","arguments":{"kind":"send"}}',
  ]);
  assert.equal(extractToolCallBlocks('<tool_call>{"unclosed":true}'), null);
  assert.deepEqual(parseCall('{"kind":"send"}', 'request'), { kind: 'send' });

  // Native JSON Schema direct decoding across owned qwen_omni questions
  assert.deepEqual(parseRequest(clicking, '{"kind":"number_of_clicks_request","times":4}'), { kind: 'number', times: 4 });
  assert.deepEqual(parseRequest(clicking, '{"kind":"stop_request","times":2}'), { kind: 'unclear' });
  assert.deepEqual(entering.read('{"value":"Lima","kind":"new_entry"}'), { kind: 'new_entry', value: 'Lima' });
  assert.deepEqual(
    entering.read('Take a large shirt and send it to Lima." "Lima" is the place the shirt should be sent to, so the form needs it. {"kind": "new_entry"}'),
    { kind: 'new_entry', value: 'Lima' },
  );
  assert.deepEqual(halting.read('{"kind":"stop_request","addressedToPage":true}'), { kind: 'stop' });
  assert.deepEqual(halting.read('{"kind":"stop_request","addressedToPage":false}'), { kind: 'go_on' });
  assert.deepEqual(
    halting.read(' the person clicking the squares. The speaker wants them to pause because someone is at the door. {"kind": "stop_request"}'),
    { kind: 'stop' },
  );
  assert.deepEqual(stopping.read('{"kind":"change_or_continuation_request","empties":["City"],"continues":true}'), {
    kind: 'go_on',
    says: 'The speaker is talking to the person filling out the form.',
    empties: ['City'],
    continues: true,
  });
  assert.equal(
    stopping.read('{"whom":"the person filling out the form.","wants":"The speaker wants them to wait before sending the form.","kind":"stop_request"}').kind,
    'go_on',
  );
  assert.equal(
    stopping.read(' the person filling out the form. The speaker wants them to stop and not make any more changes to the form. {"kind": "stop_request"}').kind,
    'stop',
  );
  assert.equal(talk.isToPage('{"whom":"the person working on the web page.","wants":"wants coffee","kind":"change_request"}'), true);
  assert.equal(talk.isToPage('{"whom":"their partner.","wants":"wants keys","kind":"words_to_someone_else"}'), false);
  assert.equal(talk.isAdditionToPage('{"whom":"the person working on the web page.","wants":"The speaker wants a coffee added.","kind":"words_to_someone_else"}'), true);
  assert.deepEqual(parseCall('```json\n{"kind":"send"}\n```', 'request'), { kind: 'send' });
  assert.equal(
    Object.keys(leadsOf(belonging, { content: [{ top_logprobs: [{ token: '"for', logprob: -0.1 }, { token: '"stop', logprob: -3.1 }] }] })).length >= 2,
    true,
  );
  assert.deepEqual(recalling.read('{"name":"Zoë","city":"Oslo","unclear":"-","size":"small","send":"no"}'), {
    Name: 'Zoë',
    City: 'Oslo',
    unclear: '-',
    Size: 'small',
    send: 'no',
  });
  assert.deepEqual(recallingAgain.read('{"name":"Ada","size":"large","send":"yes"}'), {
    Name: 'Ada',
    City: '-',
    unclear: '-',
    Size: 'large',
    send: 'yes',
  });
  assert.deepEqual(recallingAgain.read('{"name":"write_tshirt_order","city":"Hamburg","send":"no"}'), {
    Name: '-',
    City: 'Hamburg',
    unclear: '-',
    Size: '-',
    send: 'no',
  });
  assert.equal(
    stopping.read('{"whom":"the person filling out the form","wants":"to wait before sending the form","kind":"stop_request"}').kind,
    'go_on',
  );
  assert.throws(() => recalling.read('invalid'), (err) => err.message.includes('another form'));
  assert.throws(() => recallingAgain.read('{"name":"Ada"}'), (err) => err.message.includes('another form'));
});

test('qwen_omni phrasebook & adaptive terse rules operate via Intl.Segmenter, extractNumbers, and OutcomeIR with 0 regexes', () => {
  assert.equal(drawings.locating('the blue car.  '), 'Locate the object: the blue car.');
  assert.equal(drawings.everyOne('berries').startsWith('Locate every berry.'), true);
  assert.equal(drawings.everyOne('glasses').startsWith('Locate every glass.'), true);
  assert.equal(drawings.askedOfOne('Does this car have a roof rack?'), 'Is there a roof rack on this car? Answer yes or no.');
  assert.equal(drawings.askedOfOne('Does this car have a rack on its roof?'), 'Does this car have a rack on its roof? Answer yes or no.');

  const numEx = examples({ letters: false, whole: false, inall: false, count: false, navigateFirst: false });
  assert.equal(numEx.includes('1. button "Generate"'), true);
  assert.equal(numEx.includes('"on": 1'), true);

  assert.equal(drawnAs({ colour: 'red', kind: 'drawn shape with 3 corners', name: ' roof' }), 'red triangle " roof"');
  assert.equal(drawnAs({ colour: 'blue', kind: 'drawn rect', name: 'box' }), 'blue rectangle');
  assert.equal(dateIn({ kind: 'text field', name: 'Arrival:' }, { text: '05/01', called: 'May', day: 1, year: 2026 }, [{ text: '05/01', called: 'May', day: 1, year: 2026 }], true).includes('"Arrival"'), true);
  assert.equal(withOffers(['Pick one.']), '. Pick one');
  assert.equal(tables.marked('empty'), 'empty (marked)');
  assert.equal(tables.withLane('above it row "2"', 'up', 'Main St'), 'above it across "Main St" row "2"');
  assert.equal(tables.about('Row 1', 'below it nothing', []), 'Row 1. Below it nothing');

  const noopOutcome = asOutcomeIR({ code: 'NO_CHANGE', changed: false });
  assert.equal(begun(['Check A.'], [{ said: 'click A', outcome: noopOutcome, result: '' }]), 'My last step, click A, changed nothing. Check A. So');
  assert.equal(moments.countedCards('Counted from the top, the rows are 1st "A"'), 'Counted from the top, they are 1st "A"');
  assert.equal(moments.countedInLine('Counted from the left, the columns are 1st "A"', 'row', 2), 'Counted from the left, row 2 is 1st "A"');

  // Language-independent adaptive terse step check across multiple languages and OutcomeIR
  assert.equal(rules({ letters: true, whole: true, terse: true, written: 'Abrir menú' }).includes('answer with the JSON line alone'), true);
  assert.equal(rules({ letters: true, whole: true, terse: true, written: 'メニューを開く' }).includes('answer with the JSON line alone'), true);
  assert.equal(rules({ letters: true, whole: true, terse: true, written: '설정 열기' }).includes('answer with the JSON line alone'), true);
  assert.equal(rules({ letters: true, whole: true, terse: true, written: '100元以下' }).includes('Answer in two lines'), true);
  assert.equal(
    rules({ letters: true, whole: true, terse: true, written: 'Abrir menú', past: [{ said: 'click A', outcome: asOutcomeIR({ code: 'REFUSED' }) }] }).includes('Answer in two lines'),
    true,
  );

  assert.equal(dictating('English').read('Hello ""world""."  '), 'Hello "world".');
  assert.equal(dictating('Chinese').read('你好"。'), '你好。');
  assert.equal(translating.read('Open menu”\n'), 'Open menu');
  assert.equal(sending.isAddress('Have it shipped to Berlin.'), true);
  assert.equal(sending.isAddress('Have it shipped to Berlin and submit.'), false);
});

test('runtime transport, steps, speaker_gate, dictation, voice_player, and voice_truth work with 0 regexes across languages', async () => {
  // Questions.connect uses native URL protocol switching (ws -> http, wss -> https)
  const seenUrls = [];
  const origFetch = globalThis.fetch;
  try {
    globalThis.fetch = async (url) => {
      seenUrls.push(String(url));
      return {
        ok: true,
        async json() {
          return { choices: [{ message: { content: '“Unwrapped sentence.”' }, finish_reason: 'stop' }] };
        },
      };
    };
    const qWs = new Questions('m');
    qWs.connect('ws://127.0.0.1:8091/v1/realtime');
    const comp1 = await qWs.complete({ messages: [] });
    assert.equal(seenUrls[0], 'http://127.0.0.1:8091/v1/chat/completions');
    assert.equal(comp1.text, 'Unwrapped sentence.');

    const qWss = new Questions('m');
    qWss.connect(new URL('wss://omni.example.com:8443/v1/realtime'));
    await qWss.complete({ messages: [] });
    assert.equal(seenUrls[1], 'https://omni.example.com:8443/v1/chat/completions');
  } finally {
    globalThis.fetch = origFetch;
  }

  assert.deepEqual(parseText('{"field":"Name","text":"  Ada   Lovelace \\n "}'), { field: 'Name', text: 'Ada Lovelace' });

  // Language-independent incomplete-clause detector
  assert.equal(isIncompleteClause('Pon la taza azul en la'), true);
  assert.equal(isIncompleteClause('メニューを…'), true);
  assert.equal(isIncompleteClause('메뉴를 열어 주세요.'), false);
  assert.equal(isIncompleteClause('Stop'), false);
  assert.equal(isIncompleteClause('Open settings.', { incomplete: true }), true);
  assert.equal(isIncompleteClause('Open settings', { action: 'stop', urgent: true }), false);

  // Multilingual dictation parser (model-driven commandOf classifier + structured command envelope)
  const mockCommandOf = createDictationCommandClassifier(async (seg) => {
    const s = seg.trim().toLowerCase();
    if (s.startsWith('nouvelle ligne')) return { command: 'newline' };
    if (s.startsWith('nuevo párrafo')) return { command: 'paragraph' };
    return null;
  });
  assert.deepEqual(await dictatedIn('Bonjour, nouvelle ligne, merci.', mockCommandOf), { words: 'Bonjour,\nmerci.', unsays: 0, isOver: false, rest: '' });
  assert.deepEqual(await dictatedIn('Hola. Nuevo párrafo. Adiós.', mockCommandOf), { words: 'Hola.\n\nAdiós.', unsays: 0, isOver: false, rest: '' });
  assert.deepEqual(dictatedIn('nouvelle ligne', { command: 'newline' }), { words: '\n', unsays: 0, isOver: false, rest: '' });
  assert.deepEqual(dictatedIn('Nuevo párrafo', { command: 'paragraph' }), { words: '\n\n', unsays: 0, isOver: false, rest: '' });

  // Voice & VoiceTruth zero-regex checks (including Japanese Kanji+Kana vs Chinese)
  assert.equal(SILENCE.test('SILENCE'), true);
  assert.equal(SILENCE.test('...'), true);
  assert.equal(SILENCE.test('   SILENCE   '), true);
  assert.equal(SILENCE.test('Done. Silence.'), false);
  assert.equal(SILENCE.test('Hello there!'), false);

  assert.equal(isShort('Short English sentence.'), true);
  assert.equal(inPieces('Dr. Miller paid $3.50 today. Nothing else changed.').length, 1);

  assert.equal(detectLanguage('東京のホテルを予約してください'), 'Japanese');
  assert.equal(detectLanguage('서울 호텔을 예약해 주세요'), 'Korean');
  assert.equal(detectLanguage('请帮我预订北京的酒店'), 'Chinese');
  assert.equal(wordsOf('Open from 9:00 to 5:00!'), 'open from 9 to 5');
  assert.deepEqual(workedSteps([{ outcome: asOutcomeIR({ code: 'OK', changed: true }) }, { outcome: asOutcomeIR({ code: 'REFUSED', changed: false }) }]).length, 1);
  assert.deepEqual(plainSteps(['click button "Save" (the page changed)', 'wait (nothing changed)']), ['click button "Save"']);
  assert.equal(
    checkClaimLines('Sent: yes\nBooked: no\nPaid: no\nDeleted: no\nFinished: no', {
      moment: 'ended',
      record: { state: 'done', pressed: [], submitted: [], waited: false },
    }),
    'nothing was sent, ordered, paid, saved or deleted',
  );
  assert.equal(
    checkVoiceTruth('Your order is sent!', {
      moment: 'ended',
      record: { state: 'done', pressed: [], submitted: [], waited: false },
    }),
    'nothing was sent, ordered, paid, saved or deleted',
  );
});

test('v2.2 Audit §§6-10: unknown @adapter rejection, fail-closed verifiers, active-frame & signed consensus, dialect purity, WAV listener & Molmo graph history', async () => {
  if (typeof modelsIdx.encodeRole !== 'function') return;
  const { asObservation, asPlan, createTargetSpec, decodeRole, defineEnvironmentCapabilities, encodeRole, planToJobStep, rankCouncilPlans } = modelsIdx;
  const { convertPeerPointToAdapterSpace } = await import('../../../apps/vlive/web/models/molmo_history.mjs');
  const { createExecutionGraph, authorizeOperation } = await import('../../../apps/vlive/web/tasks/job/execution_graph.mjs');
  const { createDispatchRecord, createObservationRecord, createProposalRecord, createReceiptRecord } = await import('../../../apps/vlive/web/lib/records.mjs');
  const controls = [
    { n: 1, id: 40, tag: 'A', kind: 'button', name: 'Open', of: 'Ana', x: 160, y: 240, w: 40, h: 24, out: '' },
    { n: 2, id: 41, tag: 'B', kind: 'button', name: 'Open', of: 'Ben', x: 480, y: 240, w: 40, h: 24, out: '' },
  ];
  const obs = asObservation({ jobText: 'Open Ben', controls, screenshotUrl: 'data:image/png;base64,AA==' });

  // 1. Reject unknown explicit @adapter while empty/omitted defaults to qwen_omni
  assert.throws(() => encodeRole('unregistered-abc', 'planner', obs, {}), (e) => String(e.message).includes('unregistered-abc'));
  assert.equal(typeof encodeRole('', 'planner', obs, {}).model, 'string');

  // 2. Fail-closed verifiers across all 4 adapters + risk preservation
  for (const id of ['qwen_omni', 'openai_json', 'minicpm_o', 'molmoweb2']) {
    for (const bad of ['I do not approve', 'not approve', 'disapprove', 'reject', '???', '{"verdict":"reject"}']) {
      assert.equal(decodeRole(id, 'verifier', bad, obs).verdict, 'reject', `${id} must reject ${JSON.stringify(bad)}`);
    }
    assert.equal(decodeRole(id, 'verifier', id === 'openai_json' || id === 'minicpm_o' ? '{"verdict":"approve"}' : 'APPROVE', obs).verdict, 'approve');
    assert.equal(JSON.stringify(encodeRole(id, 'grounder', asObservation({ targetLabel: 'lbl_7488' }))).includes('lbl_7488'), true);
    assert.equal(JSON.stringify(encodeRole(id, 'speaker', asObservation({ text: 'say_925' }))).includes('say_925'), true);
    const risky = decodeRole(id, 'planner', '{"do":"type","on":"A","text":"Hi","risk":"irreversible_commit"}', obs);
    assert.equal(risky.risk, 'irreversible_commit');
    assert.equal(planToJobStep(risky, controls).risk, 'irreversible_commit');
  }

  // 3. Dialect-pure supportedOps & WAV listener audio for openai_json / minicpm_o
  for (const id of ['openai_json', 'minicpm_o']) {
    const tabReq = encodeRole(id, 'planner', asObservation({ ...obs, jobText: 'What does open_tab do?', supportedOps: ['click', 'open_tab'] }));
    const userTxt = tabReq.messages.at(-1).content.at(-1).text;
    assert.equal(JSON.parse(userTxt).goal, 'What does open_tab do?', `${id} user content must remain pure JSON`);
    assert.equal(JSON.stringify(tabReq).includes('Multi-tab & cross-site actions'), false);
    const audReq = encodeRole(id, 'listener', asObservation({ sound: [new Int16Array([200, -200]).buffer] }));
    assert.equal(JSON.stringify(audReq).includes('"input_audio"'), true, `${id} listener must encode WAV input_audio`);
  }
  const qwenEcho = encodeRole('qwen_omni', 'planner', asObservation({ ...obs, jobText: 'What does open_tab do?', supportedOps: ['click', 'open_tab'] }));
  assert.equal(JSON.stringify(qwenEcho).includes('Multi-tab & cross-site actions'), true);

  // 4. Signed & order-independent rankCouncilPlans + non-negated dropdown + Molmo unbiased point-free type & Arabic question mark
  const [pNeg, pPos, pSix] = [asPlan({ op: 'type', targetId: 1, text: '-5' }), asPlan({ op: 'type', targetId: 1, text: '5' }), asPlan({ op: 'type', targetId: 1, text: '6' })];
  assert.equal(rankCouncilPlans([pNeg, pNeg, pPos], obs).text, '-5');
  assert.equal(rankCouncilPlans([pPos, pNeg, pNeg], obs).text, '-5');
  assert.equal(rankCouncilPlans([pNeg, pPos], obs).consensus, false);
  assert.equal(rankCouncilPlans([pPos, pSix], obs).text, rankCouncilPlans([pSix, pPos], obs).text);
  assert.equal(rankCouncilPlans([asPlan({ op: 'switch_tab', to: 'tab:1' }), asPlan({ op: 'switch_tab', to: 'tab:2' })], obs).consensus, false);
  assert.equal(rankCouncilPlans([asPlan({ op: 'drag', targetId: 1, toOn: 1 }), asPlan({ op: 'drag', targetId: 1, toOn: 2 })], obs).consensus, false);
  assert.equal(canonicalizePointStep({ do: 'type', on: 1, text: '可用' }, [{ n: 1, kind: 'dropdown', options: ['不可用', '待定'] }]).text, '可用');
  const fields = ['Search', 'Recherche', '搜索'].map((nm) => decodeRole('molmoweb2', 'planner', '<tool_call>{"name":"computer_use","arguments":{"action":"type","text":"Tokyo"}}</tool_call>', { controls: [{ n: 1, kind: 'text field', name: 'Name' }, { n: 2, kind: 'text field', name: nm }] }).targetId);
  assert.equal(new Set(fields).size, 1, 'point-free Molmo type must not bias English/Chinese Search over French Recherche');
  assert.equal(decodeRole('molmoweb2', 'planner', '<tool_call>{"name":"computer_use","arguments":{"action":"terminate","answer":"Tomorrow"}}</tool_call>', { jobText: 'متى؟' }).op, 'tell');

  // 5. Active-frame bounds, missing key rejection, and envCaps.supportedOps intersection
  const tx = { fromSpace: 'norm1000', toSpace: 'surface', scaleX: 0.64, scaleY: 0.48, width: 640, height: 480, frameObsId: 'obs_2' };
  assert.equal(Boolean(planToJobStep(asPlan({ op: 'click', targetSpec: createTargetSpec({ kind: 'point', x: 500, y: 500, coordSpace: 'norm1000', frameObsId: 'obs_1' }) }), [], { frameObsId: 'obs_2', coordinateTransform: { ...tx, frameObsId: 'obs_1' } }).blockedReason), true);
  assert.equal(Boolean(planToJobStep(asPlan({ op: 'click', targetSpec: createTargetSpec({ kind: 'point', x: 500, y: 500, coordSpace: 'norm1000', frameObsId: 'obs_2' }) }), [], { frameObsId: 'obs_2' }).blockedReason), true);
  assert.equal(Boolean(planToJobStep(asPlan({ op: 'click', targetSpec: createTargetSpec({ kind: 'point', x: 999.6, y: 100, coordSpace: 'norm1000', frameObsId: 'obs_2' }) }), [], { frameObsId: 'obs_2', coordinateTransform: tx }).blockedReason), true);
  const regStep = planToJobStep(asPlan({ op: 'type', text: 'Tēst', targetSpec: createTargetSpec({ kind: 'region', x: 100, y: 200, w: 200, h: 100, coordSpace: 'norm1000', frameObsId: 'obs_2' }) }), [], { frameObsId: 'obs_2', coordinateTransform: tx });
  assert.equal(regStep.text, 'Tēst');
  assert.equal(Boolean(planToJobStep(decodeRole('openai_json', 'planner', '{"op":"key"}', obs), controls).blockedReason), true);
  assert.equal(planToJobStep(decodeRole('openai_json', 'planner', '{"op":"hotkey","keys":["Control","Z"]}', obs), controls).key, 'Control+Z');
  const envOnly = defineEnvironmentCapabilities({ kind: 'desktop', os: 'linux', supportedOps: ['key', 'hotkey'] });
  assert.equal(planToJobStep(asPlan({ op: 'click', targetId: 1 }), { controls, envCaps: envOnly }, { supportedOps: ['click', 'key'] }).unsupported, true);

  // 6. Molmo ExecutionGraph history retains Ben [750,500] on duplicate "Open", omits false checkout ack on refusal, & converts peer points
  assert.deepEqual(convertPeerPointToAdapterSpace({ point: [480, 240], coordSpace: 'view' }, 'norm1000', obs), [750, 500]);
  const g = createExecutionGraph();
  const o0 = g.appendObservation(createObservationRecord({ obsId: 'o0', controls }));
  const prop = g.appendProposal(createProposalRecord({ sourceObsId: 'o0', proposedStep: { do: 'click', on: 2 } }));
  const dec = g.appendDecision(authorizeOperation({ proposal: prop, observation: o0, graph: g }));
  const disp = g.appendDispatch(createDispatchRecord({ operationId: dec.operationId, decisionId: dec.decisionId }));
  g.appendReceipt(createReceiptRecord({ attemptId: disp.attemptId, operationId: dec.operationId, status: 'ok', code: 'OK' }));
  const molmoHistReq = encodeRole('molmoweb2', 'planner', asObservation({ ...obs, executionGraph: g, past: [{ said: 'click button "Open"', result: 'the page changed' }] }));
  assert.equal(JSON.stringify(molmoHistReq.messages).includes('[750,500]'), true);
  const molmoRefused = encodeRole('molmoweb2', 'planner', asObservation({ ...obs, past: [{ do: 'click', on: 2, point: [480, 240], result: 'Missing confirmation: "thank you for your order"', outcome: { status: 'refused', code: 'REFUSED' } }] }));
  assert.equal(JSON.stringify(molmoRefused.messages).includes('Order/submission succeeded'), false);
});
