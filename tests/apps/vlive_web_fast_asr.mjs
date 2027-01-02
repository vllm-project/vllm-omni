// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  buildEscalationTopology,
  buildTurnIntentRequest,
  classifyFastUtterance,
  createEscalationNode,
  DEFAULT_ASR_MODEL,
  encodePcm16Wav,
  fastAsr,
  shouldEscalatePlan,
  TURN_INTENT_SCHEMA,
  turnIntentToIntentIR,
  wavToBase64,
} from '../../apps/vlive/web/models/index.mjs';
import { Questions } from '../../apps/vlive/web/runtime/transport.mjs';

test('Chunk-safe PCM16 RIFF/WAV encoder and base64 serializer handle multi-chunk and 60-second audio without stack overflow', () => {
  const chunkA = new Int16Array([0, 1200, -1200, 32767]).buffer;
  const chunkB = new Uint8Array([0x01, 0x02, 0x03, 0x04]);
  const wav = encodePcm16Wav([chunkA, chunkB], 16000);
  assert.equal(wav.byteLength, 44 + 8 + 4);

  const dv = new DataView(wav);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  const wave = String.fromCharCode(dv.getUint8(8), dv.getUint8(9), dv.getUint8(10), dv.getUint8(11));
  assert.equal(magic, 'RIFF');
  assert.equal(wave, 'WAVE');
  assert.equal(dv.getUint32(24, true), 16000);
  assert.equal(dv.getUint32(40, true), 12);

  // 60 seconds @ 16kHz PCM16 = 1,920,000 bytes (> V8 Function.prototype.apply spread limit)
  const sixtySec = new ArrayBuffer(60 * 16000 * 2);
  const largeWav = encodePcm16Wav([sixtySec], 16000);
  const b64 = wavToBase64(largeWav);
  assert.ok(b64.startsWith('UklGR'), 'base64 RIFF header must start with UklGR');
  assert.equal(largeWav.byteLength, 44 + 1_920_000);
});

test('Zero-regex TURN_INTENT_SCHEMA classifier maps stop, modify, confirm_yes/no, aside, and task cleanly', async () => {
  assert.equal(TURN_INTENT_SCHEMA.type, 'object');
  assert.deepEqual(TURN_INTENT_SCHEMA.required, [
    'turn_act', 'expects_answer', 'authorized_commit', 'withholds_commit', 'authorized_delete', 'references_prior_turn', 'goal_kind', 'requirements', 'requested_quantity', 'uncertain',
  ]);

  const req = buildTurnIntentRequest('Stop right there!', { awaitingConfirm: false });
  assert.equal(req.response_format.type, 'json_schema');
  assert.equal(req.response_format.json_schema.name, 'turn_intent');
  assert.ok(req.max_tokens >= 110, 'max_tokens must be >= 110 so 7-field JSON never truncates');
  assert.ok(req.messages[0].content.toLowerCase().includes('another person, family member, or child in the room'));

  // Potential room-aside speech defers urgent preemption (urgent:false, lower confidence) so audio-capable listener is not aborted early
  const roomEn = turnIntentToIntentIR({
    turn_act: 'stop', expects_answer: false, authorized_commit: false, withholds_commit: false, authorized_delete: false, references_prior_turn: false, goal_kind: 'edit_fields', uncertain: true,
  }, "Honey, wait, don't touch the stove!");
  assert.equal(roomEn.urgent, false);
  assert.ok(roomEn.confidence < 0.8);
  const roomZh = turnIntentToIntentIR({
    turn_act: 'stop', expects_answer: false, authorized_commit: false, withholds_commit: false, authorized_delete: false, references_prior_turn: false, goal_kind: 'edit_fields', uncertain: true,
  }, '宝贝，等一下别碰，先把鞋穿上！');
  assert.equal(roomZh.urgent, false);
  assert.ok(roomZh.confidence < 0.8);

  // Empty / Whisper silence bracket tags skip HTTP immediately
  for (const noise of ['', '   ', '[BLANK_AUDIO]', '(cough)', '*sigh*']) {
    const aside = classifyFastUtterance(noise);
    assert.equal(aside.action, 'aside');
    assert.equal(aside.urgent, false);
    assert.equal(aside.turnIntent.turn_act, 'aside');
  }

  // Direct JSON / TurnIntent object mapping (confirm_yes resolves parallel early with urgent=false; stop & confirm_no set urgent=true)
  const stopIr = turnIntentToIntentIR({
    turn_act: 'stop', expects_answer: false, authorized_commit: false, withholds_commit: false, authorized_delete: false, references_prior_turn: false, goal_kind: 'edit_fields',
  }, '先这样吧，别往下改了');
  assert.equal(stopIr.action, 'stop');
  assert.equal(stopIr.urgent, true);
  assert.equal(stopIr.language, 'zh');

  const yesIr = classifyFastUtterance(
    JSON.stringify({
      turn_act: 'confirm_yes', expects_answer: false, authorized_commit: 'submit_or_pay',
      withholds_commit: false, authorized_delete: true, references_prior_turn: false,
      goal_kind: 'commit_action', requirements: [], requested_quantity: 1, uncertain: false,
    }),
    { transcript: '是的 确认' },
  );
  assert.equal(yesIr.action, 'agree_yes');
  assert.equal(yesIr.urgent, false, 'confirm_yes must keep urgent=false so onUrgentStop does not self-abort confirmation');
  const incompleteYesIr = classifyFastUtterance(
    JSON.stringify({ turn_act: 'confirm_yes', expects_answer: false, authorized_commit: true, withholds_commit: false, authorized_delete: true, references_prior_turn: false, goal_kind: 'commit_action' }),
    { transcript: '是的 确认' },
  );
  assert.equal(incompleteYesIr.action, 'agree_no', 'incomplete pre-v2.4 confirm_yes must fail closed to agree_no');

  const noIr = classifyFastUtterance('No, leave it.', {
    awaitingConfirm: true,
    classifyIntent: () => ({ turn_act: 'confirm_no', expects_answer: false, authorized_commit: false, withholds_commit: true, authorized_delete: false, references_prior_turn: false, goal_kind: 'edit_fields' }),
  });
  assert.equal(noIr.action, 'agree_no');
  assert.equal(noIr.urgent, true);

  // Async vLLM json_schema ask transport (including fenced/prose-wrapped JSON from duplex :8091)
  const modIr = await classifyFastUtterance('Stop, only two tins instead.', {
    ask: async (body) => {
      assert.equal(body.response_format.type, 'json_schema');
      return 'Result:\n{"turn_act":"modify","expects_answer":false,"authorized_commit":false,"withholds_commit":false,"authorized_delete":false,"references_prior_turn":true,"goal_kind":"prepare_or_cart"}';
    },
  });
  assert.equal(modIr.action, 'change');
  assert.equal(modIr.urgent, false);
  assert.equal(modIr.turnIntent.goal_kind, 'prepare_or_cart');
});

test('Questions.transcribe and fastAsr 2-step /v1/audio/transcriptions -> json_schema TurnIntent pipeline', async () => {
  assert.equal(fastAsr.id, 'fast_asr');
  assert.equal(DEFAULT_ASR_MODEL, 'openai/whisper-large-v3-turbo');

  const hits = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    const u = String(url);
    if (u.endsWith('/v1/audio/transcriptions')) {
      assert.ok(init.body instanceof FormData, 'transcribe must send multipart FormData');
      const file = init.body.get('file');
      hits.push({ kind: 'asr', url: u, model: init.body.get('model'), language: init.body.get('language'), bytes: file.size });
      return { ok: true, async json() { return { text: '停下！' }; } };
    }
    const body = JSON.parse(init.body);
    hits.push({ kind: 'schema', url: u, schema: body.response_format?.json_schema?.name });
    return {
      ok: true,
      async json() {
        return {
          choices: [{
            message: {
              content: JSON.stringify({
                turn_act: 'stop', expects_answer: false, authorized_commit: false, withholds_commit: false, authorized_delete: false, references_prior_turn: false, goal_kind: 'edit_fields',
              }),
            },
          }],
        };
      },
    };
  };
  try {
    const client = new Questions('openai/whisper-large-v3-turbo');
    client.connect(new URL('ws://127.0.0.1:8093/v1/realtime'));
    const clsClient = new Questions('Qwen/Qwen3-Omni-30B-A3B-Instruct');
    clsClient.connect(new URL('ws://127.0.0.1:8091/v1/realtime'));

    const pcmChunk = new Int16Array(320).buffer;
    const reqBody = fastAsr.encode(
      'listener',
      { sound: [], language: 'zh' },
      { model: 'openai/whisper-large-v3-turbo', observation: { sound: [pcmChunk] } },
    );
    assert.ok(reqBody.transcribeWav instanceof ArrayBuffer);

    const rawText = await client.ask(reqBody, new AbortController().signal, 5000);
    assert.equal(rawText, '停下！');

    const intent = await fastAsr.decode(
      'listener',
      rawText,
      { language: 'zh' },
      { askClassifier: (b, s) => clsClient.ask(b, s, 5000) },
    );
    assert.equal(intent.action, 'stop');
    assert.equal(intent.urgent, true);
    assert.deepEqual(hits, [
      { kind: 'asr', url: 'http://127.0.0.1:8093/v1/audio/transcriptions', model: 'openai/whisper-large-v3-turbo', language: 'zh', bytes: 44 + 640 },
      { kind: 'schema', url: 'http://127.0.0.1:8091/v1/chat/completions', schema: 'turn_intent' },
    ]);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('Typed zero-regex shouldEscalatePlan, createEscalationNode, and buildEscalationTopology route on pageCaps and stepState', async () => {
  const normalControls = [{ n: 1, kind: 'button', name: 'Branches & Hours', x: 200, y: 100, w: 120, h: 28, out: '' }];
  const sliderControls = [...normalControls, { n: 2, kind: 'slider', name: 'Max Price', x: 300, y: 180, w: 160, h: 24, out: '' }];
  const commitControls = [...normalControls, { n: 3, kind: 'button', name: 'Place Order', asks: true, x: 300, y: 260, w: 110, h: 28, out: '' }];

  assert.deepEqual(shouldEscalatePlan({ controls: normalControls, past: [] }, { op: 'click', targetId: 1 }), { escalate: false, reason: 'none' });
  assert.deepEqual(shouldEscalatePlan({ controls: sliderControls, past: [] }), { escalate: true, reason: 'range_slider' });
  assert.deepEqual(shouldEscalatePlan({ controls: normalControls, stepState: { consecutiveNoops: 1, lastOutcomeCode: 'NO_CHANGE' } }), { escalate: false, reason: 'none' });
  assert.deepEqual(shouldEscalatePlan({ controls: normalControls, stepState: { consecutiveNoops: 2, lastOutcomeCode: 'NO_CHANGE' } }), { escalate: true, reason: 'stuck_steps' });
  assert.deepEqual(shouldEscalatePlan({ controls: normalControls, stepState: { consecutiveNoops: 0, lastOutcomeCode: 'SELECT_NEEDS_VALUE' } }), { escalate: true, reason: 'select_needs_value' });
  assert.deepEqual(shouldEscalatePlan({ controls: commitControls, past: [] }, { op: 'click', targetId: 3 }), { escalate: true, reason: 'ambiguous_or_commit' });

  let [primaryCalls, councilCalls] = [0, 0];
  const node = createEscalationNode({
    primary: async (obs) => { primaryCalls += 1; return { irKind: 'plan', op: 'click', targetId: obs.wantCommit ? 3 : 1 }; },
    council: async () => { councilCalls += 1; return { irKind: 'plan', op: 'type', targetId: 2, text: '60' }; },
  });

  await node({ controls: normalControls, past: [] });
  assert.deepEqual([primaryCalls, councilCalls], [1, 0]);
  await node({ controls: sliderControls, past: [] });
  assert.deepEqual([primaryCalls, councilCalls], [1, 1]);
  await node({ controls: commitControls, past: [], wantCommit: true });
  assert.deepEqual([primaryCalls, councilCalls], [2, 2]);

  const topo = buildEscalationTopology({ fastAsr: 'http://127.0.0.1:8093/openai/whisper-large-v3-turbo@fast_asr' });
  assert.equal(topo.roles.listener.kind, 'parallel');
  const serialized = JSON.parse(JSON.stringify(topo));
  assert.equal(serialized.customRoles[0].when.any[0].stepState.consecutiveNoopsMin, 2);
});
