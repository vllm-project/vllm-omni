// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import test from 'node:test';
import { Listening } from '../../../apps/vlive/web/runtime/listening.mjs';
import * as transportMod from '../../../apps/vlive/web/runtime/transport.mjs';
import * as voiceTruthMod from '../../../apps/vlive/web/runtime/voice_truth.mjs';
import { decodeVerifierEnvelope } from '../../../apps/vlive/web/models/verifier_envelope.mjs';
import { speakerGate } from '../../../apps/vlive/web/runtime/speaker_gate.mjs';

const { Questions } = transportMod;
const { checkClaimLines } = voiceTruthMod;

const modelsIdx = await import('../../../apps/vlive/web/models/index.mjs');
const molmoMod = await import('../../../apps/vlive/web/models/molmoweb2.mjs').catch(() => null);
const molmoHistMod = await import('../../../apps/vlive/web/models/molmo_history.mjs').catch(() => null);
const fastAsrMod = await import('../../../apps/vlive/web/models/fast_asr.mjs').catch(() => null);
const irConsMod = await import('../../../apps/vlive/web/models/ir_consensus.mjs').catch(() => null);
const irBaseMod = await import('../../../apps/vlive/web/models/ir_base.mjs').catch(() => null);

class FakeListening extends Listening {
  sent = [];
  notes = [];
  ended = '';
  constructor() {
    super({ screen: { heard() {} }, task: { fixes: { gamePlay: true } }, send: (m) => this.sent.push(m), note: (k, f) => this.notes.push({ k, f }), end: (m) => { this.ended = m; } });
  }
}

test('1. kernel-06: Listening correlates nameless function_call_arguments.done with named output_item.done without poisoning seenCalls', async () => {
  const l = new FakeListening();
  const calls = [];
  l.onDuplexToolCall = async (payload) => {
    calls.push(payload);
    return { ok: true, status: 'ok', result: 'moved right' };
  };
  l.handle({ type: 'response.created', response: { id: 'resp_1' } });
  // Case A: nameless function_call_arguments.done with NO prior .added event, followed by named output_item.done
  l.handle({ type: 'response.function_call_arguments.done', response_id: 'resp_1', call_id: 'call_a', arguments: '{"do":"key","k":"ArrowRight"}' });
  l.handle({ type: 'response.output_item.done', response_id: 'resp_1', item: { type: 'function_call', call_id: 'call_a', name: 'act', arguments: '{"do":"key","k":"ArrowRight"}' } });
  // Case B: output_item.added provides name, followed by nameless function_call_arguments.done and output_item.done
  l.handle({ type: 'response.output_item.added', response_id: 'resp_1', item: { type: 'function_call', call_id: 'call_b', name: 'act' } });
  l.handle({ type: 'response.function_call_arguments.done', response_id: 'resp_1', call_id: 'call_b', arguments: '{"do":"key","k":"ArrowUp"}' });
  l.handle({ type: 'response.output_item.done', response_id: 'resp_1', item: { type: 'function_call', call_id: 'call_b', name: 'act', arguments: '{"do":"key","k":"ArrowUp"}' } });
  await new Promise((r) => setTimeout(r, 20));

  assert.equal(calls.length, 2);
  assert.deepEqual(calls.map((c) => [c.callId, c.name]), [['call_a', 'act'], ['call_b', 'act']]);
  assert.equal(l.sent.some((m) => String(m?.item?.output ?? '').includes('unsupported_duplex_tool')), false);
});

test('2. H9 + N12: Questions.ask escalates on finish_reason="length", retries transient TypeErrors, handles null body, and replyText keeps prose + tool_calls', async () => {
  assert.equal(typeof transportMod.replyText, 'function');
  const combined = transportMod.replyText({
    content: 'The speaker is talking to the person working on the web page.',
    tool_calls: [{ function: { name: 'request', arguments: '{"kind":"stop_request"}' } }],
  });
  assert.equal(combined.includes('The speaker is talking to'), true);
  assert.equal(combined.includes('"stop_request"'), true);

  const origFetch = globalThis.fetch;
  const seenMaxTokens = [];
  let callIdx = 0;
  globalThis.fetch = async (_url, init) => {
    const body = JSON.parse(init.body);
    seenMaxTokens.push(body.max_tokens);
    callIdx += 1;
    if (callIdx === 1) throw new TypeError('transient socket reset');
    if (body.max_tokens < 800) {
      return { ok: true, status: 200, json: async () => ({ choices: [{ finish_reason: 'length', message: { content: '{"do":"type","on":1,"text":"cut' } }] }) };
    }
    return { ok: true, status: 200, json: async () => ({ choices: [{ finish_reason: 'stop', message: { content: '{"do":"type","on":1,"text":"complete"}' } }] }) };
  };
  try {
    const q = new Questions('Qwen/Qwen3-Omni-30B-A3B-Instruct');
    q.connect('http://127.0.0.1:8091');
    const ans = await q.ask({ model: 'm', max_tokens: 220, messages: [] });
    assert.equal(ans, '{"do":"type","on":1,"text":"complete"}');
    assert.equal(seenMaxTokens[0], 220);
    assert.equal(seenMaxTokens.at(-1) >= 880, true);
    assert.equal(q.reached, true);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('3. N14 + qwen-05 + N11 + models-07: MiniCPM dictation.read, verifier REVISE reason+JSON, translation number/quote guard, and fail-closed claim check', () => {
  const mini = modelsIdx.modelFor('minicpm_o').adapter;
  assert.equal(typeof mini.words.dictating('English').read, 'function');
  assert.equal(mini.words.dictating('English').read('<think>hmm</think>Hello world'), 'Hello world');

  if (typeof modelsIdx.decodeRole === 'function') {
    const rev = modelsIdx.decodeRole('qwen_omni', 'verifier', 'REVISE: wrong button with {"do": "click", "on": 2}', { controls: [{ n: 2, kind: 'button', name: 'OK' }] });
    assert.equal(rev.verdict, 'revise');
    assert.equal(rev.suggestedPlan?.op, 'click');
    assert.equal(rev.suggestedPlan?.targetId, 2);
    assert.equal(modelsIdx.decodeRole('qwen_omni', 'verifier', 'APPROVE.').verdict, 'approve');
    assert.equal(modelsIdx.decodeRole('qwen_omni', 'verifier', 'Should I approve?').verdict, 'reject');
  }
  assert.equal(decodeVerifierEnvelope('Should I approve?').verdict, 'reject');

  assert.equal(typeof voiceTruthMod.checkTranslatedSpeech, 'function');
  assert.notEqual(voiceTruthMod.checkTranslatedSpeech('La chambre coûte 19 euros.', 'The room costs 190 euros.'), '');
  assert.notEqual(voiceTruthMod.checkTranslatedSpeech("Est-ce que j'annule la chambre ?", 'Say yes if “Book now” should be pressed'), '');
  assert.equal(voiceTruthMod.checkTranslatedSpeech('Est-ce que j’appuie sur « Book now » ?', 'Say yes if “Book now” should be pressed'), '');

  // Unreadable / non-yes-no claim lines when record has 0 commits must fail closed
  const badClaims = 'Paid: maybe\nDeleted: unknown\nSent: ???\nBooked: ...\nFinished: hmm';
  assert.notEqual(checkClaimLines(badClaims, { moment: 'ended', record: { state: 'halted', pressed: [], submitted: [] } }), '');
});

test('4. N3 + N7 + molmo-03 + reading-06 + H14: MolmoWeb2 terminate failure/text, no prose (x,y) click, no undefined type wipe, held history, and frozen step safety', () => {
  if (!molmoMod || !molmoHistMod || !irBaseMod) return;
  const { molmoweb2 } = molmoMod;
  const { extractHistory, formatMolmoExecutionHistory } = molmoHistMod;

  // molmo-03: prose coordinates `(922, 105)` on truncated `<tool_call>` must NOT become a click
  const trunc = molmoweb2.decode('planner', 'The Close button is near (922, 105) in the 1280x720 screenshot.\n<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coord', { controls: [] });
  assert.notEqual(trunc.op, 'click');

  // reading-06: type without text must NOT coerce to ""
  const noTxt = molmoweb2.decode('planner', '<tool_call>{"name":"computer_use","arguments":{"action":"type","coordinate":[500,500]}}</tool_call>', {
    controls: [{ n: 1, kind: 'text field', name: 'Email', x: 320, y: 240, w: 200, h: 30 }],
  });
  assert.notEqual(noTxt.op, 'type');

  // N3: terminate with status="failure" carries failed: true and text
  const failTerm = molmoweb2.decode('planner', '<tool_call>{"name":"computer_use","arguments":{"action":"terminate","status":"failure","answer":"Out of stock"}}</tool_call>', { controls: [] });
  assert.equal(failTerm.op, 'done');
  assert.equal(failTerm.failed, true);
  assert.equal(failTerm.text, 'Out of stock');

  // N7: held steps stay in Molmo execution history with "not executed" feedback
  const hist = extractHistory({
    jobText: 'Send form',
    past: [{ do: 'click', on: 1, said: 'click button "Send"', result: 'not pressed: missing Email', held: true }],
  });
  assert.equal(hist.length, 1);
  const formatted = formatMolmoExecutionHistory('Send form', { jobText: 'Send form', controls: [{ n: 1, kind: 'button', name: 'Send', x: 100, y: 100 }] }, {}, hist);
  assert.equal(formatted.steps[0].did.toLowerCase().includes('not executed'), true);

  // H14: canonicalizePointStep never throws on Object.freeze(step)
  const frozenStep = Object.freeze({ do: 'type', on: 1, text: 'Delete' });
  const norm = irBaseMod.canonicalizePointStep(frozenStep, [{ n: 1, kind: 'dropdown', name: 'Action', now: 'Choose...; options: Choose..., Delete account' }], true);
  assert.equal(norm.text, 'Delete account');
});

test('5. N8 + N13 + presets-06: mid-job unreadable listener returns unclear, incomplete confirm_yes is rejected, and valid 10-field confirm_yes with authorized_commit="none" passes', () => {
  if (!fastAsrMod || !irConsMod || typeof modelsIdx.decodeRole !== 'function') return;
  const midUnreadable = modelsIdx.decodeRole('qwen_omni', 'listener', 'Sorry, I did not catch that.', {}, { midJob: true, turnPhase: 'mid_job' });
  assert.equal(midUnreadable.action, 'unclear');
  assert.equal(modelsIdx.intentToWireText(midUnreadable, { begins: 'The speaker is talking to' }), '');

  // Incomplete confirm_yes missing withholds_commit / uncertain fails closed
  const incomplete = fastAsrMod.turnIntentToIntentIR({ turn_act: 'confirm_yes', authorized_commit: 'submit_or_pay' }, 'yes');
  assert.notEqual(incomplete.action, 'agree_yes');

  // Complete 10-field confirm_yes with authorized_commit="none", withholds_commit=false, uncertain=false succeeds
  const fullTen = fastAsrMod.turnIntentToIntentIR({
    turn_act: 'confirm_yes', expects_answer: false, authorized_commit: 'none',
    withholds_commit: false, authorized_delete: false, references_prior_turn: false,
    goal_kind: 'commit_action', requirements: [], requested_quantity: 1, uncertain: false,
  }, 'Yes, please.');
  assert.equal(fullTen.action, 'agree_yes');
  assert.equal(modelsIdx.intentToWireText(fullTen, { turnPhase: 'confirm', requiredCommitScope: 'submit_or_pay' }), 'yes');

  // cart_or_draft still blocked when requiredCommitScope is submit_or_pay
  const cartOnly = fastAsrMod.turnIntentToIntentIR({
    turn_act: 'confirm_yes', expects_answer: false, authorized_commit: 'cart_or_draft',
    withholds_commit: false, authorized_delete: false, references_prior_turn: false,
    goal_kind: 'prepare_or_cart', requirements: [], requested_quantity: 1, uncertain: false,
  }, 'Yes, for the cart only.');
  assert.equal(modelsIdx.intentToWireText(cartOnly, { turnPhase: 'confirm', requiredCommitScope: 'submit_or_pay' }), 'not_yes');
});

test('6. Slice-1 foundation Push-to-talk zeroes microphone PCM frames when unheld (#13145 and #13146)', () => {
  speakerGate.reset();
  try {
    speakerGate.setMode('ptt');
    speakerGate.setPttHeld(false);
    const live = Int16Array.from({ length: 512 }, (_, i) => ((i % 16) - 8) * 1200).buffer;
    const muted = new Int16Array(speakerGate.processFrame(live));
    assert.equal(muted.every((s) => s === 0), true);
    speakerGate.setPttHeld(true);
    const open = new Int16Array(speakerGate.processFrame(live));
    assert.equal(open.some((s) => s !== 0), true);
  } finally {
    speakerGate.reset();
  }
});
