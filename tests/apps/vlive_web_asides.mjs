// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// Tests for Item 7: ignoring words to somebody else in the room while keeping polite additions ("Thanks! And a coffee").
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { dictating, talk, translating } from '../../apps/vlive/web/models/index.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';

const later = () => new Promise((done) => setImmediate(done));
const button = (n, tag, name) => ({
  n,
  tag,
  id: n,
  kind: 'button',
  name,
  of: '',
  now: '',
  value: '',
  place: '',
  out: '',
  x: 100,
  y: 50 * n,
  w: 80,
  h: 30,
});

function makeHarness({
  fixes = {},
  controls = [button(1, 'A', 'Add paint'), button(2, 'B', 'Add coffee'), { ...button(3, 'C', 'Submit'), asks: true }],
  onStep,
  onTalk,
  onJoined,
  onAgreed,
} = {}) {
  const log = { took: [], notes: [], talks: [], joined: [], agreedSounds: [], ended: [], looks: 0 };
  let sound = [];
  const screen = {
    controls,
    cells: [],
    heard: () => {},
    look: async () => {
      log.looks += 1;
      await later();
    },
    take: async (step) => {
      log.took.push(`${step.do} ${step.on ?? ''}`.trim());
      await later();
      return { over: false, result: `the page changed: step ${log.took.length}` };
    },
    shown: () => 'data:shown',
  };
  const agent = new Agent({
    screen,
    task: { ...job, fixes: { ...job.fixes, long: false, sure: false, stuck: false, ...fixes } },
    recorded: () => sound,
    send: () => {},
    note: (kind, fields) => log.notes.push({ kind, ...fields }),
    end: (reason) => log.ended.push(reason),
    ask: async (parts, signal) => {
      await later();
      signal.throwIfAborted();
      const last = (parts.after ?? parts.before).at(-1)?.text ?? '';
      if (last.endsWith('What is the next step?')) return onStep(last, parts, signal);
      if ([dictating(), translating].some(({ after }) => after[0].text === last)) return parts.sound.join(' ');
      if ((parts.instructions ?? '').includes('whether the user has agreed')) {
        log.agreedSounds.push([...(parts.sound ?? [])]);
        return onAgreed ? onAgreed(parts) : 'not_yes';
      }
      if (parts.begins === 'The speaker is talking to') {
        log.talks.push({ instructions: parts.instructions, before: parts.before, sound: [...(parts.sound ?? [])] });
        return onTalk(parts);
      }
      if (parts.begins === 'The job is now:') {
        log.joined.push({ before: parts.before, sound: [...(parts.sound ?? [])] });
        return onJoined ? onJoined(parts) : ' Put paint and a coffee in the basket.';
      }
      throw new Error(`Unexpected question: ${last}`);
    },
  });
  const say = (words, continued = false) => {
    sound = [words];
    return agent.said(continued);
  };
  const speak = () => agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  const ending = () => log.notes.findLast(({ kind }) => kind === 'waiting')?.ending ?? '';
  return { agent, log, say, speak, ending };
}

test('talk.question includes own-style multi-speaker rule and multilingual mid-job examples only when midAside is on', () => {
  const base = talk.question({ job: 'Put paint in the basket.', state: 'running' });
  const enhanced = talk.question({ job: 'Put paint in the basket.', state: 'running', midAside: true });
  assert.ok(!base.instructions.includes('Other people may talk at the same time'));
  assert.ok(enhanced.instructions.includes('Other people may talk at the same time'));
  assert.ok(enhanced.instructions.includes('妈，有人敲门'));
  assert.ok(enhanced.instructions.includes('Thanks! And a coffee, please.'));
  assert.ok(enhanced.instructions.includes('Hör auf damit, Jonas'));
});

test('mid-job aside does NOT reset the step budget when midAside is on', async () => {
  let stepsAsked = 0;
  let injected = false;
  let asideDone = Promise.resolve();
  const h = makeHarness({
    fixes: { midAside: true },
    onStep: async () => {
      stepsAsked += 1;
      return `Step ${stepsAsked}.\n{"do":"click","on":"A"}`;
    },
    onTalk: () => ' Mia. The speaker wants Mia to put it down.\n<tool_call>\n{"name": "request", "arguments": {"kind": "words_to_someone_else"}}\n</tool_call>',
  });
  const origTake = h.agent.screen.take;
  h.agent.screen.take = async (step) => {
    const res = await origTake(step);
    if (h.log.took.length === 10 && !injected) {
      injected = true;
      h.speak();
      asideDone = new Promise((resolve, reject) => {
        setImmediate(() => h.say('Mia, put that down!').then(resolve, reject));
      });
    }
    return res;
  };
  await h.say('Click Add paint repeatedly.');
  await asideDone;
  assert.equal(h.log.took.length, 15, 'step budget must stay capped at 15 total across mid-job asides');
  assert.ok(h.ending().startsWith('I stopped here after 15 steps.'));
});

test('repeated mid-job asides while thinking (inside onStep) do NOT burn step budget', async () => {
  let interruptsLeft = 16;
  const turns = [];
  const h = makeHarness({
    fixes: { midAside: true },
    onStep: async (_last, _parts, signal) => {
      if (interruptsLeft > 0) {
        interruptsLeft -= 1;
        h.speak();
        turns.push(h.say('妈，有人敲门，你去开一下好吗？'));
        signal.throwIfAborted();
      }
      if (h.log.took.length < 2) return 'Clicking.\n{"do":"click","on":"A"}';
      return 'All done.\n{"do":"done"}';
    },
    onTalk: () => ' their mother. The speaker wants their mother to open the door.\n<tool_call>\n{"name": "request", "arguments": {"kind": "words_to_someone_else"}}\n</tool_call>',
  });
  await h.say('Put paint in the basket.');
  while (turns.length) await turns.shift();
  assert.equal(interruptsLeft, 0);
  assert.equal(h.log.took.length, 2);
  assert.ok(h.ending().startsWith('Done, as far as I can see'));
});

test('3-rule priority classifier keeps polite user orders ("Thanks! Also add an oat latte") and drops pure remarks', () => {
  const realAdditions = [
    ' the person working on the web page. The speaker thanks them and wants a medium oat latte added.',
    ' the person working on the web page. The speaker apologizes and wants two brushes instead of one.',
    ' the person working on the web page. The speaker wants a coffee added in addition to the paint.',
    ' the person working on the web page. The speaker wants to add milk as well.',
    ' the person working on the web page. The speaker wants a coffee.',
    ' the person working on the web page. The speaker wants the blue one selected.',
  ];
  for (const ans of realAdditions) assert.equal(talk.isAdditionToPage(ans), true, `should rescue: ${ans}`);

  const remarks = [
    ' the person working on the web page. The speaker wants to express surprise at how fast the form is being filled out.',
    ' the person working on the web page. The speaker wants to inform the person about the timers that have finished.',
    ' the person working on the web page. The speaker wants to know if anyone has seen the hamster.',
    ' the person working on the web page. The speaker wants to clarify that the previous statement was made by the television, not by them.',
    ' the person working on the web page. The speaker wants to know where the car keys are and is reminding the person that they are in their pocket as usual.',
    ' the person working on the web page. The speaker thanks them for the quick help.',
    " the person working on the web page. The speaker doesn't want anything else added.",
    ' their partner. The speaker wants a coffee.',
  ];
  for (const ans of remarks) assert.equal(talk.isAdditionToPage(ans), false, `should stay aside: ${ans}`);
});

test('discourse-addressee + zero-control-overlap gating drops room asides and preserves control-matching commands', () => {
  const controls = ['Add paint', 'Add coffee', 'Submit'];
  assert.equal(talk.isRoomAside('Honey, the kettle is boiling!', controls), true);
  assert.equal(talk.isRoomAside('妈，快递到楼下了！', controls), true);
  // Shares control token "coffee" or actionable verb "add" -> NOT a room aside!
  assert.equal(talk.isRoomAside('Honey, add coffee', controls), false);
  assert.equal(talk.isRoomAside('Hey, coffee please', controls), false);
});

test('mid-job polite real addition ("Thanks! And a coffee") is rescued even when !continued', async () => {
  const h = makeHarness({
    fixes: { midAside: true },
    onStep: (last) => {
      if (h.log.took.length === 0) return 'Adding paint.\n{"do":"click","on":"A"}';
      if (last.toLowerCase().includes('coffee') && h.log.took.length === 1) return 'Adding coffee.\n{"do":"click","on":"B"}';
      return 'Done.\n{"do":"done"}';
    },
    onTalk: () =>
      ' the person working on the web page. The speaker thanks them and wants a coffee added in addition to the paint.\n<tool_call>\n{"name": "request", "arguments": {"kind": "words_to_someone_else"}}\n</tool_call>',
    onJoined: () => ' Put paint and a coffee in the basket.',
  });
  let added;
  const origTake = h.agent.screen.take;
  h.agent.screen.take = async (step) => {
    const res = await origTake(step);
    if (h.log.took.length === 1 && !added) {
      h.speak();
      added = h.say('Thanks! And a coffee, please.', false);
    }
    return res;
  };
  await h.say('Put paint in the basket.');
  await added;
  assert.deepEqual(h.log.took, ['click 1', 'click 2']);
  assert.equal(h.log.joined.length, 1);
});

test('mid-job page-directed chat/surprise remark (real answers.jsonl patterns) is NOT misclassified as a job change', async () => {
  const realNonActionableRemarks = [
    ' the person working on the web page. The speaker wants to express surprise at how fast the form is being filled out.',
    ' the person working on the web page. The speaker wants to inform the person about the timers that have finished.',
    ' the person working on the web page. The speaker wants to know if anyone has seen the hamster.',
    ' the person working on the web page. The speaker thanks them for working fast.',
  ];
  for (const remarkAnswer of realNonActionableRemarks) {
    const h = makeHarness({
      fixes: { midAside: true },
      onStep: () => (h.log.took.length < 2 ? 'Clicking.\n{"do":"click","on":"A"}' : 'Done.\n{"do":"done"}'),
      onTalk: () => `${remarkAnswer}\n<tool_call>\n{"name": "request", "arguments": {"kind": "words_to_someone_else"}}\n</tool_call>`,
    });
    let remarked;
    const origTake = h.agent.screen.take;
    h.agent.screen.take = async (step) => {
      const res = await origTake(step);
      if (h.log.took.length === 1 && !remarked) {
        h.speak();
        remarked = h.say('Whoa, thanks, that is fast!', false);
      }
      return res;
    };
    await h.say('Put paint in the basket.');
    await remarked;
    assert.equal(h.log.joined.length, 0);
    assert.deepEqual(h.log.took, ['click 1', 'click 1']);
  }
});

test('aside while page is waiting for confirmation clears aside audio from asks.heard', async () => {
  const h = makeHarness({
    fixes: { midAside: true },
    onStep: () => (h.log.took.length === 0 ? 'Clicking Submit.\n{"do":"click","on":"C"}' : 'Done.\n{"do":"done"}'),
    onTalk: () => ' their partner. The speaker wants to know when their partner gets up tomorrow.\n<tool_call>\n{"name": "request", "arguments": {"kind": "words_to_someone_else"}}\n</tool_call>',
    onAgreed: ({ sound }) => (sound.includes('yes') ? 'yes' : 'not_yes'),
  });
  await h.say('Press Submit.');
  assert.ok(h.ending().startsWith('Say yes if “Submit” should be pressed'));

  await h.say('Darling, when do you get up tomorrow?');
  assert.ok(h.ending().startsWith('Say yes if “Submit” should be pressed'));

  await h.say('yes');
  assert.deepEqual(h.log.agreedSounds.at(-1), ['yes']);
  assert.deepEqual(h.log.took, ['click 3']);
});

test('aside after a finished job leaves the job done and takes zero extra steps', async () => {
  const h = makeHarness({
    fixes: { midAside: true },
    onStep: () => (h.log.took.length === 0 ? 'Clicking.\n{"do":"click","on":"A"}' : 'Done.\n{"do":"done"}'),
    onTalk: () => ' their dog. The speaker wants the dog to leave it.\n<tool_call>\n{"name": "request", "arguments": {"kind": "words_to_someone_else"}}\n</tool_call>',
  });
  await h.say('Put paint in the basket.');
  const doneEnding = h.ending();
  assert.ok(doneEnding.startsWith('Done, as far as I can see'));
  await h.say('Leave it, Rex! Bad dog!');
  assert.equal(h.ending(), doneEnding);
  assert.deepEqual(h.log.took, ['click 1']);
});

test('real stop right after a mid-job aside still stops immediately', async () => {
  let talkIdx = 0;
  const h = makeHarness({
    fixes: { midAside: true },
    onStep: () => 'Clicking.\n{"do":"click","on":"A"}',
    onTalk: () => {
      talkIdx += 1;
      if (talkIdx === 1) {
        return ' their partner. The speaker wants them to turn off the stove.\n<tool_call>\n{"name": "request", "arguments": {"kind": "words_to_someone_else"}}\n</tool_call>';
      }
      return ' the person working on the web page. The speaker wants them to stop now.\n<tool_call>\n{"name": "request", "arguments": {"kind": "stop_request"}}\n</tool_call>';
    },
  });
  let asideTurn, stopTurn;
  const origTake = h.agent.screen.take;
  h.agent.screen.take = async (step) => {
    const res = await origTake(step);
    if (h.log.took.length === 1 && !asideTurn) {
      h.speak();
      asideTurn = h.say('Honey, turn off the stove!');
    } else if (h.log.took.length === 2 && !stopTurn) {
      h.speak();
      stopTurn = h.say('Wait, stop!');
    }
    return res;
  };
  await h.say('Put paint in the basket.');
  await asideTurn;
  await stopTurn;
  assert.equal(h.log.took.length, 2);
  assert.ok(h.ending().startsWith('I stopped.'));
});
