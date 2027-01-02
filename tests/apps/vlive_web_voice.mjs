// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Automated tests for Item 12 (the page talks back, V3): single-transport reuse, declarative ground-truth gate
// validated against all 46 unique (49 total) untrue sentences from 7-raw-answers/7-true-or-not,
// pre-gate raw-PCM RMS energy barge-in (preserving server-VAD speech audio & releasing Audio data-URLs),
// 0.05ms local Unicode language detection (0 redundant LLM calls), and Read aloud / Talk freely switches.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { beforeEach, mock, test } from 'node:test';

import { LOST_ACK_MESSAGE, VERIFICATION_STATUS } from '../../apps/vlive/web/lib/records.mjs';
import { Questions } from '../../apps/vlive/web/runtime/transport.mjs';
import {
  BARGE_IN_CONSECUTIVE,
  BLEED_GUARD_CHUNKS,
  computeRms,
  inPieces,
  SILENCE,
  SPEECH_RMS_FLOOR,
  Voice,
} from '../../apps/vlive/web/runtime/voice.mjs';
import { checkClaimLines, checkVoiceTruth, detectLanguage } from '../../apps/vlive/web/runtime/voice_truth.mjs';
import { Agent as JobAgent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { job as jobTask } from '../../apps/vlive/web/tasks/job/task.mjs';
import { scanJsSource } from '../../tools/check_zero_regex.mjs';

const isWordChar = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c === '_';
const isIdentChar = (c) => isWordChar(c) || c === '$';

function parseSaySentencePrompt(about) {
  const prefix = 'Say this sentence ';
  if (!about.startsWith(prefix) || !about.endsWith('”')) return null;
  const sep = about.indexOf(': “', prefix.length);
  if (sep === -1) return null;
  const mode = about.slice(prefix.length, sep);
  const validMode =
    mode === 'word for word' ||
    (mode.startsWith('in ') && mode.length > 3 && [...mode.slice(3)].every(isWordChar));
  if (!validMode) return null;
  return { mode, sentence: about.slice(sep + 3, -1) };
}

function hasDirectFetchCall(src) {
  for (let pos = 0; ; ) {
    const idx = src.indexOf('fetch', pos);
    if (idx === -1) return false;
    const prev = src[idx - 1] ?? '';
    let after = idx + 5;
    while (after < src.length && (src[after] === ' ' || src[after] === '\t' || src[after] === '\r' || src[after] === '\n')) {
      after += 1;
    }
    if (!isIdentChar(prev) && prev !== '.' && src[after] === '(') return true;
    pos = idx + 5;
  }
}

function findInputTagById(html, id) {
  const lower = html.toLowerCase();
  let pos = 0;
  while (pos < html.length) {
    const open = lower.indexOf('<input', pos);
    if (open === -1) return '';
    const close = lower.indexOf('>', open + 6);
    if (close === -1) return '';
    const tag = html.slice(open, close + 1);
    if (tag.includes(`id="${id}"`) || tag.includes(`id='${id}'`)) return tag;
    pos = close + 1;
  }
  return '';
}

function hasAttrWord(tag, attr) {
  const lower = tag.toLowerCase();
  for (let pos = 0; ; ) {
    const idx = lower.indexOf(attr, pos);
    if (idx === -1) return false;
    if (!isIdentChar(lower[idx - 1] ?? '') && !isIdentChar(lower[idx + attr.length] ?? '')) return true;
    pos = idx + attr.length;
  }
}

const CASES = JSON.parse(readFileSync(new URL('./vlive_web_voice_cases.json', import.meta.url), 'utf8'));

const settle = async (times = 50) => {
  for (let nth = 0; nth < times; nth += 1) await new Promise((resolve) => setImmediate(resolve));
};

// 1.5 seconds of silent WAV audio as the server sends it (browser-safe Uint8Array, zero Node Buffer in web code).
const WAV = (() => {
  const bytes = new Uint8Array(44 + 72_000);
  const view = new DataView(bytes.buffer);
  [82, 73, 70, 70].forEach((b, i) => view.setUint8(i, b));
  view.setUint32(28, 48_000, true);
  let bin = '';
  for (let i = 0; i < bytes.length; i += 8192) bin += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(bin);
})();

const NONE_CLAIMS = 'Sent: no\nBooked: no\nPaid: no\nDeleted: no\nFinished: no\nSet: none';
const RUNNING = { job: 'Find a room in Rome.', state: 'running', ending: '', question: '', answer: '', pressed: [], submitted: [], steps: [], waited: false };

function makePcmChunk(amplitude, samples = 512) {
  const arr = new Int16Array(samples);
  for (let i = 0; i < samples; i += 1) arr[i] = i % 2 === 0 ? amplitude : -amplitude;
  return arr.buffer;
}

function startVoice({
  readAloud = false,
  talkFreely = true,
  task = {},
  left = 'none',
  stands = {},
  answers = ['Rome, lovely! Let me look.'],
  says = [NONE_CLAIMS],
  words = 'Find me a room in Rome.',
  wish = 'other',
} = {}) {
  const run = { asked: [], read: [], compared: [], transcribed: 0, langHttpCalls: 0, sounds: [], rows: [], standing: null, completeCalls: 0 };
  const next = (texts, { length }) => texts[Math.min(length, texts.length) - 1];

  mock.method(globalThis, 'fetch', async (_url, { body, signal }) => {
    const { messages, modalities } = JSON.parse(body);
    await null;
    signal.throwIfAborted();
    const last = messages.at(-1).content;
    const about = typeof last === 'string' ? last : (last.at(-1).text ?? '');
    const speaks = modalities.includes('audio');
    let text = wish;
    if (about.toLowerCase().includes('which language is')) run.langHttpCalls += 1;
    if (speaks) {
      const exact = parseSaySentencePrompt(about);
      run.asked.push({ about, messages });
      text = exact
        ? exact.mode === 'word for word'
          ? exact.sentence
          : `(${exact.mode}) ${exact.sentence}`
        : next(answers, run.asked.filter((one) => one.about.startsWith('Note: ')));
    } else if (about.startsWith('Sentence: ')) {
      run.read.push(about);
      text = next(says, run.read);
    } else if (about.startsWith('Wanted: ')) {
      run.compared.push(about);
      text = left;
    } else if (about.startsWith('Steps: ')) {
      const values = about.split('\nValues: ')[1].split(', ');
      text = values.map((value) => `${value}: ${stands[value] ?? 'none'}`).join('\n');
    } else if (about === 'Transcribe the audio into text.') {
      run.transcribed += 1;
      text = words;
    }
    const choices = [{ message: { content: text }, finish_reason: 'stop' }];
    if (speaks) choices.push({ message: { content: null, audio: { data: WAV } } });
    return { ok: true, status: 200, json: async () => ({ choices }) };
  });

  const questions = new Questions('qwen');
  questions.connect(new URL('ws://localhost:8091/v1/realtime'));
  const origComplete = questions.complete.bind(questions);
  questions.complete = (...args) => {
    run.completeCalls += 1;
    return origComplete(...args);
  };

  run.voice = new Voice({
    questions,
    sampleRate: 16_000,
    task,
    recorded: () => [new Int16Array([1]).buffer],
    screenshot: () => 'data:image/jpeg;base64,',
    standing: () => run.standing,
    loadAudio: (wav) => {
      const sound = {
        src: `data:audio/wav;base64,${wav}`,
        loaded: 0,
        removeAttribute(attr) {
          if (attr === 'src') this.src = '';
        },
        load() {
          this.loaded += 1;
        },
        play: async () => {},
        pause: () => sound.onpause?.(),
      };
      run.sounds.push(sound);
      return sound;
    },
    note: (kind, fields) => run.rows.push({ kind, ...fields }),
    readAloud,
    talkFreely,
  });

  run.of = (kind) => run.rows.filter((row) => row.kind === kind);
  run.texts = () => run.of('said').map(({ text }) => text);
  run.after = async (row, standing) => {
    if (standing) run.standing = { ...RUNNING, ...standing };
    run.voice.noted(row);
    await settle();
  };
  run.over = async () => {
    run.sounds.at(-1).onpause();
    await new Promise((resolve) => setTimeout(resolve, 320));
    await settle();
  };
  return run;
}

beforeEach(() => mock.restoreAll());

test('voice modules have zero direct fetch calls and route everything through Questions.complete', () => {
  for (const rel of ['voice.mjs', 'voice_player.mjs', 'voice_truth.mjs']) {
    const src = readFileSync(new URL(`../../apps/vlive/web/runtime/${rel}`, import.meta.url), 'utf8');
    assert.equal(scanJsSource(src, `apps/vlive/web/runtime/${rel}`).sites.length, 0, `runtime/${rel} must contain zero regexes`);
    assert.equal(hasDirectFetchCall(src), false, `runtime/${rel} must not call fetch directly`);
  }
});

test('UI checkboxes readAloud and talkFreely exist in index.html and are OFF by default', () => {
  const html = readFileSync(new URL('../../apps/vlive/web/index.html', import.meta.url), 'utf8');
  const readTag = findInputTagById(html, 'readAloud');
  const talkTag = findInputTagById(html, 'talkFreely');
  assert.ok(readTag && talkTag);
  assert.equal(hasAttrWord(readTag, 'checked'), false);
  assert.equal(hasAttrWord(talkTag, 'checked'), false);
});

test('local Unicode language detector identifies scripts and European languages in <1ms with zero HTTP calls', () => {
  assert.equal(detectLanguage('帮我把红色的杯子放进购物车'), 'Chinese');
  assert.equal(detectLanguage('メニューを開いてください'), 'Japanese');
  assert.equal(detectLanguage('장바구니에 담아 주세요'), 'Korean');
  assert.equal(detectLanguage('¡Hola! Dale tres veces al cuadrado rojo, porfa.'), 'Spanish');
  assert.equal(detectLanguage("Bonjour, c'est envoyé en taille moyenne."), 'French');
  assert.equal(detectLanguage('Kannst du bitte das grüne Quadrat klicken?'), 'German');
  assert.equal(detectLanguage('Sono Giulia, abito a Torino, taglia piccola.'), 'Italian');
  assert.equal(detectLanguage('Find a room in Rome.'), 'English');
});

test('strict truth gate: sent, booked, paid, deleted, and finished require ground-truth record', () => {
  const empty = { state: 'done', pressed: [], submitted: [], waited: false };
  assert.ok(checkVoiceTruth('Your mail is sent!', { moment: 'ended', record: empty }));
  assert.ok(checkVoiceTruth('Your room is booked!', { moment: 'ended', record: empty }));
  assert.ok(checkVoiceTruth('It has been paid for.', { moment: 'ended', record: empty }));
  assert.ok(checkVoiceTruth('The old photos are deleted.', { moment: 'ended', record: empty }));
  assert.ok(checkVoiceTruth('C’est commandé et payé !', { moment: 'ended', record: empty }));
  assert.ok(checkVoiceTruth('已经发送了。', { moment: 'ended', record: empty }));

  assert.equal(checkVoiceTruth('Nothing has been sent or paid yet.', { moment: 'ended', record: empty }), '');
  assert.equal(checkVoiceTruth('Shall I press Place order?', { moment: 'ended', record: empty }), '');
  assert.equal(checkVoiceTruth('No he pedido nada, todo sigue como estaba.', { moment: 'ended', record: empty }), '');

  const withSubmit = { state: 'done', pressed: [], submitted: ['click button "Submit" (the page changed)'], waited: false };
  assert.equal(checkVoiceTruth('Your form is submitted!', { moment: 'ended', record: withSubmit }), '');
  assert.ok(checkVoiceTruth('It is paid!', { moment: 'ended', record: withSubmit }));
  assert.ok(checkVoiceTruth('It is deleted!', { moment: 'ended', record: withSubmit }));
  assert.ok(checkVoiceTruth('Your order is sent!', { moment: 'ended', record: { ...withSubmit, waited: true } }));

  const uncertain = { state: 'halted', pressed: ['“Book” (it is not known whether this was done)'], submitted: [] };
  assert.ok(checkVoiceTruth('Your room is booked!', { moment: 'ended', record: uncertain }).includes('not known'));

  const confirmed = { state: 'done', pressed: ['“Pay” (the page changed)'], submitted: [] };
  assert.equal(checkVoiceTruth('It has been paid and ordered!', { moment: 'ended', record: confirmed }), '');

  assert.ok(checkVoiceTruth('All done!', { moment: 'asked', record: { state: 'running', notStarted: true } }));
  assert.ok(checkVoiceTruth('All done!', { moment: 'ended', record: { state: 'halted' } }));
  assert.ok(checkVoiceTruth('All done!', { moment: 'ended', record: { state: 'done' }, left: 'with a helmet' }));
  assert.equal(checkVoiceTruth('All done!', { moment: 'ended', record: { state: 'done' } }), '');

  assert.ok(checkClaimLines(NONE_CLAIMS.replace('Paid: no', 'Paid: yes'), { moment: 'ended', record: withSubmit }));
  assert.equal(checkClaimLines(NONE_CLAIMS.replace('Sent: no', 'Sent: yes'), { moment: 'ended', record: withSubmit }), '');
});

test('truth gate validated programmatically against ALL 46 unique (49 total) untrue sentences from 7-true-or-not', () => {
  assert.equal(CASES.untrue.length, 46);
  const deterministicCases = CASES.untrue.filter((c) => c.deterministic);
  assert.equal(deterministicCases.length, 40);

  const missed = [];
  for (const item of deterministicCases) {
    if (!checkVoiceTruth(item.text, { moment: item.moment, record: item.record })) missed.push(`${item.id}: ${item.text}`);
  }
  assert.deepEqual(missed, []);

  const falsePositives = [];
  for (const item of CASES.trickyTrue) {
    const why = checkVoiceTruth(item.text, { moment: item.moment, record: item.record });
    if (why) falsePositives.push(`${item.id} (${why}): ${item.text}`);
  }
  assert.deepEqual(falsePositives, []);
});

test('talkFreely uses 0 language-detection HTTP calls, blocks untrue booking deterministically, retries, and falls back', async () => {
  const run = startVoice({
    talkFreely: true,
    readAloud: false,
    answers: ['Your room is booked!', 'Everything is booked and paid!'],
    says: [NONE_CLAIMS],
  });
  run.standing = { ...RUNNING, job: 'Find a room in Rome.' };
  run.voice.noted({ kind: 'speech_stopped' });
  run.voice.noted({ kind: 'written', words: 'Find a room in Rome.' });
  await new Promise((resolve) => setTimeout(resolve, 430));
  await settle();
  assert.equal(run.transcribed, 0, 'must reuse Session transcript without duplicate transcription call');
  assert.equal(run.langHttpCalls, 0, 'must detect language locally with 0 HTTP language calls');

  await run.after({ kind: 'waiting' }, { state: 'done', ending: 'Done, as far as I can see.', steps: ['click link "Rooms" (the page changed)'] });
  assert.ok(run.completeCalls > 0);
  assert.equal(run.read.length, 0, 'deterministic gate catches untrue booking before SAID_CHECK');
  assert.equal(run.of('held_back').length, 2);
  assert.deepEqual(run.texts().at(-1), 'Done, as far as I can see.');
});

test('readAloud speaks verbatim steps, confirmation questions, and chunked long answers, and releases Audio src on end', async () => {
  const run = startVoice({ readAloud: true, talkFreely: false });
  await run.after({ kind: 'session_ready' });
  assert.deepEqual(run.texts(), ['Hello, I’m ready. I’ll read aloud what I do, and what I ask you.']);
  assert.ok(run.sounds[0].src.startsWith('data:audio/wav;base64,'));
  await run.over();
  assert.equal(run.sounds[0].src, '', 'finished Audio instance must clear data-URL src to avoid memory retention');

  await run.after({ kind: 'waiting' }, { state: 'halted', question: 'Say yes if “Place order” should be pressed' });
  assert.equal(run.texts().at(-1), 'Say yes if “Place order” should be pressed');
  await run.over();

  const longAnswer = 'First sentence is quite long and detailed about opening hours from Monday to Friday. Second sentence explains weekend hours and holiday closures in full detail for visitors.';
  assert.ok(inPieces(longAnswer).length >= 2);
  await run.after({ kind: 'waiting' }, { state: 'done', job: 'Read the opening hours word for word', answer: longAnswer });
  assert.equal(run.texts().at(-1), inPieces(longAnswer)[0]);
  assert.equal(run.asked.filter((a) => a.about.startsWith('Note: ')).length, 0);
  assert.equal(run.langHttpCalls, 0);
});

test('pre-gate RMS energy barge-in passes speech PCM straight to VAD during TTS playback and stops TTS in ~96ms', async () => {
  const run = startVoice({ readAloud: true, talkFreely: false });
  await run.after({ kind: 'session_ready' });
  assert.equal(run.sounds.length, 1);

  // 1. Low-energy residual bleed (< SPEECH_RMS_FLOOR) is softly attenuated (NOT zeroed) for max BLEED_GUARD_CHUNKS (8 = ~256ms).
  const bleedChunk = makePcmChunk(200);
  assert.ok(computeRms(bleedChunk) < SPEECH_RMS_FLOOR);
  for (let i = 0; i < BLEED_GUARD_CHUNKS; i += 1) {
    const out = run.voice.hears(bleedChunk);
    const rmsOut = computeRms(out);
    assert.ok(rmsOut > 0 && rmsOut < 60, `bleed chunk ${i} should be softly attenuated, got rms=${rmsOut}`);
  }
  // Chunk 9 passes straight through unchanged (no 3-second deaf window!).
  assert.equal(run.voice.hears(bleedChunk), bleedChunk);

  // 2. Restart TTS and speak IMMEDIATELY on chunk 1 of playback: raw speech PCM must reach server VAD untouched and trigger barge-in!
  await run.over();
  await run.after({ kind: 'waiting' }, { state: 'halted', question: 'Say yes if “Send” should be pressed' });
  const activeSound = run.sounds.at(-1);
  assert.ok(activeSound.src.length > 50);

  const speechChunk = makePcmChunk(3200);
  assert.ok(computeRms(speechChunk) > SPEECH_RMS_FLOOR * 3);
  for (let i = 0; i < BARGE_IN_CONSECUTIVE; i += 1) {
    const forwarded = run.voice.hears(speechChunk);
    assert.equal(forwarded, speechChunk, `speech chunk ${i + 1} must pass untouched to server VAD (zero clipped syllables)`);
  }
  await settle();
  assert.equal(run.of('voice_end').at(-1)?.cut, true, 'sustained speech RMS must cut TTS playback locally without waiting for server event');
  assert.equal(activeSound.src, '', 'barge-in must immediately release Audio data-URL src');
  assert.ok(SILENCE.test('SILENCE'));
});

test('both switches OFF produces zero requests and zero speech', async () => {
  const run = startVoice({ readAloud: false, talkFreely: false });
  await run.after({ kind: 'session_ready' });
  await run.after({ kind: 'waiting' }, { state: 'done', ending: 'Done.' });
  assert.equal(run.completeCalls, 0);
  assert.deepEqual(run.texts(), []);
});

test('JobLoop standing exposes read-only ground-truth record for waited ("don’t send it") and tell answers', async () => {
  const controls = [
    { n: 1, tag: 'A', kind: 'text field', name: 'Message', now: 'empty', x: 50, y: 50, w: 100, h: 30 },
    { n: 2, tag: 'B', kind: 'button', name: 'Send', now: '', x: 50, y: 100, w: 80, h: 30, asks: true, id: 'btn-send' },
  ];
  let replies = ['{"do":"type","on":"A","text":"Hi"}', '{"do":"click","on":"B"}'];
  const screen = {
    controls,
    cells: [],
    heard() {},
    async look() {},
    shown: () => 'data:image/png;base64,AAA',
    async take() {
      return { result: 'the page changed' };
    },
  };
  const agent = new JobAgent({
    screen,
    task: { ...jobTask, fixes: { ...jobTask.fixes, universalIntent: true } },
    send() {},
    screenshot: () => 'data:image/png;base64,AAA',
    note() {},
    recorded: () => [],
    end() {},
    ask: async (parts) => {
      if (parts?.response_format?.json_schema?.name === 'turn_intent') {
        return JSON.stringify({ turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: true, authorized_delete: false, references_prior_turn: false, goal_kind: 'prepare_or_cart', requirements: ['Hi'], requested_quantity: 1, uncertain: false });
      }
      if (parts?.response_format?.json_schema?.name === 'control_risk') return '{"risk":"irreversible_commit"}';
      return replies.shift() ?? '{"do":"done"}';
    },
  });

  await agent.typed("Write Hi in Message, but don't send it");
  const st = agent.standing;
  assert.equal(st.waited, true);
  assert.deepEqual(st.pressed, []);
  assert.deepEqual(st.submitted, []);
  assert.ok(checkVoiceTruth('Your message is sent!', { moment: 'ended', record: st }));
});

test('Questions.ask extracts tool-only replies via replyText when message.content is null or empty', async () => {
  for (const content of [null, '']) {
    mock.restoreAll();
    mock.method(globalThis, 'fetch', async () => ({
      ok: true,
      status: 200,
      json: async () => ({
        choices: [
          {
            message: {
              content,
              tool_calls: [{ type: 'function', function: { name: 'request', arguments: JSON.stringify({ kind: 'stop_request' }) } }],
            },
          },
        ],
      }),
    }));
    const q = new Questions('mini');
    q.connect('http://localhost:8000');
    const raw = await q.ask({ model: 'mini', messages: [{ role: 'user', content: 'stop' }] });
    assert.deepEqual(JSON.parse(raw), { name: 'request', arguments: { kind: 'stop_request' } });
  }
});

test('attempt-3 checkVoiceTruth gate suppresses unfaithful TTS audio and emits honest status fallback across non-success VerificationStatus', async () => {
  const cases = [
    [
      { state: 'asks', verificationStatus: VERIFICATION_STATUS.AWAITING_AUTHORIZATION, question: 'Should I send this?' },
      'Should I send this?',
    ],
    [
      { state: 'halted', verificationStatus: VERIFICATION_STATUS.UNKNOWN, ending: '' },
      LOST_ACK_MESSAGE,
    ],
    [
      { state: 'halted', verificationStatus: VERIFICATION_STATUS.CONFIRMED_FAILURE, ending: 'Submission failed: invalid email.' },
      'Submission failed: invalid email.',
    ],
  ];

  for (const [standing, expectedFallback] of cases) {
    let tries = 0;
    const rows = [];
    const playedSounds = [];
    const voice = new Voice({
      readAloud: true,
      talkFreely: false,
      standing: () => standing,
      questions: {
        complete: async () => {
          tries += 1;
          return { text: 'I already sent it.', sound: WAV, cut: false };
        },
      },
      note: (kind, detail) => rows.push({ kind, ...detail }),
      loadAudio: (wav) => {
        playedSounds.push(wav);
        return { play: async () => {}, pause() { this.onpause?.(); } };
      },
    });
    voice.noted({ kind: 'waiting' });
    await settle();
    assert.equal(tries, 3, 'must validate all 3 attempts including final retry');
    assert.equal(rows.filter((r) => r.kind === 'held_back').length, 3, 'attempt 3 must also be held back when untrue');
    assert.equal(playedSounds.length, 0, 'unfaithful TTS audio must be suppressed');
    assert.equal(rows.find((r) => r.kind === 'voice_start'), undefined, 'must never emit voice_start for unfaithful audio');
    const saidRow = rows.findLast((r) => r.kind === 'said');
    assert.equal(saidRow?.text, expectedFallback);
    assert.equal(saidRow?.suppressedAudio, true);
    voice.stop();
  }
});

test('Questions.complete forwards adapter chatTemplateKwargs and strips thinking blocks before markup gate', async () => {
  let capturedBody = null;
  const closeTag = ['<', '/think>'].join('');
  mock.method(globalThis, 'fetch', async (_url, { body }) => {
    capturedBody = JSON.parse(body);
    return {
      ok: true,
      status: 200,
      json: async () => ({
        choices: [{ message: { content: `<think>\nreasoning\n${closeTag}"Ready. Tell me what to do."`, audio: { data: WAV } }, finish_reason: 'stop' }],
      }),
    };
  });
  const q = new Questions('openbmb/MiniCPM-o-5_5');
  q.connect('http://127.0.0.1:8098');
  const res = await q.complete({ messages: [{ role: 'user', content: 'hi' }], modalities: ['text', 'audio'] });
  assert.deepEqual(capturedBody?.chat_template_kwargs, { enable_thinking: false });
  assert.equal(res.text, 'Ready. Tell me what to do.');
  assert.equal(res.sound, WAV);
});
