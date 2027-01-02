// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// What somebody says while a whole browser job is there: it can stop the job, change it, let it go on, be another job, or be
// meant for somebody else. The model says whom it is for and what the speaker wants, and then calls it one of these kinds.
import { detectWritingScripts, normalizeTokens, segmentWords } from '../../lib/text.mjs';

const HERE = 'the person working on the web page.';
const TRAIN = 'Find the train to Leeds and book the early one.';
const ALARM = 'Set the alarm to seven and save it.';
const PAINT = 'Put three tins of paint into the basket.';
const CARD = 'Write "See you soon" on the card and print it.';

const STATES = {
  new: 'It has only just been asked for, and nothing of it is done.',
  running: 'It is still being done.',
  done: 'It is done.',
  stopped: 'It was stopped halfway because the speaker said so.',
  halted: 'It was stopped halfway.',
  asks: 'The page has just asked the speaker whether to press the last button.',
};

// Made up. After each sentence stand its kind, whom it is for and what the speaker wants.
const EXAMPLES = [
  [TRAIN, 'running', 'Leave it, my sister will do it.', 'stop', HERE, 'wants that person to stop working and let their sister do it.'],
  [TRAIN, 'running', 'Not the early one, the one at noon.', 'change', HERE, 'wants the train at noon instead of the early one.'],
  [
    TRAIN,
    'running',
    'Leeds is so pretty in spring.',
    'else',
    'someone they are chatting with.',
    'wants to say how pretty Leeds is in spring.',
  ],
  [TRAIN, 'done', 'Now look up the weather in Leeds.', 'new', HERE, 'wants the weather in Leeds, which is something else than the train.'],
  [TRAIN, 'stopped', 'All right, you can go on.', 'go_on', HERE, 'wants that person to go on with booking the train.'],
  [ALARM, 'asks', 'No, half past six.', 'change', HERE, 'wants the alarm at half past six instead of seven, and then saved.'],
  [ALARM, 'asks', 'No, no, leave it.', 'stop', HERE, 'wants the alarm not to be saved.'],
  [ALARM, 'asks', 'Darling, when do you get up tomorrow?', 'else', 'their partner.', 'wants to know when their partner gets up tomorrow.'],
  [ALARM, 'running', 'And another one for eight.', 'change', HERE, 'wants a second alarm at eight in addition to the first one.'],
  [ALARM, 'running', 'One second, let me think.', 'stop', HERE, 'wants that person to wait while they think.'],
  [ALARM, 'running', 'Forget the alarm, play some music.', 'new', HERE, 'no longer wants the alarm and wants music instead.'],
  [PAINT, 'running', 'White ones, please.', 'change', HERE, 'wants the three tins to be white.'],
  [PAINT, 'running', 'Mia, put that down, it is wet!', 'else', 'Mia.', 'wants Mia to put something down because it is wet.'],
  [PAINT, 'running', 'Yes, exactly, those.', 'go_on', HERE, 'agrees and wants that person to go on.'],
  [PAINT, 'done', 'No, that was one too many.', 'change', HERE, 'wants two tins in the basket instead of three.'],
  [PAINT, 'done', 'Then find me a brush.', 'new', HERE, 'wants a brush, which is something else than the paint.'],
  [PAINT, 'running', 'Okay, enough.', 'stop', HERE, 'wants that person to stop.'],
  [PAINT, 'running', 'Stop, only two tins.', 'change', HERE, 'wants two tins instead of three.'],
];

// “That's everything” right after the request ends the request. While a job is being done it could also mean “stop now”.
const AT_FIRST = [
  [PAINT, 'new', 'So, now you know my whole list.', 'go_on', HERE, 'has nothing to add and wants the paint.'],
  [ALARM, 'new', 'Take your time.', 'go_on', HERE, 'is in no hurry but still wants the alarm.'],
];

const MID_ASIDE = [
  [PAINT, 'running', '妈，有人敲门，你去开一下好吗？', 'else', 'their mother.', 'wants their mother to answer the door.'],
  [TRAIN, 'running', 'Hang on, Dad, the kettle is boiling!', 'else', 'their father.', 'wants their father to wait because the kettle is boiling.'],
  [ALARM, 'running', 'Hör auf damit, Jonas, das tut ihr weh!', 'else', 'Jonas.', 'wants Jonas to stop because he is hurting someone.'],
  [PAINT, 'running', 'Thanks! And a coffee, please.', 'change', HERE, 'thanks them and wants a coffee added in addition to the paint.'],
  [PAINT, 'running', '再来一杯咖啡。', 'change', HERE, 'wants a coffee added as well.'],
  [PAINT, 'running', 'Bella, off the bed! Oh, and two brushes too.', 'change', HERE, 'wants two brushes added while telling Bella to get off the bed.'],
];

const OWN_STYLE_RULE =
  ' Other people may talk at the same time, before or after, also louder or longer. If someone is talking to the person ' +
  'working on the web page, go by those words and leave the rest aside.';

const KINDS = {
  stop: [
    'stop_request',
    'the speaker wants the person working on the web page to stop now, for now or for good: stop, wait, not yet, leave it, ' +
      'cancel or forget it. Also when the speaker says no to a question of the page, wants to do the rest themselves, or has had enough.',
  ],
  go_on: ['continuation_request', 'the speaker agrees, or wants the person working on the web page to go on with the job as it is.'],
  change: [
    'change_request',
    'the speaker corrects the job, adds something to it, takes a part of it back, or says more exactly what is meant, so the ' +
      'rest of the job still counts. Also when the speaker begins with stop, no or wait and then says what is right.',
  ],
  new: ['new_request', 'the speaker wants something else on a web page that has nothing to do with the job.'],
  else: [
    'words_to_someone_else',
    'anything else, such as a remark or words to another person, a child or a pet, on the phone or from a film.',
  ],
};
const NAMES = Object.values(KINDS).map(([name]) => name);

const shown = (examples) =>
  examples
    .map(
      ([job, state, said, kind, whom, wants]) =>
        `The job was "${job}" ${STATES[state]} Now "${said}" The speaker is talking to ${whom} The speaker ${wants} {"kind": "${KINDS[kind][0]}"}`,
    )
    .join('\n');
const INSTRUCTIONS =
  'The person working on the web page does a job for the speaker, step by step. The audio is what the speaker says after that, ' +
  'in any language. Say who the speaker is talking to, and what the speaker wants, in two short sentences. Go by what the ' +
  'speaker wants, not by single words. Do not do what the speaker wants. Then call the request tool once.\n\nExamples:\n' +
  shown(EXAMPLES);

const TOOL =
  '{"type": "function", "function": {"name": "request", "description": "Say who the speaker is talking to, what the speaker wants, and what kind of request it is.", "parameters": ' +
  '{"type": "object", "properties": {"whom": {"type": "string", "description": "Who the speaker is talking to."}, ' +
  '"wants": {"type": "string", "description": "What the speaker wants, in one short phrase."}, ' +
  `"kind": {"type": "string", "enum": [${NAMES.map((name) => `"${name}"`).join(', ')}], ` +
  `"description": "${Object.values(KINDS)
    .map(([name, means]) => `${name}: ${means}`)
    .join(' ')}"}}, "required": ["whom", "wants", "kind"]}}}`;

const TALK_SCHEMA = Object.freeze({
  type: 'object',
  additionalProperties: false,
  required: ['whom', 'wants', 'kind'],
  properties: {
    whom: { type: 'string' },
    wants: { type: 'string' },
    actionable: { type: 'boolean' },
    kind: { type: 'string', enum: NAMES },
  },
});

function parseTalkJson(answer) {
  const trimmed = String(answer ?? '').trim();
  if (!trimmed.startsWith('{') || !trimmed.endsWith('}')) return null;
  try {
    const obj = JSON.parse(trimmed);
    const args = obj?.arguments && typeof obj.arguments === 'object' ? obj.arguments : obj;
    return args && typeof args === 'object' && !Array.isArray(args) ? args : null;
  } catch {
    return null;
  }
}

function isWhomToPage(whom) {
  const low = String(whom ?? '').trim().toLowerCase();
  return (
    low.startsWith('the person working on the web page') ||
    low.startsWith('person working on the web page') ||
    low.startsWith('the assistant') ||
    low === 'assistant' ||
    low === 'the web page' ||
    low === 'the page'
  );
}

const text = (words) => ({ type: 'text', text: words });

// `job` is the job in writing, `asked` what the page has just asked the user, and `typed` a sentence that was typed.
const situation = ({ job, state, asked, typed }) =>
  `${job} ${asked ? `The page has just asked the speaker: "${asked}"` : STATES[state]} Now the speaker says:${typed ? ` "${typed}"` : ''}`;

// Model-specific Qwen3-Omni CoT preamble + Intl.Segmenter control-overlap rescue (zero regex).
const DISCOURSE_ONLY_VERBS = new Set([
  'express', 'inform', 'know', 'clarify', 'comment', 'remark', 'chat', 'praise', 'compliment', 'ask', 'say', 'tell', 'remind',
]);
const PAGE_ACTION_TOKENS = new Set([
  'add', 'include', 'change', 'correct', 'update', 'replace', 'remove', 'delete', 'switch', 'swap',
  'put', 'order', 'buy', 'book', 'send', 'choose', 'select', 'pick', 'enter', 'fill', 'set', 'make', 'also', 'instead',
]);
const KINSHIP_VOCATIVES = new Set([
  'hey', 'hi', 'honey', 'darling', 'sweetheart', 'sweetie', 'babe', 'mom', 'mum', 'dad', 'kid', 'kids',
  '妈', '爸', '老婆', '老公', '宝贝', '宝宝',
]);
const VOCATIVE_DELIMS = new Set([',', '，', '!', '！', ' ']);

function extractKindFromAnswer(answer) {
  const raw = String(answer ?? '').trim();
  if (!raw) return '';
  const tc = raw.indexOf('<tool_call>');
  const scope = tc !== -1 ? raw.slice(tc + 11) : raw;
  const open = scope.indexOf('{');
  const close = scope.lastIndexOf('}');
  if (open !== -1 && close > open) {
    try {
      const obj = JSON.parse(scope.slice(open, close + 1));
      const k = obj?.arguments?.kind ?? obj?.kind;
      if (typeof k === 'string') return k;
    } catch {}
  }
  const marker = '"kind": "';
  const idx = raw.indexOf(marker);
  if (idx === -1) return '';
  const end = raw.indexOf('"', idx + marker.length);
  return end === -1 ? '' : raw.slice(idx + marker.length, end);
}

const tokensIn = (str) =>
  segmentWords(str)
    .map((w) => w.toLowerCase())
    .filter((w) => (detectWritingScripts(w).has('Han') ? [...w].length >= 2 : [...w].length >= 3));

const hasControlOverlap = (utterance, controlNames = []) => {
  if (!utterance || !controlNames.length) return false;
  const controlTokens = new Set(controlNames.flatMap(tokensIn));
  return tokensIn(utterance).some((tok) => controlTokens.has(tok));
};

function hasNegatedWant(toks, wantIdx) {
  for (let i = Math.max(0, wantIdx - 3); i < wantIdx; i += 1) {
    if (toks[i] === 'not' || toks[i] === 't' || toks[i] === 'never') return true;
    if (toks[i] === 'no' && toks[i + 1] === 'longer') return true;
  }
  return false;
}

function hasActionableWantInPreamble(rest) {
  const toks = normalizeTokens(rest);
  const wi = toks.findIndex((t) => t === 'wants' || t === 'want');
  if (wi === -1 || hasNegatedWant(toks, wi)) return false;
  const next = toks[wi + 1] ?? '';
  if (!next) return false;
  if (next === 'to') {
    const verb = toks[wi + 2] ?? '';
    return Boolean(verb) && !DISCOURSE_ONLY_VERBS.has(verb);
  }
  if ((next === 'them' || next === 'that') && ['stop', 'wait', 'pause', 'rest', 'leave'].includes(toks[wi + 2] ?? toks[wi + 3] ?? '')) {
    return false;
  }
  return true;
}

function startsWithRoomVocative(utterance) {
  const s = String(utterance ?? '').trim();
  if (!s) return false;
  const words = segmentWords(s);
  const first = words[0]?.toLowerCase() ?? '';
  if (KINSHIP_VOCATIVES.has(first)) {
    const afterFirst = s[words[0].length] ?? '';
    if (VOCATIVE_DELIMS.has(afterFirst)) return true;
  }
  return words.slice(1).some((w) => KINSHIP_VOCATIVES.has(w.toLowerCase()) && (s.includes(`, ${w}`) || s.includes(`，${w}`)));
}

const instructionsFor = (state, midAside) => {
  const base = midAside ? INSTRUCTIONS.replace(' Then call the request tool once.', `${OWN_STYLE_RULE} Then call the request tool once.`) : INSTRUCTIONS;
  const extra = [state === 'new' && shown(AT_FIRST), midAside && shown(MID_ASIDE)].filter(Boolean);
  return extra.length ? `${base}\n${extra.join('\n')}` : base;
};

export const talk = {
  question: (about, opts = {}) => ({
    instructions: instructionsFor(about.state, Boolean(opts.midAside ?? about.midAside)),
    tool: TOOL,
    schema: TALK_SCHEMA,
    before: [text(`The job was ${situation({ ...about, job: `"${about.job}"` })}`)],
    begins: 'The speaker is talking to',
    maxTokens: 200,
  }),
  // One of the kinds above, or undefined.
  read: (answer) => {
    const found = extractKindFromAnswer(answer);
    return Object.keys(KINDS).find((kind) => KINDS[kind][0] === found || kind === found);
  },
  // “I have a railcard” is a remark for the model, but it says that the page is meant, not somebody else in the room.
  isToPage: (answer) => {
    const obj = parseTalkJson(answer);
    if (obj) return obj.whom ? isWhomToPage(obj.whom) : obj.kind !== 'words_to_someone_else';
    return Boolean(answer?.trim().startsWith(HERE));
  },
  isAdditionToPage: (answer, { utterance = '', controlNames = [] } = {}) => {
    const obj = parseTalkJson(answer);
    if (obj) {
      if (typeof obj.actionable === 'boolean') return obj.actionable;
      if (obj.whom && !isWhomToPage(obj.whom)) return false;
      const rawWants = String(obj.wants ?? '').trim();
      const wantsClause = normalizeTokens(rawWants).some((t) => t === 'want' || t === 'wants') ? rawWants : `wants ${rawWants}`;
      if (rawWants && hasActionableWantInPreamble(wantsClause)) return true;
      if (startsWithRoomVocative(utterance) && !hasControlOverlap(utterance, controlNames)) return false;
      return false;
    }
    const trimmed = answer?.trim() ?? '';
    if (!trimmed.startsWith(HERE)) return false;
    const rest = trimmed.slice(HERE.length).split('\n')[0];
    if (hasActionableWantInPreamble(rest)) return true;
    if (startsWithRoomVocative(utterance) && !hasControlOverlap(utterance, controlNames)) return false;
    return false;
  },
  isRoomAside: (utterance = '', controlNames = []) =>
    startsWithRoomVocative(utterance) &&
    !normalizeTokens(utterance).some((tok) => PAGE_ACTION_TOKENS.has(tok)) &&
    !hasControlOverlap(utterance, controlNames),
};

// What the whole job is after a change, in one sentence.
const CHANGES = [
  [TRAIN, 'running', 'Not the early one, the one at noon.', 'Find the train to Leeds and book the one at noon.'],
  [ALARM, 'asks', 'No, half past six.', 'Set the alarm to half past six and save it.'],
  [ALARM, 'running', 'And another one for eight.', 'Set the alarm to seven and another one to eight, and save them.'],
  [PAINT, 'running', 'White ones, please.', 'Put three tins of white paint into the basket.'],
  [PAINT, 'done', 'No, that was one too many.', 'Put two tins of paint into the basket.'],
  [CARD, 'running', "Stop, don't print it, just save it.", 'Write "See you soon" on the card and save it.'],
  [CARD, 'done', 'Once more, on blue paper.', 'Print the card with "See you soon" once more, on blue paper.'],
  ['把报告发给王老师。', 'running', '不对，是发给李老师。', '把报告发给李老师。'],
];

export const joined = {
  question: (about) => ({
    instructions:
      'The person working on the web page does a job for the speaker, step by step. The audio is what the speaker says after ' +
      'that, in any language, to change the job. Say what the whole job is now, in one sentence, for somebody who has not heard ' +
      'the job before. Keep everything of the job that the speaker does not change, with the same words and names. Do not do the ' +
      'job.\n\nExamples:\n' +
      CHANGES.map(([job, state, said, now]) => `The job was: ${job} ${STATES[state]} Now "${said}" The job is now: ${now}`).join('\n'),
    before: [text(`The job was: ${situation(about)}`)],
    begins: 'The job is now:',
    maxTokens: 220,
  }),
};
