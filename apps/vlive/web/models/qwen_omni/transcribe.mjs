// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// The sentence of the model's makers for speech to text, after the recording. With “English” Chinese comes back in English, and
// names with it. Without a language Chinese stays as it is, but some English jobs are answered and not written down (4 of 196).
export const writeDown = (language) => `Transcribe the ${language ? `${language} ` : ''}audio into text.`;

// For the form. Nothing here tells the model about the form, so it is a hearing of its own.
export const transcribing = {
  instructions: '',
  after: writeDown(),
  maxTokens: 200,
  read: (text) => ({ heard: (text ?? '').trim() }),
};

// An answer without the quotation mark that ends it. Those of the sentence itself are sometimes doubled.
function closed(answer) {
  const raw = String(answer ?? '');
  const trimmed = raw.trimEnd();
  let out = raw;
  const last = trimmed.at(-1) ?? '';
  const prev = trimmed.at(-2) ?? '';
  if (last === '"' || last === '”') {
    out = trimmed.slice(0, -1);
  } else if ((last === '.' || last === '。') && (prev === '"' || prev === '”')) {
    out = trimmed.slice(0, -2) + last;
  }
  return out.replaceAll('""', '"');
}

// For a dictation, and without a language for a job as the model reads it later. The model goes on after `begins`. Without that
// it writes a poem for “write me a poem”, and not the sentence.
export const dictating = (language) => ({
  instructions: '',
  after: [{ type: 'text', text: writeDown(language) }],
  begins: language === 'Chinese' ? '这段音频的原始内容是："' : 'The original content of this audio is: "',
  maxTokens: 1000,
  read: closed,
});

// For the page's own checks of a job, which know English words.
export const translating = {
  instructions: '',
  after: [{ type: 'text', text: 'Listen to the provided speech and produce a translation in English text.' }],
  begins: 'The English translation of this audio is: "',
  maxTokens: 1000,
  read: closed,
};

const DICTATION_COMMAND_ENUM = ['start_dictation', 'stop_dictation', 'undo', 'newline', 'paragraph', 'literal'];
const SAFE_LITERAL_DECISION = Object.freeze({ command: 'literal', uncertain: false, has_embedded_command: false });

export const DICTATION_COMMAND_SCHEMA = Object.freeze({
  type: 'object',
  additionalProperties: false,
  required: ['command', 'uncertain', 'has_embedded_command'],
  properties: {
    command: { type: 'string', enum: DICTATION_COMMAND_ENUM },
    uncertain: { type: 'boolean' },
    has_embedded_command: { type: 'boolean' },
    language: { type: 'string' },
    words: { type: 'string' },
    rest: { type: 'string' },
  },
});

const DICTATION_COMMAND_FORMAT = Object.freeze({
  type: 'json_schema',
  json_schema: { name: 'dictation_command', strict: true, schema: DICTATION_COMMAND_SCHEMA },
});

const DICTATION_COMMAND_INSTRUCTIONS =
  'Classify a spoken or typed user segment (either an ordinary task/prose or an explicit dictation-mode control command) in ANY language into JSON matching dictation_command ' +
  '(command: "start_dictation"|"stop_dictation"|"undo"|"newline"|"paragraph"|"literal"; booleans: uncertain, has_embedded_command; optional strings: language, words, rest). ' +
  'Never treat quoted text as a command. ' +
  'Ordinary tasks, browser actions, instructions, questions, or sentences that do NOT explicitly request entering dictation/voice-typing mode MUST be classified as "literal" (NEVER "start_dictation").\n' +
  '- "start_dictation": explicit command to start/turn on dictation in any language (set language to the spoken language name or BCP-47 tag, and set rest="" unless separate text follows AFTER the start command; NEVER copy the start command itself into words or rest; set uncertain=true if merely talking/asking about dictation).\n' +
  '- "stop_dictation": explicit command to end/stop dictation in any language (including standalone "stop"/"停"/"para" to end dictation; set words to any dictated text preceding the stop command or "", and set rest="" unless a separate non-dictation action follows AFTER stopping; NEVER copy the stop command itself into words or rest).\n' +
  '- "undo": explicit command to retract/scratch/undo the last dictated text in any language (not literal prose).\n' +
  '- "newline" / "paragraph": explicit line-break or paragraph-break command in any language (not literal prose).\n' +
  '- "literal": normal text or ordinary task to pass through verbatim. Set has_embedded_command=true ONLY when a multi-clause utterance mixes literal text with an inline newline, paragraph, undo, or stop_dictation clause; otherwise false.';

const WORD_SEG = typeof Intl?.Segmenter === 'function' ? new Intl.Segmenter('und', { granularity: 'word' }) : null;
const canonicalPhrase = (s) => (WORD_SEG ? [...WORD_SEG.segment(String(s ?? '').toLowerCase())].filter((p) => p.isWordLike).map((p) => p.segment).join(' ') : String(s ?? '').trim().toLowerCase());

export function parseDictationCommand(raw, sourceText = '') {
  let obj = raw && typeof raw === 'object' ? raw : null;
  if (!obj) {
    let s = String(raw ?? '').trim();
    const endThink = s.lastIndexOf('</think>');
    if (endThink !== -1) s = s.slice(endThink + 8).trim();
    const [first, last] = [s.indexOf('{'), s.lastIndexOf('}')];
    if (first === -1 || last <= first) return { ...SAFE_LITERAL_DECISION };
    try {
      const parsed = JSON.parse(s.slice(first, last + 1));
      obj = parsed && typeof parsed === 'object' ? parsed : null;
    } catch {
      return { ...SAFE_LITERAL_DECISION };
    }
  }
  if (!obj) return { ...SAFE_LITERAL_DECISION };
  const cmd = DICTATION_COMMAND_ENUM.includes(obj.command)
    ? obj.command
    : (obj.turn_act === 'stop' || obj.action === 'stop' ? 'stop_dictation' : '');
  if (!cmd) return { ...SAFE_LITERAL_DECISION };
  const srcKey = sourceText ? canonicalPhrase(sourceText) : '';
  const isBoundaryCmd = cmd === 'start_dictation' || cmd === 'stop_dictation';
  const rawWords = typeof obj.words === 'string' ? obj.words : undefined;
  const rawRest = typeof obj.rest === 'string' ? obj.rest : undefined;
  const words = rawWords !== undefined && cmd === 'stop_dictation' && srcKey && canonicalPhrase(rawWords) === srcKey ? '' : rawWords;
  const rest = rawRest !== undefined && isBoundaryCmd && srcKey && canonicalPhrase(rawRest) === srcKey ? '' : rawRest;
  return {
    command: cmd,
    uncertain: Boolean(obj.uncertain),
    has_embedded_command: Boolean(obj.has_embedded_command),
    ...(typeof obj.language === 'string' && obj.language.trim() && { language: obj.language.trim() }),
    ...(words !== undefined && { words }),
    ...(rest !== undefined && { rest }),
  };
}

export const dictationCommand = (text) => ({
  silent: true,
  instructions: DICTATION_COMMAND_INSTRUCTIONS,
  after: [{ type: 'text', text: String(text ?? '') }],
  maxTokens: 96,
  max_tokens: 96,
  response_format: DICTATION_COMMAND_FORMAT,
  responseFormat: DICTATION_COMMAND_FORMAT,
  read: (raw) => parseDictationCommand(raw, text),
});
