// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Model-driven & protocol-compliant dictation session wrapper (`dictate(words)`, `unsay()`, `createDictationCommandClassifier`).
// Contains zero natural-language word lists and zero regular expressions.
import { detectWritingScripts, holds, inferLanguageFromScripts, isWordGrapheme, normalizeTokens, plain } from '../lib/text.mjs';
import { dictating, dictationCommand, parseDictationCommand } from '../models/index.mjs';

const QUOTE_SPANS = [['"', '"'], ['“', '”'], ['„', '“'], ['„', '”'], ['‚', '‘'], ['‚', '’'], ['‘', '’'], ['「', '」'], ['『', '』'], ['《', '》'], ['«', '»'], ['‹', '›']];
const CLAUSE_PUNCT = new Set(['.', ',', ';', ':', '!', '?', '。', '，', '、', '；', '：', '！', '？', '…']);
const COMMA_PUNCT = new Set([',', '，', '、']);
const VALID_COMMANDS = new Set(['start_dictation', 'stop_dictation', 'undo', 'newline', 'paragraph', 'literal']);
const PHRASE_COMMANDS = new Set(['stop_dictation', 'undo', 'newline', 'paragraph']);
const SAFE_LITERAL = Object.freeze({ command: 'literal', uncertain: false, has_embedded_command: false });
const LANG_DISPLAY = new Intl.DisplayNames(['en'], { type: 'language' });

function findQuotedEnd(src, idx) {
  for (const [open, close] of QUOTE_SPANS) {
    if (src.startsWith(open, idx)) {
      const end = src.indexOf(close, idx + open.length);
      if (end !== -1) return end + close.length;
    }
  }
  if (src[idx] === "'" && (idx === 0 || !isWordGrapheme(src[idx - 1]))) {
    for (let k = idx + 1; k < src.length; k += 1) if (src[k] === "'" && (k + 1 === src.length || !isWordGrapheme(src[k + 1]))) return k + 1;
  }
  return -1;
}

function hasQuotedPhrase(segment) {
  const src = String(segment ?? '');
  for (let i = 0; i < src.length; i += 1) if (findQuotedEnd(src, i) > i + 2) return true;
  return false;
}

const phraseOf = (part) => normalizeTokens(part).join(' ');

function parseStructuredEnvelope(raw) {
  if (raw && typeof raw === 'object') return raw;
  const s = String(raw ?? '').trim();
  if (!s.startsWith('{') || !s.endsWith('}')) return null;
  try { const obj = JSON.parse(s); return obj && typeof obj === 'object' ? obj : null; } catch { return null; }
}

const wireCommandOf = (toks) => { const w = toks.join('_'); return VALID_COMMANDS.has(w) && w !== 'literal' ? w : ''; };

export const createDictationCommandClassifier = (classifyFn) => async (segment, signal) => {
  if (typeof classifyFn !== 'function' || hasQuotedPhrase(segment)) return { command: 'literal', uncertain: false };
  const res = await classifyFn(segment, signal);
  if (!res || typeof res !== 'object') return null;
  const cmd = VALID_COMMANDS.has(res.command) ? res.command : (res.turn_act === 'stop' || res.action === 'stop' ? 'stop_dictation' : '');
  return cmd ? { command: cmd, uncertain: Boolean(res.uncertain), ...(res.has_embedded_command !== undefined && { has_embedded_command: Boolean(res.has_embedded_command) }), ...(res.language !== undefined && { language: res.language }), ...(res.words !== undefined && { words: res.words }), ...(res.text !== undefined && { text: res.text }), ...(res.rest !== undefined && { rest: res.rest }) } : null;
};

export function createSessionCommandOf(config, task, loop, sessionAsk, graphQuestions = null) {
  if (typeof config?.commandOf === 'function') return config.commandOf;
  if (typeof task?.commandOf === 'function') return (seg, sig) => task.commandOf(seg, sig, graphQuestions ?? sessionAsk);
  if (!loop?.hasDictation || typeof sessionAsk !== 'function') return undefined;
  const cache = new Map();
  let noSchema = false;
  return createDictationCommandClassifier(async (segment, sig) => {
    const key = String(segment ?? '').trim();
    if (!key) return SAFE_LITERAL;
    const wire = wireCommandOf(normalizeTokens(segment));
    if (wire) return { command: wire, uncertain: false, has_embedded_command: false };
    if (cache.has(key)) { const hit = cache.get(key); cache.delete(key); cache.set(key, hit); return hit; }
    const baseReq = dictationCommand(segment), strip = { ...baseReq, response_format: undefined, responseFormat: undefined };
    let raw;
    try {
      raw = await sessionAsk(noSchema ? strip : baseReq, sig);
    } catch (err) {
      if (sig?.aborted || err?.name === 'AbortError') throw err;
      const msg = String(err?.message ?? '');
      if (noSchema || !(err?.status === 400 || err?.status === 422 || msg.includes('400') || msg.includes('422'))) return SAFE_LITERAL;
      noSchema = true;
      try { raw = await sessionAsk(strip, sig); } catch (err2) { if (sig?.aborted || err2?.name === 'AbortError') throw err2; return SAFE_LITERAL; }
    }
    const parsed = baseReq.read(raw);
    if (cache.size >= 64) cache.delete(cache.keys().next().value);
    cache.set(key, parsed);
    return parsed;
  });
}

export function classifyDictationCommand(segment, { alone: _alone = false, structured = null } = {}) {
  if (hasQuotedPhrase(segment)) return { command: 'literal', phrase: '', matchedStop: '' };
  const env = structured && typeof structured === 'object' ? structured : parseStructuredEnvelope(segment);
  if (env && VALID_COMMANDS.has(env.command)) {
    const toks = normalizeTokens(env === structured ? segment : (env.text ?? ''));
    const phrase = toks.join(' ');
    if (env.uncertain === true && env.command !== 'stop_dictation') return { command: 'literal', phrase, matchedStop: '' };
    return { command: env.command, phrase, matchedStop: env.command === 'stop_dictation' ? phrase : '' };
  }
  const toks = normalizeTokens(segment), phrase = toks.join(' ');
  if (!phrase) return { command: 'empty', phrase: '', matchedStop: '' };
  const wire = wireCommandOf(toks);
  if (wire) return { command: wire, phrase, matchedStop: wire === 'stop_dictation' ? phrase : '' };
  return { command: 'literal', phrase, matchedStop: '' };
}

function partsOf(rawText) {
  const [text, out] = [String(rawText ?? ''), []];
  for (let i = 0, start = 0; i < text.length; start = i) {
    while (i < text.length && !CLAUSE_PUNCT.has(text[i])) { const qEnd = findQuotedEnd(text, i); i = qEnd > i ? qEnd : i + 1; }
    while (i < text.length && CLAUSE_PUNCT.has(text[i])) i += 1;
    while (i < text.length && text[i].trim() === '') i += 1;
    if (i > start) out.push(text.slice(start, i));
  }
  return out;
}

const trimTrailingSpaces = (str) => { let end = str.length; while (end > 0 && str[end - 1] === ' ') end -= 1; return str.slice(0, end); };

function runDictatedIn(text, wholeEnv = null, partEnvs = null, fromClassifier = false) {
  let [words, courtesy, unsays] = ['', '', 0];
  if (wholeEnv && typeof wholeEnv === 'object' && !hasQuotedPhrase(text)) {
    const wholeDecision = classifyDictationCommand(text, { alone: true, structured: wholeEnv });
    if (wholeDecision.command === 'stop_dictation') return { words: trimTrailingSpaces(String(wholeEnv.words ?? '')), unsays, isOver: true, rest: String(wholeEnv.rest ?? '') };
    if (wholeDecision.command === 'undo') return { words: '', unsays: 1, isOver: false, rest: '' };
    if (wholeDecision.command === 'newline') return { words: '\n', unsays: 0, isOver: false, rest: '' };
    if (wholeDecision.command === 'paragraph') return { words: '\n\n', unsays: 0, isOver: false, rest: '' };
    if (wholeDecision.command === 'literal' && (!fromClassifier || wholeEnv.text !== undefined)) {
      return { words: trimTrailingSpaces(String(wholeEnv.text ?? text ?? '')), unsays: 0, isOver: false, rest: '' };
    }
  }
  const parts = partsOf(text);
  let isText = true;
  for (const [at, part] of parts.entries()) {
    const pEnv = partEnvs?.[at] ?? null;
    const { command, phrase, matchedStop } = classifyDictationCommand(part, { structured: pEnv });
    if (command === 'stop_dictation') {
      const rest = pEnv?.rest !== undefined ? String(pEnv.rest) : parts.slice(matchedStop === phrase ? at + 1 : at).join('');
      return { words: words.trimEnd(), unsays, isOver: true, rest: phraseOf(rest) && rest.trim() };
    }
    if (command === 'empty') {
      if (isText || COMMA_PUNCT.has(part.trimEnd().at(-1) ?? '')) courtesy += part;
      continue;
    }
    isText = false;
    if (command === 'newline') words = `${words.trimEnd()}\n`;
    else if (command === 'paragraph') words = `${words.trimEnd()}\n\n`;
    else if (command !== 'undo') [words, isText] = [words + courtesy + part, true];
    else if (words) words = '';
    else unsays += 1;
    courtesy = '';
  }
  return { words: trimTrailingSpaces(words + courtesy), unsays, isOver: false, rest: '' };
}

export function dictatedIn(text, structured = null, signal = undefined) {
  if (typeof structured !== 'function') return runDictatedIn(text, structured);
  if (!phraseOf(text) || (!hasQuotedPhrase(text) && wireCommandOf(normalizeTokens(text)))) return runDictatedIn(text, null);
  const parts = partsOf(text);
  if (parts.length <= 1 && hasQuotedPhrase(text)) return runDictatedIn(text, null);
  const whole = hasQuotedPhrase(text) ? null : structured(text, signal);
  const finish = (wEnv) => {
    if (parts.length <= 1) return runDictatedIn(text, wEnv, parts.length === 1 ? [wEnv] : null, true);
    if (wEnv?.command === 'literal' && wEnv.has_embedded_command === false) return runDictatedIn(text, null, null, true);
    if (wEnv?.command === 'stop_dictation' && wEnv.words !== undefined) return runDictatedIn(text, wEnv, null, true);
    const mapped = parts.map((p) => (hasQuotedPhrase(p) || wireCommandOf(normalizeTokens(p)) ? null : structured(p, signal)));
    return mapped.some((m) => m && typeof m.then === 'function')
      ? Promise.all(mapped).then((pEnvs) => runDictatedIn(text, null, pEnvs, true))
      : runDictatedIn(text, null, mapped, true);
  };
  return whole && typeof whole.then === 'function' ? whole.then(finish) : finish(whole);
}

function firstOf(text) {
  const parts = partsOf(text);
  const at = parts.findIndex(phraseOf);
  const rest = parts.slice(at + 1).join('');
  return { part: parts[at] ?? '', toks: normalizeTokens(parts[at] ?? ''), phrase: phraseOf(parts[at] ?? ''), rest: phraseOf(rest) && rest };
}

function isUnspacedScript(sample) {
  const scripts = detectWritingScripts(sample);
  return scripts.has('Han') || scripts.has('Hiragana') || scripts.has('Katakana') || scripts.has('Thai');
}

function isCjkPunctScript(sample) {
  const scripts = detectWritingScripts(sample);
  return scripts.has('Han') || scripts.has('Hiragana') || scripts.has('Katakana');
}

function apart(words) {
  if (!words) return ' ';
  return words[0] === '\n' || isUnspacedScript(words[0]) ? words : ` ${words}`;
}

const isPrimarySubtag = (s) => s.length >= 2 && s.length <= 3 && [...s].every((c) => c >= 'a' && c <= 'z');
function displayLanguageOf(tag) {
  const primary = String(tag ?? '').trim().replaceAll('_', '-').split('-')[0].toLowerCase();
  if (!isPrimarySubtag(primary) || primary === 'und') return '';
  try { const name = LANG_DISPLAY.of(primary); return name && name.toLowerCase() !== primary ? name : ''; } catch { return ''; }
}

export function resolveStartLanguage(sample, hint = '') {
  const rawHint = String(hint ?? '').trim();
  if (rawHint) return displayLanguageOf(rawHint) || rawHint;
  const code = inferLanguageFromScripts(sample, 'en');
  return displayLanguageOf(code) || code;
}

const [START_CHUNKS, PHRASE_CHUNKS, PAUSE_CHUNKS, QUIET] = [94, 62, 5, 0.08];

function loudnessOf(chunk) {
  const samples = new Int16Array(chunk);
  return Math.sqrt(samples.reduce((sum, sample) => sum + sample ** 2, 0) / samples.length);
}

export function piecesOf(sound) {
  const loudness = sound.map(loudnessOf);
  const quiet = QUIET * Math.max(...loudness);
  const cuts = [0];
  let since = null;
  for (const [at, level] of loudness.entries()) {
    if (level < quiet) since ??= at;
    else {
      if (since && at - since >= PAUSE_CHUNKS) cuts.push(Math.floor((since + at) / 2));
      since = null;
    }
  }
  return cuts.map((from, index) => sound.slice(from, cuts[index + 1]));
}

const isDuplexFunctionCallEvent = (event) =>
  event?.type === 'response.function_call_arguments.done' || event?.item?.type === 'function_call';

export const withDictation = (loop) => ({
  ...loop,
  hasDictation: true,
  Agent: class extends Dictation { constructor(parts) { super(loop.Agent, parts); } },
});

class Dictation {
  #parts; #fresh; #agent; #caps = null;
  #graph = undefined; #isSplit = undefined; #task = undefined;
  #language = ''; #isDictated = false;
  #turn = Promise.resolve();
  #session = new AbortController();

  constructor(Agent, parts) {
    const checkAlive = (signal) => { this.#session.signal.throwIfAborted(); signal?.throwIfAborted(); };
    const ask = async (question, signal) => {
      checkAlive(signal);
      const answer = await parts.ask(question, signal);
      checkAlive(signal);
      await this.#turn;
      checkAlive(signal);
      return answer;
    };
    this.#parts = parts;
    this.#task = parts?.task;
    this.#isSplit = parts?.isSplit;
    this.#fresh = () => {
      const a = new Agent({
        ...this.#parts,
        ...(this.#task !== undefined && { task: this.#task }),
        ...(this.#isSplit !== undefined && { isSplit: this.#isSplit }),
        ask,
      });
      if (this.#caps) a.setCapabilities?.(...this.#caps);
      if (this.#graph !== undefined) a.graph = this.#graph;
      if (this.#isSplit !== undefined) a.isSplit = this.#isSplit;
      if (this.#task !== undefined) a.task = this.#task;
      return a;
    };
    this.#agent = this.#fresh();
  }

  get standing() {
    if (this.#language) return { state: 'dictation', ending: '', steps: [], pressed: [], submitted: [] };
    return this.#agent.standing ?? null;
  }
  get executionGraph() { return this.#agent.executionGraph ?? null; }
  get asking() { return !this.#language && Boolean(this.#agent.asking); }
  get graph() { return this.#agent.graph ?? this.#graph; }
  set graph(v) { this.#graph = v; this.#agent.graph = v; }
  get isSplit() { return this.#isSplit ?? Boolean(this.#agent.isSplit); }
  set isSplit(v) { this.#isSplit = v; this.#agent.isSplit = v; }
  get task() { return this.#task ?? this.#agent.task; }
  set task(v) { this.#task = v; this.#parts = { ...this.#parts, task: v }; this.#agent.task = v; }
  get visualTransport() { return this.#agent.visualTransport ?? 'still_image'; }
  get isDuplexActActive() { return !this.#language && Boolean(this.#agent.isDuplexActActive); }
  takeVideoFrames(chunk) { return this.#agent.takeVideoFrames?.(chunk) ?? null; }
  setCapabilities(caps, adapterCaps) { this.#caps = [caps, adapterCaps]; return this.#agent.setCapabilities?.(caps, adapterCaps); }

  stop() {
    this.#language = '';
    this.#session.abort();
    this.#agent.stop();
  }

  handle(event) {
    if (!this.#language) return this.#agent.handle(event);
    if (isDuplexFunctionCallEvent(event)) return undefined;
    if (event?.type !== 'input_audio_buffer.speech_started') return this.#agent.handle(event);
    this.#agent.interrupt?.();
    this.#parts.screen.heard();
    return this.#parts.note('speech_started', { ms: event.audio_start_ms });
  }

  continues(soon) {
    return !this.#isDictated && (this.#agent.continues?.(soon) ?? soon);
  }

  said(continued) {
    const sound = this.#parts.recorded();
    const isDictated = Boolean(this.#language);
    this.#isDictated = isDictated;
    const heard = this.#next(() => this.#hear(sound, isDictated));
    return isDictated ? heard : Promise.all([heard, this.#agent.said(continued)]).then(([, res]) => res);
  }

  typed(text) {
    if (!this.#language) return this.#agent.typed(text);
    return this.#next(async () => {
      const { signal } = this.#session;
      if (signal.aborted) return;
      const { isOver, rest } = await dictatedIn(text, this.#parts.commandOf ?? null, signal);
      if (signal.aborted) return;
      const job = isOver ? rest : text;
      this.#end();
      if (job) this.#agent.typed(job);
    });
  }

  #next(step) {
    const { signal } = this.#session;
    this.#turn = this.#turn.then(() => signal.throwIfAborted()).then(step).catch((e) => { if (!signal.aborted) this.#parts.end(e.message); });
    return this.#turn;
  }

  async #resolveCommand(segment, toks, signal, skipClassifier = false) {
    if (!phraseOf(segment) || hasQuotedPhrase(segment)) return null;
    const parsed = parseStructuredEnvelope(segment);
    if (parsed) return parsed;
    const wire = wireCommandOf(toks);
    if (wire) return { command: wire, uncertain: false };
    if (skipClassifier) return null;
    return typeof this.#parts.commandOf === 'function' ? this.#parts.commandOf(segment, signal) : null;
  }

  async #hear(sound, isDictated, signal = this.#session.signal) {
    if (signal?.aborted) return undefined;
    if (this.#language) {
      const text = await this.#dictated(sound, this.#language, signal);
      if (signal?.aborted) return undefined;
      return this.#type(text, signal);
    }
    if (isDictated) return this.#end('the last sentence');
    const beginning = await this.#written(sound.slice(0, START_CHUNKS), undefined, signal);
    if (signal?.aborted) return undefined;
    const first = firstOf(beginning);
    const env = await this.#resolveCommand(first.part, first.toks, signal, first.toks.length > 8);
    if (signal?.aborted) return undefined;
    const startLang = env?.command === 'start_dictation' && !env.uncertain ? resolveStartLanguage(beginning, env.language) : '';
    if (!startLang) return undefined;
    this.#agent.stop();
    this.#agent = this.#fresh();
    [this.#language, this.#isDictated] = [startLang, true];
    const text = sound.length > START_CHUNKS ? await this.#dictated(sound, startLang, signal) : beginning;
    if (signal?.aborted) return undefined;
    const fullFirst = firstOf(text);
    const envFull = sound.length > START_CHUNKS ? await this.#resolveCommand(fullFirst.part, fullFirst.toks, signal) : env;
    if (signal?.aborted) return undefined;
    const started = envFull?.command === 'start_dictation' && !envFull.uncertain;
    const words = started ? fullFirst.rest : text;
    if (words || !text) return this.#type(words, signal);
    if (signal?.aborted) return undefined;
    return this.#tell(await this.#parts.screen.dictate(''));
  }

  async #dictated(sound, language, signal = this.#session.signal) {
    const pieces = piecesOf(sound);
    const isShortPiece = (piece) => pieces.length > 1 && piece.length <= PHRASE_CHUNKS;
    const whole = this.#written(sound, language, signal);
    const alone = pieces.map((piece) => (isShortPiece(piece) ? this.#written(piece, language, signal) : ''));
    const [text, ...heard] = await Promise.all([whole, ...alone]);
    if (signal?.aborted) return '';
    const flags = await Promise.all(
      heard.map(async (words) => {
        const env = await this.#resolveCommand(words, normalizeTokens(words), signal);
        return PHRASE_COMMANDS.has(classifyDictationCommand(words, { structured: env }).command);
      }),
    );
    if (signal?.aborted) return '';
    const inWhole = (words) => (isUnspacedScript(words) ? plain(text).includes(phraseOf(words)) : holds(plain(text), phraseOf(words)));
    if (!heard.some((words, at) => flags[at] && !inWhole(words))) return text;
    const parts = [[]];
    for (const [at, piece] of pieces.entries()) {
      if (flags[at]) parts.push(heard[at], []);
      else parts.at(-1).push(...piece);
    }
    const said = parts.filter(({ length }) => length);
    const texts = await Promise.all(said.map((part) => (Array.isArray(part) ? this.#written(part, language, signal) : part)));
    if (signal?.aborted || texts.includes('')) return '';
    const cjkEnd = language === displayLanguageOf('zh') || language === displayLanguageOf('ja') || isCjkPunctScript(texts[0] ?? '');
    const [end, space] = cjkEnd ? ['。', ''] : ['.', ' '];
    return texts.map((words) => (CLAUSE_PUNCT.has(words.trimEnd().at(-1) ?? '') ? words : words + end)).join(space);
  }

  async #written(sound, language, signal = this.#session.signal) {
    if (signal?.aborted) return '';
    const { ask, note } = this.#parts;
    try {
      const question = dictating(language);
      const raw = await ask({ sound, ...question }, signal);
      signal?.throwIfAborted();
      return typeof question.read === 'function' ? question.read(raw) : String(raw ?? '').trim();
    } catch (error) {
      signal?.throwIfAborted();
      note('transcribed', { error: error.message });
      return '';
    }
  }

  async #type(text, signal = this.#session.signal) {
    if (signal?.aborted || !this.#language) return undefined;
    const { screen, note, commandOf } = this.#parts;
    const { words, unsays, isOver, rest } = await dictatedIn(text, commandOf ?? null, signal);
    if (signal?.aborted || !this.#language) return undefined;
    const steps = Array(unsays).fill(['take back the last words', () => screen.unsay()]);
    if (words) steps.push([words.trim() ? `write “${words.trim()}”` : 'begin a new line', () => screen.dictate(apart(words))]);
    let place = text ? null : { refused: 'the last sentence did not get through. Please say it again' };
    for (const [does, step] of steps) {
      if (signal?.aborted) return undefined;
      place = await step();
      signal?.throwIfAborted();
      note(place.refused ? 'held' : 'step', { does });
    }
    if (signal?.aborted) return undefined;
    return isOver ? this.#end(rest && `“${rest}”`) : this.#tell(place ?? (await screen.dictate('')));
  }

  #tell({ into, refused }) {
    this.#session.signal.throwIfAborted();
    const ending = refused ? `Dictation is on, but ${refused}.` : `Dictation is on, into ${into}. Say “stop dictation” to end it.`;
    this.#parts.note('waiting', { ending });
  }

  #end(again = '') {
    this.#language = '';
    this.#parts.note('waiting', { ending: `Dictation is off. ${again ? `Please say ${again} again.` : 'Say what to do next.'}` });
  }
}
