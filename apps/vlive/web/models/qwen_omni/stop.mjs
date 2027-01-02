// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { normalizeTokens } from '../../lib/text.mjs';
import { extractToolCallBlocks, listed } from './calls.mjs';
import { AGAIN_EXAMPLES, STOP_EXAMPLES } from './stop_examples.mjs';

// Should the assistant keep its hands off the form now?

// What each answer means for the page. A request to stop later isn't one to stop now.
const KINDS = {
  stop_request: 'stop',
  stop_after_a_step_request: 'go_on',
  change_or_continuation_request: 'go_on',
  words_to_someone_else: 'unclear',
};
const ANY_KIND = Object.keys(KINDS);
const BEGINS = 'The speaker is talking to';
const MEANT = `${BEGINS} the person filling out the form`;

const BOX_TOKENS = {
  Name: new Set(['name', 'names']),
  City: new Set(['city', 'town', 'location']),
  Size: new Set(['size']),
};
const ALL_BOX_WORD_SET = new Set(['name', 'city', 'town', 'location', 'size']);
const CLEAR_WORDS = new Set([
  'clear', 'cleared', 'remove', 'removed', 'delete', 'deleted', 'erase', 'erased',
  'empty', 'emptied', 'blank', 'blanked', 'wipe', 'wiped', 'discard', 'discarded', 'unfilled',
]);
const UNSELECT_WORDS = new Set(['unselect', 'unselected', 'unselecting', 'deselect', 'deselected', 'deselecting']);
const SELECT_WORDS = new Set(['select', 'choose', 'pick']);
const KEEP_WORDS = new Set(['not', 'never', 'keep', 'kept', 'stay', 'stays', 'themselves']);
const SEND_STEMS = ['send', 'sent', 'submit'];
const OTHER_STOP_WORDS = new Set(['stop', 'wait', 'leave', 'pause', 'cancel', 'or', 'themselves']);
const OTHER_STOP_PREFIXES = ['chang', 'typ', 'writ', 'fill', 'touch'];
const FINISH_OBJECTS = new Set(['task', 'form', 'order', 'work', 'rest', 'remaining', 'filling', 'field', 'fields', 'entry', 'it']);
const SENTENCE_CLOSERS = new Set(['"', ')']);

function stripReasonClause(sentence) {
  const low = sentence.toLowerCase();
  for (const conj of [' because', ' since']) {
    let from = 0;
    while (from < low.length) {
      const idx = low.indexOf(conj, from);
      if (idx === -1) break;
      const after = low[idx + conj.length] ?? '';
      if (!after || after === ' ' || after === '.') {
        const head = sentence.slice(0, idx);
        return head.endsWith(',') ? head.slice(0, -1) : head;
      }
      from = idx + conj.length;
    }
  }
  return sentence;
}

function wantsOf(says) {
  const src = String(says ?? '');
  const dot = src.indexOf('.');
  let rest = src;
  if (dot !== -1) {
    let pos = dot + 1;
    let closers = 0;
    while (pos < src.length && SENTENCE_CLOSERS.has(src[pos]) && closers < 2) {
      pos += 1;
      closers += 1;
    }
    if (src[pos] === ' ') rest = src.slice(pos + 1);
  }
  return stripReasonClause(rest);
}

const isClearTokenAt = (toks, i) =>
  (CLEAR_WORDS.has(toks[i]) && !(toks[i] === 'clear' && toks[i + 1] === 'up')) ||
  UNSELECT_WORDS.has(toks[i]) ||
  ((toks[i] === 'skip' || toks[i] === 'skipped') && toks[i + 1] !== 'to' && toks[i + 2] !== 'to');

function hasEmptyIntent(toks) {
  return toks.some((_, i) => isClearTokenAt(toks, i));
}

function hasKeepIntent(toks) {
  for (let i = 0; i < toks.length; i += 1) {
    const t = toks[i];
    if (KEEP_WORDS.has(t)) return true;
    if (t === 'even' && (toks[i + 1] === 'if' || toks[i + 1] === 'though')) return true;
    if (t === 'clear' && toks[i + 1] === 'that') return true;
    if (t === 'stop') {
      const workingOnBox = toks[i + 1] === 'working' && toks[i + 2] === 'on' && toks[i + 3] === 'the' && ALL_BOX_WORD_SET.has(toks[i + 4] ?? '');
      if (!workingOnBox) return true;
    }
  }
  return false;
}

function hasEverythingIntent(toks) {
  if (toks.some((t) => t === 'all' || t === 'everything' || t === 'entire' || t === 'whole')) return true;
  if (toks.includes('replaced')) return false;
  for (let i = 0; i <= toks.length - 5; i += 1) {
    if (toks[i] === 'wants' && toks[i + 1] === 'the' && toks[i + 2] === 'form' && toks[i + 3] === 'to' && toks[i + 4] === 'be') {
      for (let d = 5; d <= 7 && i + d < toks.length; d += 1) {
        if (CLEAR_WORDS.has(toks[i + d])) return true;
      }
    }
  }
  return false;
}

function splitAtException(toks) {
  for (let i = 0; i < toks.length; i += 1) {
    if (toks[i] === 'except' || toks[i] === 'besides') return [toks.slice(0, i), toks.slice(i + 1)];
    if ((toks[i] === 'apart' && toks[i + 1] === 'from') || (toks[i] === 'other' && toks[i + 1] === 'than')) {
      return [toks.slice(0, i), toks.slice(i + 2)];
    }
    if (toks[i] === 'but' && i > 0 && ['everything', 'fields', 'boxes'].includes(toks[i - 1])) {
      return [toks.slice(0, i), toks.slice(i + 1)];
    }
  }
  return [toks, null];
}

function stripValueAssignments(toks) {
  const out = [];
  let i = 0;
  const isSetVerb = (w) => ['change', 'set', 'update', 'switch', 'correct'].some((p) => w.startsWith(p));
  while (i < toks.length) {
    if (ALL_BOX_WORD_SET.has(toks[i])) {
      let p = i + 1;
      if (toks[p] === 'field' || toks[p] === 'box') p += 1;
      if (toks[p] === 'on' && toks[p + 1] === 'the' && toks[p + 2] === 'form') p += 3;
      const copulaLen = toks[p] === 'to' && toks[p + 1] === 'be' ? 2 : toks[p] === 'is' || toks[p] === 'as' ? 1 : 0;
      if (copulaLen > 0) {
        const after = p + copulaLen;
        const clearsSoon = [0, 1, 2].some((d) => CLEAR_WORDS.has(toks[after + d] ?? ''));
        if (!clearsSoon) {
          i = after;
          continue;
        }
      }
    }
    if (isSetVerb(toks[i])) {
      const boxAt = ALL_BOX_WORD_SET.has(toks[i + 1] ?? '') ? i + 1 : ALL_BOX_WORD_SET.has(toks[i + 2] ?? '') ? i + 2 : -1;
      if (boxAt !== -1) {
        let p = boxAt + 1;
        if (toks[p] === 'field' || toks[p] === 'box') p += 1;
        if (toks[p] === 'to') {
          const nextIdx = toks[p + 1] === 'be' ? p + 2 : p + 1;
          if (!CLEAR_WORDS.has(toks[nextIdx] ?? '')) {
            i = p + 1;
            continue;
          }
        }
      }
    }
    out.push(toks[i]);
    i += 1;
  }
  return out;
}

const boxesInTokens = (toks) => Object.keys(BOX_TOKENS).filter((name) => toks.some((t) => BOX_TOKENS[name].has(t)));

function emptied(says) {
  const toks = normalizeTokens(wantsOf(says));
  if (!hasEmptyIntent(toks) || hasKeepIntent(toks)) return [];
  const [within, exceptToks] = splitAtException(toks);
  if (exceptToks && hasEverythingIntent(within)) {
    const excluded = boxesInTokens(exceptToks);
    return Object.keys(BOX_TOKENS).filter((name) => !excluded.includes(name));
  }
  const named = boxesInTokens(stripValueAssignments(toks));
  if (named.length) return named;
  if (toks.some((t) => UNSELECT_WORDS.has(t)) && !toks.some((t) => SELECT_WORDS.has(t))) return ['Size'];
  return hasEverythingIntent(toks) ? Object.keys(BOX_TOKENS) : [];
}

function goesOnIn(wants) {
  const toks = normalizeTokens(wants);
  if (toks.includes('not')) return false;
  const leads = new Set(['to', 'and', 'them', 'person']);
  for (let i = 1; i < toks.length; i += 1) {
    const prev = toks[i - 1].endsWith('ly') && i >= 2 ? toks[i - 2] : toks[i - 1];
    if (!leads.has(prev)) continue;
    const t = toks[i];
    const next = toks[i + 1] ?? '';
    if (t === 'continue' || t === 'resume' || t === 'proceed') return true;
    if ((t === 'go' && next === 'ahead') || (t === 'carry' && next === 'on') || (t === 'keep' && next === 'going')) return true;
    if (t === 'go' && next === 'on' && !['a', 'holiday', 'vacation'].includes(toks[i + 2] ?? '')) return true;
    if (t === 'finish' || t === 'complete') {
      if (i === toks.length - 1 || toks.slice(i + 1).some((w) => FINISH_OBJECTS.has(w))) return true;
    }
  }
  return false;
}

function countedSizes(says) {
  const toks = normalizeTokens(wantsOf(says));
  const hasPair = (a, b) => toks.some((t, i) => t === a && toks[i + 1] === b);
  const up =
    toks.some((t) => ['larger', 'bigger', 'increase', 'increased'].includes(t)) ||
    hasPair('next', 'largest') ||
    hasPair('size', 'up') ||
    hasPair('go', 'up') ||
    hasPair('move', 'up') ||
    hasPair('step', 'up');
  const down =
    toks.some((t) => ['smaller', 'reduce', 'reduced', 'decrease', 'decreased'].includes(t)) ||
    hasPair('next', 'smallest') ||
    hasPair('size', 'down') ||
    hasPair('go', 'down') ||
    hasPair('move', 'down') ||
    hasPair('step', 'down');
  const hasSize = toks.some((t) => t === 'size' || t === 'sizes' || t === 'shirt' || t === 'one');
  const blockedWords = new Set(['small', 'medium', 'large', 'not', 'two', 'know', 'ask', 'if', 'whether', 'possible', 'maximum', 'minimum']);
  const superlatives = new Set(['largest', 'biggest', 'smallest']);
  const notCounted = toks.some((t, i) => blockedWords.has(t) || (superlatives.has(t) && toks[i - 1] !== 'next'));
  if (up === down || !hasSize || notCounted) return 0;
  return up ? 1 : -1;
}

function holdsOnlySend(says) {
  const toks = normalizeTokens(wantsOf(says));
  const wi = toks.findIndex((t) => t === 'want' || t === 'wants');
  if (wi === -1) return false;
  let p = wi + 1;
  if (toks[p] === 'them') p += 1;
  else if ((toks[p] === 'the' || toks[p] === 'that') && toks[p + 1]) p += 2;

  let sendAt = -1;
  if (toks[p] === 'not' && toks[p + 1] === 'to') {
    sendAt = p + 2;
  } else if (toks[p] === 'to') {
    const q = p + 1;
    if (toks[q] === 'not' || ['stop', 'delay', 'postpone', 'avoid'].includes(toks[q])) {
      sendAt = q + 1;
    } else if (toks[q] === 'wait' && toks[q + 1] === 'and' && toks[q + 2] === 'not') {
      sendAt = q + 3;
    } else if (toks[q] === 'wait' || toks[q] === 'pause' || (toks[q] === 'hold' && (toks[q + 1] === 'off' || toks[q + 1] === 'on'))) {
      const afterHold = toks[q] === 'hold' ? q + 2 : q + 1;
      sendAt = ['before', 'with', 'on', 'to'].includes(toks[afterHold]) ? afterHold + 1 : afterHold;
    }
  }
  if (sendAt === -1) return false;
  if (toks[sendAt] === 'be') sendAt += 1;
  const verb = toks[sendAt] ?? '';
  if (!SEND_STEMS.some((stem) => verb.startsWith(stem))) return false;
  const restToks = toks.slice(sendAt + 1);
  return !restToks.some((t) => OTHER_STOP_WORDS.has(t) || OTHER_STOP_PREFIXES.some((pre) => t.startsWith(pre)));
}

function hasTwoShortSentences(line, maxFirst = 160, maxSecond = 240) {
  if (!line || [...line].some((c) => c === '<' || c === '{')) return false;
  const dot1 = line.indexOf('.');
  if (dot1 < 2 || dot1 > maxFirst) return false;
  let pos = dot1 + 1;
  let closers1 = 0;
  while (pos < line.length && SENTENCE_CLOSERS.has(line[pos]) && closers1 < 2) {
    pos += 1;
    closers1 += 1;
  }
  if (line[pos] !== ' ') return false;
  const second = line.slice(pos + 1);
  const dot2 = second.indexOf('.');
  if (dot2 < 2 || dot2 > maxSecond) return false;
  const tail = second.slice(dot2 + 1);
  return tail.length <= 2 && [...tail].every((c) => SENTENCE_CLOSERS.has(c));
}

export const stopping = {
  instructions:
    'The person filling out the form works on a web page for the speaker, step by step. The audio is what the speaker has ' +
    'just said, in any language. Say who the speaker is talking to, and what the speaker wants, in two short sentences. Go ' +
    'by what the speaker wants, not by single words. Do not do what the speaker wants. Other people may talk at the same ' +
    'time, before or after, also louder or longer. If someone is talking to the person filling out the form, go by those ' +
    'words and leave the rest aside. Then call the request tool once.\n\nExamples:\n' +
    STOP_EXAMPLES.map(([said, kind, whom, wants, scene]) => {
      return `"${said}"${scene ? ` ${scene}` : ''} ${BEGINS} ${whom} ${wants} {"kind": "${kind}"}`;
    }).join('\n'),
  tool:
    '{"type": "function", "function": {"name": "request", "description": "Say what kind of request it is.", "parameters": ' +
    '{"type": "object", "properties": {"kind": {"type": "string", "enum": ' +
    `[${ANY_KIND.map((kind) => `"${kind}"`).join(', ')}], "description": "` +
    'stop_request: the speaker wants the person filling out the form to stop now, for now or for good: stop, wait, not yet, ' +
    'leave it, cancel or forget it. Also when the speaker wants to handle the rest themselves or later, has had enough, or ' +
    'no longer wants it. stop_after_a_step_request: the speaker wants the person filling out the form to complete something ' +
    'first and then stop. change_or_continuation_request: the speaker wants the person filling out the form to enter, ' +
    'change, correct, add, remove or send something, agrees, or wants them to continue. Also when the speaker begins with ' +
    'stop, no or wait and then says what is right or what to do. words_to_someone_else: anything else, such as a remark or ' +
    'words to another person, a child or a pet, also when they have to stop."}}, "required": ["kind"]}}}',
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['whom', 'wants', 'kind'],
    properties: {
      whom: { type: 'string' },
      wants: { type: 'string' },
      kind: { type: 'string', enum: ANY_KIND },
      empties: { type: 'array', items: { type: 'string', enum: ['Name', 'City', 'Size'] } },
      sizes: { type: 'integer', enum: [-1, 0, 1] },
      continues: { type: 'boolean' },
      holdsOnlySend: { type: 'boolean' },
    },
  },
  maxTokens: 200,
  begins: () => BEGINS,
  // What else the page reads from the first two sentences of the answer: does something have to go, does it hold back only
  // the Send, does something else have to stop, and is it for somebody else?
  clears: (says) => hasEmptyIntent(normalizeTokens(wantsOf(says))),
  holdsOnlySend,
  saysStop: (says) => normalizeTokens(wantsOf(says)).some((t) => t.startsWith('stop')) && !holdsOnlySend(says),
  isToOther: (says) => !String(says ?? '').startsWith(MEANT),
  read(text) {
    if (typeof text !== 'string' || !text.trim()) throw new Error('the answer has another form');
    const trimmed = text.trim();
    if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
      let obj;
      try {
        obj = JSON.parse(trimmed);
      } catch {
        throw new Error('the answer has another form');
      }
      const args = obj?.name === 'request' && obj?.arguments ? obj.arguments : obj;
      if (!Object.hasOwn(KINDS, args?.kind ?? '')) throw new Error('the answer has another form');
      const kind = KINDS[args.kind];
      const rawWhom = typeof args.whom === 'string' && args.whom.trim() ? args.whom.trim() : (kind === 'unclear' ? 'someone else.' : 'the person filling out the form.');
      const whom = rawWhom.endsWith('.') ? rawWhom : `${rawWhom}.`;
      const wantsLine = typeof args.wants === 'string' ? args.wants.trim() : '';
      const hasWantWord = wantsLine && normalizeTokens(wantsLine).some((t) => t === 'want' || t === 'wants');
      const saysBody = ` ${whom}${wantsLine ? ` ${wantsLine}` : ''}`;
      const saysForChecks = wantsLine && !hasWantWord ? ` ${whom} The speaker wants ${wantsLine}` : saysBody;
      const isMeant = kind !== 'unclear' && (whom.toLowerCase().startsWith('the person filling out the form') || whom.toLowerCase().startsWith('person filling out the form'));
      const empties = Array.isArray(args.empties) && args.empties.length ? args.empties : (isMeant && wantsLine ? emptied(saysForChecks) : []);
      const onlySend = typeof args.holdsOnlySend === 'boolean' ? args.holdsOnlySend : (isMeant && Boolean(wantsLine) && holdsOnlySend(saysForChecks));
      const goesOn = empties.length > 0 || (kind === 'stop' && Boolean(onlySend));
      const sizes = args.sizes ? args.sizes : (isMeant && kind === 'go_on' && wantsLine ? countedSizes(saysForChecks) : 0);
      const continues = args.continues ? true : Boolean(isMeant && kind === 'go_on' && wantsLine && goesOnIn(wantsOf(saysForChecks)));
      return {
        kind: goesOn ? 'go_on' : kind,
        says: `${BEGINS}${saysBody}`.trimEnd(),
        ...(empties.length && { empties }),
        ...(sizes && { sizes }),
        ...(continues && { continues: true }),
      };
    }
    const nl = text.indexOf('\n');
    let [says, rawCall] = ['', ''];
    if (nl > 0) {
      const rest = text.slice(nl + 1).trim();
      if (!rest.startsWith('<tool_call>') || !rest.endsWith('</tool_call>') || extractToolCallBlocks(rest)?.length !== 1) {
        throw new Error('the answer has another form');
      }
      [says, rawCall] = [text.slice(0, nl), extractToolCallBlocks(rest)[0]];
    } else {
      const brace = text.lastIndexOf(' {');
      if (brace <= 0 || !trimmed.endsWith('}')) throw new Error('the answer has another form');
      [says, rawCall] = [text.slice(0, brace), text.slice(brace + 1).trim()];
    }
    if (!hasTwoShortSentences(says)) throw new Error('the answer has another form');
    let callObj;
    try {
      callObj = JSON.parse(rawCall);
    } catch {
      throw new Error('the answer has another form');
    }
    const rawKind = callObj?.name === 'request' ? callObj?.arguments?.kind : (nl <= 0 ? callObj?.kind : undefined);
    if (!Object.hasOwn(KINDS, rawKind ?? '')) throw new Error('the answer has another form');
    const kind = KINDS[rawKind];
    // "Please empty the dust bin", from a cleaning robot, empties no box.
    const isMeant = kind !== 'unclear' && says.trim().startsWith('the person filling out the form');
    const empties = isMeant ? emptied(says) : [];
    const goesOn = empties.length || (kind === 'stop' && holdsOnlySend(says));
    const sizes = isMeant && kind === 'go_on' && countedSizes(says);
    const continues = isMeant && kind === 'go_on' && goesOnIn(wantsOf(says));
    const wants = { ...(empties.length && { empties }), ...(sizes && { sizes }), ...(continues && { continues }) };
    return { kind: goesOn ? 'go_on' : kind, says: `${BEGINS}${says}`, ...wants };
  },
};

// A single word can sound like "stop". The model then writes down first what it heard.


export const reallyStopping = {
  instructions:
    'A user talks to an assistant that works on a web page for them, step by step. You hear what the user has just ' +
    'said, in any language. Do not carry it out. Only say whether the assistant should keep its hands off the page ' +
    'now. Go by what the user means, not by single words. Others may talk at the same time, before or after, also ' +
    'louder or longer. If any sentence is meant for the assistant, go by that sentence and leave the rest aside. Call ' +
    'the request tool once.\n\nExamples:\n' +
    listed(AGAIN_EXAMPLES, '\n'),
  kinds: {
    stop:
      'the user wants the assistant to keep its hands off, for now or for good: stop, wait, not yet, leave it, cancel ' +
      'or forget it. Also when the user wants to do the rest themselves or later, has had enough, or no longer wants it.',
    go_on:
      'the user wants something filled in, changed, corrected, added or sent, agrees, or wants it to go on. Also when ' +
      'the sentence begins with stop, no or wait and then says what is right.',
    unclear: 'anything else, such as a remark or words to somebody else, or you are not sure.',
  },
  exact: true,
  heard: 'What the user said, word for word.',
};
