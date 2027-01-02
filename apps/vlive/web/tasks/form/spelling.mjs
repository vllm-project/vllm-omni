// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Is a name in a sentence, and is it spelled as it was said?
import { holds, normalizeTokens, plain, segmentWords } from '../../lib/text.mjs';

// From this likeness on, a word counts as the one that was said.
const IS_HEARD = 0.55;
const PHRASE_SEPS = new Set([',', ';', ':', '!', '?', '，', '；', '：', '！', '？', '。']);
const LIST_SEPS = new Set([',', '，', '、']);

function startsWithLower(word) {
  const s = String(word ?? '');
  if (!s) return false;
  const ch = String.fromCodePoint(s.codePointAt(0));
  return ch !== ch.toUpperCase() && ch === ch.toLowerCase();
}

const isProperOrCaseless = (word) => Boolean(String(word ?? '')) && !startsWithLower(word);

function splitPhrases(sentence) {
  const src = String(sentence ?? '');
  const out = [];
  let cur = '';
  for (let i = 0; i < src.length; i += 1) {
    const ch = src[i];
    if (PHRASE_SEPS.has(ch)) {
      out.push(cur);
      cur = '';
    } else if (ch === '.' && i + 1 < src.length && src[i + 1].trim() === '') {
      out.push(cur);
      cur = '';
      i += 1;
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out;
}

// How many letters two words share in the same order, from 0 to 1.
function likeness(one, other) {
  let row = new Array(other.length + 1).fill(0);
  for (const letter of one) {
    const next = [0];
    for (let at = 1; at <= other.length; at += 1) {
      next.push(letter === other[at - 1] ? row[at - 1] + 1 : Math.max(row[at], next[at - 1]));
    }
    row = next;
  }
  return (2 * row.at(-1)) / (one.length + other.length || 1);
}

// The words of a sentence that are most like this name. A name begins with a capital: "Um, and I live there" has no Ann.
// Small words count too for what the model has just typed: a transcript can turn “Krakow” into “cracker”.
function nearest(name, sentence, isTyped) {
  const [words, parts] = [segmentWords(sentence), segmentWords(name)];
  const isName = (span) => span.length === parts.length && (isTyped || span.some(isProperOrCaseless));
  const spans = words.map((_, at) => ({ at, span: words.slice(at, at + parts.length) })).filter(({ span }) => isName(span));
  const ranked = spans.map(({ at, span }) => ({ at, span, near: likeness(span.map(plain).join(' '), parts.map(plain).join(' ')) }));
  return ranked.reduce((best, one) => (one.near > best.near ? one : best), { span: [], near: 0 });
}

// Does a sentence say more than this name, and is that what was typed? After the name, another spelling counts too: “for
// Douglas Care, a small”. “Penelope, Lisbon” has a comma in between.
export function hasMore(typed, name, sentence) {
  return splitPhrases(sentence).some((phrase) => {
    const words = segmentWords(phrase);
    const isAfter = (at) => ` ${plain(words.slice(0, at).join(' '))}`.endsWith(` ${plain(name)}`);
    const isLast = (word, at) => isAfter(at) && (isProperOrCaseless(word) || holds(plain(typed), plain(word)));
    return holds(plain(phrase), plain(typed)) || words.some(isLast);
  });
}

// Is this the word that was said rather than the other one? The last sentence with one of them decides. If it has both, the
// longer one only counts when all its words are proper or caseless: “Jason Lee” rather than “Jason”. Two words in different
// places were both said, as in “Cairo, not Hamburg.”, also if one is spelled another way there. Then what the form had
// before doesn't count more.
export function isRather(value, other, sentences, isTyped = false) {
  const heard = sentences.map((sentence) => [nearest(value, sentence, isTyped), nearest(other, sentence, isTyped)]);
  const [first, second] = heard.findLast((both) => both.some(({ near }) => near >= IS_HEARD)) ?? [];
  if (!first) return false;
  const [before, after] = first.at < second.at ? [first, second] : [second, first];
  if (!isTyped && [first, second].every(({ near }) => near >= IS_HEARD) && before.at + before.span.length <= after.at) return false;
  if (first.near < 1 || second.near < 1) return first.near > second.near;
  const [longer, shorter] = [value, other].map((name) => ` ${segmentWords(name).map(plain).join(' ')} `);
  return longer.includes(shorter) && first.span.every(isProperOrCaseless);
}

// The names that may come up, as the user has listed them.
export function namesFrom(text) {
  const items = [];
  let cur = '';
  for (const ch of String(text ?? '')) {
    if (LIST_SEPS.has(ch)) {
      const trimmed = cur.trim();
      if (trimmed) items.push(trimmed);
      cur = '';
    } else {
      cur += ch;
    }
  }
  const tail = cur.trim();
  if (tail) items.push(tail);
  return [...new Set(items)];
}

const letters = (text) => normalizeTokens(text).join('');
export const onTheList = (names, text) => names.find((name) => letters(text) && letters(name) === letters(text));
