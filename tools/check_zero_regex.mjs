#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex ECMAScript lexical/AST scanner, HTML `<input pattern>` detector, outbound
// `structured_outputs.regex` detector, and per-path zero-regex ratchet gate.
// IMPORTANT: This file itself must contain ZERO regular expressions (`selfSites === 0`).
import { readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const THIS_FILE = fileURLToPath(import.meta.url);
const ROOT_DIR = path.resolve(path.dirname(THIS_FILE), '..');

const VALUE_KEYWORDS = new Set(['this', 'true', 'false', 'null', 'super']);
const STMT_PAREN_KEYWORDS = new Set(['if', 'while', 'for', 'with', 'catch']);
const ALL_KEYWORDS = new Set([
  'await', 'break', 'case', 'catch', 'class', 'const', 'continue', 'debugger', 'default', 'delete',
  'do', 'else', 'export', 'extends', 'false', 'finally', 'for', 'function', 'if', 'import', 'in',
  'instanceof', 'let', 'new', 'null', 'of', 'return', 'static', 'super', 'switch', 'this', 'throw',
  'true', 'try', 'typeof', 'var', 'void', 'while', 'with', 'yield',
]);

const TWO_CHAR_OPS = new Set([
  '==', '!=', '<=', '>=', '&&', '||', '??', '++', '--', '=>', '+=', '-=', '*=', '%=', '&=', '|=', '^=', '<<', '>>', '**',
]);
const THREE_CHAR_OPS = new Set(['===', '!==', '>>>', '...', '<<=', '>>=', '**=', '&&=', '||=', '??=']);
const FOUR_CHAR_OPS = new Set(['>>>=']);

// Paths locked permanently at 0 regexes (JS literals, RegExp constructors, HTML `pattern`, and outbound `structured_outputs.regex`).
export const ZERO_REGEX_LOCKED_PATHS = Object.freeze([
  'apps/vlive/web',
  'tests/apps',
  'tools',
]);

export const MAX_TOTAL_RATCHET = Object.freeze({
  allJsSites: 0,
  appJsSites: 0,
  testsJsSites: 0,
  htmlPatternSites: 0,
  toolsJsSites: 0,
  zeroRegexSuiteSites: 0,
  outboundRegexSenders: 0,
});

const isAsciiDigit = (c) => c >= '0' && c <= '9';
const isAsciiAlpha = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
const isIdentStart = (c) => isAsciiAlpha(c) || c === '_' || c === '$' || c === '#' || (c.codePointAt(0) ?? 0) > 0x7f;
const isIdentPart = (c) => isIdentStart(c) || isAsciiDigit(c);
const isSpace = (c) => c === ' ' || c === '\t' || c === '\r' || c === '\n' || c === '\f' || c === '\v' || c === '\ufeff';

function buildLineStarts(src) {
  const starts = [0];
  for (let i = 0; i < src.length; i += 1) {
    if (src[i] === '\n') starts.push(i + 1);
  }
  return starts;
}

function lineColAt(lineStarts, offset) {
  let lo = 0;
  let hi = lineStarts.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (lineStarts[mid] <= offset) lo = mid + 1;
    else hi = mid - 1;
  }
  const lineIdx = Math.max(0, hi);
  return { line: lineIdx + 1, column: offset - lineStarts[lineIdx] + 1 };
}

function canStartRegex(prev) {
  if (!prev) return true;
  if (prev.type === 'kw') return !prev.afterDot && !VALUE_KEYWORDS.has(prev.value);
  if (prev.type === 'punc') {
    if (prev.value === 'expr-)' || prev.value === ']' || prev.value === '++' || prev.value === '--') return false;
    return true;
  }
  return false;
}

function scanTemplatePart(src, startIdx) {
  let i = startIdx;
  while (i < src.length) {
    const ch = src[i];
    if (ch === '\\') {
      i += 2;
      continue;
    }
    if (ch === '`') return { end: i + 1, interpolated: false };
    if (ch === '$' && src[i + 1] === '{') return { end: i + 2, interpolated: true };
    i += 1;
  }
  return { end: src.length, interpolated: false };
}

const GLOBAL_HOSTS = new Set(['globalThis', 'window', 'self']);
const IMPLICIT_REGEX_METHODS = new Set(['match', 'matchAll', 'search']);
const ASSIGN_OPS = new Set(['=', '??=', '||=', '&&=']);

function isKeyToken(tok, name) {
  if (!tok) return false;
  if (tok.type === 'id' && tok.value === name) return true;
  return tok.type === 'str' && (tok.value === `"${name}"` || tok.value === `'${name}'`);
}

function isCloseParenTok(tok) {
  return tok?.type === 'punc' && (tok.value === 'expr-)' || tok.value === 'stmt-)');
}

function findCloseBrace(tokens, openIdx) {
  let depth = 0;
  for (let k = openIdx; k < tokens.length; k += 1) {
    if (tokens[k].type === 'punc' && tokens[k].value === '{') depth += 1;
    else if (tokens[k].type === 'punc' && tokens[k].value === '}') {
      depth -= 1;
      if (depth === 0) return k;
    }
  }
  return tokens.length - 1;
}

function findCloseParen(tokens, openIdx) {
  let depth = 0;
  for (let k = openIdx; k < tokens.length; k += 1) {
    if (tokens[k].type === 'punc' && tokens[k].value === '(') depth += 1;
    else if (isCloseParenTok(tokens[k])) {
      depth -= 1;
      if (depth === 0) return k;
    }
  }
  return tokens.length - 1;
}

function objectBraceAfterAssign(tokens, eqIdx) {
  const t1 = tokens[eqIdx + 1];
  if (t1?.type === 'punc' && t1.value === '{') return eqIdx + 1;
  if (
    t1?.type === 'id' && !t1.afterDot && t1.value === 'Object' &&
    tokens[eqIdx + 2]?.value === '.' && tokens[eqIdx + 3]?.value === 'freeze' &&
    tokens[eqIdx + 4]?.value === '(' && tokens[eqIdx + 5]?.value === '{'
  ) {
    return eqIdx + 5;
  }
  return -1;
}

function extractObjectDefinedMethods(tokens, openBraceIdx, closeBraceIdx) {
  const found = new Set();
  let braceDepth = 0;
  let parenDepth = 0;
  let bracketDepth = 0;
  let atPropStart = true;
  for (let k = openBraceIdx + 1; k < closeBraceIdx; k += 1) {
    const t = tokens[k];
    if (t.type === 'punc') {
      if (t.value === '{') braceDepth += 1;
      else if (t.value === '}') braceDepth -= 1;
      else if (t.value === '(') parenDepth += 1;
      else if (isCloseParenTok(t)) parenDepth -= 1;
      else if (t.value === '[') bracketDepth += 1;
      else if (t.value === ']') bracketDepth -= 1;
      if (braceDepth === 0 && parenDepth === 0 && bracketDepth === 0 && t.value === ',') {
        atPropStart = true;
        continue;
      }
    }
    if (braceDepth !== 0 || parenDepth !== 0 || bracketDepth !== 0 || !atPropStart) continue;
    if ((t.type === 'id' || t.type === 'kw') && (t.value === 'async' || t.value === 'get' || t.value === 'set')) continue;
    if (t.type === 'punc' && t.value === '*') continue;
    atPropStart = false;
    let keyName = '';
    if (t.type === 'id' || t.type === 'kw') keyName = t.value;
    else if (t.type === 'str' && t.value.length >= 2) keyName = t.value.slice(1, -1);
    const nextTok = tokens[k + 1];
    if (IMPLICIT_REGEX_METHODS.has(keyName) && nextTok?.type === 'punc' && (nextTok.value === '(' || nextTok.value === ':')) {
      found.add(keyName);
    }
  }
  return found;
}

function collectLocalObjectMethods(tokens) {
  const localMethods = new Map();
  for (let idx = 0; idx < tokens.length; idx += 1) {
    const tok = tokens[idx];
    if (tok.type !== 'id' || tok.afterDot || !ASSIGN_OPS.has(tokens[idx + 1]?.value ?? '')) continue;
    const prevTok = tokens[idx - 1];
    if (prevTok?.type === 'punc' && (prevTok.value === '.' || prevTok.value === '?.')) continue;
    const braceIdx = objectBraceAfterAssign(tokens, idx + 1);
    if (braceIdx !== -1) {
      const closeIdx = findCloseBrace(tokens, braceIdx);
      const methods = extractObjectDefinedMethods(tokens, braceIdx, closeIdx);
      if (methods.size > 0) localMethods.set(tok.value, methods);
      else localMethods.delete(tok.value);
    } else {
      localMethods.delete(tok.value);
    }
  }
  return localMethods;
}

function matchRegExpTarget(tokens, idx, aliases) {
  const tok = tokens[idx];
  if (!tok) return null;
  if (tok.type === 'punc' && tok.value === '(') {
    const inner = matchRegExpTarget(tokens, idx + 1, aliases);
    if (inner && isCloseParenTok(tokens[inner.endIdx + 1])) {
      return { startIdx: idx, endIdx: inner.endIdx + 1, isAlias: inner.isAlias };
    }
    return null;
  }
  if (tok.type === 'id' && !tok.afterDot) {
    if (tok.value === 'RegExp') return { startIdx: idx, endIdx: idx, isAlias: false };
    if (aliases.has(tok.value)) return { startIdx: idx, endIdx: idx, isAlias: true };
    if (GLOBAL_HOSTS.has(tok.value)) {
      const n1 = tokens[idx + 1];
      const n2 = tokens[idx + 2];
      if (n1?.type === 'punc' && (n1.value === '.' || n1.value === '?.') && n2?.type === 'id' && n2.value === 'RegExp') {
        return { startIdx: idx, endIdx: idx + 2, isAlias: false };
      }
      if (n1?.type === 'punc' && n1.value === '[' && isKeyToken(n2, 'RegExp') && tokens[idx + 3]?.value === ']') {
        return { startIdx: idx, endIdx: idx + 3, isAlias: false };
      }
    }
  }
  return null;
}

function collectRegExpAliases(tokens) {
  const aliases = new Set();
  for (let pass = 0; pass < 3; pass += 1) {
    const beforeSize = aliases.size;
    for (let idx = 0; idx < tokens.length; idx += 1) {
      const tok = tokens[idx];
      if (tok.type === 'id' && !tok.afterDot && ASSIGN_OPS.has(tokens[idx + 1]?.value ?? '')) {
        if (matchRegExpTarget(tokens, idx + 2, aliases)) aliases.add(tok.value);
      } else if (tok.type === 'punc' && tok.value === '{') {
        const closeIdx = findCloseBrace(tokens, idx);
        const eqTok = tokens[closeIdx + 1];
        const hostTok = tokens[closeIdx + 2];
        if (eqTok?.value === '=' && hostTok?.type === 'id' && !hostTok.afterDot && GLOBAL_HOSTS.has(hostTok.value)) {
          for (let k = idx + 1; k < closeIdx; k += 1) {
            if (isKeyToken(tokens[k], 'RegExp') && tokens[k + 1]?.value === ':' && tokens[k + 2]?.type === 'id') {
              aliases.add(tokens[k + 2].value);
            }
          }
        }
      }
    }
    if (aliases.size === beforeSize) break;
  }
  return aliases;
}

function objectBlockHasRegex(tokens, openBraceIdx, closeBraceIdx, carriers) {
  let braceDepth = 0;
  let parenDepth = 0;
  let bracketDepth = 0;
  for (let k = openBraceIdx + 1; k < closeBraceIdx; k += 1) {
    const t = tokens[k];
    if (t.type === 'punc') {
      if (t.value === '{') braceDepth += 1;
      else if (t.value === '}') braceDepth -= 1;
      else if (t.value === '(') parenDepth += 1;
      else if (isCloseParenTok(t)) parenDepth -= 1;
      else if (t.value === '[') bracketDepth += 1;
      else if (t.value === ']') bracketDepth -= 1;
    }
    if (braceDepth !== 0 || parenDepth !== 0 || bracketDepth !== 0) continue;
    if (isKeyToken(t, 'regex') && tokens[k + 1]?.value === ':') return true;
    const prevVal = tokens[k - 1]?.value;
    const nextVal = tokens[k + 1]?.value;
    if (t.type === 'id' && !t.afterDot && t.value === 'regex' && (prevVal === '{' || prevVal === ',') && (nextVal === ',' || nextVal === '}' || nextVal === '=')) {
      return true;
    }
    if (t.type === 'punc' && t.value === '...' && tokens[k + 1]?.type === 'id' && !tokens[k + 1].afterDot && carriers.has(tokens[k + 1].value)) {
      return true;
    }
  }
  return false;
}

function exprHasRegexCarrier(tokens, startIdx, carriers) {
  let braceDepth = 0;
  let parenDepth = 0;
  let bracketDepth = 0;
  for (let k = startIdx; k < tokens.length; k += 1) {
    const t = tokens[k];
    if (braceDepth === 0 && parenDepth === 0 && bracketDepth === 0 && t.type === 'punc') {
      if (t.value === ',' || t.value === '}' || t.value === ']' || t.value === ';' || isCloseParenTok(t)) break;
    }
    if (t.type === 'punc' && t.value === '{') {
      const closeIdx = findCloseBrace(tokens, k);
      if (objectBlockHasRegex(tokens, k, closeIdx, carriers)) return true;
      braceDepth += 1;
      continue;
    }
    if (t.type === 'punc') {
      if (t.value === '}') braceDepth -= 1;
      else if (t.value === '(') parenDepth += 1;
      else if (isCloseParenTok(t)) parenDepth -= 1;
      else if (t.value === '[') bracketDepth += 1;
      else if (t.value === ']') bracketDepth -= 1;
    }
    if (t.type === 'id' && !t.afterDot && carriers.has(t.value)) return true;
  }
  return false;
}

function collectRegexCarrierVars(tokens) {
  const carriers = new Set();
  for (let pass = 0; pass < 3; pass += 1) {
    const beforeSize = carriers.size;
    for (let idx = 0; idx < tokens.length; idx += 1) {
      const tok = tokens[idx];
      if (tok.type !== 'id' || tok.afterDot) continue;
      if (ASSIGN_OPS.has(tokens[idx + 1]?.value ?? '')) {
        const braceIdx = objectBraceAfterAssign(tokens, idx + 1);
        if (braceIdx !== -1) {
          const closeIdx = findCloseBrace(tokens, braceIdx);
          if (objectBlockHasRegex(tokens, braceIdx, closeIdx, carriers)) carriers.add(tok.value);
        } else if (exprHasRegexCarrier(tokens, idx + 2, carriers)) {
          carriers.add(tok.value);
        }
      } else if (
        (tokens[idx + 1]?.value === '.' && tokens[idx + 2]?.value === 'regex' && ASSIGN_OPS.has(tokens[idx + 3]?.value ?? '')) ||
        (tokens[idx + 1]?.value === '[' && isKeyToken(tokens[idx + 2], 'regex') && tokens[idx + 3]?.value === ']' && ASSIGN_OPS.has(tokens[idx + 4]?.value ?? ''))
      ) {
        carriers.add(tok.value);
      }
    }
    if (carriers.size === beforeSize) break;
  }
  return carriers;
}

export function scanJsSource(src, relPath = '') {
  const lineStarts = buildLineStarts(src);
  const tokens = [];
  const sites = [];
  const parenStack = [];
  const braceStack = [];
  let prev = null;
  let i = 0;

  if (src.startsWith('#!')) {
    const nl = src.indexOf('\n');
    i = nl === -1 ? src.length : nl + 1;
  }

  while (i < src.length) {
    const ch = src[i];
    if (isSpace(ch)) {
      i += 1;
      continue;
    }
    if (ch === '/' && src[i + 1] === '/') {
      const nl = src.indexOf('\n', i + 2);
      i = nl === -1 ? src.length : nl + 1;
      continue;
    }
    if (ch === '/' && src[i + 1] === '*') {
      const close = src.indexOf('*/', i + 2);
      i = close === -1 ? src.length : close + 2;
      continue;
    }
    if (ch === "'" || ch === '"') {
      const quote = ch;
      const start = i;
      i += 1;
      while (i < src.length) {
        if (src[i] === '\\') {
          i += 2;
          continue;
        }
        if (src[i] === quote) {
          i += 1;
          break;
        }
        i += 1;
      }
      prev = { type: 'str', value: src.slice(start, i), offset: start, afterDot: false };
      tokens.push(prev);
      continue;
    }
    if (ch === '`') {
      const start = i;
      const res = scanTemplatePart(src, i + 1);
      i = res.end;
      if (res.interpolated) {
        braceStack.push('template');
        prev = { type: 'punc', value: '${', offset: start, afterDot: false };
      } else {
        prev = { type: 'str', value: '`...`', offset: start, afterDot: false };
      }
      tokens.push(prev);
      continue;
    }
    if (ch === '}' && braceStack.at(-1) === 'template') {
      braceStack.pop();
      const start = i;
      const res = scanTemplatePart(src, i + 1);
      i = res.end;
      if (res.interpolated) {
        braceStack.push('template');
        prev = { type: 'punc', value: '${', offset: start, afterDot: false };
      } else {
        prev = { type: 'str', value: '`...`', offset: start, afterDot: false };
      }
      tokens.push(prev);
      continue;
    }
    if (ch === '/') {
      if (canStartRegex(prev)) {
        const start = i;
        i += 1;
        let inClass = false;
        while (i < src.length) {
          const rc = src[i];
          if (rc === '\\') {
            i += 2;
            continue;
          }
          if (rc === '[') inClass = true;
          else if (rc === ']') inClass = false;
          else if (rc === '/' && !inClass) {
            i += 1;
            break;
          }
          i += 1;
        }
        while (i < src.length && isAsciiAlpha(src[i])) i += 1;
        const expr = src.slice(start, i);
        const pos = lineColAt(lineStarts, start);
        sites.push({ category: 'JavaScript', path: relPath, line: pos.line, column: pos.column, kind: 'literal', expression: expr });
        prev = { type: 'regex', value: expr, offset: start, afterDot: false };
        tokens.push(prev);
        continue;
      }
      const start = i;
      const op = src[i + 1] === '=' ? '/=' : '/';
      i += op.length;
      prev = { type: 'punc', value: op, offset: start, afterDot: false };
      tokens.push(prev);
      continue;
    }
    if (isAsciiDigit(ch) || (ch === '.' && isAsciiDigit(src[i + 1] ?? ''))) {
      const start = i;
      i += 1;
      while (i < src.length && (isIdentPart(src[i]) || src[i] === '.')) {
        if ((src[i] === 'e' || src[i] === 'E') && (src[i + 1] === '+' || src[i + 1] === '-')) {
          i += 2;
          continue;
        }
        i += 1;
      }
      prev = { type: 'num', value: src.slice(start, i), offset: start, afterDot: false };
      tokens.push(prev);
      continue;
    }
    if (isIdentStart(ch)) {
      const start = i;
      i += 1;
      while (i < src.length && isIdentPart(src[i])) i += 1;
      const word = src.slice(start, i);
      const afterDot = prev?.type === 'punc' && (prev.value === '.' || prev.value === '?.');
      const type = !afterDot && ALL_KEYWORDS.has(word) ? 'kw' : 'id';
      prev = { type, value: word, offset: start, afterDot };
      tokens.push(prev);
      continue;
    }
    const start = i;
    const s4 = src.slice(i, i + 4);
    const s3 = src.slice(i, i + 3);
    const s2 = src.slice(i, i + 2);
    let op = ch;
    if (FOUR_CHAR_OPS.has(s4)) op = s4;
    else if (THREE_CHAR_OPS.has(s3)) op = s3;
    else if (TWO_CHAR_OPS.has(s2) || (s2 === '?.' && !isAsciiDigit(src[i + 2] ?? ''))) op = s2;
    i += op.length;

    if (op === '(') {
      const kind = prev?.type === 'kw' && !prev.afterDot && STMT_PAREN_KEYWORDS.has(prev.value) ? 'stmt' : 'expr';
      parenStack.push(kind);
      prev = { type: 'punc', value: '(', offset: start, afterDot: false };
    } else if (op === ')') {
      const kind = parenStack.pop() ?? 'expr';
      prev = { type: 'punc', value: kind === 'stmt' ? 'stmt-)' : 'expr-)', offset: start, afterDot: false };
    } else if (op === '{') {
      braceStack.push('code');
      prev = { type: 'punc', value: '{', offset: start, afterDot: false };
    } else if (op === '}') {
      braceStack.pop();
      prev = { type: 'punc', value: '}', offset: start, afterDot: false };
    } else {
      prev = { type: 'punc', value: op, offset: start, afterDot: false };
    }
    tokens.push(prev);
  }

  // Detect direct/aliased `RegExp(...)` constructors, implicit `.match`/`.matchAll`/`.search` calls,
  // and direct/two-hop outbound `structured_outputs.regex` senders from token stream.
  const localObjectMethods = collectLocalObjectMethods(tokens);
  const regexpAliases = collectRegExpAliases(tokens);
  const regexCarrierVars = collectRegexCarrierVars(tokens);
  const seenSiteOffsets = new Set();
  const outboundSenders = [];

  for (let idx = 0; idx < tokens.length; idx += 1) {
    const tok = tokens[idx];

    const regTarget = matchRegExpTarget(tokens, idx, regexpAliases);
    if (regTarget) {
      const prev1 = tokens[idx - 1];
      const hasNew = prev1?.type === 'kw' && !prev1.afterDot && prev1.value === 'new';
      const afterTarget = tokens[regTarget.endIdx + 1];
      const callOpenIdx =
        afterTarget?.type === 'punc' && afterTarget.value === '('
          ? regTarget.endIdx + 1
          : afterTarget?.type === 'punc' && afterTarget.value === '?.' && tokens[regTarget.endIdx + 2]?.value === '('
            ? regTarget.endIdx + 2
            : -1;
      if (hasNew || callOpenIdx !== -1) {
        const anchor = hasNew ? prev1 : tok;
        if (!seenSiteOffsets.has(anchor.offset)) {
          seenSiteOffsets.add(anchor.offset);
          const pos = lineColAt(lineStarts, anchor.offset);
          const endTok = tokens[regTarget.endIdx];
          let endOff = endTok.offset + endTok.value.length;
          if (callOpenIdx !== -1) {
            const closeIdx = findCloseParen(tokens, callOpenIdx);
            endOff = tokens[closeIdx].offset + 1;
          }
          sites.push({
            category: 'JavaScript',
            path: relPath,
            line: pos.line,
            column: pos.column,
            kind: regTarget.isAlias ? 'constructor_alias' : 'constructor',
            expression: src.slice(anchor.offset, endOff),
          });
        }
        idx = regTarget.endIdx;
        continue;
      }
    }

    let implicitMethod = '';
    let methodEndIdx = idx;
    let recvTok = null;
    if (tok.type === 'id' && tok.afterDot && IMPLICIT_REGEX_METHODS.has(tok.value)) {
      implicitMethod = tok.value;
      methodEndIdx = idx;
      recvTok = tokens[idx - 2] ?? null;
    } else if (tok.type === 'punc' && tok.value === '[' && tokens[idx + 2]?.value === ']') {
      const inner = tokens[idx + 1];
      const key = inner?.type === 'str' && inner.value.length >= 2 ? inner.value.slice(1, -1) : '';
      if (IMPLICIT_REGEX_METHODS.has(key)) {
        implicitMethod = key;
        methodEndIdx = idx + 2;
        recvTok = tokens[idx - 1]?.value === '?.' ? (tokens[idx - 2] ?? null) : (tokens[idx - 1] ?? null);
      }
    }
    if (implicitMethod) {
      const afterM = tokens[methodEndIdx + 1];
      const callIdx =
        afterM?.type === 'punc' && afterM.value === '('
          ? methodEndIdx + 1
          : afterM?.type === 'punc' && afterM.value === '?.' && tokens[methodEndIdx + 2]?.value === '('
            ? methodEndIdx + 2
            : -1;
      if (callIdx !== -1) {
        const isLocalLiteralMethod =
          recvTok?.type === 'id' && !recvTok.afterDot && Boolean(localObjectMethods.get(recvTok.value)?.has(implicitMethod));
        if (!isLocalLiteralMethod && !seenSiteOffsets.has(tok.offset)) {
          seenSiteOffsets.add(tok.offset);
          const pos = lineColAt(lineStarts, tok.offset);
          const closeIdx = findCloseParen(tokens, callIdx);
          sites.push({
            category: 'JavaScript',
            path: relPath,
            line: pos.line,
            column: pos.column,
            kind: 'implicit_method',
            expression: src.slice(tok.offset, tokens[closeIdx].offset + 1),
          });
        }
      }
    }

    if (isKeyToken(tok, 'structured_outputs')) {
      const next1 = tokens[idx + 1];
      const prev1 = tokens[idx - 1];
      if (next1?.type === 'punc' && (next1.value === ':' || ASSIGN_OPS.has(next1.value))) {
        if (exprHasRegexCarrier(tokens, idx + 2, regexCarrierVars)) {
          const pos = lineColAt(lineStarts, tok.offset);
          outboundSenders.push({ category: 'Outbound field', path: relPath, line: pos.line, column: pos.column, kind: 'conditional sender', expression: 'structured_outputs.regex' });
        }
      } else if (
        tok.type === 'id' && !tok.afterDot &&
        (prev1?.value === '{' || prev1?.value === ',') &&
        (next1?.value === ',' || next1?.value === '}') &&
        regexCarrierVars.has('structured_outputs')
      ) {
        const pos = lineColAt(lineStarts, tok.offset);
        outboundSenders.push({ category: 'Outbound field', path: relPath, line: pos.line, column: pos.column, kind: 'conditional sender', expression: 'structured_outputs.regex' });
      } else if (
        (next1?.type === 'punc' && (next1.value === '.' || next1.value === '?.') && tokens[idx + 2]?.value === 'regex') ||
        (next1?.type === 'punc' && next1.value === '[' && isKeyToken(tokens[idx + 2], 'regex') && tokens[idx + 3]?.value === ']')
      ) {
        const pos = lineColAt(lineStarts, tok.offset);
        outboundSenders.push({ category: 'Outbound field', path: relPath, line: pos.line, column: pos.column, kind: 'property access', expression: 'structured_outputs.regex' });
      }
    }
  }

  sites.sort((a, b) => a.line - b.line || a.column - b.column);
  return { sites, outboundSenders };
}

export function scanHtmlSource(src, relPath = '') {
  const lineStarts = buildLineStarts(src);
  const sites = [];
  let i = 0;
  while (i < src.length) {
    if (src.startsWith('<!--', i)) {
      const end = src.indexOf('-->', i + 4);
      i = end === -1 ? src.length : end + 3;
      continue;
    }
    if (src[i] !== '<') {
      i += 1;
      continue;
    }
    const tagOpen = i;
    i += 1;
    while (i < src.length && isSpace(src[i])) i += 1;
    const nameStart = i;
    while (i < src.length && (isAsciiAlpha(src[i]) || isAsciiDigit(src[i]) || src[i] === '-')) i += 1;
    const tagName = src.slice(nameStart, i).toLowerCase();
    while (i < src.length && src[i] !== '>') {
      if (isSpace(src[i]) || src[i] === '/') {
        i += 1;
        continue;
      }
      const attrStart = i;
      while (i < src.length && !isSpace(src[i]) && src[i] !== '=' && src[i] !== '>' && src[i] !== '/') i += 1;
      const attrName = src.slice(attrStart, i).toLowerCase();
      while (i < src.length && isSpace(src[i])) i += 1;
      let attrVal = '';
      if (src[i] === '=') {
        i += 1;
        while (i < src.length && isSpace(src[i])) i += 1;
        if (src[i] === '"' || src[i] === "'") {
          const q = src[i++];
          const vStart = i;
          while (i < src.length && src[i] !== q) i += 1;
          attrVal = src.slice(vStart, i);
          if (src[i] === q) i += 1;
        } else {
          const vStart = i;
          while (i < src.length && !isSpace(src[i]) && src[i] !== '>') i += 1;
          attrVal = src.slice(vStart, i);
        }
      }
      if (tagName === 'input' && attrName === 'pattern') {
        const pos = lineColAt(lineStarts, tagOpen);
        const attrPos = lineColAt(lineStarts, attrStart);
        sites.push({ category: 'HTML', path: relPath, line: attrPos.line, column: attrPos.column, tagLine: pos.line, kind: 'URL input', expression: attrVal });
      }
    }
    if (src[i] === '>') i += 1;
  }
  return sites;
}

function walkRepoFiles(baseDir, relDir, out = []) {
  const absDir = path.join(baseDir, relDir);
  let entries = [];
  try {
    entries = readdirSync(absDir).sort();
  } catch {
    return out;
  }
  for (const name of entries) {
    if (name.startsWith('.') || name === 'node_modules' || name === '_modular_work') continue;
    const rel = `${relDir}/${name}`;
    const abs = path.join(baseDir, rel);
    const st = statSync(abs);
    if (st.isDirectory()) walkRepoFiles(baseDir, rel, out);
    else if (name.endsWith('.mjs') || name.endsWith('.js') || name.endsWith('.cjs') || name.endsWith('.html')) out.push(rel);
  }
  return out;
}

export function auditZeroRegex(rootDir = ROOT_DIR) {
  const selfSrc = readFileSync(THIS_FILE, 'utf8');
  const selfCheck = scanJsSource(selfSrc, 'tools/check_zero_regex.mjs');
  if (selfCheck.sites.length > 0) {
    throw new Error(`check_zero_regex.mjs must contain 0 regexes, found ${selfCheck.sites.length}`);
  }

  const files = [
    ...walkRepoFiles(rootDir, 'apps/vlive/web'),
    ...walkRepoFiles(rootDir, 'tests/apps'),
    ...walkRepoFiles(rootDir, 'tools'),
  ];

  const jsSites = [];
  const htmlSites = [];
  const outboundSenders = [];
  const byFile = new Map();

  for (const rel of files) {
    const src = readFileSync(path.join(rootDir, rel), 'utf8');
    if (rel.endsWith('.html')) {
      const found = scanHtmlSource(src, rel);
      htmlSites.push(...found);
      byFile.set(rel, found.length);
    } else {
      const res = scanJsSource(src, rel);
      jsSites.push(...res.sites);
      if (rel.startsWith('apps/')) outboundSenders.push(...res.outboundSenders);
      byFile.set(rel, res.sites.length);
    }
  }

  const appJsSites = jsSites.filter((s) => s.path.startsWith('apps/')).length;
  const testsJsSites = jsSites.filter((s) => s.path.startsWith('tests/')).length;
  const toolsJsSites = jsSites.filter((s) => s.path.startsWith('tools/')).length;
  const zeroRegexSuiteSites = jsSites.filter((s) => s.path.startsWith('tests/apps/zero_regex/')).length;

  const lockedViolations = [];
  for (const [rel, count] of byFile.entries()) {
    if (count === 0) continue;
    const isLocked = ZERO_REGEX_LOCKED_PATHS.some((locked) => rel === locked || rel.startsWith(`${locked}/`));
    if (isLocked) lockedViolations.push({ path: rel, count });
  }

  const ceilingViolations = [];
  if (jsSites.length > MAX_TOTAL_RATCHET.allJsSites) ceilingViolations.push(`allJsSites ${jsSites.length} > ${MAX_TOTAL_RATCHET.allJsSites}`);
  if (appJsSites > MAX_TOTAL_RATCHET.appJsSites) ceilingViolations.push(`appJsSites ${appJsSites} > ${MAX_TOTAL_RATCHET.appJsSites}`);
  if (testsJsSites > MAX_TOTAL_RATCHET.testsJsSites) ceilingViolations.push(`testsJsSites ${testsJsSites} > ${MAX_TOTAL_RATCHET.testsJsSites}`);
  if (htmlSites.length > MAX_TOTAL_RATCHET.htmlPatternSites) ceilingViolations.push(`htmlPatternSites ${htmlSites.length} > ${MAX_TOTAL_RATCHET.htmlPatternSites}`);
  if (toolsJsSites > MAX_TOTAL_RATCHET.toolsJsSites) ceilingViolations.push(`toolsJsSites ${toolsJsSites} > ${MAX_TOTAL_RATCHET.toolsJsSites}`);
  if (zeroRegexSuiteSites > MAX_TOTAL_RATCHET.zeroRegexSuiteSites) ceilingViolations.push(`zeroRegexSuiteSites ${zeroRegexSuiteSites} > ${MAX_TOTAL_RATCHET.zeroRegexSuiteSites}`);
  if (outboundSenders.length > MAX_TOTAL_RATCHET.outboundRegexSenders) ceilingViolations.push(`outboundRegexSenders ${outboundSenders.length} > ${MAX_TOTAL_RATCHET.outboundRegexSenders}`);

  return {
    selfSites: selfCheck.sites.length,
    totals: {
      allJsSites: jsSites.length,
      appJsSites,
      testsJsSites,
      toolsJsSites,
      zeroRegexSuiteSites,
      htmlPatternSites: htmlSites.length,
      outboundRegexSenders: outboundSenders.length,
    },
    jsSites,
    htmlSites,
    outboundSenders,
    byFile,
    lockedViolations,
    ceilingViolations,
    ok: lockedViolations.length === 0 && ceilingViolations.length === 0,
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === THIS_FILE) {
  const report = auditZeroRegex(ROOT_DIR);
  const auditOnly = process.argv.includes('--audit');
  console.log(JSON.stringify({ selfSites: report.selfSites, totals: report.totals, lockedViolations: report.lockedViolations, ceilingViolations: report.ceilingViolations, ok: report.ok }, null, 2));
  if (!auditOnly && !report.ok) process.exit(1);
}
