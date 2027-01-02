// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Language-agnostic commit-withhold & action-signature helpers driven strictly by structured TurnIntent (zero natural-language word lists, zero regexes).
import { bare } from './words.mjs';

const isAsciiDigit = (c) => c >= '0' && c <= '9';

function stripCount(s) {
  const str = String(s ?? '');
  let out = '';
  for (let i = 0; i < str.length;) {
    const close = str[i] === '(' ? ')' : str[i] === '[' ? ']' : '';
    if (close) {
      let j = i + 1;
      while (j < str.length && isAsciiDigit(str[j])) j += 1;
      if (j > i + 1 && str[j] === close) { i = j + 1; continue; }
    }
    out += str[i];
    i += 1;
  }
  return bare(out);
}

export const actionSignature = (step, { kind = '', name = '', of = '', cell, place = '', where = '' } = {}) =>
  `${step?.do || 'click'}|${stripCount(name || kind)}|${stripCount(of)}|${stripCount(cell?.row || place || where)}`;

const pickTurnIntent = (input) =>
  input && typeof input === 'object' ? (input.turnIntent ?? input.intentIr?.turnIntent ?? input) : null;

export function isExplicitCommitOverride(utteranceOrJob, _button) {
  const ti = pickTurnIntent(utteranceOrJob);
  return Boolean(
    ti &&
    !ti.withholds_commit &&
    !ti.permissions?.stopBeforeCommit &&
    (ti.turn_act === 'confirm_yes' || ti.authorized_commit === 'submit_or_pay'),
  );
}

export function isLeft(utteranceOrJob, _button, _strict = false, maybeJob = null) {
  const ti = pickTurnIntent(utteranceOrJob) ?? pickTurnIntent(maybeJob);
  return Boolean(ti && (ti.withholds_commit === true || ti.permissions?.stopBeforeCommit === true));
}
