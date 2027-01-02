// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { hasDuplicateJsonKeys } from '../contracts.mjs';
import { buildAgreementQuestion } from '../intent_prompts.mjs';
import { context } from './listing.mjs';

const isTruthyFlag = (v) => v === true || v === 'true' || v === 1 || v === '1';

export function readAgreement(raw) {
  const trimmed = String(raw ?? '').trim();
  if (trimmed === 'yes' || trimmed === 'not_yes') return trimmed;
  const open = trimmed.indexOf('{');
  const close = trimmed.lastIndexOf('}');
  if (open !== -1 && close > open) {
    const slice = trimmed.slice(open, close + 1);
    if (hasDuplicateJsonKeys(slice)) return 'not_yes';
    try {
      const obj = JSON.parse(slice);
      const ans = obj?.answer;
      if (ans !== 'yes' && ans !== 'not_yes') return '';
      if (ans === 'yes') {
        const conf = obj?.confidence !== undefined && obj?.confidence !== null ? Number(obj.confidence) : 1;
        if (!Number.isFinite(conf) || conf < 0.6) return 'not_yes';
        if (
          isTruthyFlag(obj?.uncertain) ||
          isTruthyFlag(obj?.withholds_commit) ||
          isTruthyFlag(obj?.stopBeforeCommit) ||
          isTruthyFlag(obj?.permissions?.stopBeforeCommit) ||
          obj?.confirmed === false ||
          obj?.confirmed === 'false' ||
          obj?.permissions?.allowCommit === false ||
          obj?.permissions?.allowCommit === 'false'
        ) return 'not_yes';
      }
      return ans;
    } catch {}
  }
  return '';
}

export const agreement = {
  question: (opts = {}) => buildAgreementQuestion(opts, context),
  read: readAgreement,
};
