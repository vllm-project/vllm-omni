// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

export function normalizeIdentityText(value) {
  let text = '', gap = false;
  for (const ch of String(value ?? '').normalize('NFC').trim()) {
    if (!ch.trim() || ch === '\u0085') {
      gap = text.length > 0;
    } else {
      if (gap) text += ' ';
      text += ch;
      gap = false;
    }
  }
  return text;
}

const lower = value => normalizeIdentityText(value).toLowerCase();
const owner = c => lower(c.ownerContext ?? c.of ?? c.parentAnchor);
const present = id => id != null && id !== '';
const list = value => Array.isArray(value) ? value : [];
const sameId = (a, b) => a != null && b != null && String(a) === String(b);

function outcome(reason, candidates = [], requiresFreshValidation = false) {
  return Object.freeze({
    control: reason === 'ok' ? candidates[0] : null,
    candidates: Object.freeze(candidates),
    ambiguous: reason === 'ambiguous_target' || reason === 'ambiguous_unlabeled_twins',
    requiresFreshValidation,
    reason,
  });
}

export function matchScopedControl(target, controls = [], currentScope = {}, {
  sameObservation = false,
} = {}) {
  if (!target) return outcome('not_found');
  for (const key of ['envInstanceId', 'surfaceKey']) {
    const a = target[key], b = currentScope?.[key];
    if (present(a) && present(b) && a !== b) return outcome('scope_mismatch');
  }

  const usable = list(controls).filter(c => c && c.n !== 0 && !c.out);
  const sameGen = target.docGeneration == null || currentScope?.docGeneration == null ||
    Number(target.docGeneration) === Number(currentScope.docGeneration);
  const id = target.id ?? target.localControlId;
  const kind = lower(target.kind), name = lower(target.name), context = owner(target);
  function compatible(c) {
    const k = lower(c.kind), label = lower(c.name);
    return (!kind || !k || kind === k) && (!name || !label || name === label) &&
      (!context || context === owner(c));
  }

  if (sameGen && present(id)) {
    const byId = usable.filter(c => sameId(c.id, id) && compatible(c));
    if (byId.length === 1) {
      if (!name && !context) {
        const twins = usable.filter(c => compatible(c) && !lower(c.name) && !lower(c.of ?? c.ownerContext));
        if (twins.length > 1) return outcome('ambiguous_unlabeled_twins', byId, true);
      }
      return outcome('ok', byId);
    }
    if (byId.length > 1 && !name && !context) return outcome('ambiguous_target', byId, true);
  }

  // A displaced ID is only a hint. Require positive evidence before proposing its replacement.
  if (name || context) {
    const matches = usable.filter(c => compatible(c) && (!name || name === lower(c.name)));
    if (matches.length === 1) return outcome('ok', matches, !sameGen || id != null);
    if (matches.length > 1) return outcome('ambiguous_target', matches, true);
    return outcome('not_found');
  }

  if (sameObservation === true && sameGen && target.id == null && target.localControlId == null) {
    const keys = [target.on, target.n, target.tag].filter(present);
    const hits = usable.filter(c => keys.some(key => sameId(key, c.n) || sameId(key, c.tag)));
    if (hits.length > 1) return outcome('ambiguous_target', hits, true);
    if (hits.length && compatible(hits[0])) return outcome('ok', hits);
  }
  return outcome('not_found');
}

export function findControlStrictIdFirst(controls = [], localControlId = '', stepOn = null, {
  allowOrdinal = false,
  hasExplicitId = null,
} = {}) {
  const rows = list(controls);
  if (present(localControlId)) {
    const hit = rows.find(c => c && sameId(c.id, localControlId));
    if (hit) return hit;
  }
  if (hasExplicitId === true || allowOrdinal !== true) return null;
  return rows.find(c => c && (
    (present(localControlId) && (c.tag === localControlId || sameId(c.n, localControlId))) ||
    (stepOn != null && (c.n === stepOn || c.tag === stepOn))
  )) ?? null;
}

const positiveCount = q => Number.isInteger(q) && q >= 1;

function countResult(quantity, aliasConflict, refIds) {
  return Object.freeze({
    quantity: quantity ?? 1,
    quantitySource: quantity == null ? 'default_cap_one' : 'explicit_structured',
    aliasConflict,
    refIds: Object.freeze(refIds),
  });
}

export function resolveSubjectQuantity(intent = {}, resolvedControl = null, targetKey = '') {
  const refs = list(intent?.references), constraints = list(intent?.constraints);
  const name = lower(resolvedControl?.name), context = lower(resolvedControl?.of);
  function binds(r) {
    if (present(targetKey) && r.targetKey === targetKey) return true;
    if (present(r.anchorId) && sameId(r.anchorId, resolvedControl?.id)) return true;
    const hint = lower(r.hint);
    return hint !== '' && (hint === name || (!name && hint === context));
  }

  // Repeated evidence for the same reference is idempotent. Independent counts never sum.
  const quantities = new Set(), ids = new Set();
  for (const entries of [refs, constraints]) {
    for (const r of entries) {
      if (!positiveCount(r?.quantity) || r.quantitySource === 'default_cap_one' || !binds(r)) continue;
      quantities.add(r.quantity);
      if (present(r.refId)) ids.add(r.refId);
    }
  }
  if (quantities.size > 1 || ids.size > 1) return countResult(null, true, [...ids]);
  if (quantities.size === 1) return countResult(quantities.values().next().value, false, [...ids]);
  if (!refs.length && intent?.quantitySource === 'explicit_structured' && positiveCount(intent.requestedQuantity)) {
    return countResult(intent.requestedQuantity, false, []);
  }
  return countResult(null, false, []);
}
